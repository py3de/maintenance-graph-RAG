"""Answer quality: are generated answers grounded in the retrieved records, and do they answer the question?

Metrics (definitions follow RAGAS; implemented here so any of the project's LLMs can be the judge and
every request is counted against the free quota):
  faithfulness      - the judge splits the answer into statements and checks each against the retrieved
                      records; share of supported statements (RAGAS "faithfulness")
  answer relevancy  - the judge writes 3 questions the answer would answer; mean cosine similarity to the
                      real question with the project's embedder (RAGAS "answer relevancy")
  citations valid   - share of cited record ids that were actually retrieved (no LLM needed)
  cites gold ticket - the answer cites a ticket of the correct fault pattern (no LLM needed)

    python -m eval.answer_quality                         # offline: extractive answers, citation metrics only
    python -m eval.answer_quality --llm gemini --limit 8  # Gemini answers + Gemini judge: 2 requests per question
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import llm as answer_llm  # noqa: E402
from src.agents.llm import QuotaExhausted, load_dotenv, make_chat  # noqa: E402
from src.pipeline import MaintenanceRAG  # noqa: E402

JUDGE = """You check answers of a maintenance assistant against the maintenance records it was given.
Return ONLY JSON:
{"statements": [{"text": "<one factual statement from the answer>", "supported": true|false}],
 "questions": ["<question 1 this answer would answer>", "<question 2>", "<question 3>"]}
Rules: split the answer into short self-contained factual statements (skip greetings and record ids);
"supported" is true only if the records state or directly imply it; write the questions in the
language of the answer."""


def parse_judge(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    st = [s for s in out.get("statements", []) if isinstance(s, dict) and "supported" in s]
    qs = [q for q in out.get("questions", []) if isinstance(q, str) and q.strip()]
    return {"statements": st, "questions": qs[:3]}


def cosine(embedder, a: str, others: list[str]) -> float:
    if not others:
        return 0.0
    vec = lambda t: (lambda v: np.asarray(v.toarray() if hasattr(v, "toarray") else v, dtype=float).ravel())(
        embedder.embed_query(t))
    q = vec(a)
    vs = [vec(o) for o in others]
    sims = [float(q @ v / (np.linalg.norm(q) * np.linalg.norm(v) + 1e-12)) for v in vs]
    return float(np.mean(sims))


def load_questions(limit: int | None) -> list[dict]:
    qs = [json.loads(l) for f in ("queries.jsonl", "queries_hard.jsonl")
          for l in open(ROOT / "eval" / f, encoding="utf-8") if l.strip()]
    if limit:  # take from both sets so the sample covers easy and hard wording
        easy, hard = [q for q in qs if q["qid"].startswith("Q")], [q for q in qs if q["qid"].startswith("H")]
        qs = (easy[: (limit + 1) // 2] + hard[: limit // 2])[:limit]
    return qs


def evaluate(rag: MaintenanceRAG, questions: list[dict], judge=None, k: int = 6) -> dict:
    pattern_of = {d["id"]: d.get("pattern") for d in rag.docs}
    rows, stopped = [], None
    for q in questions:
        try:
            docs = rag.retrieve(q["query"], k)
            answer, provider = answer_llm.generate(q["query"], docs)
            ids = {d["id"] for d in docs}
            cited = sorted(set(re.findall(r"\[((?:INC|MAN)-[\w-]+)\]", answer)))
            gold = set(q["gold_pattern"] if isinstance(q["gold_pattern"], list) else [q["gold_pattern"]])
            row = {"qid": q["qid"], "provider": provider, "cited": cited,
                   "citations_valid": (sum(c in ids for c in cited) / len(cited)) if cited else 0.0,
                   "cites_gold": any(pattern_of.get(c) in gold for c in cited), "faithfulness": None,
                   "answer_relevancy": None, "statements": None}
            if judge is not None:
                ctx = answer_llm.build_context(docs)
                turn = judge.chat(JUDGE, [{"role": "user", "content":
                                           f"Records:\n{ctx}\n\nAnswer to check:\n{answer}"}], [])
                j = parse_judge(turn.text)
                if j and j["statements"]:
                    row["statements"] = len(j["statements"])
                    row["faithfulness"] = sum(bool(s["supported"]) for s in j["statements"]) / len(j["statements"])
                if j:
                    row["answer_relevancy"] = cosine(rag.embedder, q["query"], j["questions"])
            rows.append(row)
            print(f"  [{len(rows)}/{len(questions)}] {q['qid']} cited {len(cited)} | valid {row['citations_valid']:.2f} | "
                  f"gold {'yes' if row['cites_gold'] else 'no '} | faith {row['faithfulness'] if row['faithfulness'] is not None else '-'}",
                  flush=True)
        except QuotaExhausted:
            stopped = f"daily quota used up after {len(rows)} of {len(questions)} questions"
            print("  stopped:", stopped)
            break
    mean = lambda key: (statistics.mean(r[key] for r in rows if r[key] is not None)
                        if any(r[key] is not None for r in rows) else None)
    return {"n": len(rows), "provider": rows[0]["provider"] if rows else None, "stopped": stopped,
            "summary": {"faithfulness": mean("faithfulness"), "answer_relevancy": mean("answer_relevancy"),
                        "citations_valid": mean("citations_valid"),
                        "cites_gold": (sum(r["cites_gold"] for r in rows) / len(rows)) if rows else None},
            "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="none", help="answer and judge model: none | gemini | anthropic | openai | ollama")
    ap.add_argument("--model", default=None, help="model id for the answers and the judge")
    ap.add_argument("--limit", type=int, default=None, help="number of questions (2 LLM requests each)")
    ap.add_argument("--preset", default=None)
    a = ap.parse_args()
    load_dotenv()
    os.environ["LLM_PROVIDER"] = a.llm
    if a.model:
        os.environ["LLM_MODEL"] = a.model
    rag = MaintenanceRAG(preset=a.preset)
    judge = None if a.llm == "none" else make_chat(a.llm, a.model)
    rep = evaluate(rag, load_questions(a.limit), judge)
    rep.update({"retrieval": rag.describe(), "judge": judge.name if judge else None})
    tag = a.llm if a.llm != "none" else "offline"
    (ROOT / "eval" / f"answer_quality_{tag}.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    f = lambda v: "–" if v is None else f"{v:.3f}"
    s = rep["summary"]
    lines = [f"# Answer quality ({tag}, {rep['n']} questions)", "",
             f"Answers: {rep['provider']} · judge: {rep['judge'] or 'none'} · retrieval: {rep['retrieval']}", "",
             "| Faithfulness | Answer relevancy | Citations valid | Cites a correct ticket |", "|---|---|---|---|",
             f"| {f(s['faithfulness'])} | {f(s['answer_relevancy'])} | {f(s['citations_valid'])} | {f(s['cites_gold'])} |"]
    if rep["stopped"]:
        lines += ["", f"Partial run: {rep['stopped']}."]
    if judge is None:
        lines += ["", "Faithfulness and answer relevancy need an LLM judge: `python -m eval.answer_quality --llm gemini --limit 8`."]
    out = ROOT / "eval" / f"answer_quality_{tag}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-6:]))
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
