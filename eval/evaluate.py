"""Benchmark retrievers on labelled queries.

Metrics (computed over incident tickets only):
  Hit@1, Hit@3   - is a ticket of the correct fault pattern in the top 1 / top 3?
  MRR            - mean reciprocal rank of the first correct ticket
  Recall@5       - share of the 3 correct tickets found in the top 5
Run:  python -m eval.evaluate
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline import MaintenanceRAG  # noqa: E402


def evaluate(rag: MaintenanceRAG, queries: list[dict], methods=("bm25", "dense", "graph", "hybrid")):
    incident_ids = {d["id"] for d in rag.docs if d["type"] == "incident"}
    pattern_of = {d["id"]: d["pattern"] for d in rag.docs if d["type"] == "incident"}
    results, per_query = {}, []
    for m in methods:
        h1 = h3 = mrr = rec5 = 0.0
        for q in queries:
            hits = [h.doc_id for h in rag.retrievers[m].search(q["query"], 30) if h.doc_id in incident_ids]
            gp = q["gold_pattern"] if isinstance(q["gold_pattern"], list) else [q["gold_pattern"]]
            gold = {i for i, p in pattern_of.items() if p in gp}
            ranks = [r for r, d in enumerate(hits, 1) if d in gold]
            first = ranks[0] if ranks else None
            h1 += first == 1
            h3 += bool(first and first <= 3)
            mrr += 1 / first if first else 0
            rec5 += len([r for r in ranks if r <= 5]) / min(5, len(gold))
            per_query.append({"method": m, "qid": q["qid"], "first_correct_rank": first})
        n = len(queries)
        results[m] = {"Hit@1": h1 / n, "Hit@3": h3 / n, "MRR": mrr / n, "Recall@5": rec5 / n}
    return results, per_query


def main():
    rag = MaintenanceRAG()
    print(f"Docs: {len(rag.docs)}  |  dense backend: {rag.dense.backend}")
    report = {}
    for name in ("queries", "queries_hard"):
        queries = [json.loads(l) for l in open(ROOT / "eval" / f"{name}.jsonl", encoding="utf-8")]
        results, per_query = evaluate(rag, queries)
        print(f"\n== {name} ({len(queries)} questions) ==")
        print(f"{'retriever':<10}" + "".join(f"{k:>10}" for k in next(iter(results.values()))))
        for m, r in results.items():
            print(f"{m:<10}" + "".join(f"{v:>10.3f}" for v in r.values()))
        misses = [p for p in per_query if p["method"] == "hybrid" and p["first_correct_rank"] != 1]
        if misses:
            print("hybrid not at rank 1:", ", ".join(f"{m['qid']}(rank {m['first_correct_rank']})" for m in misses))
        report[name] = {"summary": results, "per_query": per_query}
    out = ROOT / "eval" / "results.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
