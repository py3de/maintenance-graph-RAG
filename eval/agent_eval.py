"""Evaluate the diagnosis agent.

Question sets
  sensor - machine stops taken from the sensor data; only the machine data reveals the cause
           (gold cause = the recorded AI4I failure mode: TWF wear, HDF cooling, PWF power failure, OSF overstrain)
  text   - multi-hop questions from eval/multihop.jsonl, answerable from tickets and the causal graph
  sql    - natural-language questions about the machine data with gold SQL (needs a real LLM)

Configurations compared: the agent without sensor tools (text only) and with them.

  python -m eval.agent_eval                       # scripted stand-in, no key needed
  python -m eval.agent_eval --llm gemini          # Gemini (GEMINI_API_KEY in .env); also runs the SQL set
  python -m eval.agent_eval --llm gemini --limit 10
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agents.graph import DiagnosisAgent, TicketStore  # noqa: E402
from src.agents.llm import QuotaExhausted, make_chat  # noqa: E402
from src.agents.sensors import SensorDB  # noqa: E402
from src.agents.tools import Toolbox  # noqa: E402
from src.pipeline import MaintenanceRAG  # noqa: E402

QFILE = ROOT / "eval" / "agent_questions.jsonl"
SQLFILE = ROOT / "eval" / "sql_questions.jsonl"
MODE_CAUSE = {"TWF": "wear", "HDF": "cooling", "PWF": "power_failure", "OSF": "overstrain"}


def build_questions(db: SensorDB, per_mode: int = 6, seed: int = 7) -> list[dict]:
    rnd = random.Random(seed)
    events = [e for e in db.failures(limit=10000) if len(e["modes"]) == 1 and e["modes"][0] in MODE_CAUSE]
    out, n = [], 1
    for mode in MODE_CAUSE:
        pick = rnd.sample([e for e in events if e["modes"][0] == mode], per_mode)
        for i, e in enumerate(pick):
            d, t = e["ts"].split(" ")
            q = (f"{e['station']} stopped with a machine failure on {d} {t}. What is the most likely cause?" if i % 2 == 0 else
                 f"Maschinenstopp an {e['station']} am {d} {t}. Was ist die wahrscheinlichste Ursache?")
            out.append({"qid": f"S{n:02d}", "set": "sensor", "lang": "en" if i % 2 == 0 else "de", "query": q,
                        "station": e["station"], "gold_causes": [MODE_CAUSE[mode]], "mode": mode})
            n += 1
    multihop = [json.loads(l) for l in open(ROOT / "eval" / "multihop.jsonl", encoding="utf-8") if l.strip()]
    for j, m in enumerate(multihop[::3][:16]):
        out.append({"qid": f"T{j + 1:02d}", "set": "text", "lang": m["lang"], "query": m["query"],
                    "station": m["station"], "gold_causes": m["gold_causes"]})
    QFILE.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in out), encoding="utf-8")
    return out


def run_agent(agent: DiagnosisAgent, questions: list[dict]) -> dict:
    rows, stopped = [], None
    for q in questions:
        t0 = time.perf_counter()
        try:
            s = agent.start(q["query"])
        except QuotaExhausted as exc:
            stopped = f"daily quota used up after {len(rows)} of {len(questions)} questions"
            print(f"  stopped: {stopped}\n  {str(exc)[:160]}", flush=True)
            break
        ms = (time.perf_counter() - t0) * 1000
        r = s["result"]
        print(f"  [{len(rows) + 1}/{len(questions)}] {q['set']:<6} {r['cause'] or 'refused':<14} "
              f"{'ok ' if r['cause'] in q['gold_causes'] else 'MISS'} {ms / 1000:.1f}s", flush=True)
        rows.append({"qid": q["qid"], "set": q["set"], "cause": r["cause"], "gold": q["gold_causes"],
                     "correct": r["cause"] in q["gold_causes"], "refused": r["cause"] is None,
                     "steps": r["steps"], "tool_calls": r["tool_calls"], "ms": ms,
                     "ticket_pending": s["waiting_for_approval"]})
    summary = {}
    for name in ("sensor", "text", "all"):
        rs = [x for x in rows if name == "all" or x["set"] == name]
        if rs:
            summary[name] = {"n": len(rs), "accuracy": sum(x["correct"] for x in rs) / len(rs),
                             "refusal_rate": sum(x["refused"] for x in rs) / len(rs),
                             "avg_steps": statistics.mean(x["steps"] for x in rs),
                             "avg_tool_calls": statistics.mean(x["tool_calls"] for x in rs),
                             "median_ms": statistics.median(x["ms"] for x in rs)}
    return {"summary": summary, "rows": rows, "stopped": stopped}


def _fmt(name: str, s: dict) -> str:
    acc = lambda k: f"{s[k]['accuracy']:.3f} ({s[k]['n']})" if k in s else "–"
    a = s.get("all")
    if not a:
        return f"{name:<13} no questions answered"
    return (f"{name:<13} sensor acc {acc('sensor')} | text acc {acc('text')} | refusals {a['refusal_rate']:.2f} | "
            f"steps {a['avg_steps']:.1f} | tool calls {a['avg_tool_calls']:.1f} | median {a['median_ms']:.0f} ms")


def run_sql_eval(llm, db: SensorDB, limit: int | None = None) -> dict:
    """The model writes SQL for each question; its last successful result is compared with the gold result."""
    from src.agents.tools import SENSOR_TOOLS, Toolbox as _TB

    qs = [json.loads(l) for l in open(SQLFILE, encoding="utf-8") if l.strip()][:limit]
    tb = _TB(rag=None, sensors=db)
    tb.specs = [t for t in SENSOR_TOOLS if t["name"] == "run_sql"]
    system = "Answer questions about machine data by calling run_sql exactly once with a correct DuckDB query. Then reply DONE."
    rows = []
    for q in qs:
        gold = db.run_sql(q["sql"])["rows"]
        msgs, got, sql = [{"role": "user", "content": q["question"]}], None, None
        for _ in range(3):
            turn = llm.chat(system, msgs, tb.specs)
            if not turn.tool_calls:
                break
            c = turn.tool_calls[0]
            sql = c.args.get("sql")
            out, _, err = tb.call("run_sql", c.args)
            msgs += [{"role": "assistant", "content": turn.text, "tool_calls": [{"id": c.id, "name": c.name, "args": c.args}]},
                     {"role": "tool", "tool_call_id": c.id, "name": c.name, "content": out}]
            if not err:
                got = json.loads(out)["rows"]
                break
        rows.append({"qid": q["qid"], "correct": got is not None and _same(got, gold), "sql": sql})
    return {"n": len(rows), "accuracy": sum(r["correct"] for r in rows) / max(1, len(rows)), "rows": rows}


def _same(a, b) -> bool:
    norm = lambda rows: sorted(tuple(round(v, 1) if isinstance(v, float) else v for v in r) for r in rows)
    return norm(a) == norm(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="scripted", help="scripted | gemini | anthropic | openai | ollama")
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N questions per set (saves API quota)")
    ap.add_argument("--agents", default="both", choices=["both", "sensors", "text"],
                    help="which agent variants to run (one variant halves the API calls)")
    ap.add_argument("--no-sql", action="store_true", help="skip the text-to-SQL questions")
    a = ap.parse_args()

    rag, db = MaintenanceRAG(), SensorDB()
    questions = build_questions(db)
    if a.limit:
        questions = [q for s in ("sensor", "text") for q in [x for x in questions if x["set"] == s][: a.limit]]
    llm = make_chat(a.llm, a.model)
    report = {"llm": llm.name, "data_source": db.source, "questions": len(questions)}
    tmp = Path("/tmp") if Path("/tmp").exists() else ROOT
    variants = [v for v in (("text_only", None), ("with_sensors", db))
                if a.agents == "both" or (a.agents == "sensors") == (v[1] is not None)]
    quota_out = False
    for name, sensors in variants:
        if quota_out:
            break
        print(f"{name}: {len(questions)} questions with {llm.name}", flush=True)
        agent = DiagnosisAgent(llm, Toolbox(rag, sensors), tickets=TicketStore(tmp / "eval_tickets.jsonl"), audit_path=None)
        report[name] = run_agent(agent, questions)
        quota_out = bool(report[name]["stopped"])
        print(_fmt(name, report[name]["summary"]), flush=True)
    if llm.name == "scripted":
        report["sql"] = {"note": "needs a real LLM: python -m eval.agent_eval --llm gemini"}
    elif a.no_sql or quota_out:
        report["sql"] = {"note": "skipped"}
    else:
        try:
            report["sql"] = run_sql_eval(llm, db, a.limit)
            print(f"text-to-SQL accuracy {report['sql']['accuracy']:.3f} on {report['sql']['n']} questions")
        except QuotaExhausted:
            report["sql"] = {"note": "daily quota used up"}
            print("text-to-SQL stopped: daily quota used up")

    out = ROOT / "eval" / f"agent_eval_{llm.name.split(':')[0]}.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    lines = [f"# Agent evaluation ({llm.name}, data: {db.source})", "",
             "| Agent | Sensor questions accuracy | Text questions accuracy | Refusals | Avg steps | Avg tool calls | Median latency |",
             "|---|---|---|---|---|---|---|"]
    for name in ("text_only", "with_sensors"):
        s = report.get(name, {}).get("summary", {})
        if "all" not in s:
            continue
        acc = lambda k: f"{s[k]['accuracy']:.3f} (n={s[k]['n']})" if k in s else "–"
        lines.append(f"| {name.replace('_', ' ')} | {acc('sensor')} | {acc('text')} | "
                     f"{s['all']['refusal_rate']:.2f} | {s['all']['avg_steps']:.1f} | {s['all']['avg_tool_calls']:.1f} | {s['all']['median_ms']:.0f} ms |")
    stops = [f"{n.replace('_', ' ')}: {report[n]['stopped']}" for n in ("text_only", "with_sensors") if report.get(n, {}).get("stopped")]
    if stops:
        lines += ["", "Partial run: " + "; ".join(stops) + "."]
    if "accuracy" in report["sql"]:
        lines += ["", f"Text-to-SQL: {report['sql']['accuracy']:.3f} correct result sets on {report['sql']['n']} questions."]
    md = ROOT / "eval" / f"agent_eval_{llm.name.split(':')[0]}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
