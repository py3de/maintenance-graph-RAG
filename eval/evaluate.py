"""Benchmark retrievers on labelled queries.

Metrics (computed over incident tickets only):
  Hit@1, Hit@3   - is a ticket of the correct fault pattern in the top 1 / top 3?
  MRR            - mean reciprocal rank of the first correct ticket
  Recall@5       - share of the correct tickets found in the top 5 (max 5)
  p50/p95 ms     - search latency per query (index build excluded)

  python -m eval.evaluate                          # default config
  python -m eval.evaluate --preset e5-hybrid       # any preset from config.yaml
  python -m eval.evaluate --check eval/baseline.json   # quality gate (exit 1 on regression)
  python -m eval.evaluate --write-baseline         # refresh eval/baseline.json from this run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline import MaintenanceRAG  # noqa: E402

SETS = ("queries", "queries_hard")
METRICS = ("Hit@1", "Hit@3", "MRR", "Recall@5")


def load_queries(name: str) -> list[dict]:
    return [json.loads(l) for l in open(ROOT / "eval" / f"{name}.jsonl", encoding="utf-8") if l.strip()]


def evaluate(rag: MaintenanceRAG, queries: list[dict], methods=("bm25", "dense", "graph", "hybrid")):
    incident_ids = {d["id"] for d in rag.docs if d["type"] == "incident"}
    pattern_of = {d["id"]: d["pattern"] for d in rag.docs if d["type"] == "incident"}
    results, per_query = {}, []
    for m in methods:
        if m not in rag.retrievers:
            continue
        h1 = h3 = mrr = rec5 = 0.0
        lat = []
        for q in queries:
            t0 = time.perf_counter()
            raw = rag.retrievers[m].search(q["query"], 30)
            lat.append((time.perf_counter() - t0) * 1000)
            hits = [h.doc_id for h in raw if h.doc_id in incident_ids]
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
        results[m] = {"Hit@1": h1 / n, "Hit@3": h3 / n, "MRR": mrr / n, "Recall@5": rec5 / n,
                      "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95))}
    return results, per_query


def run(rag: MaintenanceRAG, methods=("bm25", "dense", "graph", "hybrid"), quiet: bool = False) -> dict:
    report = {"config": rag.describe(), "index_seconds": rag.index_seconds}
    if not quiet:
        print(f"{rag.describe()}\nDocs: {len(rag.docs)}  |  index build {rag.index_seconds:.2f}s")
    for name in SETS:
        queries = load_queries(name)
        results, per_query = evaluate(rag, queries, methods)
        report[name] = {"summary": results, "per_query": per_query}
        if quiet:
            continue
        print(f"\n== {name} ({len(queries)} questions) ==")
        print(f"{'retriever':<14}" + "".join(f"{k:>10}" for k in METRICS) + f"{'p50 ms':>9}{'p95 ms':>9}")
        for m, r in results.items():
            print(f"{m:<14}" + "".join(f"{r[k]:>10.3f}" for k in METRICS) + f"{r['p50_ms']:>9.1f}{r['p95_ms']:>9.1f}")
        misses = [p for p in per_query if p["method"] == "hybrid" and p["first_correct_rank"] != 1]
        if misses:
            print("hybrid not at rank 1:", ", ".join(f"{m['qid']}(rank {m['first_correct_rank']})" for m in misses))
    return report


def check(report: dict, baseline_path: Path, tolerance: float) -> list[str]:
    """Return regressions: hybrid metrics more than `tolerance` below the stored baseline."""
    base = json.loads(Path(baseline_path).read_text())
    problems = []
    for s, metrics in base["hybrid"].items():
        for k, v in metrics.items():
            now = report[s]["summary"]["hybrid"][k]
            if now < v - tolerance:
                problems.append(f"{s} {k}: {now:.3f} < baseline {v:.3f} - {tolerance}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default=None)
    ap.add_argument("--check", type=Path, default=None, help="baseline JSON to compare against")
    ap.add_argument("--tolerance", type=float, default=0.02)
    ap.add_argument("--write-baseline", action="store_true")
    a = ap.parse_args()

    rag = MaintenanceRAG(preset=a.preset)
    methods = ["bm25", "dense", "graph", "hybrid"] + (["qdrant_hybrid"] if "qdrant_hybrid" in rag.retrievers else [])
    report = run(rag, methods)
    out = ROOT / "eval" / "results.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out.relative_to(ROOT)}")

    if a.write_baseline:
        b = {"config": report["config"], "hybrid": {s: {k: round(report[s]["summary"]["hybrid"][k], 4) for k in METRICS} for s in SETS}}
        (ROOT / "eval" / "baseline.json").write_text(json.dumps(b, indent=2) + "\n")
        print("Wrote eval/baseline.json")
    if a.check:
        problems = check(report, a.check, a.tolerance)
        if problems:
            print("\nQUALITY GATE FAILED:\n  " + "\n  ".join(problems))
            sys.exit(1)
        print(f"\nQuality gate passed (tolerance {a.tolerance}).")


if __name__ == "__main__":
    main()
