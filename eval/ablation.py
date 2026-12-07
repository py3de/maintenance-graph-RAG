"""Ablation study: run every preset marked `ablation: true` in config.yaml and compare.

  python -m eval.ablation                    # all ablation presets
  python -m eval.ablation baseline e5-hybrid # selected presets

Presets whose models cannot be loaded (not installed, no internet) are reported as
skipped instead of failing, so the same command works offline and in CI.
Writes eval/ablation.md (table) and eval/ablation.json (all numbers).
"""
from __future__ import annotations

import json
import platform
import sys
import time
import traceback
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.evaluate import run  # noqa: E402
from src.config import list_presets  # noqa: E402
from src.pipeline import MaintenanceRAG  # noqa: E402


def main(names: list[str]):
    presets = list_presets(ablation_only=True)
    names = names or list(presets)
    rows, raw = [], {}
    for name in names:
        print(f"\n### {name}: {presets.get(name, name)}", flush=True)
        t0 = time.perf_counter()
        try:
            rag = MaintenanceRAG(preset=name)
            report = run(rag, ["dense", "hybrid"], quiet=True)
        except Exception as exc:  # model missing, no network, etc.
            reason = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
            print("  skipped:", reason)
            if "-v" in sys.argv:
                traceback.print_exc()
            rows.append({"preset": name, "label": presets.get(name, name), "skipped": reason})
            continue
        raw[name] = report
        h, hh = report["queries"]["summary"]["hybrid"], report["queries_hard"]["summary"]["hybrid"]
        d = report["queries_hard"]["summary"]["dense"]
        row = {"preset": name, "label": presets.get(name, name), "index_s": report["index_seconds"],
               "std_hit1": h["Hit@1"], "std_r5": h["Recall@5"], "hard_hit1": hh["Hit@1"], "hard_mrr": hh["MRR"],
               "hard_r5": hh["Recall@5"], "hard_dense_r5": d["Recall@5"],
               "p50": hh["p50_ms"], "p95": max(h["p95_ms"], hh["p95_ms"]), "total_s": time.perf_counter() - t0}
        rows.append(row)
        print(f"  hard Recall@5 {row['hard_r5']:.3f} | hard MRR {row['hard_mrr']:.3f} | p95 {row['p95']:.1f} ms")

    lines = [f"# Ablation ({date.today().isoformat()}, Python {platform.python_version()}, {platform.machine()})", "",
             "Hybrid = BM25 + dense + knowledge graph, fused with RRF + graph bonus (then reranked where noted).",
             "\"Dense only\" shows the embedding model on its own, on the hard set.", "",
             "| Configuration | Std Hit@1 | Std R@5 | Hard Hit@1 | Hard MRR | Hard R@5 | Dense-only hard R@5 | p95 ms | Index s |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "skipped" in r:
            lines.append(f"| {r['label']} | skipped: {r['skipped']} |  |  |  |  |  |  |  |")
        else:
            lines.append(f"| {r['label']} | {r['std_hit1']:.3f} | {r['std_r5']:.3f} | {r['hard_hit1']:.3f} | "
                         f"{r['hard_mrr']:.3f} | {r['hard_r5']:.3f} | {r['hard_dense_r5']:.3f} | {r['p95']:.0f} | {r['index_s']:.1f} |")
    md = "\n".join(lines) + "\n"
    (ROOT / "eval" / "ablation.md").write_text(md, encoding="utf-8")
    (ROOT / "eval" / "ablation.json").write_text(json.dumps({"rows": rows, "reports": raw}, indent=2))
    print("\n" + md)
    print("Saved eval/ablation.md and eval/ablation.json")


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("-")])
