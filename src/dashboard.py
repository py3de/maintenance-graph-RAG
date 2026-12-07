"""Build the interactive dashboard (web/dashboard_template.html + web/engine.js) from the current data.

  python -m src.dashboard        -> writes dashboard.html
Used by app.py too, so Streamlit and the standalone HTML always show the same data.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"


def build_dashboard(data_dir: Path = ROOT / "data", eval_dir: Path = ROOT / "eval") -> str:
    from .pipeline import load_documents

    docs = []
    for d in load_documents(data_dir):
        item = {k: d[k] for k in ("id", "type", "title", "text", "fix", "meta")}
        if d.get("pattern"):
            item["pattern"] = d["pattern"]
        docs.append(item)
    read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    data = {
        "ontology": json.loads((data_dir / "ontology.json").read_text(encoding="utf-8")),
        "docs": docs,
        "queries": read(eval_dir / "queries.jsonl"),
        "hard": read(eval_dir / "queries_hard.jsonl"),
    }
    summary = eval_dir / "results_summary.json"
    if summary.exists():
        data["results"] = json.loads(summary.read_text(encoding="utf-8"))
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (WEB / "dashboard_template.html").read_text(encoding="utf-8")
    return html.replace("__DATA__", payload).replace("__ENGINE__", (WEB / "engine.js").read_text(encoding="utf-8"))


if __name__ == "__main__":
    out = ROOT / "dashboard.html"
    out.write_text(build_dashboard(), encoding="utf-8")
    print(f"wrote {out.name}")
