"""Publish the dashboard to a free Hugging Face Static Space.

    python scripts/publish_hf_space.py --space py3de/maintenance-graph-rag          # needs HF_TOKEN
    python scripts/publish_hf_space.py --space py3de/maintenance-graph-rag --dry-run  # only build the folder

Only two files go to the Space: index.html (the standalone dashboard) and a README.md whose YAML header
tells Hugging Face it is a static Space. Static Spaces need no compute and are free.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CARD = """---
title: Maintenance Graph RAG
emoji: 🔧
colorFrom: gray
colorTo: yellow
sdk: static
pinned: false
short_description: Hybrid Graph RAG for manufacturing maintenance
---

# Maintenance Graph RAG: interactive dashboard

Hybrid retrieval (BM25 + vectors + knowledge graph) over maintenance tickets and manuals of a
fuel-injector assembly line, with causal diagnosis, benchmarks and per-phase model results.
Search and the knowledge graph run in your browser; nothing is sent to a server.

Source code: {repo}
"""


def build(out: Path, repo_url: str) -> Path:
    page = ROOT / "dashboard.html"
    if not page.exists():
        sys.exit("dashboard.html not found; run: python -m src.dashboard")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy(page, out / "index.html")
    (out / "README.md").write_text(CARD.format(repo=repo_url), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default=os.getenv("HF_SPACE_ID"), help="owner/name of the Space")
    ap.add_argument("--repo-url", default=os.getenv("REPO_URL", "https://github.com/py3de/maintenance-graph-RAG"))
    ap.add_argument("--out", default=str(ROOT / "build" / "hf-space"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    folder = build(Path(a.out), a.repo_url)
    print(f"built {folder}: " + ", ".join(sorted(p.name for p in folder.iterdir())))
    if a.dry_run:
        return
    if not a.space or "/" not in a.space:
        sys.exit("set --space owner/name (or HF_SPACE_ID)")
    token = os.getenv("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(a.space, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(repo_id=a.space, repo_type="space", folder_path=str(folder),
                      commit_message="Update dashboard from GitHub")
    print(f"published: https://huggingface.co/spaces/{a.space}")

if __name__ == "__main__":
    main()
