"""Expert review queue for knowledge-graph candidates.

Candidates (proposed synonyms, new entities, relations) are stored in a JSON Lines file with a
status. Only approved items change the graph, so a maintenance expert stays in control.
Every decision is logged with a timestamp, which doubles as an audit trail.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .extraction import Candidate


class ReviewStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.items: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.items[rec["id"]] = rec

    def merge(self, candidates: list[Candidate]) -> int:
        """Add new candidates; keep earlier decisions for ones already reviewed. Returns # added."""
        added = 0
        for c in candidates:
            if c.id in self.items:
                old = self.items[c.id]
                old["doc_ids"] = sorted(set(old.get("doc_ids", [])) | set(c.doc_ids))
                old["score"] = c.score
            else:
                self.items[c.id] = c.to_json()
                added += 1
        return added

    def decide(self, cid: str, status: str, entity_key: str | None = None, note: str = "") -> dict:
        if status not in ("approved", "rejected", "pending"):
            raise ValueError(status)
        rec = self.items[cid]
        rec["status"] = status
        if entity_key is not None:  # an expert may re-point a synonym to another entity
            rec["entity_key"] = entity_key
            rec["kind"] = "synonym"
        rec["note"] = note
        rec["decided_at"] = datetime.now().isoformat(timespec="seconds")
        return rec

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rows = sorted(self.items.values(), key=lambda r: (r["status"] != "pending", -len(r.get("doc_ids", [])), -r["score"]))
        self.path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    def by_status(self, status: str) -> list[dict]:
        return [r for r in self.items.values() if r["status"] == status]

    def approved_synonyms(self) -> list[tuple[str, str, str]]:
        return [(r["type"], r["entity_key"], r["surface"]) for r in self.by_status("approved")
                if r["kind"] == "synonym" and r.get("entity_key")]

    def counts(self) -> dict:
        out = {"pending": 0, "approved": 0, "rejected": 0}
        for r in self.items.values():
            out[r["status"]] = out.get(r["status"], 0) + 1
        return out
