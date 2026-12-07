"""Knowledge graph 2.0: model-based entity extraction, entity linking and graph candidates.

Pipeline (index time, not query time):
  1. an extractor finds spans in each document: GLiNER (live), or spans precomputed elsewhere
     (e.g. in the browser) and stored in data/extractions/<name>.jsonl
  2. a linker maps each span to an ontology entity of the same type:
       exact   - the span is already a known surface form
       table   - a precomputed similarity table (e.g. multilingual-e5 cosine, computed in the browser)
       char    - offline fallback: character n-gram similarity to the known surface forms
  3. spans that link to an entity under a surface form the ontology does not know yet become
     *synonym candidates*; spans that link to nothing become *new-entity candidates*
  4. candidates go to the review queue (src/review.py); approved synonyms extend the ontology,
     so both documents and queries are matched with them afterwards
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .kg import Entity, Ontology

# Ontology type -> natural-language label given to the zero-shot NER model.
TYPE_LABELS = {
    "component": "machine component",
    "symptom": "fault symptom",
    "cause": "root cause",
    "station": "production station",
}
LABEL_TYPES = {v: k for k, v in TYPE_LABELS.items()}


def text_key(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:16]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower().strip(".,;:!?()\"'"))


@dataclass
class Span:
    text: str
    label: str
    score: float
    start: int = -1
    end: int = -1

    @property
    def type(self) -> str | None:
        return LABEL_TYPES.get(self.label, self.label if self.label in TYPE_LABELS else None)


# ----------------------------------------------------------------------------- extractors
class GlinerExtractor:
    """Zero-shot NER with GLiNER (pip install gliner). Multilingual default model."""

    def __init__(self, model: str = "urchade/gliner_multi-v2.1", threshold: float = 0.3):
        from gliner import GLiNER

        self.name = f"gliner:{model}"
        self.model = GLiNER.from_pretrained(model)
        self.threshold = threshold

    def extract(self, text: str) -> list[Span]:
        preds = self.model.predict_entities(text, list(TYPE_LABELS.values()), threshold=self.threshold)
        return [Span(p["text"], p["label"], float(p["score"]), p.get("start", -1), p.get("end", -1)) for p in preds]


class PrecomputedExtractor:
    """Spans computed elsewhere, keyed by text_key(text). Missing texts yield no spans."""

    def __init__(self, path: str | Path, threshold: float = 0.0):
        self.path = Path(path)
        self.name = f"precomputed:{self.path.stem}"
        self.threshold = threshold
        self.spans: dict[str, list[Span]] = {}
        meta_lines = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if "meta" in rec:
                meta_lines.append(rec["meta"])
                continue
            self.spans[rec["key"]] = [Span(**s) for s in rec["spans"]]
        self.meta = meta_lines[0] if meta_lines else {}
        self.missing = 0

    def extract(self, text: str) -> list[Span]:
        spans = self.spans.get(text_key(text))
        if spans is None:
            self.missing += 1
            return []
        return [s for s in spans if s.score >= self.threshold]


def make_extractor(cfg: dict, root: Path):
    backend = (cfg.get("backend") or "none").lower()
    if backend == "none":
        return None
    if backend == "gliner":
        return GlinerExtractor(cfg.get("model") or "urchade/gliner_multi-v2.1", float(cfg.get("threshold", 0.3)))
    if backend == "precomputed":
        return PrecomputedExtractor(root / cfg["path"], float(cfg.get("threshold", 0.0)))
    raise ValueError(f"Unknown extractor backend: {backend}")


# ----------------------------------------------------------------------------- linking
@dataclass
class Link:
    span: Span
    entity: Entity | None
    similarity: float
    method: str  # exact | table | char | none


class SpanLinker:
    def __init__(self, ontology: Ontology, threshold: float = 0.8, table: dict | None = None,
                 char_threshold: float = 0.55, embedder=None):
        self.ont = ontology
        self.threshold = threshold
        self.char_threshold = char_threshold
        self.table = dict(table or {})  # {"<type>|<norm span>": [entity_key, similarity]}
        self.embedder = embedder        # any src.embeddings embedder, e.g. multilingual-e5 via FastEmbed
        self._names = {}
        self.surface = {}  # (type, norm surface) -> key
        self._char = {}
        for etype, keys in ontology.entities.items():
            names, owners = [], []
            for key, forms in keys.items():
                for f in forms:
                    self.surface[(etype, norm(f))] = key
                    names.append(norm(f))
                    owners.append(key)
            if names:
                vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4)).fit(names)
                self._char[etype] = (vec, normalize(vec.transform(names)), owners)

    def link(self, span: Span) -> Link:
        etype = span.type
        if etype not in self.ont.entities:
            return Link(span, None, 0.0, "none")
        n = norm(span.text)
        key = self.surface.get((etype, n))
        if key:
            return Link(span, Entity(etype, key), 1.0, "exact")
        if f"{etype}|{n}" not in self.table and self.embedder is not None:
            self.table[f"{etype}|{n}"] = self._embed_link(etype, span.text)
        hit = self.table.get(f"{etype}|{n}")
        if hit:
            k, sim = hit
            if k in self.ont.entities[etype] and sim >= self.threshold:
                return Link(span, Entity(etype, k), float(sim), "table")
            return Link(span, None, float(sim), "table")
        if etype in self._char:
            vec, mat, owners = self._char[etype]
            sims = np.asarray((mat @ normalize(vec.transform([n])).T).toarray()).ravel()
            i = int(sims.argmax())
            if sims[i] >= self.char_threshold:
                return Link(span, Entity(etype, owners[i]), float(sims[i]), "char")
            return Link(span, None, float(sims[i]), "char")
        return Link(span, None, 0.0, "none")


def _embed_link_impl(self, etype: str, text: str) -> list:
    """Cosine similarity of the span to each entity's canonical name (cached per type)."""
    if etype not in self._names:
        keys = list(self.ont.entities[etype])
        vecs = np.vstack([self.embedder.embed_query(self.ont.entities[etype][k][0]) for k in keys])
        self._names[etype] = (keys, vecs)
    keys, vecs = self._names[etype]
    sims = vecs @ np.asarray(self.embedder.embed_query(text)).ravel()
    i = int(sims.argmax())
    return [keys[i], round(float(sims[i]), 4)]


SpanLinker._embed_link = _embed_link_impl


def load_link_table(path: str | Path | None) -> dict:
    if not path or not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- candidates
@dataclass
class Candidate:
    id: str
    kind: str                 # synonym | new_entity
    type: str
    surface: str
    entity_key: str | None    # target entity for a synonym
    score: float              # mean span score x link similarity
    method: str
    doc_ids: list[str] = field(default_factory=list)
    status: str = "pending"   # pending | approved | rejected
    note: str = ""

    def to_json(self) -> dict:
        return asdict(self)


def build_candidates(docs: list[dict], extractor, linker: SpanLinker, min_score: float = 0.0) -> tuple[list[Candidate], dict]:
    """Run extraction + linking over documents.

    Returns (candidates, doc_links) where doc_links[doc_id] is the set of entities the model
    linked in that document (used directly as graph edges in 'auto' mode).
    """
    agg: dict[tuple, dict] = {}
    doc_links: dict[str, set] = defaultdict(set)
    for d in docs:
        for span in extractor.extract(d["text"]):
            ln = linker.link(span)
            if ln.entity is not None:
                doc_links[d["id"]].add(ln.entity)
                if ln.method == "exact":
                    continue
                k = ("synonym", ln.entity.type, norm(span.text), ln.entity.key)
            else:
                if span.type is None:
                    continue
                k = ("new_entity", span.type, norm(span.text), None)
            a = agg.setdefault(k, {"scores": [], "docs": set(), "surface": span.text.strip(), "method": ln.method})
            a["scores"].append(span.score * (ln.similarity if ln.entity is not None else 1.0))
            a["docs"].add(d["id"])
    cands = []
    for (kind, etype, n, key), a in agg.items():
        score = float(np.mean(a["scores"]))
        if score < min_score:
            continue
        cid = text_key(f"{kind}|{etype}|{n}|{key}")
        cands.append(Candidate(cid, kind, etype, a["surface"], key, round(score, 4), a["method"], sorted(a["docs"])))
    cands.sort(key=lambda c: (-len(c.doc_ids), -c.score))
    return cands, doc_links


def entity_quality(pred: dict[str, set], gold: dict[str, set], types=("component", "symptom", "cause", "station")) -> dict:
    """Micro precision / recall / F1 of extracted entities per type, against reference entity sets."""
    out = {}
    for t in list(types) + ["all"]:
        tp = fp = fn = 0
        for doc_id in gold:
            p = {e for e in pred.get(doc_id, set()) if t == "all" and e.type in types or e.type == t}
            g = {e for e in gold[doc_id] if t == "all" and e.type in types or e.type == t}
            tp += len(p & g)
            fp += len(p - g)
            fn += len(g - p)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[t] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                  "tp": tp, "fp": fp, "fn": fn}
    return out
