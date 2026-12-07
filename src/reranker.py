"""Cross-encoder rerankers for the second retrieval stage.

A cross-encoder reads query and document together, which is slower than vector search
but much more precise, so it only re-scores the top-N fused candidates.
"""
from __future__ import annotations

import numpy as np


class Reranker:
    name = "none"

    def score(self, query: str, docs: list[str]) -> list[float]:
        raise NotImplementedError


class FastEmbedReranker(Reranker):
    def __init__(self, model: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = f"fastembed:{model}"
        self.model = TextCrossEncoder(model_name=model)

    def score(self, query, docs):
        return [float(s) for s in self.model.rerank(query, docs)]


class SentenceTransformerReranker(Reranker):
    def __init__(self, model: str):
        from sentence_transformers import CrossEncoder

        self.name = f"st:{model}"
        self.model = CrossEncoder(model)

    def score(self, query, docs):
        return [float(s) for s in self.model.predict([(query, d) for d in docs])]


def make_reranker(cfg: dict) -> Reranker | None:
    backend = (cfg.get("backend") or "none").lower()
    if backend == "none":
        return None
    model = cfg.get("model") or "BAAI/bge-reranker-v2-m3-int8"
    if backend == "fastembed":
        return FastEmbedReranker(model)
    if backend in ("sentence-transformers", "st"):
        return SentenceTransformerReranker(model)
    raise ValueError(f"Unknown reranker backend: {backend}")


def _minmax(x: np.ndarray) -> np.ndarray:
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.ones_like(x)


def rerank_hits(hits, texts: dict[str, str], query: str, reranker: Reranker, top_n: int = 20, blend: float = 0.0):
    """Re-score the first top_n hits; the rest keep their order below them.

    blend = 0   -> pure cross-encoder order
    blend = 0.5 -> average of min-max normalised cross-encoder and fused scores
    """
    head, tail = hits[:top_n], hits[top_n:]
    if not head:
        return hits
    ce = np.array(reranker.score(query, [texts[h.doc_id] for h in head]), dtype=float)
    base = np.array([h.score for h in head], dtype=float)
    final = (1 - blend) * _minmax(ce) + blend * _minmax(base) if blend > 0 else ce
    order = np.argsort(-final, kind="stable")
    cls = type(head[0])
    return [cls(head[i].doc_id, float(final[i])) for i in order] + list(tail)
