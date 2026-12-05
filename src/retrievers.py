"""Three complementary retrievers + Reciprocal Rank Fusion.

BM25    - exact keywords, error codes
Dense   - semantic similarity (multilingual embeddings if available, TF-IDF fallback)
Graph   - ontology entities + plant topology (synonyms, German/English, causal chains)
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .kg import MaintenanceKG

TOKEN_RE = re.compile(r"[\wäöüÄÖÜß]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


@dataclass
class Hit:
    doc_id: str
    score: float


class BM25Retriever:
    name = "bm25"

    def __init__(self, ids: list[str], texts: list[str]):
        self.ids = ids
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query: str, k: int = 10) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:k]
        return [Hit(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]


class DenseRetriever:
    """Embedding search. Uses sentence-transformers (multilingual-e5) when installed and
    the model can be downloaded; otherwise falls back to character n-gram TF-IDF, which
    still captures morphology (e.g. 'drifting' ~ 'drift') without any downloads."""

    name = "dense"

    def __init__(self, ids: list[str], texts: list[str], model_name: str | None = None):
        self.ids = ids
        self.backend = "tfidf-char"
        model_name = model_name or os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
        if os.getenv("USE_TFIDF", "0") != "1":
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(model_name)
                self.matrix = self.model.encode(["passage: " + t for t in texts], normalize_embeddings=True)
                self.backend = f"st:{model_name}"
                return
            except Exception:
                pass
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True)
        self.matrix = normalize(self.vec.fit_transform(texts))

    def _embed_query(self, query: str):
        if self.backend.startswith("st:"):
            return self.model.encode(["query: " + query], normalize_embeddings=True)
        return normalize(self.vec.transform([query]))

    def search(self, query: str, k: int = 10) -> list[Hit]:
        q = self._embed_query(query)
        sims = self.matrix @ q.T
        sims = np.asarray(sims.toarray() if hasattr(sims, "toarray") else sims).ravel()
        order = np.argsort(-sims)[:k]
        return [Hit(self.ids[i], float(sims[i])) for i in order if sims[i] > 0]


class GraphRetriever:
    name = "graph"

    def __init__(self, kg: MaintenanceKG, ids: list[str]):
        self.kg = kg
        self.ids = ids

    def search(self, query: str, k: int = 10) -> list[Hit]:
        q = self.kg.expand_query(self.kg.extractor.extract(query))
        scored = [(d, self.kg.score(q, d)) for d in self.ids]
        scored = [x for x in scored if x[1] > 0]
        scored.sort(key=lambda x: -x[1])
        return [Hit(d, s) for d, s in scored[:k]]


class HybridRetriever:
    """Reciprocal Rank Fusion plus a graph-confidence bonus.

    score(d) = sum_r w_r / (k + rank_r(d))  +  beta * graph_score(d)

    Plain RRF only looks at ranks, so a confident knowledge-graph match (all query
    entities found) counts the same as a weak one. The bonus term lets a strong
    structural match survive when keyword/vector search are distracted by generic words.
    """

    name = "hybrid"

    def __init__(self, retrievers: list, weights: dict[str, float] | None = None, rrf_k: int = 60,
                 depth: int = 30, graph_beta: float = 0.12):
        self.retrievers = retrievers
        self.weights = weights or {}
        self.rrf_k = rrf_k
        self.depth = depth
        self.graph_beta = graph_beta

    def search(self, query: str, k: int = 10, return_parts: bool = False):
        fused: dict[str, float] = {}
        parts = {}
        for r in self.retrievers:
            hits = r.search(query, self.depth)
            parts[r.name] = hits
            w = self.weights.get(r.name, 1.0)
            for rank, h in enumerate(hits, start=1):
                fused[h.doc_id] = fused.get(h.doc_id, 0.0) + w / (self.rrf_k + rank)
                if r.name == "graph":
                    fused[h.doc_id] += self.graph_beta * h.score
        out = [Hit(d, s) for d, s in sorted(fused.items(), key=lambda x: -x[1])[:k]]
        return (out, parts) if return_parts else out
