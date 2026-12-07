"""Three complementary retrievers + Reciprocal Rank Fusion.

BM25    - exact keywords, error codes
Dense   - semantic similarity (char TF-IDF, LSA, or real multilingual embeddings; see config.yaml)
Graph   - ontology entities + plant topology (synonyms, German/English, causal chains)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .kg import MaintenanceKG
from .reranker import rerank_hits
from .vectorstore import tokenize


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


class VectorRetriever:
    """Embedding search through a vector store (in-memory or Qdrant)."""

    name = "dense"

    def __init__(self, ids: list[str], texts: list[str], embedder, store, payloads=None, sparse=None):
        self.ids = ids
        self.embedder = embedder.fit(texts)
        self.store = store
        self.store.add(ids, embedder.embed_documents(texts), payloads=payloads, sparse=sparse)
        self.backend = f"{embedder.name} @ {store.backend}"

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return [Hit(d, s) for d, s in self.store.search_dense(self.embedder.embed_query(query), k) if s > 0]


class QdrantSparseRetriever:
    """BM25 as sparse vectors inside Qdrant (IDF computed by Qdrant)."""

    name = "bm25"

    def __init__(self, store, encoder):
        self.store, self.encoder = store, encoder

    def search(self, query: str, k: int = 10) -> list[Hit]:
        idx, val = self.encoder.encode_query(query)
        return [Hit(d, s) for d, s in self.store.search_sparse(idx, val, k) if s > 0]


class QdrantHybridRetriever:
    """Qdrant's own dense + sparse fusion (RRF inside the database), without the graph.
    Useful as a comparison point for the graph-aware HybridRetriever."""

    name = "qdrant_hybrid"

    def __init__(self, store, embedder, encoder, depth: int = 30):
        self.store, self.embedder, self.encoder, self.depth = store, embedder, encoder, depth

    def search(self, query: str, k: int = 10) -> list[Hit]:
        idx, val = self.encoder.encode_query(query)
        return [Hit(d, s) for d, s in self.store.search_hybrid(self.embedder.embed_query(query), idx, val, k, self.depth)]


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


class RerankedRetriever:
    """Second stage: a cross-encoder re-scores the top-N candidates of a first-stage retriever."""

    def __init__(self, base, reranker, texts: dict[str, str], top_n: int = 20, blend: float = 0.0):
        self.base, self.reranker, self.texts = base, reranker, texts
        self.top_n, self.blend = top_n, blend
        self.name = base.name

    def search(self, query: str, k: int = 10) -> list[Hit]:
        hits = self.base.search(query, max(k, self.top_n))
        return rerank_hits(hits, self.texts, query, self.reranker, self.top_n, self.blend)[:k]
