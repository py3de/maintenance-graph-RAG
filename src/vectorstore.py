"""Vector stores: an in-memory store and Qdrant (local mode or server).

Qdrant collection layout
  dense  : named dense vector (cosine)
  bm25   : named sparse vector; values = BM25 term-frequency part, Qdrant applies IDF
           (Modifier.IDF), so the index updates IDF itself when documents are added
  payload: doc_id, type, title
"""
from __future__ import annotations

import re
import uuid
import zlib
from collections import Counter

import numpy as np

TOKEN_RE = re.compile(r"[\wäöüÄÖÜß]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def token_id(tok: str) -> int:
    return zlib.crc32(tok.encode("utf-8")) & 0x7FFFFFFF


class Bm25SparseEncoder:
    """BM25 document weights as sparse vectors (the IDF part is left to Qdrant)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b, self.avgdl = k1, b, 1.0

    def fit(self, texts: list[str]) -> "Bm25SparseEncoder":
        lens = [len(tokenize(t)) for t in texts]
        self.avgdl = (sum(lens) / len(lens)) if lens else 1.0
        return self

    def encode_document(self, text: str) -> tuple[list[int], list[float]]:
        toks = tokenize(text)
        dl = len(toks) or 1
        tf = Counter(token_id(t) for t in toks)
        norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl)
        idx = sorted(tf)
        return idx, [tf[i] * (self.k1 + 1) / (tf[i] + norm) for i in idx]

    @staticmethod
    def encode_query(text: str) -> tuple[list[int], list[float]]:
        idx = sorted({token_id(t) for t in tokenize(text)})
        return idx, [1.0] * len(idx)


class MemoryStore:
    """Dense numpy or sparse scipy matrix, brute-force cosine search."""

    backend = "memory"

    def __init__(self):
        self.ids: list[str] = []
        self.matrix = None

    def add(self, ids, vectors, payloads=None, sparse=None):
        self.ids, self.matrix = list(ids), vectors

    def search_dense(self, query, k: int):
        sims = self.matrix @ (query.T if hasattr(query, "T") and getattr(query, "ndim", 1) > 1 else query)
        sims = np.asarray(sims.toarray() if hasattr(sims, "toarray") else sims).ravel()
        order = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in order if sims[i] > 0]


class QdrantStore:
    backend = "qdrant"

    def __init__(self, location: str = ":memory:", collection: str = "maintenance"):
        from qdrant_client import QdrantClient, models

        self.models = models
        if location.startswith("http"):
            self.client = QdrantClient(url=location)
            self._wait_for_server(location)
        elif location == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(path=location)
        self.collection = collection
        self.location = location

    def _wait_for_server(self, location: str, timeout: float = 60.0) -> None:
        """A Qdrant server started next to the app (docker compose) may need a few seconds."""
        import time

        deadline = time.monotonic() + timeout
        while True:
            try:
                self.client.get_collections()
                return
            except Exception as exc:
                if time.monotonic() > deadline:
                    raise ConnectionError(f"Qdrant at {location} not reachable after {timeout:.0f}s: {exc}") from exc
                time.sleep(2)

    def add(self, ids, vectors, payloads=None, sparse=None):
        m = self.models
        dim = int(vectors.shape[1])
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": m.VectorParams(size=dim, distance=m.Distance.COSINE)},
            sparse_vectors_config={"bm25": m.SparseVectorParams(modifier=m.Modifier.IDF)},
        )
        points = []
        for i, doc_id in enumerate(ids):
            vec = {"dense": vectors[i].tolist()}
            if sparse is not None:
                idx, val = sparse[i]
                vec["bm25"] = m.SparseVector(indices=idx, values=val)
            payload = dict(payloads[i]) if payloads else {}
            payload["doc_id"] = doc_id
            # deterministic UUID per document id, so re-indexing overwrites instead of duplicating
            points.append(m.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id)), vector=vec, payload=payload))
        self.client.upsert(self.collection, points=points, wait=True)

    def _hits(self, res):
        return [(p.payload["doc_id"], float(p.score)) for p in res.points]

    def search_dense(self, query, k: int):
        q = np.asarray(query, dtype=np.float32).ravel().tolist()
        return self._hits(self.client.query_points(self.collection, query=q, using="dense", limit=k, with_payload=True))

    def search_sparse(self, idx, val, k: int):
        if not idx:
            return []
        sv = self.models.SparseVector(indices=idx, values=val)
        return self._hits(self.client.query_points(self.collection, query=sv, using="bm25", limit=k, with_payload=True))

    def search_hybrid(self, dense_query, idx, val, k: int, depth: int = 30):
        """Qdrant's native hybrid search: dense + sparse prefetch fused with RRF inside Qdrant."""
        m = self.models
        pre = [m.Prefetch(query=np.asarray(dense_query, dtype=np.float32).ravel().tolist(), using="dense", limit=depth)]
        if idx:
            pre.append(m.Prefetch(query=m.SparseVector(indices=idx, values=val), using="bm25", limit=depth))
        res = self.client.query_points(self.collection, prefetch=pre, query=m.FusionQuery(fusion=m.Fusion.RRF),
                                       limit=k, with_payload=True)
        return self._hits(res)


def make_store(cfg: dict):
    backend = (cfg.get("backend") or "memory").lower()
    if backend == "memory":
        return MemoryStore()
    if backend == "qdrant":
        return QdrantStore(cfg.get("location") or ":memory:", cfg.get("collection") or "maintenance")
    raise ValueError(f"Unknown vector store backend: {backend}")

