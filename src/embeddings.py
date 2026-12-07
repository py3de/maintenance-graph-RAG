"""Pluggable text embedders.

tfidf                  char n-gram TF-IDF, sparse, offline (the original baseline)
lsa                    TF-IDF + truncated SVD to a dense vector, offline; lets the
                       Qdrant path run without model downloads (CI, air-gapped demos)
fastembed              ONNX models via FastEmbed, no PyTorch needed
                       (multilingual-e5-large, jina-embeddings-v3, multilingual MiniLM, ...)
sentence-transformers  any SentenceTransformer model (needs PyTorch)
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class Embedder:
    name = "base"
    dim: int | None = None
    sparse = False

    def fit(self, texts: list[str]) -> "Embedder":
        return self

    def embed_documents(self, texts: list[str]):
        raise NotImplementedError

    def embed_query(self, text: str):
        raise NotImplementedError


class TfidfEmbedder(Embedder):
    sparse = True

    def __init__(self):
        self.name = "tfidf-char(3-5)"
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True)

    def fit(self, texts):
        self.vec.fit(texts)
        return self

    def embed_documents(self, texts):
        return normalize(self.vec.transform(texts))

    def embed_query(self, text):
        return normalize(self.vec.transform([text]))


class LsaEmbedder(Embedder):
    def __init__(self, dim: int = 256):
        self.target = dim
        self.tfidf = TfidfEmbedder()
        self.svd = None

    def fit(self, texts):
        self.tfidf.fit(texts)
        m = self.tfidf.embed_documents(texts)
        self.dim = max(2, min(self.target, m.shape[0] - 1, m.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=self.dim, random_state=0).fit(m)
        self.name = f"lsa-{self.dim}d"
        return self

    def _project(self, m):
        return normalize(self.svd.transform(m)).astype(np.float32)

    def embed_documents(self, texts):
        return self._project(self.tfidf.embed_documents(texts))

    def embed_query(self, text):
        return self._project(self.tfidf.embed_query(text))[0]


class FastEmbedEmbedder(Embedder):
    def __init__(self, model: str):
        from fastembed import TextEmbedding

        self.name = f"fastembed:{model}"
        self.model = TextEmbedding(model_name=model)
        self.dim = len(next(iter(self.model.query_embed(["probe"]))))

    def embed_documents(self, texts):
        return normalize(np.array(list(self.model.passage_embed(texts)), dtype=np.float32))

    def embed_query(self, text):
        return normalize(np.array(list(self.model.query_embed([text])), dtype=np.float32))[0]


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer

        self.name = f"st:{model}"
        self.model = SentenceTransformer(model)
        self.e5 = "e5" in model.lower()
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts):
        texts = [("passage: " + t) if self.e5 else t for t in texts]
        return self.model.encode(texts, normalize_embeddings=True).astype(np.float32)

    def embed_query(self, text):
        return self.model.encode([("query: " + text) if self.e5 else text], normalize_embeddings=True)[0]


def make_embedder(cfg: dict) -> Embedder:
    backend = (cfg.get("backend") or "tfidf").lower()
    model = cfg.get("model")
    if backend == "tfidf":
        return TfidfEmbedder()
    if backend == "lsa":
        return LsaEmbedder(int(cfg.get("lsa_dim") or 256))
    if backend == "fastembed":
        return FastEmbedEmbedder(model or "intfloat/multilingual-e5-large")
    if backend in ("sentence-transformers", "st"):
        return SentenceTransformerEmbedder(model or "intfloat/multilingual-e5-small")
    raise ValueError(f"Unknown embedder backend: {backend}")
