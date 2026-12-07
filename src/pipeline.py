"""End-to-end Graph RAG pipeline: load -> extract entities -> index -> retrieve -> generate."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import llm
from .kg import MaintenanceKG, Ontology
from .config import load_settings
from .embeddings import make_embedder
from .reranker import make_reranker
from .retrievers import (BM25Retriever, GraphRetriever, HybridRetriever, QdrantHybridRetriever,
                         QdrantSparseRetriever, RerankedRetriever, VectorRetriever)
from .vectorstore import Bm25SparseEncoder, make_store

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_documents(data_dir: Path = DATA) -> list[dict]:
    docs = []
    with open(data_dir / "incidents.jsonl", encoding="utf-8") as f:
        for line in f:
            inc = json.loads(line)
            docs.append({
                "id": inc["id"], "type": "incident", "title": inc["title"],
                "text": f"{inc['title']}. {inc['description']} Fix: {inc['fix']}",
                "fix": inc["fix"], "meta": {k: inc[k] for k in ("date", "shift", "downtime_min")},
                "pattern": inc.get("pattern"),
            })
    # Manuals: one chunk per troubleshooting-table row (row-level chunking keeps code+symptom+action together).
    for md in sorted((data_dir / "manuals").glob("*.md")):
        lines = md.read_text(encoding="utf-8").splitlines()
        title = lines[0].lstrip("# ").strip()
        for n, row in enumerate(l for l in lines if l.startswith("| E")):
            cells = [c.strip() for c in row.strip("|").split("|")]
            docs.append({
                "id": f"MAN-{md.stem.split('_')[0]}-{n + 1}", "type": "manual", "title": title,
                "text": f"{title}. Error {cells[0]}: symptom {cells[1]} at {cells[2]}. Typical cause: {cells[3]}. Action: {cells[4]}",
                "fix": cells[4], "meta": {},
            })
    return docs


class MaintenanceRAG:
    """Build all retrievers from settings (see config.yaml); defaults are the offline baseline."""

    def __init__(self, data_dir: Path = DATA, weights: dict | None = None, settings: dict | None = None,
                 preset: str | None = None):
        self.settings = settings or load_settings(preset)
        cfg = self.settings
        self.ont = Ontology.load(data_dir / "ontology.json")
        self.kg = MaintenanceKG(self.ont)
        self.docs = load_documents(data_dir)
        self.by_id = {d["id"]: d for d in self.docs}
        for d in self.docs:
            ents = self.kg.add_document(d["id"], d["text"])
            d["entities"] = sorted(str(e) for e in ents)
            d["causes"] = sorted(self.ont.label(e) for e in ents if e.type == "cause")
        ids = [d["id"] for d in self.docs]
        texts = [d["text"] for d in self.docs]
        payloads = [{"type": d["type"], "title": d["title"]} for d in self.docs]

        t0 = time.perf_counter()
        self.embedder = make_embedder(cfg["embedder"])
        self.store = make_store(cfg["vector_store"])
        use_qdrant_sparse = cfg["sparse"]["backend"] == "qdrant"
        if use_qdrant_sparse and self.store.backend != "qdrant":
            raise ValueError("sparse.backend: qdrant needs vector_store.backend: qdrant")
        if self.embedder.sparse and self.store.backend == "qdrant":
            raise ValueError("embedder 'tfidf' is sparse; use 'lsa' or a model embedder with Qdrant")
        encoder = Bm25SparseEncoder().fit(texts) if use_qdrant_sparse else None
        sparse = [encoder.encode_document(t) for t in texts] if encoder else None

        self.dense = VectorRetriever(ids, texts, self.embedder, self.store, payloads=payloads, sparse=sparse)
        self.bm25 = QdrantSparseRetriever(self.store, encoder) if encoder else BM25Retriever(ids, texts)
        self.graph = GraphRetriever(self.kg, ids)
        fu = cfg["fusion"]
        self.hybrid = HybridRetriever([self.bm25, self.dense, self.graph],
                                      weights=weights or fu["weights"], rrf_k=fu["rrf_k"],
                                      depth=fu["depth"], graph_beta=fu["graph_beta"])
        self.retrievers = {"bm25": self.bm25, "dense": self.dense, "graph": self.graph, "hybrid": self.hybrid}
        if encoder:
            self.retrievers["qdrant_hybrid"] = QdrantHybridRetriever(self.store, self.embedder, encoder, fu["depth"])
        self.reranker = make_reranker(cfg["reranker"])
        if self.reranker:
            rr = cfg["reranker"]
            self.hybrid = RerankedRetriever(self.hybrid, self.reranker, {d["id"]: d["text"] for d in self.docs},
                                            top_n=rr["top_n"], blend=rr["blend"])
            self.retrievers["hybrid"] = self.hybrid
        self.index_seconds = time.perf_counter() - t0

    def describe(self) -> str:
        rr = f" + rerank {self.reranker.name}" if self.reranker else ""
        return f"{self.settings['label']}: dense {self.dense.backend}, bm25 {type(self.bm25).__name__}{rr}"

    def retrieve(self, query: str, k: int = 6, method: str = "hybrid"):
        hits = self.retrievers[method].search(query, k)
        out = []
        q_ents = self.kg.expand_query(self.kg.extractor.extract(query))
        for h in hits:
            d = dict(self.by_id[h.doc_id])
            d["score"] = h.score
            d["matched_entities"] = self.kg.explain(q_ents, h.doc_id)
            out.append(d)
        return out

    def query_entities(self, query: str) -> list[str]:
        return [f"{e.type}: {self.ont.label(e)}" for e in self.kg.extractor.extract(query)]

    def ask(self, question: str, k: int = 6, method: str = "hybrid") -> dict:
        docs = self.retrieve(question, k, method)
        answer, provider = llm.generate(question, docs)
        cited = sorted(set(re.findall(r"\[((?:INC|MAN)-[\w-]+)\]", answer)))
        return {"question": question, "answer": answer, "provider": provider,
                "sources": docs, "cited": cited, "entities": self.query_entities(question)}
