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
from .extraction import SpanLinker, build_candidates, load_link_table, make_extractor
from .relations import CausalGraph, LLMRelationExtractor, RuleRelationExtractor
from .review import ReviewStore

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
        self.docs = load_documents(data_dir)
        self.by_id = {d["id"]: d for d in self.docs}
        extras = self._build_ontology(data_dir, cfg.get("graph") or {})
        self.kg = MaintenanceKG(self.ont)
        for d in self.docs:
            ents = self.kg.add_document(d["id"], d["text"], extras.get(d["id"]))
            d["entities"] = sorted(str(e) for e in ents)
            d["causes"] = sorted(self.ont.label(e) for e in ents if e.type == "cause")
        self._build_causal_graph(cfg.get("graph") or {}, data_dir)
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

    # ------------------------------------------------------------------ knowledge graph 2.0
    def _build_ontology(self, data_dir: Path, g: dict) -> dict:
        """Choose the ontology (full or canonical-only), run model extraction if configured,
        queue candidates for review and apply approved (or, in auto mode, all) synonyms.
        Returns extra entities per document (auto mode only)."""
        base = Ontology.load(data_dir / "ontology.json")
        if g.get("ontology", "full") == "canonical":
            base = base.variant(canonical_only=True)
        self.base_ont = base
        self.candidates, extras, synonyms = [], {}, []
        root = data_dir.parent
        review_path = root / g.get("review_path", "data/graph_review.jsonl")
        self.review = ReviewStore(review_path)
        extractor = make_extractor(g.get("extractor") or {}, root)
        if extractor is not None:
            link_emb = make_embedder(g["link_embedder"]) if g.get("link_embedder") else None
            linker = SpanLinker(base, threshold=float(g.get("link_threshold", 0.85)),
                                table=load_link_table(root / g["link_table"] if g.get("link_table") else None),
                                embedder=link_emb)
            self.candidates, doc_links = build_candidates(self.docs, extractor, linker,
                                                          min_score=float(g.get("min_candidate_score", 0.0)))
            if g.get("mode", "reviewed") == "auto":
                synonyms = [(c.type, c.entity_key, c.surface) for c in self.candidates if c.kind == "synonym"]
                extras = doc_links
            elif g.get("queue_for_review", True):
                self.review.merge(self.candidates)
                self.review.save()
        if g.get("use_approved", True) and g.get("mode", "reviewed") != "auto":
            synonyms += self.review.approved_synonyms()
        self.ont = base.variant(extra_synonyms=synonyms)
        self.graph_info = {"ontology": g.get("ontology", "full"), "mode": g.get("mode", "reviewed"),
                           "extractor": getattr(extractor, "name", "none"), "surfaces_base": base.surface_count(),
                           "surfaces_final": self.ont.surface_count(), "candidates": len(self.candidates),
                           "synonyms_applied": len(synonyms)}
        return extras

    def _build_causal_graph(self, g: dict, data_dir: Path) -> None:
        self.causal = CausalGraph(self.ont, self.docs)
        if g.get("relations", "rules") == "llm":
            rex = LLMRelationExtractor(self.ont, data_dir.parent / g.get("llm_cache", "data/extractions/relations_llm.json"))
        else:
            rex = RuleRelationExtractor(self.ont)
        for d in self.docs:
            if d["type"] == "incident":
                self.causal.add(rex.extract(d, self.kg.doc_entities[d["id"]]))

    def diagnose(self, question: str, k: int = 3) -> dict:
        """Multi-hop answer from the causal graph: symptom -> likely causes -> fixes, with tickets."""
        ents = self.kg.expand_query(self.kg.extractor.extract(question))
        sym = [str(e) for e in ents if e.type == "symptom"]
        comp = [str(e) for e in ents if e.type == "component"]
        st = [str(e) for e in ents if e.type == "station" and ents[e] >= self.ont.weight(e)]
        causes = self.causal.causes_of(sym, comp, st, k=k)
        up = []
        for s in st:
            up += self.causal.upstream_causes(s)
        return {"question": question, "symptoms": [self.causal.label(x) for x in sym],
                "components": [self.causal.label(x) for x in comp], "causes": causes, "upstream": up}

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
