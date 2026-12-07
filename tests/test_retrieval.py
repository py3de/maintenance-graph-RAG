import numpy as np

from src.reranker import Reranker, rerank_hits
from src.retrievers import Hit, HybridRetriever
from src.vectorstore import Bm25SparseEncoder, MemoryStore, token_id


class Fixed:
    def __init__(self, name, ids, scores=None):
        self.name, self.ids, self.scores = name, ids, scores or [1.0] * len(ids)

    def search(self, query, k=10):
        return [Hit(i, s) for i, s in zip(self.ids, self.scores)][:k]


def test_rrf_rewards_agreement():
    h = HybridRetriever([Fixed("bm25", ["a", "b"]), Fixed("dense", ["b", "a"]), Fixed("x", ["b"])], graph_beta=0)
    assert [x.doc_id for x in h.search("q", 2)] == ["b", "a"]


def test_graph_bonus_lifts_confident_graph_match():
    bm, de = Fixed("bm25", ["a", "c"]), Fixed("dense", ["a", "c"])
    g = Fixed("graph", ["c"], [1.0])
    w = {"graph": 0.0}  # isolate the bonus term from the graph's rank contribution
    assert HybridRetriever([bm, de, g], weights=w, graph_beta=0).search("q", 1)[0].doc_id == "a"
    assert HybridRetriever([bm, de, g], weights=w, graph_beta=0.12).search("q", 1)[0].doc_id == "c"


def test_bm25_sparse_encoder():
    enc = Bm25SparseEncoder().fit(["leak test failed", "screw jam at feeder feeder"])
    idx, val = enc.encode_document("screw jam at feeder feeder")
    assert len(idx) == len(val) == 4 and idx == sorted(idx)
    assert val[idx.index(token_id("feeder"))] > val[idx.index(token_id("jam"))]  # tf saturation, not idf
    assert enc.encode_query("Feeder feeder")[0] == [token_id("feeder")]


def test_memory_store_cosine():
    s = MemoryStore()
    s.add(["a", "b"], np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert s.search_dense(np.array([0.9, 0.1]), 2)[0][0] == "a"


class ReverseAlphabet(Reranker):
    name = "fake"

    def score(self, query, docs):
        return [-ord(d[0]) for d in docs]


def test_rerank_reorders_head_and_keeps_tail():
    hits = [Hit("x", 3), Hit("y", 2), Hit("z", 1)]
    texts = {"x": "c", "y": "a", "z": "b"}
    out = rerank_hits(hits, texts, "q", ReverseAlphabet(), top_n=2)
    assert [h.doc_id for h in out] == ["y", "x", "z"]


def test_blend_keeps_some_fused_order():
    hits = [Hit("x", 10), Hit("y", 0)]
    out = rerank_hits(hits, {"x": "b", "y": "a"}, "q", ReverseAlphabet(), top_n=2, blend=0.6)
    assert out[0].doc_id == "x"
