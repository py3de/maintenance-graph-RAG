import importlib.util

import pytest

from eval.evaluate import check, evaluate, load_queries


def test_hybrid_answers_with_citations(rag):
    res = rag.ask("Schraube verklemmt")
    assert res["sources"] and res["cited"]
    assert all(c in {d["id"] for d in res["sources"]} for c in res["cited"])


def test_hard_set_graph_beats_keywords(rag):
    res, _ = evaluate(rag, load_queries("queries_hard"), methods=("bm25", "hybrid"))
    assert res["hybrid"]["Recall@5"] > res["bm25"]["Recall@5"] + 0.2


def test_quality_gate_detects_regression(tmp_path, rag):
    import json

    report = {s: {"summary": {"hybrid": {"Hit@1": 0.5, "Hit@3": 1, "MRR": 1, "Recall@5": 1}}} for s in ("queries", "queries_hard")}
    base = {"hybrid": {s: {"Hit@1": 0.9} for s in ("queries", "queries_hard")}}
    p = tmp_path / "b.json"
    p.write_text(json.dumps(base))
    assert len(check(report, p, 0.02)) == 2


@pytest.mark.skipif(importlib.util.find_spec("qdrant_client") is None, reason="qdrant-client not installed")
def test_qdrant_offline_matches_baseline_quality(rag):
    from src.pipeline import MaintenanceRAG

    q = MaintenanceRAG(preset="qdrant-offline")
    hard = load_queries("queries_hard")
    a, _ = evaluate(rag, hard, methods=("hybrid",))
    b, _ = evaluate(q, hard, methods=("hybrid",))
    assert abs(a["hybrid"]["Recall@5"] - b["hybrid"]["Recall@5"]) <= 0.05
    assert q.retrievers["qdrant_hybrid"].search("E6103 bus error", 3)
