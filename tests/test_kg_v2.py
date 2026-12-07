import json

from src.extraction import Candidate, PrecomputedExtractor, Span, SpanLinker, build_candidates, entity_quality, text_key
from src.kg import Entity, Ontology
from src.relations import CausalGraph, RuleRelationExtractor
from src.review import ReviewStore


def test_canonical_variant_drops_synonyms_and_extra_synonyms_are_added(rag):
    canon = rag.ont.variant(canonical_only=True)
    assert canon.surface_count() < rag.ont.surface_count()
    assert all(len(f) == 1 for keys in canon.entities.values() for f in keys.values())
    plus = canon.variant(extra_synonyms=[("component", "nutrunner", "Schraubspindel")])
    from src.kg import EntityExtractor

    assert Entity("component", "nutrunner") in EntityExtractor(plus).extract("Schraubspindel defekt")


def test_linker_exact_table_and_unlinked(rag):
    canon = rag.ont.variant(canonical_only=True)
    table = {"component|kraftsensor": ["force_sensor", 0.93], "component|hmi": ["camera", 0.70]}
    ln = SpanLinker(canon, threshold=0.85, table=table)
    assert ln.link(Span("force sensor", "machine component", 0.9)).method == "exact"
    hit = ln.link(Span("Kraftsensor", "machine component", 0.9))
    assert hit.entity == Entity("component", "force_sensor") and hit.method == "table"
    assert ln.link(Span("HMI", "machine component", 0.9)).entity is None  # below threshold


def test_candidates_and_review_roundtrip(tmp_path, rag):
    docs = [{"id": "D1", "text": "Kraftsensor drift"}, {"id": "D2", "text": "Kraftsensor again, HMI froze"}]
    path = tmp_path / "spans.jsonl"
    with open(path, "w") as f:
        for d in docs:
            spans = [{"text": "Kraftsensor", "label": "machine component", "score": 0.8, "start": 0, "end": 11}]
            if "HMI" in d["text"]:
                spans.append({"text": "HMI", "label": "machine component", "score": 0.5, "start": 20, "end": 23})
            f.write(json.dumps({"key": text_key(d["text"]), "spans": spans}) + "\n")
    canon = rag.ont.variant(canonical_only=True)
    ln = SpanLinker(canon, table={"component|kraftsensor": ["force_sensor", 0.93], "component|hmi": ["camera", 0.7]})
    cands, links = build_candidates(docs, PrecomputedExtractor(path), ln)
    syn = [c for c in cands if c.kind == "synonym"]
    assert len(syn) == 1 and syn[0].entity_key == "force_sensor" and syn[0].doc_ids == ["D1", "D2"]
    assert any(c.kind == "new_entity" and c.surface == "HMI" for c in cands)
    assert Entity("component", "force_sensor") in links["D1"]
    store = ReviewStore(tmp_path / "review.jsonl")
    assert store.merge(cands) == len(cands) and store.merge(cands) == 0
    store.decide(syn[0].id, "approved")
    store.save()
    again = ReviewStore(tmp_path / "review.jsonl")
    assert again.approved_synonyms() == [("component", "force_sensor", "Kraftsensor")]


def test_entity_quality_counts():
    a, b = Entity("component", "x"), Entity("component", "y")
    q = entity_quality({"d": {a}}, {"d": {a, b}})
    assert q["component"]["precision"] == 1.0 and q["component"]["recall"] == 0.5


def test_causal_graph_finds_true_causes_and_upstream_origin(rag):
    res = rag.diagnose("leak rate too high at the leak test station")
    causes = {c["cause"] for c in res["causes"]}
    assert causes == {"cause:wear", "cause:contamination", "cause:misalignment"}
    assert any(u["origin"] == "ST30" and u["cause"] == "misalignment" for u in res["upstream"])


def test_diagnose_works_in_german(rag):
    res = rag.diagnose("Undichtigkeit an der Dichtheitsprüfung")
    assert {c["cause"] for c in res["causes"]} == {"cause:wear", "cause:contamination", "cause:misalignment"}


def test_recurring_faults_window(rag):
    rec = rag.causal.recurring(window_days=90, min_count=2)
    assert rec and all(r["count"] >= 2 for r in rec)
    assert all((__import__("datetime").date.fromisoformat(r["to"]) - __import__("datetime").date.fromisoformat(r["from"])).days <= 90 for r in rec)


def test_cypher_export_is_complete(rag):
    from src.graphdb import to_cypher

    cy = to_cypher(rag.causal)
    assert "MERGE (a)-[r:CAUSED_BY]->(b)" in cy and "ORIGINATES_AT" in cy and cy.count(";") > 100


def test_linker_with_live_embedder(rag):
    import numpy as np

    class Fake:  # maps both names to the same vector, so 'Schraubspindel' links to nutrunner
        def embed_query(self, t):
            return np.array([1.0, 0.0]) if t.lower() in ("nutrunner", "schraubspindel") else np.array([0.0, 1.0])

    canon = rag.ont.variant(canonical_only=True)
    ln = SpanLinker(canon, threshold=0.85, embedder=Fake())
    hit = ln.link(Span("Schraubspindel", "machine component", 0.9))
    assert hit.entity == Entity("component", "nutrunner") and hit.similarity == 1.0


def test_llm_relation_extractor_parses_and_caches(tmp_path, rag, monkeypatch):
    from src.relations import LLMRelationExtractor

    ex = LLMRelationExtractor(rag.ont, tmp_path / "cache.json")
    calls = []

    def fake(prompt):
        calls.append(prompt)
        return 'Sure: {"triples": [{"head": "symptom:leak_fail", "rel": "CAUSED_BY", "tail": "cause:wear"}, {"head": "x", "rel": "BOGUS", "tail": "y"}]}'

    monkeypatch.setattr(ex, "_call", fake)
    doc = {"id": "INC-X", "text": "Leak test failed, worn O-ring", "fix": "Replaced O-ring"}
    out = ex.extract(doc, {Entity("symptom", "leak_fail"), Entity("cause", "wear")})
    assert [(t.head, t.rel, t.tail) for t in out] == [("symptom:leak_fail", "CAUSED_BY", "cause:wear")]
    ex.extract(doc, set())
    assert len(calls) == 1  # second call served from the cache
