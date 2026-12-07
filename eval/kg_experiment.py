"""Knowledge graph 2.0 experiment: can model-based extraction replace hand-written synonyms?

Conditions
  A  full        hand-written ontology (265 names incl. synonyms and German translations)
  B  canonical   synonyms removed: one English name per entity (54 names)
  C  auto        B + every model candidate accepted without review
  D  reviewed    B + candidates checked by a simulated expert, who approves a proposed synonym if
                 the hand-written ontology agrees, re-points it if the ontology maps it to another
                 entity of the same type, and rejects it otherwise (an upper bound for careful review)

Measured on: retrieval (standard + hard questions), multi-hop diagnosis (eval/multihop.jsonl),
entity extraction quality of the model against the hand-written ontology, and candidate quality.

  python -m eval.kg_experiment                       # uses the precomputed browser extractions
  python -m eval.kg_experiment --extractor gliner    # runs GLiNER in Python (pip install gliner)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.evaluate import evaluate, load_queries  # noqa: E402
from src.config import load_settings  # noqa: E402
from src.extraction import entity_quality  # noqa: E402
from src.kg import EntityExtractor, Ontology  # noqa: E402
from src.pipeline import MaintenanceRAG  # noqa: E402
from src.review import ReviewStore  # noqa: E402

PRECOMPUTED = {"backend": "precomputed", "path": "data/extractions/gliner_small_browser.jsonl", "threshold": 0.2}
LINK_TABLE = "data/extractions/links_e5_browser.json"


def settings_for(condition: str, extractor: dict, link_threshold: float, review_path: Path) -> dict:
    s = load_settings()
    g = s["graph"]
    g.update({"ontology": "full", "extractor": {"backend": "none"}, "mode": "reviewed", "use_approved": False,
              "queue_for_review": False, "review_path": str(review_path), "link_threshold": link_threshold})
    if condition != "full":
        g["ontology"] = "canonical"
    if condition in ("auto", "reviewed"):
        g["extractor"] = copy.deepcopy(extractor)
        g["link_table"] = LINK_TABLE if extractor.get("backend") == "precomputed" else None
        if extractor.get("backend") == "gliner":
            g["link_embedder"] = {"backend": "fastembed", "model": "intfloat/multilingual-e5-large"}
    if condition == "auto":
        g["mode"] = "auto"
    if condition == "reviewed":
        g["queue_for_review"] = True
        g["use_approved"] = True
    s["label"] = condition
    return s


def simulated_review(store_path: Path, full: Ontology) -> dict:
    """Approve / re-point / reject each candidate using the hand-written ontology as the expert."""
    store = ReviewStore(store_path)
    ex = EntityExtractor(full)
    stats = {"approved": 0, "repointed": 0, "rejected": 0}
    for cid, rec in list(store.items.items()):
        found = {e for e in ex.extract(rec["surface"]) if e.type == rec["type"]}
        if rec["kind"] == "synonym" and any(e.key == rec["entity_key"] for e in found):
            store.decide(cid, "approved", note="matches ontology")
            stats["approved"] += 1
        elif len(found) == 1:
            store.decide(cid, "approved", entity_key=next(iter(found)).key, note="re-pointed by expert")
            stats["repointed"] += 1
        else:
            store.decide(cid, "rejected", note="not a valid synonym")
            stats["rejected"] += 1
    store.save()
    return stats


def diagnose_scores(rag: MaintenanceRAG, questions: list[dict], k: int = 3) -> dict:
    out = {}
    for lang in ("en", "de", "all"):
        qs = [q for q in questions if lang == "all" or q["lang"] == lang]
        p = r = hit = 0.0
        for q in qs:
            got = [c["cause"].split(":", 1)[1] for c in rag.diagnose(q["query"], k=k)["causes"]]
            gold = set(q["gold_causes"])
            p += len(set(got) & gold) / len(got) if got else 0.0
            r += len(set(got) & gold) / len(gold)
            hit += bool(got) and got[0] in gold
        n = len(qs) or 1
        out[lang] = {"precision@3": p / n, "recall@3": r / n, "top1": hit / n}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", default="precomputed", choices=["precomputed", "gliner"])
    ap.add_argument("--link-threshold", type=float, default=0.85)
    a = ap.parse_args()
    extractor = PRECOMPUTED if a.extractor == "precomputed" else {"backend": "gliner", "model": "urchade/gliner_multi-v2.1", "threshold": 0.3}

    std, hard = load_queries("queries"), load_queries("queries_hard")
    multihop = [json.loads(l) for l in open(ROOT / "eval" / "multihop.jsonl", encoding="utf-8") if l.strip()]
    full_ont = Ontology.load(ROOT / "data" / "ontology.json")
    tmp = Path(tempfile.mkdtemp())
    report, rows = {"extractor": extractor, "link_threshold": a.link_threshold}, []
    rags = {}

    for cond in ("full", "canonical", "auto", "reviewed"):
        review_path = tmp / f"review_{cond}.jsonl"
        rag = MaintenanceRAG(settings=settings_for(cond, extractor, a.link_threshold, review_path))
        if cond == "reviewed":
            report["review"] = simulated_review(review_path, full_ont)
            report["review"]["candidates"] = len(rag.candidates)
            rag = MaintenanceRAG(settings=settings_for(cond, extractor, a.link_threshold, review_path))
        rags[cond] = rag
        s, _ = evaluate(rag, std, methods=("graph", "hybrid"))
        h, _ = evaluate(rag, hard, methods=("graph", "hybrid"))
        d = diagnose_scores(rag, multihop)
        row = {"condition": cond, "names": rag.ont.surface_count(), "candidates": rag.graph_info["candidates"],
               "std_hybrid_r5": s["hybrid"]["Recall@5"], "hard_hybrid_r5": h["hybrid"]["Recall@5"],
               "hard_hybrid_hit1": h["hybrid"]["Hit@1"], "hard_graph_r5": h["graph"]["Recall@5"],
               "diag_en_recall": d["en"]["recall@3"], "diag_de_recall": d["de"]["recall@3"],
               "diag_precision": d["all"]["precision@3"], "diag_top1": d["all"]["top1"]}
        rows.append(row)
        print(f"{cond:<10} names {row['names']:>4} | hard hybrid R@5 {row['hard_hybrid_r5']:.3f} | hard graph R@5 "
              f"{row['hard_graph_r5']:.3f} | diagnose recall EN {row['diag_en_recall']:.3f} DE {row['diag_de_recall']:.3f}", flush=True)

    # Extraction quality of the model's own links, against the hand-written ontology (incidents only).
    ref = {d["id"]: {e for e in EntityExtractor(full_ont).extract(d["text"])} for d in rags["full"].docs if d["type"] == "incident"}
    auto = rags["auto"]
    canon = {d["id"]: EntityExtractor(auto.base_ont).extract(d["text"]) for d in auto.docs if d["type"] == "incident"}
    model_only = {i: auto.kg.doc_entities[i] - canon[i] - {e for e in auto.kg.doc_entities[i] if e.type == "station" and e not in canon[i] and False} for i in ref}
    report["extraction_quality"] = {
        "canonical_dictionary": entity_quality(canon, ref),
        "canonical_plus_model": entity_quality({i: auto.kg.doc_entities[i] for i in ref}, ref),
    }
    cands = auto.candidates
    syn = [c for c in cands if c.kind == "synonym"]
    ex = EntityExtractor(full_ont)
    correct = sum(any(e.key == c.entity_key for e in ex.extract(c.surface) if e.type == c.type) for c in syn)
    report["candidates"] = {"total": len(cands), "synonyms": len(syn), "new_entities": len(cands) - len(syn),
                            "synonym_precision_vs_ontology": correct / len(syn) if syn else 0.0}
    report["rows"] = rows

    lines = ["# Knowledge graph 2.0 experiment", "",
             f"Extractor: {extractor.get('path', extractor.get('model'))}; link threshold {a.link_threshold}.", "",
             "| Condition | Ontology names | Hard hybrid R@5 | Hard hybrid Hit@1 | Hard graph-only R@5 | Std hybrid R@5 | Diagnose recall@3 EN | Diagnose recall@3 DE | Diagnose top-1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['condition']} | {r['names']} | {r['hard_hybrid_r5']:.3f} | {r['hard_hybrid_hit1']:.3f} | {r['hard_graph_r5']:.3f} | "
                     f"{r['std_hybrid_r5']:.3f} | {r['diag_en_recall']:.3f} | {r['diag_de_recall']:.3f} | {r['diag_top1']:.3f} |")
    eq = report["extraction_quality"]
    c = report["candidates"]
    rv = report.get("review", {})
    lines += ["", "## Candidates and review", "",
              f"- Model candidates: {c['total']} ({c['synonyms']} proposed synonyms, {c['new_entities']} proposed new entities).",
              f"- Proposed synonyms that the hand-written ontology confirms: {c['synonym_precision_vs_ontology']:.0%}.",
              f"- Simulated expert: {rv.get('approved', 0)} approved, {rv.get('repointed', 0)} re-pointed to another entity, {rv.get('rejected', 0)} rejected.",
              "", "## Entity extraction on incident tickets (reference: hand-written ontology)", "",
              "| Setup | Precision | Recall | F1 |", "|---|---|---|---|"]
    for name, q in eq.items():
        lines.append(f"| {name.replace('_', ' ')} | {q['all']['precision']:.3f} | {q['all']['recall']:.3f} | {q['all']['f1']:.3f} |")
    md = "\n".join(lines) + "\n"
    (ROOT / "eval" / "kg_experiment.md").write_text(md, encoding="utf-8")
    (ROOT / "eval" / "kg_experiment.json").write_text(json.dumps(report, indent=2, default=str))
    print("\n" + md)


if __name__ == "__main__":
    main()
