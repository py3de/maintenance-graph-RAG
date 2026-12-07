"""Ontology-driven entity extraction and maintenance knowledge graph.

The graph has two kinds of nodes:
  * document nodes  (incident tickets, manual rows)
  * entity nodes    (station, component, symptom, cause, fault_type, error_code)
Edges link documents to the entities they mention, plus static plant topology
(component -> station, station -> upstream station).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

ERROR_CODE_RE = re.compile(r"\bE\d{4}\b")


@dataclass(frozen=True)
class Entity:
    type: str
    key: str

    def __str__(self) -> str:
        return f"{self.type}:{self.key}"


@dataclass
class Ontology:
    entities: dict
    type_weights: dict
    component_station: dict
    upstream: dict
    _patterns: list = field(default_factory=list, repr=False)

    @classmethod
    def load(cls, path: str | Path) -> "Ontology":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        st = raw["structure"]
        ont = cls(
            entities=raw["entities"],
            type_weights=raw["type_weights"],
            component_station=st["component_station"],
            upstream={k: v for k, v in st["upstream"].items() if not k.startswith("_")},
        )
        ont._compile()
        return ont

    def _compile(self) -> None:
        # Longest surface forms first so "leak test failed" wins over "leak test".
        forms = []
        for etype, keys in self.entities.items():
            for key, surfaces in keys.items():
                for s in surfaces:
                    forms.append((s, Entity(etype, key)))
        forms.sort(key=lambda x: len(x[0]), reverse=True)
        self._patterns = [
            (re.compile(r"(?<![\w-])" + re.escape(s) + r"(?![\w])", re.IGNORECASE), ent) for s, ent in forms
        ]

    def variant(self, canonical_only: bool = False, extra_synonyms: list[tuple[str, str, str]] | None = None) -> "Ontology":
        """A copy of the ontology for experiments and the review loop.

        canonical_only - keep only the first (canonical English) name of each entity,
                         i.e. remove every hand-written synonym and translation
        extra_synonyms - (type, key, surface) triples to add, e.g. approved graph candidates
        """
        import copy

        ents = copy.deepcopy(self.entities)
        if canonical_only:
            ents = {t: {k: forms[:1] for k, forms in keys.items()} for t, keys in ents.items()}
        for etype, key, surface in extra_synonyms or []:
            forms = ents.setdefault(etype, {}).setdefault(key, [])
            if surface.lower() not in {f.lower() for f in forms}:
                forms.append(surface)
        ont = Ontology(entities=ents, type_weights=dict(self.type_weights),
                       component_station=dict(self.component_station), upstream=dict(self.upstream))
        ont._compile()
        return ont

    def surface_count(self) -> int:
        return sum(len(f) for keys in self.entities.values() for f in keys.values())

    def weight(self, ent: Entity) -> float:
        return self.type_weights.get(ent.type, 1.0)

    def label(self, ent: Entity) -> str:
        if ent.type == "error_code":
            return ent.key
        return self.entities[ent.type][ent.key][0]


class EntityExtractor:
    """Dictionary + regex entity linker (fast, transparent, multilingual via synonyms)."""

    def __init__(self, ontology: Ontology):
        self.ont = ontology

    def extract(self, text: str) -> set[Entity]:
        found: set[Entity] = set()
        masked: dict[str, str] = {}  # per-type masking: a longer hit hides shorter forms of the same type only
        for pat, ent in self.ont._patterns:
            t = masked.get(ent.type, text)
            if pat.search(t):
                found.add(ent)
                masked[ent.type] = pat.sub(" ", t)
        for code in ERROR_CODE_RE.findall(text):
            found.add(Entity("error_code", code))
        return found


class MaintenanceKG:
    def __init__(self, ontology: Ontology):
        self.ont = ontology
        self.extractor = EntityExtractor(ontology)
        self.g = nx.Graph()
        self.doc_entities: dict[str, set[Entity]] = {}
        self._add_topology()

    def _add_topology(self) -> None:
        for comp, st in self.ont.component_station.items():
            self.g.add_edge(str(Entity("component", comp)), str(Entity("station", st)), rel="located_at")
        for st, up in self.ont.upstream.items():
            self.g.add_edge(str(Entity("station", st)), str(Entity("station", up)), rel="downstream_of")

    def add_document(self, doc_id: str, text: str, extra: set[Entity] | None = None) -> set[Entity]:
        """Link a document to the entities found by the dictionary, plus any `extra`
        entities a model extracted and linked (knowledge graph 2.0, 'auto' mode)."""
        ents = self.extractor.extract(text) | set(extra or ())
        # Infer the station from the component if the ticket did not name it (1-hop topology).
        for e in list(ents):
            if e.type == "component":
                st = self.ont.component_station.get(e.key)
                if st:
                    ents.add(Entity("station", st))
        self.doc_entities[doc_id] = ents
        self.g.add_node(doc_id, kind="document")
        for e in ents:
            self.g.add_edge(doc_id, str(e), rel="mentions")
        return ents

    # ------------------------------------------------------------------ query side
    def expand_query(self, ents: set[Entity]) -> dict[Entity, float]:
        """Return query entities with weights, including 1-hop graph expansion.

        * component -> its station (weight x0.5)
        * station   -> upstream station (weight x0.3): many defects (e.g. leaks)
          originate one process step earlier, so this captures causal chains.
        """
        weighted = {e: self.ont.weight(e) for e in ents}
        for e in ents:
            if e.type == "component":
                st = self.ont.component_station.get(e.key)
                if st:
                    s = Entity("station", st)
                    weighted.setdefault(s, self.ont.weight(s) * 0.5)
        for e in [x for x in weighted if x.type == "station"]:
            up = self.ont.upstream.get(e.key)
            if up:
                weighted.setdefault(Entity("station", up), self.ont.weight(e) * 0.3)
        return weighted

    def score(self, query_ents: dict[Entity, float], doc_id: str, penalty: float = 0.6) -> float:
        """Expert-weighted subgraph similarity with a penalty for partial matches.

        Partial match = query names an entity of type T, the document has an entity of
        type T too, but a different one (e.g. same symptom but another component).
        """
        if not query_ents:
            return 0.0
        d = self.doc_entities.get(doc_id, set())
        total = sum(query_ents.values())
        matched = sum(w for e, w in query_ents.items() if e in d)
        if matched == 0:
            return 0.0
        s = matched / total
        q_types = {e.type for e in query_ents if e.type in ("component", "error_code")}
        for t in q_types:
            q_set = {e for e in query_ents if e.type == t}
            d_set = {e for e in d if e.type == t}
            if d_set and not (q_set & d_set):
                s *= penalty
        return s

    def explain(self, query_ents: dict[Entity, float], doc_id: str) -> list[str]:
        d = self.doc_entities.get(doc_id, set())
        return [self.ont.label(e) for e in query_ents if e in d]
