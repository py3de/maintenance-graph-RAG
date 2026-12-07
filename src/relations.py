"""Relations between entities and the causal maintenance graph.

Schema (one ticket at a time):
    Component -[HAS_SYMPTOM]-> Symptom -[CAUSED_BY]-> Cause -[FIXED_BY]-> Action
    Component -[LOCATED_AT]-> Station,   Station -[DOWNSTREAM_OF]-> Station

Two extractors fill it:
  RuleRelationExtractor - offline; uses the entities found in each ticket and the ticket's fix
                          text (tickets are short and single-fault, so co-occurrence is reliable)
  LLMRelationExtractor  - an LLM returns the triples as JSON (Claude, OpenAI or local Ollama);
                          results are cached so the graph rebuilds without new API calls

CausalGraph aggregates triples over all tickets (edge weight = number of supporting tickets) and
answers multi-hop questions: likely causes of a symptom, fixes for a cause, faults whose cause lies
upstream, and recurring faults. It runs on networkx; src/graphdb.py mirrors it in Neo4j.
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import networkx as nx

from .kg import Entity, Ontology


@dataclass(frozen=True)
class Triple:
    head: str        # "type:key", or "action:<text>"
    rel: str         # HAS_SYMPTOM | CAUSED_BY | FIXED_BY | LOCATED_AT
    tail: str
    doc_id: str
    confidence: float = 1.0
    source: str = "rules"


def _e(ent: Entity) -> str:
    return f"{ent.type}:{ent.key}"


class RuleRelationExtractor:
    name = "rules"

    def __init__(self, ontology: Ontology):
        self.ont = ontology

    def extract(self, doc: dict, ents: set[Entity]) -> list[Triple]:
        comps = [e for e in ents if e.type == "component"]
        syms = [e for e in ents if e.type == "symptom"]
        causes = [e for e in ents if e.type == "cause"]
        stations = [e for e in ents if e.type == "station"]
        did, out = doc["id"], []
        for c in comps:
            for s in syms:
                out.append(Triple(_e(c), "HAS_SYMPTOM", _e(s), did))
            st = self.ont.component_station.get(c.key)
            if st:
                out.append(Triple(_e(c), "LOCATED_AT", f"station:{st}", did))
        for s in syms:
            for ca in causes:
                out.append(Triple(_e(s), "CAUSED_BY", _e(ca), did, 1.0 / max(1, len(causes))))
        if doc.get("fix"):
            for ca in causes:
                out.append(Triple(_e(ca), "FIXED_BY", "action:" + doc["fix"], did))
        # a ticket at one station whose fix names another station: cause lies upstream
        if len({s.key for s in stations}) > 1:
            for ca in causes:
                for st in stations:
                    if st.key != "LINE" and re.search(rf"\b{st.key}\b", doc.get("fix", "")):
                        out.append(Triple(_e(ca), "ORIGINATES_AT", _e(st), did))
        return out


LLM_PROMPT = """Extract maintenance relations from the ticket below as JSON.
Use only these entity ids (type:key):
{entities}
Return {{"triples": [{{"head": "...", "rel": "...", "tail": "..."}}]}} with rel one of
HAS_SYMPTOM (component -> symptom), CAUSED_BY (symptom -> cause), FIXED_BY (cause -> "action:<short text>"),
ORIGINATES_AT (cause -> station where the cause actually is, if different from the ticket's station).
Only state what the ticket says. Ticket:
{text}"""


class LLMRelationExtractor:
    """Calls an LLM per ticket, with a JSON cache. Provider from LLM_PROVIDER / API keys, as in src/llm.py."""

    def __init__(self, ontology: Ontology, cache: str | Path):
        self.ont, self.cache_path = ontology, Path(cache)
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.name = "llm"

    def _call(self, prompt: str) -> str:
        from . import llm

        provider = llm._provider()
        if provider == "none":
            raise RuntimeError("No LLM configured: set ANTHROPIC_API_KEY, OPENAI_API_KEY or LLM_PROVIDER=ollama")
        if provider == "anthropic":
            import anthropic

            msg = anthropic.Anthropic().messages.create(model=os.getenv("LLM_MODEL", "claude-sonnet-5-5"), max_tokens=800,
                                                        messages=[{"role": "user", "content": prompt}])
            return msg.content[0].text
        if provider == "openai":
            from openai import OpenAI

            r = OpenAI().chat.completions.create(model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
                                                 response_format={"type": "json_object"},
                                                 messages=[{"role": "user", "content": prompt}])
            return r.choices[0].message.content
        import urllib.request

        body = json.dumps({"model": os.getenv("LLM_MODEL", "llama3.1"), "stream": False, "format": "json",
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read())["message"]["content"]

    def extract(self, doc: dict, ents: set[Entity]) -> list[Triple]:
        if doc["id"] not in self.cache:
            ids = "\n".join(sorted(_e(e) for e in ents)) or "(none found)"
            raw = self._call(LLM_PROMPT.format(entities=ids, text=doc["text"]))
            m = re.search(r"\{.*\}", raw, re.S)
            self.cache[doc["id"]] = json.loads(m.group(0)).get("triples", []) if m else []
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=1, ensure_ascii=False))
        valid = {"HAS_SYMPTOM", "CAUSED_BY", "FIXED_BY", "ORIGINATES_AT", "LOCATED_AT"}
        return [Triple(t["head"], t["rel"], t["tail"], doc["id"], 0.9, "llm")
                for t in self.cache[doc["id"]] if t.get("rel") in valid and t.get("head") and t.get("tail")]


class CausalGraph:
    def __init__(self, ontology: Ontology, docs: list[dict]):
        self.ont = ontology
        self.docs = {d["id"]: d for d in docs}
        self.g = nx.MultiDiGraph()
        self.triples: list[Triple] = []
        for comp, st in ontology.component_station.items():
            self.g.add_edge(f"component:{comp}", f"station:{st}", rel="LOCATED_AT", doc=None)
        for st, up in ontology.upstream.items():
            self.g.add_edge(f"station:{st}", f"station:{up}", rel="DOWNSTREAM_OF", doc=None)

    def add(self, triples: list[Triple]) -> None:
        for t in triples:
            self.triples.append(t)
            self.g.add_edge(t.head, t.tail, rel=t.rel, doc=t.doc_id, conf=t.confidence)

    def label(self, node: str) -> str:
        t, _, k = node.partition(":")
        if t == "action":
            return k
        try:
            return self.ont.entities[t][k][0]
        except KeyError:
            return k

    def _edges(self, node: str, rel: str):
        for _, tail, d in self.g.out_edges(node, data=True):
            if d["rel"] == rel:
                yield tail, d

    def causes_of(self, symptoms: list[str], components: list[str] | None = None, stations: list[str] | None = None,
                  k: int = 5) -> list[dict]:
        """Rank causes: symptom -CAUSED_BY-> cause, counted over tickets; tickets that also match the
        given components/stations count double. Each result carries its fixes and supporting tickets."""
        comp_docs = {d["doc"] for c in components or [] for _, d in self._edges(c, "HAS_SYMPTOM")}
        st_docs = set()
        for st in stations or []:
            for comp, s in self.ont.component_station.items():
                if f"station:{s}" == st:
                    st_docs |= {d["doc"] for _, d in self._edges(f"component:{comp}", "HAS_SYMPTOM")}
        if not symptoms:  # no symptom named: use the symptoms seen on the named parts or stations
            pool = set(components or [])
            for st in stations or []:
                pool |= {f"component:{c}" for c, s in self.ont.component_station.items() if f"station:{s}" == st}
            symptoms = sorted({tail for c in pool for tail, _ in self._edges(c, "HAS_SYMPTOM")})
        score, docs = defaultdict(float), defaultdict(set)
        for s in symptoms:
            for cause, d in self._edges(s, "CAUSED_BY"):
                w = d.get("conf", 1.0) * (2.0 if d["doc"] in comp_docs or d["doc"] in st_docs else 1.0)
                score[cause] += w
                docs[cause].add(d["doc"])
        out = []
        for cause, sc in sorted(score.items(), key=lambda x: -x[1])[:k]:
            fixes = defaultdict(set)
            for act, d in self._edges(cause, "FIXED_BY"):
                if d["doc"] in docs[cause]:
                    fixes[act].add(d["doc"])
            origin = sorted({t for t, d in self._edges(cause, "ORIGINATES_AT") if d["doc"] in docs[cause]})
            out.append({"cause": cause, "label": self.label(cause), "score": round(sc, 3), "tickets": sorted(docs[cause]),
                        "fixes": [{"action": self.label(a), "tickets": sorted(t)} for a, t in
                                  sorted(fixes.items(), key=lambda x: -len(x[1]))[:2]],
                        "originates_at": [self.label(o) for o in origin]})
        return out

    def upstream_causes(self, station: str) -> list[dict]:
        """Faults seen at `station` whose cause originates at an upstream station (multi-hop)."""
        flow = nx.DiGraph([(u, v) for u, v, d in self.g.edges(data=True) if d["rel"] == "DOWNSTREAM_OF"])
        ups = set(nx.descendants(flow, station)) if station in flow else set()
        located = defaultdict(set)  # ticket -> stations of the parts it reports
        for t in self.triples:
            if t.rel == "LOCATED_AT":
                located[t.doc_id].add(t.tail)
        out = []
        for t in self.triples:
            if t.rel == "ORIGINATES_AT" and t.tail in ups and station in located[t.doc_id]:
                out.append({"cause": self.label(t.head), "origin": self.label(t.tail), "ticket": t.doc_id})
        return out

    def recurring(self, window_days: int = 90, min_count: int = 2) -> list[dict]:
        """(station, cause) pairs seen at least `min_count` times within `window_days`."""
        events = defaultdict(list)
        for t in self.triples:
            if t.rel != "CAUSED_BY":
                continue
            doc = self.docs.get(t.doc_id, {})
            when = doc.get("meta", {}).get("date")
            comps = [h for h, _, d in self.g.in_edges(t.head, data=True) if d["rel"] == "HAS_SYMPTOM" and d["doc"] == t.doc_id]
            stations = {self.ont.component_station.get(c.split(":", 1)[1]) for c in comps} - {None}
            for st in stations:
                if when:
                    events[(st, t.tail)].append((date.fromisoformat(when), t.doc_id))
        out = []
        for (st, cause), ev in events.items():
            ev = sorted(set(ev))
            best = []
            for i in range(len(ev)):
                win = [e for e in ev[i:] if (e[0] - ev[i][0]).days <= window_days]
                if len(win) > len(best):
                    best = win
            if len(best) >= min_count:
                out.append({"station": st, "cause": self.label(cause), "count": len(best),
                            "from": best[0][0].isoformat(), "to": best[-1][0].isoformat(), "tickets": [e[1] for e in best]})
        return sorted(out, key=lambda r: (-r["count"], r["from"]))

    def stats(self) -> dict:
        rels = defaultdict(int)
        for t in self.triples:
            rels[t.rel] += 1
        return {"nodes": self.g.number_of_nodes(), "edges": self.g.number_of_edges(), "triples_by_relation": dict(rels)}

    def to_json(self) -> list[dict]:
        return [asdict(t) for t in self.triples]
