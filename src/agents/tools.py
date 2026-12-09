"""Tools the agents can call. Each returns a compact JSON string (what the LLM sees)."""
from __future__ import annotations

import json
import time

from .sensors import SCHEMA, SensorDB, SqlGuardError

TEXT_TOOLS = [
    {"name": "search_tickets", "description": "Search past maintenance tickets and manual entries (hybrid keyword, vector and knowledge-graph search). Returns the best matches with id, title and fix.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Fault description, English or German"}}, "required": ["query"]}},
    {"name": "diagnose_from_graph", "description": "Ask the causal knowledge graph: likely causes of the symptom in the question, with fixes, supporting ticket ids and causes that originate at an upstream station.",
     "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}},
]
SENSOR_TOOLS = [
    {"name": "failure_indicators", "description": "Check machine data around a date at one station: recorded failures and AI4I failure-rule violations (tool wear, heat dissipation, power, overstrain) with peak values, and the most likely cause.",
     "parameters": {"type": "object", "properties": {"station": {"type": "string", "description": "ST10..ST60"},
                                                     "date": {"type": "string", "description": "YYYY-MM-DD or YYYY-MM-DD HH:MM"}},
                    "required": ["station", "date"]}},
    {"name": "sensor_failures", "description": "List recorded machine failures (with failure modes), optionally filtered by station and time range.",
     "parameters": {"type": "object", "properties": {"station": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}}}},
    {"name": "sensor_summary", "description": "Average temperatures, speed, torque, max tool wear and failure count for a station in a time range.",
     "parameters": {"type": "object", "properties": {"station": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}},
                    "required": ["station", "start", "end"]}},
    {"name": "run_sql", "description": "Run one read-only SQL SELECT on the machine data (DuckDB). Schema:\n" + SCHEMA,
     "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}},
]


class Toolbox:
    def __init__(self, rag, sensors: SensorDB | None = None):
        self.rag, self.db = rag, sensors
        self.specs = TEXT_TOOLS + (SENSOR_TOOLS if sensors else [])

    def call(self, name: str, args: dict) -> tuple[str, float, str | None]:
        """Run a tool; returns (json result, milliseconds, error or None). Errors go back to the model."""
        t0 = time.perf_counter()
        try:
            fn = getattr(self, "_" + name, None)
            if fn is None or name not in {s["name"] for s in self.specs}:
                raise ValueError(f"Unknown tool: {name}")
            out, err = fn(**args), None
        except SqlGuardError as exc:
            out, err = {"error": f"Query refused: {exc}"}, str(exc)
        except Exception as exc:  # bad arguments, SQL errors, ...
            out, err = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}, str(exc)
        return json.dumps(out, ensure_ascii=False, default=str), (time.perf_counter() - t0) * 1000, err

    # -- text and graph
    def _search_tickets(self, query: str, k: int = 5):
        return [{"id": d["id"], "title": d["title"], "fix": d.get("fix", ""), "causes": d.get("causes", []),
                 "score": round(d["score"], 4)} for d in self.rag.retrieve(query, k=k)]

    def _diagnose_from_graph(self, question: str):
        r = self.rag.diagnose(question, k=3)
        ents = self.rag.kg.extractor.extract(question)
        stations = sorted({e.key for e in ents if e.type == "station" and e.key != "LINE"} |
                          {self.rag.ont.component_station.get(e.key) for e in ents if e.type == "component"} - {None, "LINE"})
        return {"symptoms": r["symptoms"], "components": r["components"], "stations": stations,
                "causes": [{"cause": c["cause"].split(":", 1)[1], "label": c["label"], "score": c["score"],
                            "tickets": c["tickets"][:5], "fix": c["fixes"][0]["action"] if c["fixes"] else None,
                            "originates_at": c["originates_at"]} for c in r["causes"]],
                "upstream": r["upstream"][:5]}

    # -- machine data
    def _failure_indicators(self, station: str, date: str):
        return self.db.indicators(station.upper(), date)

    def _sensor_failures(self, station: str | None = None, start: str | None = None, end: str | None = None):
        return self.db.failures(station.upper() if station else None, start, end)

    def _sensor_summary(self, station: str, start: str, end: str):
        return self.db.summary(station.upper(), start, end)

    def _run_sql(self, sql: str):
        return self.db.run_sql(sql)
