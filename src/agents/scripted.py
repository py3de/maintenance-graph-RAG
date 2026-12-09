"""A deterministic stand-in for an LLM: a fixed diagnostic procedure using the same tools.

Used for tests and CI (no API key, no network) and as a no-LLM baseline in the evaluation.
Procedure: search tickets and the causal graph; if the question names a station and a date and the
sensor tools are available, check the machine data; prefer sensor evidence, then the graph; refuse
when there is no evidence.
"""
from __future__ import annotations

import json
import re

from .llm import ChatModel, ToolCall, Turn

STATION_RE = re.compile(r"\bST[1-6]0\b", re.I)
DATE_RE = re.compile(r"\b(20\d\d-\d\d-\d\d)(?:[ T](\d\d:\d\d))?")


class ScriptedChat(ChatModel):
    name = "scripted"

    def chat(self, system, messages, tools):
        question = next(m["content"] for m in messages if m["role"] == "user")
        names = {t["name"] for t in tools}
        if not any(m["role"] == "tool" for m in messages):
            calls = [ToolCall("c1", "search_tickets", {"query": question}),
                     ToolCall("c2", "diagnose_from_graph", {"question": question})]
            st, dt = STATION_RE.search(question), DATE_RE.search(question)
            if st and dt and "failure_indicators" in names:
                when = dt.group(1) + (" " + dt.group(2) if dt.group(2) else "")
                calls.append(ToolCall("c3", "failure_indicators", {"station": st.group(0).upper(), "date": when}))
            return Turn("", calls)

        results = {m["name"]: json.loads(m["content"]) for m in messages if m["role"] == "tool"}
        st = STATION_RE.search(question)
        station = st.group(0).upper() if st else None
        ind, graph, tickets = results.get("failure_indicators"), results.get("diagnose_from_graph", {}), results.get("search_tickets", [])
        if station is None and len(graph.get("stations", [])) == 1:
            station = graph["stations"][0]  # inferred from the part named in the question
        if isinstance(ind, dict) and ind.get("likely_cause"):
            p = ind["peaks"]
            final = {"cause": ind["likely_cause"], "station": station, "confidence": 0.8,
                     "evidence": [f"{ind['likely_mode']} at {station}: {ind['recorded_failures']}",
                                  f"peak tool wear {p['tool_wear_min']} min, min temp diff {p['min_temp_diff_k']} K, "
                                  f"max wear x torque {p['max_wear_x_torque']}, power {p['power_w_range']} W"],
                     "answer": f"Machine data at {station} shows {ind['likely_mode']} in the checked window, which points to {ind['likely_cause'].replace('_', ' ')}.",
                     "recommended_action": _action(ind["likely_cause"])}
        elif graph.get("causes"):
            c = graph["causes"][0]
            final = {"cause": c["cause"], "station": station, "confidence": 0.5,
                     "evidence": [f"causal graph: {c['label']} in tickets {', '.join(c['tickets'][:3])}"],
                     "answer": f"Past tickets most often trace this symptom to {c['label']}.",
                     "recommended_action": c.get("fix") or _action(c["cause"])}
        else:
            final = {"cause": None, "station": station, "confidence": 0.0, "evidence": [],
                     "answer": "Not enough evidence: no matching tickets, graph paths or machine data.",
                     "recommended_action": "Collect the error code, station and time of the stop, then ask again."}
        if not tickets and not graph.get("causes") and not (isinstance(ind, dict) and ind.get("likely_cause")):
            final["cause"] = None
        return Turn(json.dumps(final, ensure_ascii=False))


def _action(cause: str) -> str:
    return {"wear": "Replace the worn tool and check the tool-change interval.",
            "cooling": "Check coolant flow and heat dissipation; clean filters.",
            "power_failure": "Check drive power, process parameters and supply.",
            "overstrain": "Reduce load or replace the tool earlier for this product variant."}.get(cause, "Inspect the station.")
