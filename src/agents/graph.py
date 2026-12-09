"""The diagnosis agent as a LangGraph state machine.

    agent ──tool calls──> tools ──> agent ... (up to max_steps)
      │ final answer
      ▼
    finalize ──cause found──> draft_ticket ──> approval (pauses: human approves or rejects) ──> save
      │ no cause
      ▼
     END

The model chooses which tools to call (tickets, causal graph, machine data, SQL). Nothing is written
until a person approves the ticket: the graph stops at `approval` with LangGraph's interrupt() and
resumes with Command(resume="approve" | "reject"). Every model turn, tool call and decision is kept in
an audit log and appended to data/agent_audit.jsonl.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .. import tracing
from .llm import ChatModel
from .tools import Toolbox

ROOT = Path(__file__).resolve().parents[2]

SYSTEM = """You are a maintenance diagnosis agent for a fuel-injector assembly line with stations
ST10 press-fit, ST20 screwdriving, ST30 laser welding, ST40 leak test, ST50 vision, ST60 handling robot.
Gather evidence with the tools before answering; never invent data.
- Search past tickets and ask the causal graph for every question.
- If the question names a station and a date or time (a machine stop, a failure), check the machine data
  with failure_indicators; use run_sql for other questions about the machine data.
- If the evidence is missing or contradictory, say so and set cause to null.
Finish with ONLY a JSON object, no other text:
{"cause": <one of CAUSES or null>, "station": <"ST10".."ST60" or null>, "confidence": <0..1>,
 "evidence": [<short facts with ticket ids or sensor values>], "answer": <2-4 sentences>,
 "recommended_action": <one sentence>}
CAUSES = %s"""


class AgentState(TypedDict, total=False):
    run_id: str
    question: str
    messages: list[dict]
    steps: int
    tool_calls: int
    audit: list[dict]
    result: dict
    ticket: dict
    decision: str


def parse_final(text: str, allowed: set[str]) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if d.get("cause") not in allowed:
        d["cause"] = None
    st = str(d.get("station") or "").upper()
    d["station"] = st if re.fullmatch(r"ST[1-6]0", st) else None
    return d


class TicketStore:
    def __init__(self, path: Path = ROOT / "data" / "tickets_out.jsonl"):
        self.path = path

    def save(self, ticket: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(ticket, ensure_ascii=False) + "\n")

    def all(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]


class DiagnosisAgent:
    def __init__(self, llm: ChatModel, toolbox: Toolbox, max_steps: int = 6, tickets: TicketStore | None = None,
                 audit_path: Path | None = ROOT / "data" / "agent_audit.jsonl"):
        self.llm, self.tools, self.max_steps = llm, toolbox, max_steps
        self.tickets = tickets or TicketStore()
        self.audit_path = audit_path
        causes = sorted(toolbox.rag.ont.entities["cause"])
        self.allowed = set(causes)
        self.system = SYSTEM % json.dumps(causes)
        self.graph = self._build()

    # ------------------------------------------------------------------ nodes
    def _log(self, state: AgentState, entry: dict) -> list[dict]:
        entry = {"run_id": state["run_id"], "t": datetime.now().isoformat(timespec="seconds"), **entry}
        return state.get("audit", []) + [entry]

    def _agent(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        with tracing.span("agent.model", kind="generation", input=state["messages"][-1].get("content"),
                          step=state.get("steps", 0) + 1) as sp:
            turn = self.llm.chat(self.system, state["messages"], self.tools.specs)
            sp.update(output=turn.text or [c.name for c in turn.tool_calls], model=self.llm.name,
                      usage={"input": turn.usage.get("input_tokens"), "output": turn.usage.get("output_tokens")})
        msg = {"role": "assistant", "content": turn.text,
               "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in turn.tool_calls]}
        if turn.raw:
            msg["raw"] = turn.raw  # replayed to the provider as-is (Gemini needs its thought signatures back)
        audit = self._log(state, {"type": "model", "model": self.llm.name, "ms": round((time.perf_counter() - t0) * 1000),
                                  "text": turn.text[:600], "tool_calls": msg["tool_calls"], "usage": turn.usage})
        return {"messages": state["messages"] + [msg], "steps": state.get("steps", 0) + 1, "audit": audit}

    def _tools(self, state: AgentState) -> dict:
        msgs, audit, n = list(state["messages"]), list(state.get("audit", [])), 0
        for c in msgs[-1]["tool_calls"]:
            with tracing.span(f"tool.{c['name']}", kind="tool", input=c["args"]) as sp:
                out, ms, err = self.tools.call(c["name"], c["args"])
                sp.update(output=out[:600], error=err)
            msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": out})
            audit = self._log({**state, "audit": audit}, {"type": "tool", "tool": c["name"], "args": c["args"],
                                                          "ms": round(ms, 1), "error": err, "result": out[:600]})
            n += 1
        return {"messages": msgs, "audit": audit, "tool_calls": state.get("tool_calls", 0) + n}

    def _route_agent(self, state: AgentState) -> str:
        last = state["messages"][-1]
        if last.get("tool_calls") and state.get("steps", 0) < self.max_steps:
            return "tools"
        return "finalize"

    def _finalize(self, state: AgentState) -> dict:
        last = state["messages"][-1]
        result = None if last.get("tool_calls") else parse_final(last.get("content", ""), self.allowed)
        if result is None:
            result = {"cause": None, "station": None, "confidence": 0.0, "evidence": [],
                      "answer": last.get("content") or f"Stopped after {self.max_steps} steps without a final answer.",
                      "recommended_action": ""}
        result.update({"steps": state.get("steps", 0), "tool_calls": state.get("tool_calls", 0)})
        audit = self._log(state, {"type": "result", "result": result})
        if not (result["cause"] and result["station"]):
            self._persist(audit)
        return {"result": result, "audit": audit}

    def _route_final(self, state: AgentState) -> str:
        r = state["result"]
        return "draft_ticket" if r.get("cause") and r.get("station") else END

    def _draft_ticket(self, state: AgentState) -> dict:
        r = state["result"]
        cause_label = self.tools.rag.ont.entities["cause"][r["cause"]][0]
        ticket = {"id": "AGT-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + state["run_id"][:4],
                  "station": r["station"], "cause": r["cause"],
                  "title": f"{r['station']}: {cause_label} suspected",
                  "description": r.get("answer", ""), "recommended_action": r.get("recommended_action", ""),
                  "evidence": r.get("evidence", []), "confidence": r.get("confidence"),
                  "question": state["question"], "created_by": f"agent ({self.llm.name})", "status": "draft"}
        return {"ticket": ticket, "audit": self._log(state, {"type": "ticket_draft", "ticket_id": ticket["id"]})}

    def _approval(self, state: AgentState) -> dict:
        answer: Any = interrupt({"ticket": state["ticket"], "message": "Approve this maintenance ticket?"})
        decision = answer.get("decision") if isinstance(answer, dict) else str(answer)
        edits = answer.get("edits", {}) if isinstance(answer, dict) else {}
        decision = "approve" if str(decision).lower().startswith("approv") else "reject"
        ticket = {**state["ticket"], **{k: v for k, v in edits.items() if k in ("title", "description", "recommended_action")}}
        by = answer.get("by") if isinstance(answer, dict) else None
        if by:
            ticket["decided_by"] = str(by)[:80]
        return {"decision": decision, "ticket": ticket,
                "audit": self._log(state, {"type": "human_decision", "decision": decision, "edited": sorted(edits),
                                           "by": by})}

    def _save(self, state: AgentState) -> dict:
        audit = state["audit"]
        if state["decision"] == "approve":
            ticket = {**state["ticket"], "status": "approved", "approved_at": datetime.now().isoformat(timespec="seconds")}
            self.tickets.save(ticket)
            audit = self._log(state, {"type": "ticket_saved", "ticket_id": ticket["id"]})
            state = {**state, "ticket": ticket}
        else:
            audit = self._log(state, {"type": "ticket_discarded", "ticket_id": state["ticket"]["id"]})
        self._persist(audit)
        return {"ticket": state["ticket"], "audit": audit}

    def _persist(self, audit: list[dict]) -> None:
        if self.audit_path:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.audit_path, "a", encoding="utf-8") as f:
                for e in audit:
                    f.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(AgentState)
        for name in ("agent", "tools", "finalize", "draft_ticket", "approval", "save"):
            g.add_node(name, getattr(self, "_" + name))
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", self._route_agent, {"tools": "tools", "finalize": "finalize"})
        g.add_edge("tools", "agent")
        g.add_conditional_edges("finalize", self._route_final, {"draft_ticket": "draft_ticket", END: END})
        g.add_edge("draft_ticket", "approval")
        g.add_edge("approval", "save")
        g.add_edge("save", END)
        return g.compile(checkpointer=MemorySaver())

    # ------------------------------------------------------------------ public API
    def start(self, question: str, thread_id: str | None = None) -> dict:
        """Run until the answer is ready; pauses before saving a ticket. Returns the state + thread_id."""
        tid = thread_id or uuid.uuid4().hex
        with tracing.span("agent.run", kind="agent", input=question, thread_id=tid) as sp:
            state = self._invoke_start(question, tid)
            sp.update(output=state.get("result"), waiting_for_approval="__interrupt__" in state)
        state["thread_id"] = tid
        state["waiting_for_approval"] = "__interrupt__" in state
        return state

    def _invoke_start(self, question: str, tid: str) -> dict:
        return self.graph.invoke({"run_id": tid[:8], "question": question, "steps": 0, "tool_calls": 0, "audit": [],
                                   "messages": [{"role": "user", "content": question}]},
                                  {"configurable": {"thread_id": tid}})

    def resume(self, thread_id: str, decision: str | dict) -> dict:
        with tracing.span("agent.decision", kind="span", input=decision, thread_id=thread_id) as sp:
            state = self.graph.invoke(Command(resume=decision), {"configurable": {"thread_id": thread_id}})
            sp.update(output=state.get("decision"))
        state["thread_id"] = thread_id
        state["waiting_for_approval"] = "__interrupt__" in state
        return state
