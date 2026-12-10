"""REST API for the maintenance assistant.

    uvicorn src.api.main:app --port 8000        # docs at http://localhost:8000/docs

Access: every /v1 call needs an X-API-Key header. Keys and roles come from API_KEYS:
    API_KEYS="tech-secret:technician:anna,review-secret:reviewer:max"   (key:role[:name], comma-separated)
  technician - search, ask, diagnose, start agent runs, read runs and tickets
  reviewer   - everything a technician can, plus approve or reject agent tickets

Limits: RATE_LIMIT_PER_MINUTE (default 60) per key, AGENT_RATE_LIMIT_PER_MINUTE (default 10) for agent runs.
Agent LLM: AGENT_LLM (gemini | anthropic | openai | ollama | scripted), default gemini if GEMINI_API_KEY is set.

Public demo: DEMO_MODE=1 lets visitors without a key act as technicians (rate-limited per IP address),
uses the scripted agent (no LLM key is used, so no cost or quota) unless DEMO_ALLOW_LLM=1, keeps tickets
in a temporary sandbox, and serves the dashboard at /. Reviewer actions still need a reviewer key.
Keys marked llm (key:role:name:llm) get the real LLM agent in the demo (needs GEMINI_API_KEY or AGENT_LLM);
if its quota runs out, the run falls back to the scripted agent and says so.
"""
from __future__ import annotations

import hmac
import os
import re
import threading
import time
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator

from .. import tracing

ROLES = ("technician", "reviewer")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


# ----------------------------------------------------------------------------- access
class Caller(BaseModel):
    name: str
    role: Literal["technician", "reviewer"]
    key_id: str
    llm: bool = False  # demo mode: this key may use the real LLM agent


def parse_keys(spec: str) -> dict[str, Caller]:
    """Parse API_KEYS. Errors name the entry and the problem but never print the key itself."""
    keys: dict[str, Caller] = {}
    spec = (spec or "").strip().strip('"').strip("'")
    for i, item in enumerate(x.strip() for x in spec.split(",") if x.strip()):
        parts = [p.strip().strip('"').strip("'") for p in item.split(":")]
        where = f"API_KEYS entry {i + 1}"
        if len(parts) < 2:
            raise ValueError(f"{where} needs the form key:role[:name] (found {len(parts)} part)")
        key, role = parts[0], parts[1].lower()
        if role not in ROLES:
            raise ValueError(f"{where}: role is {parts[1]!r}, must be technician or reviewer")
        if len(key) < 8:
            raise ValueError(f"{where}: key has {len(key)} characters, needs at least 8")
        if key in keys:
            raise ValueError(f"{where}: same key as an earlier entry")
        name = parts[2] if len(parts) > 2 and parts[2] else f"{role}-{i + 1}"
        flags = {p.lower() for p in parts[3:] if p}
        if flags - {"llm"}:
            raise ValueError(f"{where}: unknown option {sorted(flags - {'llm'})}; the only option is llm")
        keys[key] = Caller(name=name, role=role, key_id=f"k{i + 1}", llm="llm" in flags)
    return keys


class RateLimiter:
    """Sliding one-minute window per key."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """None if allowed, else seconds until the next call is allowed."""
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] >= 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return 60 - (now - q[0])
            q.append(now)
            return None


# ----------------------------------------------------------------------------- request bodies
class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["Leak at ST40 after seal change"])

    @field_validator("question")
    @classmethod
    def clean(cls, v: str) -> str:
        v = _CTRL.sub(" ", v).strip()
        if len(v) < 3:
            raise ValueError("question is empty")
        return v


class SearchRequest(Question):
    k: int = Field(6, ge=1, le=20)
    method: str = Field("hybrid", max_length=40)


class TicketEdits(BaseModel):
    title: str | None = Field(None, max_length=200)
    description: str | None = Field(None, max_length=4000)
    recommended_action: str | None = Field(None, max_length=2000)


class Decision(BaseModel):
    decision: Literal["approve", "reject"]
    edits: TicketEdits = TicketEdits()


# ----------------------------------------------------------------------------- service
class Service:
    """Holds the loaded RAG, the agent and the run registry for one API process."""

    def __init__(self, rag=None, llm=None, sensors=None, keys: dict[str, Caller] | None = None,
                 rate_per_min: int | None = None, agent_rate_per_min: int | None = None, max_runs: int = 500,
                 demo: bool | None = None, demo_llm=None):
        from ..agents.graph import DiagnosisAgent, TicketStore
        from ..agents.llm import make_chat
        from ..agents.sensors import SensorDB
        from ..agents.tools import Toolbox
        from ..pipeline import MaintenanceRAG
        from pathlib import Path

        import tempfile

        t0 = time.perf_counter()
        self.demo = demo if demo is not None else os.getenv("DEMO_MODE", "").lower() in ("1", "true", "yes")
        self.keys = keys if keys is not None else parse_keys(os.getenv("API_KEYS", ""))
        self.rag = rag or MaintenanceRAG(preset=os.getenv("RAG_PRESET") or None)
        provider = os.getenv("AGENT_LLM") or ("gemini" if os.getenv("GEMINI_API_KEY") else "scripted")
        real_provider = provider if provider != "scripted" else None
        if self.demo and os.getenv("DEMO_ALLOW_LLM", "").lower() not in ("1", "true", "yes"):
            provider = "scripted"  # a public page must never spend the owner's LLM quota
            os.environ["LLM_PROVIDER"] = "none"  # /v1/ask answers extractively for everyone in the demo
        self.llm = llm or make_chat(provider, os.getenv("AGENT_MODEL") or None)
        self.sensors = sensors or SensorDB()
        root = Path(__file__).resolve().parent.parent.parent
        default_tickets = (Path(tempfile.gettempdir()) / "demo_tickets.jsonl" if self.demo
                           else root / "data" / "tickets_out.jsonl")
        self.tickets = TicketStore(Path(os.getenv("TICKETS_FILE", str(default_tickets))))
        audit = os.getenv("AUDIT_FILE", str(root / "data" / "agent_audit.jsonl"))
        audit_path = Path(audit) if audit != "off" else None
        self.agent = DiagnosisAgent(self.llm, Toolbox(self.rag, self.sensors), tickets=self.tickets,
                                    audit_path=audit_path)
        # Demo mode: a second agent with the real LLM, only for keys marked llm. It has its own sensor
        # connection and lock, so a slow LLM run never blocks visitors on the scripted agent.
        self.llm_agent = None
        self.llm_error = None
        if self.demo and self.llm.name == "scripted" and (demo_llm is not None or real_provider):
            try:
                chat = demo_llm or make_chat(real_provider, os.getenv("AGENT_MODEL") or None)
                self.llm_agent = DiagnosisAgent(chat, Toolbox(self.rag, SensorDB() if sensors is None else sensors),
                                                tickets=self.tickets, audit_path=audit_path)
            except Exception as exc:  # the demo still works without it
                self.llm_error = f"{type(exc).__name__}: {str(exc)[:200]}"
        self.llm_lock = threading.Lock()
        self.llm_limit = RateLimiter(int(os.getenv("LLM_RATE_LIMIT_PER_MINUTE", "3")))
        self.run_agents: dict[str, object] = {}  # thread_id -> the agent that ran it (resume needs the same one)
        self.limit = RateLimiter(rate_per_min or int(os.getenv("RATE_LIMIT_PER_MINUTE", "30" if self.demo else "60")))
        self.agent_limit = RateLimiter(agent_rate_per_min or int(os.getenv("AGENT_RATE_LIMIT_PER_MINUTE",
                                                                           "5" if self.demo else "10")))
        self.runs: OrderedDict[str, dict] = OrderedDict()
        self.max_runs = max_runs
        self.agent_lock = threading.Lock()  # one agent run at a time: the sensor DB connection is not shared-safe
        self.started = datetime.now().isoformat(timespec="seconds")
        self.load_ms = round((time.perf_counter() - t0) * 1000)

    def remember(self, run: dict, agent=None) -> None:
        self.runs[run["thread_id"]] = run
        self.runs.move_to_end(run["thread_id"])
        if agent is not None:
            self.run_agents[run["thread_id"]] = agent
        while len(self.runs) > self.max_runs:
            old, _ = self.runs.popitem(last=False)
            self.run_agents.pop(old, None)

    def agent_for(self, caller: Caller):
        """(agent, lock) for this caller: the real-LLM agent for llm keys in the demo, else the default one."""
        if self.llm_agent is not None and caller.llm:
            return self.llm_agent, self.llm_lock
        return self.agent, self.agent_lock


def _run_view(state: dict, question: str, caller: Caller, previous: dict | None = None) -> dict:
    r = state.get("result") or {}
    run = dict(previous or {})
    run.update({"thread_id": state["thread_id"], "question": question,
                "status": "waiting_for_approval" if state.get("waiting_for_approval")
                else (state.get("decision") and ("approved" if state["decision"] == "approve" else "rejected"))
                or ("no_ticket" if not r.get("cause") else "done"),
                "result": {k: r.get(k) for k in ("cause", "station", "confidence", "answer", "recommended_action",
                                                 "evidence", "steps", "tool_calls")},
                "ticket": state.get("ticket"),
                "audit": [e for e in state.get("audit", []) if e.get("type") != "result"][-40:]})
    run.setdefault("started_by", caller.name)
    run.setdefault("created", datetime.now().isoformat(timespec="seconds"))
    return run


def create_app(service: Service | None = None) -> FastAPI:
    holder: dict[str, Service] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        holder["svc"] = service or Service()
        yield
        tracing.flush()

    app = FastAPI(title="Maintenance Graph RAG API", version="1.0", lifespan=lifespan,
                  description="Hybrid Graph RAG, causal diagnosis and a human-approved diagnosis agent.")
    key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def svc() -> Service:
        if "svc" not in holder:
            raise HTTPException(503, "service is starting")
        return holder["svc"]

    def caller(request: Request, key: str | None = Security(key_header), s: Service = Depends(svc)) -> Caller:
        if s.demo and not key:  # public demo: a visitor without a key is a technician, limited per IP address
            ip = request.client.host if request.client else "unknown"
            match = Caller(name="visitor", role="technician", key_id=f"ip:{ip}")
        else:
            if not s.keys:
                raise HTTPException(503, "no API keys configured (set API_KEYS)")
            match = next((c for k, c in s.keys.items() if key and hmac.compare_digest(k, key)), None)
        if match is None:
            raise HTTPException(401, "missing or invalid X-API-Key", headers={"WWW-Authenticate": "APIKey"})
        wait = s.limit.check(match.key_id)
        if wait is not None:
            raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(int(wait) + 1)})
        request.state.caller = match
        return match

    def reviewer(c: Caller = Depends(caller)) -> Caller:
        if c.role != "reviewer":
            raise HTTPException(403, "only a reviewer may approve or reject tickets")
        return c

    @app.middleware("http")
    async def trace_requests(request: Request, call_next):
        with tracing.span(f"{request.method} {request.url.path}", kind="span", input=None) as sp:
            response: Response = await call_next(request)
            c = getattr(request.state, "caller", None)
            sp.update(output=response.status_code, status=response.status_code, user=c.name if c else None)
            response.headers["X-Trace-Id"] = sp.trace_id
            response.headers["X-Response-Time-Ms"] = f"{(time.perf_counter() - sp.t0) * 1000:.1f}"
        return response

    # ------------------------------------------------------------------ open
    @app.get("/", include_in_schema=False)
    def home():
        page = Path(__file__).resolve().parent.parent.parent / "dashboard.html"
        return FileResponse(page) if page.exists() else RedirectResponse("/docs")

    @app.get("/health", tags=["ops"])
    def health():
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"])
    def ready(s: Service = Depends(svc)):
        return {"ready": True, "documents": len(s.rag.docs), "retrieval": s.rag.describe(),
                "methods": sorted(s.rag.retrievers), "agent_llm": s.llm.name, "machine_data": s.sensors.source,
                "tracing": tracing.backend(), "started": s.started, "load_ms": s.load_ms, "demo": s.demo,
                "demo_llm": s.llm_agent.llm.name if s.llm_agent else None,
                **({"demo_llm_error": s.llm_error} if s.llm_error else {})}

    # ------------------------------------------------------------------ technician
    def _method(s: Service, m: str) -> str:
        if m not in s.rag.retrievers:
            raise HTTPException(422, f"unknown method '{m}'; use one of {sorted(s.rag.retrievers)}")
        return m

    @app.post("/v1/search", tags=["retrieval"])
    def search(body: SearchRequest, c: Caller = Depends(caller), s: Service = Depends(svc)):
        with tracing.span("rag.retrieve", kind="retriever", input=body.question, method=body.method, k=body.k) as sp:
            docs = s.rag.retrieve(body.question, body.k, _method(s, body.method))
            sp.update(output=[d["id"] for d in docs])
        return {"results": [{"id": d["id"], "type": d["type"], "title": d["title"], "score": round(d["score"], 4),
                             "matched_entities": d.get("matched_entities", [])} for d in docs],
                "entities": s.rag.query_entities(body.question)}

    @app.post("/v1/ask", tags=["retrieval"])
    def ask(body: SearchRequest, c: Caller = Depends(caller), s: Service = Depends(svc)):
        from ..agents.llm import QuotaExhausted

        try:
            out = s.rag.ask(body.question, body.k, _method(s, body.method))
        except QuotaExhausted:
            raise HTTPException(503, "LLM daily quota used up", headers={"Retry-After": "3600"})
        return {"answer": out["answer"], "provider": out["provider"], "cited": out["cited"],
                "sources": [{"id": d["id"], "title": d["title"], "score": round(d["score"], 4)} for d in out["sources"]]}

    @app.post("/v1/diagnose", tags=["retrieval"])
    def diagnose(body: Question, c: Caller = Depends(caller), s: Service = Depends(svc)):
        with tracing.span("rag.diagnose", kind="chain", input=body.question) as sp:
            out = s.rag.diagnose(body.question)
            sp.update(output=[x.get("cause") if isinstance(x, dict) else x for x in out["causes"]][:5])
        return out

    @app.post("/v1/agent/runs", tags=["agent"], status_code=201)
    def start_run(body: Question, c: Caller = Depends(caller), s: Service = Depends(svc)):
        from ..agents.llm import QuotaExhausted

        wait = s.agent_limit.check(c.key_id)
        if wait is not None:
            raise HTTPException(429, "agent rate limit exceeded", headers={"Retry-After": str(int(wait) + 1)})
        agent, lock = s.agent_for(c)
        note = None
        if agent is s.llm_agent and s.llm_limit.check(c.key_id) is not None:
            agent, lock, note = s.agent, s.agent_lock, "LLM limit of the demo reached for this minute; answered by the scripted agent"
        try:
            with lock:
                state = agent.start(body.question)
        except QuotaExhausted:
            if agent is not s.llm_agent:
                raise HTTPException(503, "LLM daily quota used up", headers={"Retry-After": "3600"})
            agent, note = s.agent, "LLM daily quota used up; answered by the scripted agent"
            with s.agent_lock:
                state = agent.start(body.question)
        except Exception as exc:
            if agent is not s.llm_agent:
                raise
            agent, note = s.agent, f"LLM unavailable ({type(exc).__name__}); answered by the scripted agent"
            with s.agent_lock:
                state = agent.start(body.question)
        run = _run_view(state, body.question, c)
        run["engine"] = agent.llm.name
        if note:
            run["engine_note"] = note
        s.remember(run, agent)
        return run

    @app.get("/v1/agent/runs/{thread_id}", tags=["agent"])
    def get_run(thread_id: str, c: Caller = Depends(caller), s: Service = Depends(svc)):
        if thread_id not in s.runs:
            raise HTTPException(404, "run not found (runs are kept in memory and reset on restart)")
        return s.runs[thread_id]

    @app.get("/v1/tickets", tags=["agent"])
    def tickets(c: Caller = Depends(caller), s: Service = Depends(svc)):
        return {"tickets": s.tickets.all()}

    # ------------------------------------------------------------------ reviewer
    @app.post("/v1/agent/runs/{thread_id}/decision", tags=["agent"])
    def decide(thread_id: str, body: Decision, c: Caller = Depends(reviewer), s: Service = Depends(svc)):
        run = s.runs.get(thread_id)
        if run is None:
            raise HTTPException(404, "run not found")
        if run["status"] != "waiting_for_approval":
            raise HTTPException(409, f"run is {run['status']}, not waiting for approval")
        edits = body.edits.model_dump(exclude_none=True)
        agent = s.run_agents.get(thread_id, s.agent)
        with (s.llm_lock if agent is s.llm_agent else s.agent_lock):
            state = agent.resume(thread_id, {"decision": body.decision, "edits": edits, "by": c.name})
        run = _run_view(state, run["question"], c, run)
        run["decided_by"] = c.name
        s.remember(run)
        return run

    return app


app = create_app()
