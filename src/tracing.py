"""Tracing: every request, model call and tool call becomes a span with timing, tokens and errors.

Backend is chosen from the environment:
  * Langfuse   - when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (cloud or self-hosted,
                 LANGFUSE_HOST); spans appear as nested observations in the Langfuse UI.
  * local file - otherwise, one JSON line per finished span in data/traces.jsonl (TRACE_FILE).
  * off        - TRACING=off.

    with span("agent.model", kind="generation", input=question) as s:
        ...
        s.update(output=text, usage={"input": 120, "output": 30}, model="gemini-3.8-flash")
"""
from __future__ import annotations

import contextvars
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_current: contextvars.ContextVar["Span | None"] = contextvars.ContextVar("span", default=None)
_lock = threading.Lock()
_langfuse = None
_KINDS = {"span", "generation", "tool", "agent", "retriever", "chain", "evaluator"}


def _short(v, n: int = 2000):
    if v is None or isinstance(v, (int, float, bool)):
        return v
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + "…"


def backend() -> str:
    mode = os.getenv("TRACING", "").lower()
    if mode == "off":
        return "off"
    if mode != "local" and os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        return "langfuse"
    return "local"


def trace_file() -> Path:
    return Path(os.getenv("TRACE_FILE", str(ROOT / "data" / "traces.jsonl")))


def _lf():
    global _langfuse
    if _langfuse is None:
        from langfuse import get_client

        _langfuse = get_client()
    return _langfuse


class Span:
    def __init__(self, name: str, kind: str, trace_id: str, parent: str | None, input=None, meta=None):
        self.name, self.kind, self.trace_id, self.parent = name, kind, trace_id, parent
        self.id = uuid.uuid4().hex[:16]
        self.input, self.meta = input, dict(meta or {})
        self.output = self.error = self.model = None
        self.usage: dict = {}
        self.t0 = time.perf_counter()
        self.started = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        self.ms: float | None = None
        self._obs = None

    def update(self, output=None, usage: dict | None = None, model: str | None = None, error: str | None = None, **meta):
        if output is not None:
            self.output = output
        if usage:
            self.usage.update({k: v for k, v in usage.items() if v is not None})
        if model:
            self.model = model
        if error:
            self.error = error
        self.meta.update(meta)

    def record(self) -> dict:
        return {"trace_id": self.trace_id, "span_id": self.id, "parent_id": self.parent, "name": self.name,
                "kind": self.kind, "start": self.started, "ms": self.ms, "model": self.model, "usage": self.usage,
                "error": self.error, "input": _short(self.input), "output": _short(self.output), "meta": self.meta}


@contextmanager
def span(name: str, kind: str = "span", input=None, trace_id: str | None = None, **meta):
    """Open a span under the current one (or a new trace). Exceptions are recorded and re-raised."""
    kind = kind if kind in _KINDS else "span"
    mode = backend()
    parent = _current.get()
    s = Span(name, kind, trace_id or (parent.trace_id if parent else uuid.uuid4().hex), parent.id if parent else None,
             input, meta)
    if mode == "off":
        yield s
        return
    token = _current.set(s)
    cm = None
    try:
        if mode == "langfuse":
            try:
                cm = _lf().start_as_current_observation(name=name, as_type=kind, input=_short(input), metadata=meta or None)
                s._obs = cm.__enter__()
            except Exception:  # tracing must never break a request
                cm = s._obs = None
        yield s
    except Exception as exc:
        s.update(error=f"{type(exc).__name__}: {exc}"[:500])
        raise
    finally:
        s.ms = round((time.perf_counter() - s.t0) * 1000, 1)
        _current.reset(token)
        if cm is not None:
            try:
                upd = {"output": _short(s.output), "metadata": {**s.meta, "ms": s.ms} or None}
                if s.error:
                    upd.update(level="ERROR", status_message=s.error)
                if kind == "generation":
                    upd.update(model=s.model, usage_details={k: int(v) for k, v in s.usage.items() if isinstance(v, (int, float))})
                s._obs.update(**upd)
                cm.__exit__(None, None, None)
            except Exception:
                pass
        elif mode == "local":
            _write_local(s.record())


_warned = False


def _write_local(record: dict) -> None:
    """Append one span; a trace file that cannot be written is reported once and never fails a request."""
    global _warned
    try:
        path = trace_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError as exc:
        if not _warned:
            _warned = True
            import logging

            logging.getLogger("tracing").warning("cannot write traces to %s (%s); tracing continues without them",
                                                 trace_file(), exc)


def current_trace_id() -> str | None:
    s = _current.get()
    return s.trace_id if s else None


def flush() -> None:
    if backend() == "langfuse" and _langfuse is not None:
        try:
            _langfuse.flush()
        except Exception:
            pass


def read_local(trace_id: str | None = None, path: Path | None = None) -> list[dict]:
    p = path or trace_file()
    if not p.exists():
        return []
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if trace_id is None or r["trace_id"] == trace_id]


def summarize(rows: list[dict]) -> dict:
    """Per-trace totals: time, model calls, tool calls, tokens."""
    by: dict[str, dict] = {}
    for r in rows:
        t = by.setdefault(r["trace_id"], {"root": None, "ms": 0.0, "model_calls": 0, "tool_calls": 0,
                                           "input_tokens": 0, "output_tokens": 0, "errors": 0})
        if r["parent_id"] is None:
            t["root"], t["ms"] = r["name"], r["ms"] or 0.0
        t["model_calls"] += r["kind"] == "generation"
        t["tool_calls"] += r["kind"] == "tool"
        t["input_tokens"] += int(r["usage"].get("input") or 0)
        t["output_tokens"] += int(r["usage"].get("output") or 0)
        t["errors"] += bool(r["error"])
    return by

