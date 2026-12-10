"""Small HTTP client for the API, shaped like DiagnosisAgent so the Streamlit app can use either."""
from __future__ import annotations

from types import SimpleNamespace

import httpx


class APIError(RuntimeError):
    pass


class RemoteAgent:
    def __init__(self, base_url: str, api_key: str, timeout: float = 600):
        headers = {"X-API-Key": api_key} if api_key else {}  # no key = visitor in the public demo
        self.http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)
        info = self._call("GET", "/ready")
        self.info = info
        engines = info["agent_llm"] + (f" (visitors), {info['demo_llm']} (demo keys)" if info.get("demo_llm") else "")
        self.llm = SimpleNamespace(name=f"{engines} via API {base_url}")
        self.tools = SimpleNamespace(specs=[{"name": "API"}])

    def _call(self, method: str, path: str, **kw) -> dict:
        r = self.http.request(method, path, **kw)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text[:200]
            raise APIError(f"{r.status_code}: {detail}")
        return r.json()

    @staticmethod
    def _state(run: dict) -> dict:
        """Map an API run to the state dict the app already renders."""
        status = run["status"]
        return {"thread_id": run["thread_id"], "result": run["result"], "ticket": run.get("ticket"),
                "audit": run.get("audit", []), "waiting_for_approval": status == "waiting_for_approval",
                "decision": {"approved": "approve", "rejected": "reject"}.get(status),
                "engine": run.get("engine"), "engine_note": run.get("engine_note")}

    def start(self, question: str) -> dict:
        return self._state(self._call("POST", "/v1/agent/runs", json={"question": question}))

    def resume(self, thread_id: str, decision) -> dict:
        body = decision if isinstance(decision, dict) else {"decision": str(decision)}
        body = {"decision": body.get("decision", "reject"), "edits": body.get("edits", {})}
        return self._state(self._call("POST", f"/v1/agent/runs/{thread_id}/decision", json=body))

    def tickets(self) -> list[dict]:
        return self._call("GET", "/v1/tickets")["tickets"]
