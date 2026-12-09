"""API latency: median and 95th percentile per endpoint.

    python -m eval.api_latency                    # in-process (no server needed), scripted agent
    python -m eval.api_latency --url http://localhost:8000 --key <technician key>   # a running server / container
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

QUESTIONS = ["Leak at ST40 after seal change", "Kraftsensor antwortet nicht an der Einpressstation",
             "Camera connection lost at ST30", "Screw jammed at ST20", "Laser source crashed",
             "Part drops from the gripper", "Press force too high and drifting", "Schutzglas verschmutzt"]


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, round(p / 100 * (len(xs) - 1))))
    return xs[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--key", default=os.getenv("API_KEY"))
    ap.add_argument("-n", type=int, default=40, help="requests per endpoint")
    a = ap.parse_args()
    os.environ.setdefault("TRACING", "off")

    if a.url:
        import httpx

        client, key, where = httpx.Client(base_url=a.url, timeout=300), a.key, a.url
        ctx = None
    else:
        from fastapi.testclient import TestClient

        from src.agents.scripted import ScriptedChat
        from src.api.main import Service, create_app, parse_keys

        key = "bench-key-123"
        t0 = time.perf_counter()
        svc = Service(llm=ScriptedChat(), keys=parse_keys(f"{key}:technician"), rate_per_min=10**6,
                      agent_rate_per_min=10**6)
        svc.agent.audit_path = None
        svc.tickets.path = Path(os.devnull)
        ctx = TestClient(create_app(svc))
        client = ctx.__enter__()
        where = f"in-process, startup {svc.load_ms} ms"
        print(f"service loaded in {(time.perf_counter() - t0):.1f}s")
    h = {"X-API-Key": key}

    from src.agents.sensors import SensorDB

    stops = SensorDB().run_sql("SELECT station, ts FROM sensor_readings WHERE machine_failure = 1 ORDER BY ts LIMIT 40")["rows"]
    calls = {
        "GET /health": lambda i: client.get("/health"),
        "POST /v1/search": lambda i: client.post("/v1/search", json={"question": QUESTIONS[i % 8]}, headers=h),
        "POST /v1/diagnose": lambda i: client.post("/v1/diagnose", json={"question": QUESTIONS[i % 8]}, headers=h),
        "POST /v1/ask (extractive)": lambda i: client.post("/v1/ask", json={"question": QUESTIONS[i % 8]}, headers=h),
        "POST /v1/agent/runs": lambda i: client.post("/v1/agent/runs", headers=h, json={
            "question": f"Machine stopped at {stops[i % len(stops)][0]} on {str(stops[i % len(stops)][1])[:16]}, what was the cause?"}),
    }
    rows = []
    for name, fn in calls.items():
        fn(0)  # warm-up
        ms, errors, limited = [], 0, 0
        for i in range(a.n):
            t = time.perf_counter()
            r = fn(i)
            ms.append((time.perf_counter() - t) * 1000)
            limited += r.status_code == 429
            errors += r.status_code >= 400 and r.status_code != 429
        rows.append({"endpoint": name, "n": a.n, "p50_ms": round(statistics.median(ms), 1),
                     "p95_ms": round(pct(ms, 95), 1), "errors": errors,
                     "rate_limited": limited})
        print(f"{name:<28} p50 {rows[-1]['p50_ms']:>8.1f} ms | p95 {rows[-1]['p95_ms']:>8.1f} ms | errors {errors} | rate-limited {limited}", flush=True)
    if ctx is not None:
        ctx.__exit__(None, None, None)

    (ROOT / "eval" / "api_latency.json").write_text(json.dumps({"where": where, "rows": rows}, indent=2))
    lines = [f"# API latency ({where}; scripted agent, so no LLM time)", "",
             "| Endpoint | Requests | Median | 95th percentile | Errors | Rate-limited |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['endpoint']} | {r['n']} | {r['p50_ms']} ms | {r['p95_ms']} ms | {r['errors']} | {r['rate_limited']} |" for r in rows]
    (ROOT / "eval" / "api_latency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nSaved eval/api_latency.md")


if __name__ == "__main__":
    main()
