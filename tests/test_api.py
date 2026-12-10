import json

import pytest
from fastapi.testclient import TestClient

from src import tracing
from src.agents.scripted import ScriptedChat
from src.agents.sensors import SensorDB
from src.api.main import Service, create_app, parse_keys

TECH, REV = {"X-API-Key": "tech-key-123"}, {"X-API-Key": "review-key-456"}


@pytest.fixture(scope="module")
def db():
    return SensorDB()


@pytest.fixture()
def client(rag, db, tmp_path):
    svc = Service(rag=rag, llm=ScriptedChat(), sensors=db,
                  keys=parse_keys("tech-key-123:technician:anna,review-key-456:reviewer:max"),
                  rate_per_min=1000, agent_rate_per_min=1000)
    svc.tickets.path = tmp_path / "tickets.jsonl"
    svc.agent.audit_path = tmp_path / "audit.jsonl"
    with TestClient(create_app(svc)) as c:
        yield c


def stop_question(db):
    rows = db.run_sql("SELECT station, ts FROM sensor_readings WHERE twf = 1 OR osf = 1 ORDER BY ts LIMIT 1")["rows"]
    station, ts = rows[0]
    return f"Machine stopped at {station} on {str(ts)[:16]}, what was the cause?"


def test_health_is_open_and_v1_needs_a_key(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["ready"] is True
    r = client.post("/v1/search", json={"question": "leak at ST40"})
    assert r.status_code == 401
    assert client.post("/v1/search", json={"question": "leak at ST40"}, headers={"X-API-Key": "wrong-key-000"}).status_code == 401


def test_search_and_diagnose(client):
    r = client.post("/v1/search", json={"question": "Leak at ST40 after seal change", "k": 3}, headers=TECH)
    assert r.status_code == 200 and len(r.json()["results"]) == 3
    assert r.headers["X-Trace-Id"] and float(r.headers["X-Response-Time-Ms"]) >= 0
    d = client.post("/v1/diagnose", json={"question": "Leak at ST40"}, headers=TECH).json()
    assert "causes" in d


def test_input_is_checked(client):
    assert client.post("/v1/search", json={"question": "x"}, headers=TECH).status_code == 422
    assert client.post("/v1/search", json={"question": "a" * 501}, headers=TECH).status_code == 422
    assert client.post("/v1/search", json={"question": "leak", "k": 99}, headers=TECH).status_code == 422
    r = client.post("/v1/search", json={"question": "leak", "method": "nope"}, headers=TECH)
    assert r.status_code == 422 and "unknown method" in r.text
    r = client.post("/v1/search", json={"question": "leak\x00\x07 at ST40"}, headers=TECH)
    assert r.status_code == 200


def test_technician_cannot_approve_reviewer_can(client, db):
    run = client.post("/v1/agent/runs", json={"question": stop_question(db)}, headers=TECH)
    assert run.status_code == 201
    run = run.json()
    assert run["status"] == "waiting_for_approval" and run["ticket"]["status"] == "draft"
    tid = run["thread_id"]
    assert client.post(f"/v1/agent/runs/{tid}/decision", json={"decision": "approve"}, headers=TECH).status_code == 403
    assert client.get("/v1/tickets", headers=TECH).json()["tickets"] == []          # nothing saved yet
    r = client.post(f"/v1/agent/runs/{tid}/decision", headers=REV,
                    json={"decision": "approve", "edits": {"title": "Checked by reviewer"}})
    assert r.status_code == 200 and r.json()["status"] == "approved" and r.json()["decided_by"] == "max"
    saved = client.get("/v1/tickets", headers=TECH).json()["tickets"]
    assert len(saved) == 1 and saved[0]["title"] == "Checked by reviewer" and saved[0]["decided_by"] == "max"
    again = client.post(f"/v1/agent/runs/{tid}/decision", json={"decision": "approve"}, headers=REV)
    assert again.status_code == 409                                                  # cannot approve twice


def test_reject_saves_nothing(client, db):
    tid = client.post("/v1/agent/runs", json={"question": stop_question(db)}, headers=TECH).json()["thread_id"]
    r = client.post(f"/v1/agent/runs/{tid}/decision", json={"decision": "reject"}, headers=REV)
    assert r.json()["status"] == "rejected"
    assert client.get("/v1/tickets", headers=REV).json()["tickets"] == []
    assert client.get(f"/v1/agent/runs/{tid}", headers=TECH).json()["status"] == "rejected"
    assert client.get("/v1/agent/runs/unknown", headers=TECH).status_code == 404


def test_rate_limit(rag, db):
    svc = Service(rag=rag, llm=ScriptedChat(), sensors=db, keys=parse_keys("tech-key-123:technician"), rate_per_min=2)
    with TestClient(create_app(svc)) as c:
        codes = [c.post("/v1/search", json={"question": "leak at ST40"}, headers=TECH).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_bad_key_config_is_rejected():
    with pytest.raises(ValueError):
        parse_keys("short:technician")
    with pytest.raises(ValueError):
        parse_keys("long-enough-key:admin")


def test_requests_are_traced(client, db):
    tid = client.post("/v1/agent/runs", json={"question": stop_question(db)}, headers=TECH).headers["X-Trace-Id"]
    spans = tracing.read_local(tid)
    names = {s["name"] for s in spans}
    assert {"POST /v1/agent/runs", "agent.run", "agent.model"} <= names
    assert any(s["kind"] == "tool" for s in spans)
    root = [s for s in spans if s["parent_id"] is None]
    assert len(root) == 1 and root[0]["meta"]["user"] == "anna"
    summary = tracing.summarize(spans)[tid]
    assert summary["model_calls"] >= 2 and summary["tool_calls"] >= 2
    json.dumps(spans)


def test_keys_tolerate_spaces_case_and_quotes_and_errors_hide_the_key():
    keys = parse_keys('"tech-key-123:technician:andy, review-key-456 : Reviewer : olga"')
    assert {c.name: c.role for c in keys.values()} == {"andy": "technician", "olga": "reviewer"}
    with pytest.raises(ValueError) as e:
        parse_keys("tech-key-123:technician,short:reviewer")
    assert "entry 2" in str(e.value) and "5 characters" in str(e.value) and "short" not in str(e.value).split(":")[-1]


class FakeGemini(ScriptedChat):
    """Stands in for the real LLM: same answers as the scripted agent, but a different name."""
    name = "gemini:fake"


class QuotaGemini(ScriptedChat):
    name = "gemini:fake"

    def chat(self, *a, **k):
        from src.agents.llm import QuotaExhausted
        raise QuotaExhausted("per day")


def make_demo(rag, db, tmp_path, monkeypatch, demo_llm=None, rate=3):
    monkeypatch.setenv("GEMINI_API_KEY", "")  # tests never reach a real LLM
    monkeypatch.delenv("AGENT_LLM", raising=False)
    monkeypatch.setenv("TICKETS_FILE", str(tmp_path / "demo_tickets.jsonl"))
    svc = Service(rag=rag, sensors=db, rate_per_min=rate, agent_rate_per_min=1000, demo=True, demo_llm=demo_llm,
                  keys=parse_keys("public-demo-reviewer:reviewer:demo reviewer,"
                                  "private-llm-key-1:reviewer:panel:llm"))
    svc.agent.audit_path = None
    if svc.llm_agent:
        svc.llm_agent.audit_path = None
    return svc


@pytest.fixture()
def demo_client(rag, db, tmp_path, monkeypatch):
    with TestClient(create_app(make_demo(rag, db, tmp_path, monkeypatch))) as c:
        yield c


def test_demo_visitor_needs_no_key_but_cannot_approve(demo_client, db):
    assert demo_client.get("/ready").json()["demo"] is True
    assert demo_client.get("/ready").json()["agent_llm"] == "scripted"           # never the owner's Gemini key
    run = demo_client.post("/v1/agent/runs", json={"question": stop_question(db)})
    assert run.status_code == 201 and run.json()["started_by"] == "visitor"
    tid = run.json()["thread_id"]
    assert demo_client.post(f"/v1/agent/runs/{tid}/decision", json={"decision": "approve"}).status_code == 403
    r = demo_client.post(f"/v1/agent/runs/{tid}/decision", json={"decision": "approve"},
                         headers={"X-API-Key": "public-demo-reviewer"})
    assert r.status_code == 200 and r.json()["decided_by"] == "demo reviewer"
    assert demo_client.post("/v1/search", json={"question": "leak"}, headers={"X-API-Key": "wrong-key-000"}).status_code == 401


def test_demo_rate_limit_is_per_visitor(demo_client):
    codes = [demo_client.post("/v1/search", json={"question": "leak at ST40"}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_home_serves_the_dashboard(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (200, 307)
    if r.status_code == 200:
        assert "text/html" in r.headers["content-type"]


def test_llm_key_gets_the_real_agent_visitors_get_scripted(rag, db, tmp_path, monkeypatch):
    svc = make_demo(rag, db, tmp_path, monkeypatch, demo_llm=FakeGemini(), rate=1000)
    with TestClient(create_app(svc)) as c:
        assert c.get("/ready").json()["demo_llm"] == "gemini:fake"
        visitor = c.post("/v1/agent/runs", json={"question": stop_question(db)}).json()
        assert visitor["engine"] == "scripted"
        panel = c.post("/v1/agent/runs", json={"question": stop_question(db)},
                       headers={"X-API-Key": "private-llm-key-1"}).json()
        assert panel["engine"] == "gemini:fake" and "engine_note" not in panel
        r = c.post(f"/v1/agent/runs/{panel['thread_id']}/decision", json={"decision": "approve"},
                   headers={"X-API-Key": "private-llm-key-1"})
        assert r.status_code == 200 and r.json()["status"] == "approved"      # resumed on the same LLM agent
        reviewer_without_llm = c.post("/v1/agent/runs", json={"question": stop_question(db)},
                                      headers={"X-API-Key": "public-demo-reviewer"}).json()
        assert reviewer_without_llm["engine"] == "scripted"


def test_used_up_llm_quota_falls_back_to_scripted(rag, db, tmp_path, monkeypatch):
    svc = make_demo(rag, db, tmp_path, monkeypatch, demo_llm=QuotaGemini(), rate=1000)
    with TestClient(create_app(svc)) as c:
        r = c.post("/v1/agent/runs", json={"question": stop_question(db)}, headers={"X-API-Key": "private-llm-key-1"})
        assert r.status_code == 201
        assert r.json()["engine"] == "scripted" and "quota" in r.json()["engine_note"]
        assert r.json()["status"] == "waiting_for_approval"
        tid = r.json()["thread_id"]
        ok = c.post(f"/v1/agent/runs/{tid}/decision", json={"decision": "reject"}, headers={"X-API-Key": "private-llm-key-1"})
        assert ok.json()["status"] == "rejected"


def test_llm_option_in_keys():
    keys = parse_keys("tech-key-123:technician:anna:llm,review-key-456:reviewer")
    assert [c.llm for c in keys.values()] == [True, False]
    with pytest.raises(ValueError):
        parse_keys("tech-key-123:technician:anna:admin")
