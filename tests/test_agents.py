import json
from types import SimpleNamespace

import pytest

from src.agents.graph import DiagnosisAgent, TicketStore, parse_final
from src.agents.llm import ChatModel, GeminiChat, ToolCall, Turn, with_retry
from src.agents.scripted import ScriptedChat
from src.agents.sensors import SensorDB, SqlGuardError, check_sql
from src.agents.tools import Toolbox


@pytest.fixture(scope="module")
def db():
    return SensorDB()


@pytest.fixture()
def agent(rag, db, tmp_path):
    return DiagnosisAgent(ScriptedChat(), Toolbox(rag, db), tickets=TicketStore(tmp_path / "t.jsonl"), audit_path=tmp_path / "a.jsonl")


@pytest.mark.parametrize("bad", ["DROP TABLE sensor_readings", "SELECT 1; DELETE FROM sensor_readings",
                                 "select * from read_csv_auto('/etc/passwd')", "UPDATE sensor_readings SET rpm=0",
                                 "WITH x AS (SELECT 1) INSERT INTO t SELECT * FROM x", "PRAGMA database_list"])
def test_sql_guard_blocks_writes_and_file_access(bad):
    with pytest.raises(SqlGuardError):
        check_sql(bad)


def test_sql_runs_reads_and_config_is_locked(db):
    r = db.run_sql("SELECT station, count(*) FROM sensor_readings GROUP BY 1 -- comment")
    assert len(r["rows"]) == 6
    with pytest.raises(Exception):
        db.con.execute("SET enable_external_access = true")


def test_failure_indicators_match_recorded_mode(db):
    from data.sensor_data import FAILURE_CAUSE

    for e in [e for e in db.failures(limit=500) if len(e["modes"]) == 1 and e["modes"][0] != "RNF"][:20]:
        assert db.indicators(e["station"], e["ts"])["likely_cause"] == FAILURE_CAUSE[e["modes"][0]]


def test_ticket_needs_human_approval(agent, db):
    e = db.failures("ST40", limit=1)[0]
    s = agent.start(f"ST40 stopped on {e['ts']}. Cause?")
    assert s["waiting_for_approval"] and s["ticket"]["status"] == "draft"
    assert agent.tickets.all() == []                      # nothing written before approval
    s = agent.resume(s["thread_id"], "approve")
    saved = agent.tickets.all()
    assert len(saved) == 1 and saved[0]["status"] == "approved" and s["decision"] == "approve"


def test_rejected_ticket_is_not_saved_and_audit_is_written(agent, db):
    e = db.failures("ST20", limit=1)[0]
    s = agent.resume(agent.start(f"ST20 stopped on {e['ts']}. Cause?")["thread_id"], {"decision": "reject"})
    assert agent.tickets.all() == [] and s["decision"] == "reject"
    types = [json.loads(l)["type"] for l in agent.audit_path.read_text().splitlines()]
    assert {"model", "tool", "result", "ticket_draft", "human_decision", "ticket_discarded"} <= set(types)


def test_refuses_without_evidence(agent):
    s = agent.start("Something odd happened in the canteen")
    assert s["result"]["cause"] is None and not s["waiting_for_approval"]


def test_stops_after_max_steps(rag, db, tmp_path):
    class Looper(ChatModel):
        name = "looper"

        def chat(self, system, messages, tools):
            return Turn("", [ToolCall("x", "search_tickets", {"query": "leak"})])

    a = DiagnosisAgent(Looper(), Toolbox(rag, db), max_steps=3, tickets=TicketStore(tmp_path / "t.jsonl"), audit_path=None)
    s = a.start("leak?")
    assert s["result"]["steps"] == 3 and s["result"]["cause"] is None


def test_parse_final_validates_cause_and_station():
    d = parse_final('Here: {"cause": "aliens", "station": "st40", "answer": "x"}', {"wear"})
    assert d["cause"] is None and d["station"] == "ST40"


def test_unknown_tool_and_bad_args_return_errors(rag, db):
    tb = Toolbox(rag, db)
    out, _, err = tb.call("delete_everything", {})
    assert err and "Unknown tool" in out
    out, _, err = tb.call("run_sql", {"sql": "DROP TABLE x"})
    assert err and "refused" in out


def test_text_only_toolbox_hides_sensor_tools(rag):
    assert {t["name"] for t in Toolbox(rag, None).specs} == {"search_tickets", "diagnose_from_graph"}


def test_gemini_message_translation_and_parsing():
    from google.genai import types

    captured = {}

    def generate_content(model, contents, config):
        captured.update(model=model, contents=contents, config=config)
        part = types.Part(function_call=types.FunctionCall(name="run_sql", args={"sql": "SELECT 1"}))
        return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
                               usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=2))

    g = GeminiChat(model="gemini-test", client=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "name": "t1", "args": {}}, {"id": "b", "name": "t2", "args": {}}]},
            {"role": "tool", "tool_call_id": "a", "name": "t1", "content": "r1"},
            {"role": "tool", "tool_call_id": "b", "name": "t2", "content": "r2"}]
    turn = g.chat("sys", msgs, [{"name": "run_sql", "description": "d", "parameters": {"type": "object", "properties": {}}}])
    roles = [c.role for c in captured["contents"]]
    assert roles == ["user", "model", "user"]                    # both tool results in one user turn
    assert len(captured["contents"][2].parts) == 2
    assert captured["config"].automatic_function_calling.disable is True
    assert turn.tool_calls[0].name == "run_sql" and turn.tool_calls[0].args == {"sql": "SELECT 1"}
    assert turn.usage["input_tokens"] == 10


def test_retry_on_rate_limit(monkeypatch):
    import src.agents.llm as llm

    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return "ok"

    assert with_retry(flaky) == "ok" and calls["n"] == 3


def test_pick_gemini_flash_prefers_newest_stable_text_model():
    from types import SimpleNamespace as NS
    from src.agents.llm import pick_gemini_flash

    names = ["gemini-2.5-flash", "gemini-3.7-flash", "gemini-3.8-flash-preview", "gemini-3.8-flash-lite",
             "gemini-3.8-flash-tts", "gemini-3.1-pro-preview", "gemini-3.6-flash", "text-embedding-004"]
    client = NS(models=NS(list=lambda: [NS(name=f"models/{n}", supported_actions=["generateContent"]) for n in names]))
    assert pick_gemini_flash(client) == "gemini-3.7-flash"


def test_gemini_thought_signature_is_sent_back():
    from google.genai import types

    seen = []

    def generate_content(model, contents, config):
        seen.append(contents)
        if len(seen) == 1:
            part = types.Part(function_call=types.FunctionCall(name="search_tickets", args={"query": "leak"}),
                              thought_signature=b"\x01sig")
        else:
            part = types.Part(text="done")
        return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))], usage_metadata=None)

    g = GeminiChat(model="gemini-test", client=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    msgs = [{"role": "user", "content": "q"}]
    turn = g.chat("sys", msgs, [])
    msgs += [{"role": "assistant", "content": turn.text, "raw": turn.raw,
              "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in turn.tool_calls]},
             {"role": "tool", "tool_call_id": turn.tool_calls[0].id, "name": "search_tickets", "content": "[]"}]
    json.dumps(msgs)                                              # storable in the checkpoint and audit
    g.chat("sys", msgs, [])
    model_part = seen[1][1].parts[0]
    assert model_part.function_call.name == "search_tickets" and model_part.thought_signature == b"\x01sig"


def test_daily_quota_is_not_retried(monkeypatch):
    import src.agents.llm as llm

    monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("must not wait for a daily quota"))

    class E(Exception):
        code = 429

    def boom():
        raise E("RESOURCE_EXHAUSTED quotaId GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    with pytest.raises(llm.QuotaExhausted):
        llm.with_retry(boom)


def test_eval_keeps_partial_results_when_quota_runs_out():
    from eval.agent_eval import run_agent
    from src.agents.llm import QuotaExhausted

    class Agent:
        n = 0

        def start(self, q):
            self.n += 1
            if self.n > 2:
                raise QuotaExhausted("per day")
            return {"result": {"cause": "wear", "steps": 2, "tool_calls": 2}, "waiting_for_approval": True}

    qs = [{"qid": i, "set": "sensor", "query": "q", "gold_causes": ["wear"]} for i in range(5)]
    out = run_agent(Agent(), qs)
    assert len(out["rows"]) == 2 and out["summary"]["sensor"]["accuracy"] == 1.0 and "2 of 5" in out["stopped"]
