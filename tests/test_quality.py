import json

from src.agents.llm import Turn
from eval.answer_quality import evaluate, load_questions, parse_judge
from src import tracing


class FakeJudge:
    name = "fake"

    def chat(self, system, messages, tools):
        assert "Records:" in messages[0]["content"]
        return Turn(json.dumps({"statements": [{"text": "a", "supported": True}, {"text": "b", "supported": True},
                                               {"text": "c", "supported": False}],
                                "questions": ["Load cell drifting at press-fit station"] * 3}))


def test_parse_judge_tolerates_extra_text():
    assert parse_judge('Sure: {"statements": [{"text": "x", "supported": false}], "questions": ["q"]} done')["questions"] == ["q"]
    assert parse_judge("no json") is None


def test_faithfulness_and_relevancy_with_judge(rag):
    rep = evaluate(rag, load_questions(2), judge=FakeJudge())
    assert rep["n"] == 2
    assert abs(rep["summary"]["faithfulness"] - 2 / 3) < 1e-9
    assert 0 < rep["summary"]["answer_relevancy"] <= 1
    assert rep["summary"]["citations_valid"] == 1.0


def test_tracing_off_records_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("TRACING", "off")
    monkeypatch.setenv("TRACE_FILE", str(tmp_path / "t.jsonl"))
    with tracing.span("x"):
        pass
    assert not (tmp_path / "t.jsonl").exists()


def test_span_records_errors(monkeypatch, tmp_path):
    monkeypatch.setenv("TRACE_FILE", str(tmp_path / "t.jsonl"))
    try:
        with tracing.span("boom", kind="tool"):
            raise ValueError("bad")
    except ValueError:
        pass
    (row,) = tracing.read_local(path=tmp_path / "t.jsonl")
    assert row["error"].startswith("ValueError") and row["kind"] == "tool"



def test_unwritable_trace_file_never_breaks_the_caller(monkeypatch, tmp_path):
    '''
    bad = tmp_path / "ro"
    bad.mkdir()
    bad.chmod(0o500)
    monkeypatch.setenv("TRACE_FILE", str(bad / "sub" / "t.jsonl"))
    import os
    if os.geteuid() == 0:  # root ignores permissions; point at a file inside a regular file instead
        f = tmp_path / "file"
        f.write_text("x")
    '''    
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x")
    monkeypatch.setenv("TRACE_FILE", str(blocker / "t.jsonl"))
    with tracing.span("ok") as s:   
        s.update(output=1)
    assert s.ms is not None
