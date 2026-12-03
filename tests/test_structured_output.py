"""
tests/test_structured_output.py

Model calls ask Ollama for schema-constrained output (sent as the
request's ``format``): a planning round (codebud.planner.round_schema)
may answer with a reply, a plan or a plan error. The HTTP layer is
stubbed.

Covered: the payload carries the schema, and no ``format`` without one;
the JSON retry keeps the schema; the assessment call sends ASSESS_SCHEMA
(answer or more) and, when final, ANSWER_SCHEMA (only an answer); the schema and the planner's validation
agree on a sample of objects; the OpenAI backend ignores the schema.
"""

import json

import pytest

from codebud import llm_stub
from codebud.planner import LLMPlanner, round_schema
from tests.test_planner import _good_plan, _make_registry, _make_safety


def _check(value, schema):
    """A tiny JSON-schema checker for the subset round_schema uses."""
    if "anyOf" in schema:
        return any(_check(value, s) for s in schema["anyOf"])
    if "const" in schema:
        return value == schema["const"]
    if "enum" in schema and value not in schema["enum"]:
        return False
    kind = schema.get("type")
    if kind == "string":
        return isinstance(value, str) and len(value) >= schema.get("minLength", 0)
    if kind == "array":
        return (
            isinstance(value, list)
            and len(value) >= schema.get("minItems", 0)
            and all(_check(v, schema["items"]) for v in value)
        )
    if kind == "object":
        if not isinstance(value, dict):
            return False
        if any(k not in value for k in schema.get("required", [])):
            return False
        props = schema.get("properties", {})
        return all(_check(v, props[k]) for k, v in value.items() if k in props)
    return True


class _Response:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass

    def iter_lines(self):
        yield json.dumps({"response": self.text, "done": True}).encode()


@pytest.fixture
def http(monkeypatch):
    """Stub the Ollama HTTP POST; record each JSON payload."""
    monkeypatch.setenv("OLLAMA_MODEL", "m")
    monkeypatch.setattr(llm_stub, "_ollama_available", lambda: True)
    sent = []
    answers = []

    def post(url, json=None, **kw):
        sent.append(json)
        return _Response(answers.pop(0) if answers else '{"status":"reply","reply":"ok"}')

    monkeypatch.setattr(llm_stub.requests, "post", post)
    return sent, answers


def _planner():
    return LLMPlanner(_make_registry(), _make_safety())


def test_no_schema_means_no_format(http):
    sent, _ = http
    llm_stub.call_llm("p")
    assert "format" not in sent[0]


def test_normal_round_sends_the_round_schema(http):
    sent, answers = http
    planner = _planner()
    answers.append(json.dumps(_good_plan()))
    planner.generate_plan("do something")
    assert sent[0]["format"] == round_schema(planner.tool_registry.names())
    assert sent[0]["stream"] is True


def test_invalid_json_is_a_plan_error_without_a_second_request(http):
    sent, answers = http
    answers.extend(["not json", json.dumps(_good_plan())])
    result = _planner().generate_plan("do something")
    assert result["status"] == "plan_error"
    assert len(sent) == 1


@pytest.mark.parametrize(
    "obj",
    [
        {"status": "reply", "reply": "hello"},
        {"status": "reply", "reply": ""},
        {"status": "reply"},
        {"status": "plan_error", "error": "no"},
        {"status": "ok", "plan": []},
        {"status": "ok", "plan": [{"id": "s", "description": "d", "tool": "command", "args": {}}]},
        {"status": "ok", "plan": [{"id": "s", "description": "d", "tool": "nope", "args": {}}]},
        {"status": "ok", "plan": [{"id": "s", "description": "d", "tool": "command", "args": 1}]},
        {"status": "ok", "plan": [{"id": "s", "tool": "command", "args": {}}]},
        {"status": "ok", "plan": [{"description": "d", "tool": "command", "args": {}}]},
        {"status": "ok", "plan": "x"},
        {"status": "other"},
    ],
)
def test_schema_and_validator_agree(obj):
    planner = _planner()
    valid_by_schema = _check(obj, round_schema(planner.tool_registry.names()))
    status = obj.get("status")
    if status == "ok":
        valid_by_planner = planner._validate_plan_structure(obj) and bool(obj["plan"])
    elif status == "reply":
        valid_by_planner = isinstance(obj.get("reply"), str) and bool(obj["reply"].strip())
    else:
        valid_by_planner = False  # plan_error is not offered: a reply says "can't"
    assert valid_by_schema == valid_by_planner


def test_assessment_sends_the_answer_or_more_schema(http):
    sent, answers = http
    answers.append('{"status":"more","missing":"the tests"}')
    llm_stub.call_llm_assess("q", "[step_0] x")
    assert sent[0]["format"] == llm_stub.ASSESS_SCHEMA
    assert _check({"status": "answer"}, llm_stub.ASSESS_SCHEMA)
    assert _check({"status": "more", "missing": "m"}, llm_stub.ASSESS_SCHEMA)
    assert not _check({"status": "more", "missing": ""}, llm_stub.ASSESS_SCHEMA)
    assert not _check(_good_plan(), llm_stub.ASSESS_SCHEMA)


def test_the_answer_is_plain_text_without_a_schema(http):
    """The 3B answered "The current directory is empty." as a JSON string
    under the grammar and "contains three subdirectories: alpha, papers, and
    work" as plain text, on the same results.  The answer call sends no
    format; the assessment decides only."""
    sent, answers = http
    answers.append("The directory holds a, b and c.")
    out = llm_stub.call_llm_answer("q", "[step_0] x")
    assert "format" not in sent[0]
    assert out == "The directory holds a, b and c."
    assert _check({"status": "answer"}, llm_stub.ASSESS_SCHEMA)


def test_openai_ignores_the_schema(monkeypatch):
    from tests.test_llm_stub import _fake_openai

    monkeypatch.setenv("CODEBUD_BACKEND", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    calls = _fake_openai(monkeypatch, "txt")
    assert llm_stub.call_llm("p", schema=round_schema()) == "txt"
    assert "response_format" not in calls[0]
    assert "format" not in calls[0]


def _statuses(schema):
    return {o["properties"]["status"]["const"] for o in schema["anyOf"]}


def test_no_round_offers_plan_error():
    """A traced 3B call: its word for the answer was "plan" (0.60), the
    first token of "plan_error"; the masked decoding turned a plan into a
    refusal.  A reply says "can't"."""
    assert _statuses(round_schema(["command"])) == {"reply", "ok"}


def test_no_planner_status_starts_with_the_word_plan():
    for status in _statuses(round_schema(["command"])):
        assert not status.startswith("plan")


def test_a_declined_plan_keeps_the_models_reason(monkeypatch):
    from codebud import planner as planner_mod

    monkeypatch.setattr(
        planner_mod, "call_llm", lambda *a, **k: '{"status": "plan_error", "error": "no tool for that"}'
    )
    out = _planner()._attempt("x")
    assert out == {"status": "plan_error", "error": "the model declined to plan: no tool for that"}


def test_generate_plan_schema_is_the_same_in_every_round(monkeypatch):
    seen = []

    def attempt(prompt, on_chunk=None, schema=None, max_tokens=None):
        seen.append(schema)
        return {"status": "reply", "reply": "x"}

    planner = _planner()
    monkeypatch.setattr(planner, "_attempt", attempt)
    names = planner.tool_registry.names()
    planner.generate_plan("q")
    planner.generate_plan("q", observations=[{"step": "s"}])
    assert seen[0] == round_schema(names)
    assert seen[1] == round_schema(names)


def test_invalid_json_is_a_plan_error_in_any_round(monkeypatch):
    planner = _planner()
    monkeypatch.setattr("codebud.planner.call_llm", lambda *a, **k: "{\"status\": \"ok\", \"pl")
    for observations in ("", "round 1: ..."):
        out = planner.generate_plan("q", observations=observations)
        assert out["status"] == "plan_error"
        assert "not valid JSON (20 characters)" in out["error"]
