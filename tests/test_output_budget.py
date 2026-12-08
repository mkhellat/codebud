"""
tests/test_output_budget.py

Every Ollama generation carries an output budget (num_predict), so a model
that degenerates is cut off instead of running until the total timeout.
"""

import json
import logging

import pytest

from codebud import llm_stub


class _FakeResponse:
    def raise_for_status(self):
        pass

    def iter_lines(self):
        yield json.dumps({"response": "{}", "done": True}).encode()


@pytest.fixture
def sent(monkeypatch):
    payloads = []

    def fake_post(url, json=None, **kwargs):
        payloads.append(json)
        return _FakeResponse()

    monkeypatch.setenv("OLLAMA_MODEL", "m")
    monkeypatch.delenv("CODEBUD_NUM_CTX", raising=False)
    monkeypatch.setattr(llm_stub, "_ollama_available", lambda: True)
    monkeypatch.setattr(llm_stub.requests, "post", fake_post)
    return payloads


def test_each_call_kind_sends_its_budget(sent):
    llm_stub.call_llm("plan this")
    llm_stub.call_llm_plain("hello")
    llm_stub.call_llm_assess("q", "obs")
    llm_stub.call_llm_answer("q", "obs")
    llm_stub.call_llm_review("q", "obs", "draft")
    llm_stub.call_llm_revision("q", "obs", "draft")
    llm_stub.summarize_conversation([{"role": "user", "content": "x"}])
    budgets = [p["options"]["num_predict"] for p in sent]
    assert budgets == [
        llm_stub.PLAN_MAX_TOKENS,
        llm_stub.PLAN_MAX_TOKENS,
        llm_stub.ANSWER_MAX_TOKENS,
        llm_stub.ANSWER_MAX_TOKENS,
        llm_stub.ANSWER_MAX_TOKENS,
        llm_stub.ANSWER_MAX_TOKENS,
        llm_stub.ANSWER_MAX_TOKENS,
    ]
    assert (llm_stub.PLAN_MAX_TOKENS, llm_stub.ANSWER_MAX_TOKENS) == (2048, 1024)


def test_warmup_keeps_its_tiny_budget(sent):
    llm_stub.warm_model_sync("m")
    assert sent[0]["options"]["num_predict"] == 2


def test_budget_never_exceeds_half_the_context(monkeypatch):
    monkeypatch.setenv("CODEBUD_NUM_CTX", "2048")
    assert llm_stub.output_budget(2048) == 1024
    monkeypatch.delenv("CODEBUD_NUM_CTX")
    assert llm_stub.output_budget(2048) == 2048


def test_timeout_log_says_how_many_characters_arrived(monkeypatch, caplog):
    class _Slow:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            yield json.dumps({"response": "abc", "done": False}).encode()
            yield json.dumps({"response": "de", "done": False}).encode()

    ticks = iter([0.0, 0.0, 100.0])
    monkeypatch.setattr(llm_stub.requests, "post", lambda *a, **k: _Slow())
    monkeypatch.setattr("time.monotonic", lambda: next(ticks, 100.0))
    with caplog.at_level(logging.WARNING):
        out = llm_stub._call_ollama("m", "p", 5)
    assert out == "abc"
    assert "(3 characters received)" in caplog.text


def test_openai_gets_max_tokens(monkeypatch):
    seen = {}

    class _Completions:
        def create(self, **kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop")

    class _Client:
        chat = type("C", (), {"completions": _Completions()})()

    monkeypatch.setenv("OPENAI_API_KEY", "k")
    import sys
    import types

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=lambda: _Client()))
    with pytest.raises(llm_stub.LLMUnavailable):
        llm_stub._call_openai("p", 1024)
    assert seen["max_tokens"] == 1024


def _stream(*chunks):
    class _R:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            for c in chunks:
                yield json.dumps(c).encode()

    return lambda *a, **k: _R()


def test_ollama_error_in_the_stream_is_kept(monkeypatch):
    """Ollama ends a generation with {"error": ...} (seen: "prediction
    aborted, token repeat limit reached" after the model closed the JSON
    inside an unclosed string).  The output so far is returned, and
    last_end() says what stopped it."""
    monkeypatch.setenv("OLLAMA_MODEL", "m")
    monkeypatch.setattr(llm_stub, "_ollama_available", lambda: True)
    monkeypatch.setattr(
        llm_stub.requests,
        "post",
        _stream(
            {"response": '{"status": "ok", "plan": [{"cmd": "ls', "done": False},
            {"error": "prediction aborted, token repeat limit reached"},
        ),
    )
    out = llm_stub.call_llm("p")
    assert out == '{"status": "ok", "plan": [{"cmd": "ls'
    assert llm_stub.last_end() == (
        "Ollama stopped it: prediction aborted, token repeat limit reached"
    )


def test_output_limit_is_kept_and_a_new_call_clears_it(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "m")
    monkeypatch.delenv("CODEBUD_NUM_CTX", raising=False)
    monkeypatch.setattr(llm_stub, "_ollama_available", lambda: True)
    monkeypatch.setattr(
        llm_stub.requests, "post", _stream({"response": "{", "done": True, "done_reason": "length"})
    )
    llm_stub.call_llm("p", max_tokens=100)
    assert llm_stub.last_end() == "it reached the output limit of 100 tokens"
    monkeypatch.setattr(llm_stub.requests, "post", _stream({"response": "{}", "done": True}))
    llm_stub.call_llm("p")
    assert llm_stub.last_end() == ""


def test_planner_says_why_the_plan_stopped(monkeypatch):
    from codebud import planner

    monkeypatch.setattr(planner, "call_llm", lambda *a, **k: '{"status": "ok", "plan": [')
    monkeypatch.setattr(planner, "last_end", lambda: "Ollama stopped it: token repeat limit reached")
    out = planner.LLMPlanner.__new__(planner.LLMPlanner)._attempt("x")
    assert out == {
        "status": "plan_error",
        "error": "the model's output stopped after 26 characters, not a complete plan: "
        "Ollama stopped it: token repeat limit reached",
    }
