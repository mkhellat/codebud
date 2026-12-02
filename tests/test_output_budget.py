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
    llm_stub.call_llm_assess("q", "obs", final=False)
    llm_stub.call_llm_assess("q", "obs", final=True)
    llm_stub.call_llm_review("q", "obs", "draft")
    llm_stub.summarize_conversation([{"role": "user", "content": "x"}])
    budgets = [p["options"]["num_predict"] for p in sent]
    assert budgets == [
        llm_stub.PLAN_MAX_TOKENS,
        llm_stub.PLAN_MAX_TOKENS,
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
