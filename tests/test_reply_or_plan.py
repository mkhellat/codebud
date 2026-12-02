"""
tests/test_reply_or_plan.py

The planner may answer directly ("reply") when a request needs no step.
A plan is not second-guessed (an echo step is a step), and a refused one
is reported once, with its plan: the turn loop shows the refusal to the
model in the next round (tests/test_agent_loop.py).
"""

import json
import sys
from unittest.mock import patch

import pytest

from codebud import planner as planner_mod
from codebud.planner import LLMPlanner
from codebud.safety import SafetyEngine
from codebud.tools.tool_registry import ToolRegistry


def _cmd(cmd, n=0):
    return {"id": f"step_{n}", "description": "d", "tool": "command", "args": {"cmd": cmd}}


def _plan(*cmds):
    return {"status": "ok", "plan": [_cmd(c, i) for i, c in enumerate(cmds)]}


def _reply(text):
    return {"status": "reply", "reply": text}


@pytest.fixture
def planner():
    safety = SafetyEngine.__new__(SafetyEngine)
    safety.mode = "ask"
    safety.harmless_commands = ["ls", "echo", "grep", "wc"]
    safety.powerful_commands = []
    safety.trusted_sequences = []
    safety.refused = {}
    return LLMPlanner(ToolRegistry(sandbox=None), safety)


@pytest.fixture
def answers(monkeypatch):
    """Queue model answers (dicts, dumped as JSON); record the prompts."""
    state = {"queue": [], "prompts": []}

    def fake_call(prompt, on_chunk=None, schema=None, max_tokens=None):
        state["prompts"].append(prompt)
        return json.dumps(state["queue"].pop(0))

    monkeypatch.setattr(planner_mod, "call_llm", fake_call)
    return state


# -- replies ------------------------------------------------------------------


def test_reply_is_returned_as_reply(planner, answers):
    answers["queue"] = [_reply("  Run du -sh DIR.  ")]
    assert planner.generate_plan("how big is a dir?") == {
        "status": "reply",
        "reply": "Run du -sh DIR.",
    }
    assert len(answers["prompts"]) == 1


@pytest.mark.parametrize("bad", ["", "   ", None, 5])
def test_empty_or_invalid_reply_takes_the_json_retry_path(planner, answers, bad):
    answers["queue"] = [{"status": "reply", "reply": bad}, _reply("hello")]
    assert planner.generate_plan("hi") == {"status": "reply", "reply": "hello"}
    assert len(answers["prompts"]) == 2
    assert '"status":"reply"' in answers["prompts"][1]  # the retry prompt knows the form


def test_empty_reply_twice_is_a_plan_error(planner, answers):
    answers["queue"] = [_reply(""), _reply("")]
    assert planner.generate_plan("hi")["status"] == "plan_error"


# -- plans are not second-guessed ---------------------------------------------


def test_an_echo_only_plan_is_a_plan(planner, answers):
    """No rule about what the model may plan: an echo step is a step."""
    answers["queue"] = [_plan("echo 'it is 4'")]
    assert planner.generate_plan("what is 2+2?")["status"] == "ok"
    assert len(answers["prompts"]) == 1


def test_a_pipe_plan_is_refused_once_with_its_plan(planner, answers):
    """The refusal (whatever its reason) goes to the turn loop, which shows
    it to the model in the next round; the planner does not retry it."""
    answers["queue"] = [_plan("ls | wc -l"), _plan("ls")]
    result = planner.generate_plan("count")
    assert result["status"] == "plan_refused"
    assert "`|`" in result["error"]
    assert result["plan"] == _plan("ls | wc -l")["plan"]
    assert len(answers["prompts"]) == 1


def test_allow_list_refusal_is_not_retried(planner, answers):
    answers["queue"] = [_plan("curl example.org")]
    result = planner.generate_plan("fetch")
    assert result["status"] == "plan_refused"
    assert "allow-list" in result["error"]
    assert len(answers["prompts"]) == 1


def test_json_retry_then_pipe_is_refused_without_a_third_call(planner, monkeypatch):
    calls = []
    outputs = ["not json", json.dumps(_plan("ls | wc")), json.dumps(_plan("ls"))]

    def fake_call(prompt, on_chunk=None, schema=None, max_tokens=None):
        calls.append(prompt)
        return outputs.pop(0)

    monkeypatch.setattr(planner_mod, "call_llm", fake_call)
    assert planner.generate_plan("x")["status"] == "plan_refused"
    assert len(calls) == 2


def test_no_json_retry_once_there_are_observations(planner, monkeypatch):
    """The minimal retry prompt has no room for observations: a later
    round's unusable output is reported, and the loop shows it to the
    model."""
    calls = []

    def fake_call(prompt, on_chunk=None, schema=None, max_tokens=None):
        calls.append(prompt)
        return "prose, not JSON"

    monkeypatch.setattr(planner_mod, "call_llm", fake_call)
    result = planner.generate_plan("x", observations="round 1, step 1: command(ls) -> exit 0")
    assert result == {"status": "plan_error", "error": "LLM returned invalid JSON"}
    assert len(calls) == 1


# -- the prompt ---------------------------------------------------------------


def test_prompt_has_identity_reply_form_and_no_answer_rules(planner, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5-coder:3b")
    prompt = planner._build_prompt("hi")
    first = prompt.splitlines()[0]
    assert first.startswith("You are Codebud, a local coding agent")
    assert "running qwen2.5-coder:3b via Ollama" in first
    assert '{"status": "reply", "reply": "<the answer>"}' in prompt
    rules = prompt.split("AVAILABLE TOOLS")[0]
    assert "echo" not in rules and "10." not in rules  # no rule against echo steps
    assert '{"status": "reply", "reply": "' in prompt  # the few-shot reply


def test_prompt_names_the_openai_model_and_omits_an_unknown_one(planner, monkeypatch):
    monkeypatch.setenv("CODEBUD_BACKEND", "openai")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    assert "running gpt-4o-mini via OpenAI." in planner._build_prompt("hi").splitlines()[0]
    monkeypatch.delenv("CODEBUD_BACKEND")
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    first = planner._build_prompt("hi").splitlines()[0]
    assert "running" not in first and "via" not in first


def test_prompt_has_no_codebud_source_paths(planner):
    assert "src/codebud" not in planner._build_prompt("hi")
    assert "src/codebud" not in planner._build_retry_prompt("hi")


# -- through AgentCore and the CLI --------------------------------------------


@pytest.fixture
def agent(tmp_path, monkeypatch, answers):
    from codebud import memory as memory_mod
    from codebud.core import AgentCore

    monkeypatch.setattr(memory_mod, "MEMORY_PATH", str(tmp_path / "entries.jsonl"))
    monkeypatch.setattr("codebud.core.prewarm_model", lambda: None)
    monkeypatch.setattr("codebud.core.ModelHeartbeat.start", lambda self: None)
    monkeypatch.setattr("codebud.core.ModelHeartbeat.stop", lambda self: None)
    core = AgentCore()
    yield core
    core.close()


def test_core_turns_a_reply_into_chat_reply_and_records_it(agent, answers):
    answers["queue"] = [_reply("Hello, I am Codebud.")]
    out = agent.handle_user_message("hi")
    assert out == {"status": "chat_reply", "reply": "Hello, I am Codebud."}
    assert agent.get_history() == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello, I am Codebud."},
    ]


def test_run_prints_a_direct_reply(agent, answers, monkeypatch, capsys):
    from codebud.cli import main as run_agent

    answers["queue"] = [_reply("2+2 is 4.")]
    monkeypatch.setattr("codebud.cli.common.no_progress", lambda _: True)
    monkeypatch.setattr("codebud.cli.common.make_agent", lambda: agent)
    with patch.object(sys, "argv", ["codebud", "run", "what is 2+2?"]):
        try:
            run_agent.main()
        except SystemExit as exc:
            assert not exc.code
    assert "2+2 is 4." in capsys.readouterr().out
