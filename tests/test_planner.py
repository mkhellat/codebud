"""
tests/test_planner.py

Tests for LLMPlanner: prompt content, retry logic, and JSON parsing.
"""

import json
from unittest.mock import MagicMock, patch

from codebud.planner import LLMPlanner

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_registry(tool_names=None):
    """Minimal ToolRegistry substitute."""
    if tool_names is None:
        tool_names = ["file_write", "file_read", "command", "patch"]

    class FakeTool:
        description = "a tool"
        usage_hint = "use me"

    reg = MagicMock()
    reg.tools = {n: FakeTool() for n in tool_names}
    reg.describe_tools.return_value = "\n".join(
        f"- {n}: a tool\n  When to use: use me" for n in tool_names
    )
    reg.has.side_effect = lambda n: n in tool_names
    reg.names.return_value = list(tool_names)
    return reg


def _make_safety():
    safety = MagicMock()
    safety.describe_rules.return_value = "No dangerous commands."
    safety.validate_step.return_value = True
    return safety


def _good_plan(tool="command"):
    return {
        "status": "ok",
        "plan": [
            {
                "id": "step_0",
                "description": "do something",
                "tool": tool,
                "args": {"cmd": "ls"},
            }
        ],
    }


# ---------------------------------------------------------------------------
# Prompt content tests
# ---------------------------------------------------------------------------


class TestPromptContent:
    def test_prompt_asks_for_careful_but_effective_work(self):
        """User principle 2026-10-28: act safely -- competent, not timid."""
        prompt = LLMPlanner(_make_registry(), _make_safety())._build_prompt("x")
        assert "Work carefully but get the job done" in prompt
        assert "read a file before changing it" in prompt
        assert "never delete or overwrite anything the request did not ask for" in prompt

    def test_few_shot_examples_in_prompt(self):
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("list files")
        assert "Example 1" in prompt
        assert "Example 2" in prompt
        assert "file_read" in prompt
        assert "command" in prompt

    def test_tool_descriptions_in_prompt(self):
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("do something")
        assert "file_write" in prompt
        assert "file_read" in prompt
        assert "command" in prompt

    def test_safety_rules_in_prompt(self):
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("do something")
        assert "No dangerous commands" in prompt

    def test_ask_mode_safety_block_is_unchanged(self):
        """The lists are enforced outside full-auto: the old wording stays."""
        for mode in ("ask", "auto", "plan", "edit"):
            safety = _make_safety()
            safety.mode = mode
            prompt = LLMPlanner(_make_registry(), safety)._build_prompt("x")
            assert (
                "AVAILABLE TOOLS:\n- file_write: a tool\n  When to use: use me\n"
                "- file_read: a tool\n  When to use: use me\n"
                "- command: a tool\n  When to use: use me\n"
                "- patch: a tool\n  When to use: use me\n\n"
                "SAFETY RULES (commands violating these will be rejected):\n"
                "No dangerous commands.\n\nRESPONSE FORMAT:\n"
            ) in prompt

    def test_full_auto_says_what_is_stopped_not_an_allow_list(self):
        safety = _make_safety()
        safety.mode = "full-auto"
        prompt = LLMPlanner(_make_registry(), safety)._build_prompt("x")
        assert "will be rejected" not in prompt
        assert "No dangerous commands." not in prompt  # the allow-list text
        assert "SAFETY RULES (full-auto):" in prompt
        for stopped in ("force pushes", "sudo", "undeclared package installs"):
            assert stopped in prompt
        assert prompt.count("force pushes") == 1  # said once, not in MODE too

    def test_user_message_in_prompt(self):
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("my unique request xyz")
        assert "my unique request xyz" in prompt

    def test_critical_rule_file_read_vs_command(self):
        """The prompt must warn that file_read is not for listing directories."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("any request")
        assert "file_read" in prompt
        assert "command" in prompt
        # The key disambiguation hint must be present
        assert "list directory" in prompt or "directory contents" in prompt

    def test_critical_rule_pytest(self):
        """The prompt must show pytest as the way to run tests."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("any request")
        assert "pytest" in prompt

    def test_critical_rule_no_shell_vars_in_file_write(self):
        """The prompt must forbid shell variable substitution in file_write content."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("any request")
        assert "file_write" in prompt
        assert "shell" in prompt or "command substitution" in prompt or "variables" in prompt

    def test_patch_example_in_prompt(self):
        """A patch-based example must appear in the few-shot section."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("any request")
        assert '"tool": "patch"' in prompt or "'tool': 'patch'" in prompt

    def test_usage_hints_in_tool_descriptions(self):
        """describe_tools() must include usage_hint lines."""
        registry = _make_registry()
        result = registry.describe_tools()
        assert "When to use" in result


# ---------------------------------------------------------------------------
# Retry logic tests
# ---------------------------------------------------------------------------


class TestRetryLogic:
    def test_valid_json_first_attempt_no_retry(self):
        """If first call returns valid JSON, the second call is never made."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        call_count = [0]
        good = json.dumps(_good_plan())

        def fake_llm(prompt, timeout=600.0, on_chunk=None, schema=None, max_tokens=None):
            call_count[0] += 1
            return good

        with patch("codebud.planner.call_llm", fake_llm):
            result = planner.generate_plan("do something")

        assert result["status"] == "ok"
        assert call_count[0] == 1

    def test_prose_is_a_plan_error_with_no_second_call(self):
        """Output that is not JSON is reported as a plan_error that says how
        much arrived; there is no retry with a context-free prompt."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompts = []

        def fake_llm(prompt, timeout=600.0, on_chunk=None, schema=None, max_tokens=None):
            prompts.append(prompt)
            return "Sure! Here is my plan for you..."

        with patch("codebud.planner.call_llm", fake_llm):
            result = planner.generate_plan("do something")

        assert result["status"] == "plan_error"
        assert "not valid JSON (32 characters)" in result["error"]
        assert len(prompts) == 1

    def test_empty_output_returns_plan_error_immediately(self):
        """Empty string output returns plan_error without a retry."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        call_count = [0]

        def fake_llm(prompt, timeout=600.0, on_chunk=None, schema=None, max_tokens=None):
            call_count[0] += 1
            return ""

        with patch("codebud.planner.call_llm", fake_llm):
            result = planner.generate_plan("do something")

        assert result["status"] == "plan_error"
        assert "empty output" in result["error"]
        assert call_count[0] == 1

    def test_code_fence_stripped_before_parse(self):
        """JSON wrapped in ```json...``` should be parsed successfully."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        fenced = "```json\n" + json.dumps(_good_plan()) + "\n```"

        with patch("codebud.planner.call_llm", return_value=fenced):
            result = planner.generate_plan("do something")

        assert result["status"] == "ok"

    def test_on_chunk_forwarded_to_llm(self):
        """on_chunk callback must be forwarded to call_llm."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        received = {}

        def fake_llm(prompt, timeout=600.0, on_chunk=None, schema=None, max_tokens=None):
            received["on_chunk"] = on_chunk
            return json.dumps(_good_plan())

        sentinel = lambda t: None  # noqa: E731
        with patch("codebud.planner.call_llm", fake_llm):
            planner.generate_plan("do something", on_chunk=sentinel)

        assert received["on_chunk"] is sentinel


# ---------------------------------------------------------------------------
# Validation edge cases
# ---------------------------------------------------------------------------


class TestValidation:
    def test_unknown_tool_returns_plan_error(self):
        """A plan that names a non-existent tool must fail validation."""
        registry = _make_registry(["command"])
        planner = LLMPlanner(registry, _make_safety())
        bad_plan = {
            "status": "ok",
            "plan": [{"id": "step_0", "description": "x", "tool": "nonexistent", "args": {}}],
        }
        with patch("codebud.planner.call_llm", return_value=json.dumps(bad_plan)):
            result = planner.generate_plan("do something")
        assert result["status"] == "plan_error"

    def test_missing_required_field_returns_plan_error(self):
        """A step without 'args' must fail validation."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        bad_plan = {
            "status": "ok",
            "plan": [{"id": "step_0", "description": "x", "tool": "command"}],
        }
        with patch("codebud.planner.call_llm", return_value=json.dumps(bad_plan)):
            result = planner.generate_plan("do something")
        assert result["status"] == "plan_error"


# ---------------------------------------------------------------------------
# Conversation history tests
# ---------------------------------------------------------------------------


class TestConversationHistory:
    def test_no_history_prompt_unchanged(self):
        """Without history, the prompt must not contain the history block."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("do something", history=None)
        assert "CONVERSATION HISTORY" not in prompt

    def test_empty_history_prompt_unchanged(self):
        """An empty history list must behave identically to None."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("do something", history=[])
        assert "CONVERSATION HISTORY" not in prompt

    def test_history_block_appears_in_prompt(self):
        """A non-empty history must inject a CONVERSATION HISTORY block."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        history = [
            {"role": "user", "content": "list files"},
            {"role": "assistant", "content": "planned: command(list files)"},
        ]
        prompt = planner._build_prompt("now read README.md", history=history)
        assert "CONVERSATION HISTORY" in prompt
        assert "list files" in prompt
        assert "planned: command(list files)" in prompt

    def test_history_appears_before_user_request(self):
        """The history block must come before the current USER REQUEST line."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        history = [{"role": "user", "content": "earlier turn"}]
        prompt = planner._build_prompt("current request", history=history)
        history_pos = prompt.index("CONVERSATION HISTORY")
        request_pos = prompt.index("USER REQUEST")
        assert history_pos < request_pos

    def test_history_window_capped_at_six(self):
        """Only the last _HISTORY_WINDOW turns are included, not all of them."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        history = [{"role": "user", "content": f"turn {i}"} for i in range(20)]
        prompt = planner._build_prompt("latest request", history=history)
        # The last 6 turns (14..19) must be present, with 12..19 shown
        assert "turn 19" in prompt
        assert "turn 14" in prompt
        assert "turn 12" in prompt
        # Earlier turns must be excluded
        assert "turn 11" not in prompt
        assert "turn 0" not in prompt

    def test_history_start_stable_between_block_boundaries(self):
        """The window start moves only in whole blocks, never one turn at a time."""
        starts = [LLMPlanner._history_start(n) for n in range(0, 61, 2)]
        moves = [b - a for a, b in zip(starts, starts[1:]) if b != a]
        assert moves and all(m == LLMPlanner._HISTORY_BLOCK for m in moves)
        assert all(s % LLMPlanner._HISTORY_BLOCK == 0 for s in starts)
        # Most turns do not move it at all.
        assert len(moves) < len(starts) // 2

    def test_history_window_keeps_last_six(self):
        """At least the last _HISTORY_WINDOW messages are always shown."""
        n = LLMPlanner._HISTORY_WINDOW
        for length in range(1, 80):
            start = LLMPlanner._history_start(length)
            assert length - start >= min(n, length)
            assert length - start < n + LLMPlanner._HISTORY_BLOCK

    def test_history_block_is_prefix_of_next_turn(self):
        """Between drops, turn k's history block is a prefix of turn k+1's."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        hist = [{"role": "user", "content": f"m{i}"} for i in range(40)]
        prefixes = 0
        for length in range(2, 38, 2):
            a = planner._format_history(planner._history_window(hist[:length]))
            b = planner._format_history(planner._history_window(hist[: length + 2]))
            if LLMPlanner._history_start(length) == LLMPlanner._history_start(length + 2):
                # drop the closing blank line, then b must continue a
                assert b.startswith(a.rstrip("\n"))
                prefixes += 1
            else:
                assert not b.startswith(a.rstrip("\n"))
        assert prefixes > 10

    def test_history_overflow_trimming_still_drops_oldest(self):
        """A prompt over the context budget still sheds the oldest history."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        history = [{"role": "user", "content": f"turn {i} " + "x" * 400} for i in range(12)]
        with patch("codebud.planner.num_ctx", return_value=2500):
            prompt = planner._build_prompt("req", history=history)
        assert "turn 11 " in prompt
        assert "turn 6 " not in prompt and "turn 9 " not in prompt

    def test_history_forwarded_through_generate_plan(self):
        """history passed to generate_plan must reach _build_prompt."""
        planner = LLMPlanner(_make_registry(), _make_safety())
        captured = {}

        def fake_llm(prompt, timeout=600.0, on_chunk=None, schema=None, max_tokens=None):
            captured["prompt"] = prompt
            return json.dumps(_good_plan())

        history = [{"role": "user", "content": "prior turn content xyz"}]
        with patch("codebud.planner.call_llm", fake_llm):
            planner.generate_plan("new request", history=history)

        assert "prior turn content xyz" in captured["prompt"]


# ---------------------------------------------------------------------------
# Context budget tests
# ---------------------------------------------------------------------------


def _long_history(n=6, size=400):
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn-{i:02d} " + "x" * size}
        for i in range(n)
    ]


class TestContextBudget:
    def test_oldest_history_dropped_to_fit_context(self, monkeypatch):
        """With a small context, the oldest turns go first; the newest stays."""
        from codebud import planner as planner_mod

        monkeypatch.setenv("CODEBUD_NUM_CTX", "2300")
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("latest request", history=_long_history())

        budget = 2300 - planner_mod._OUTPUT_RESERVE_TOKENS
        assert planner_mod.estimate_tokens(prompt) <= budget
        assert "turn-05" in prompt
        assert "turn-00" not in prompt

    def test_instructions_and_request_always_kept(self, monkeypatch):
        monkeypatch.setenv("CODEBUD_NUM_CTX", "2300")
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("latest request", history=_long_history())
        assert prompt.startswith("You are Codebud, a local coding agent")
        assert "CRITICAL RULES" in prompt
        assert "USER REQUEST: latest request" in prompt

    def test_history_kept_when_it_fits(self, monkeypatch):
        monkeypatch.delenv("CODEBUD_NUM_CTX", raising=False)
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("latest request", history=_long_history())
        assert all(f"turn-{i:02d}" in prompt for i in range(6))

    def test_oversized_request_warns(self, monkeypatch, caplog):
        monkeypatch.setenv("CODEBUD_NUM_CTX", "1700")
        caplog.set_level("WARNING")
        planner = LLMPlanner(_make_registry(), _make_safety())
        prompt = planner._build_prompt("y" * 20000, history=_long_history())
        assert "CONVERSATION HISTORY" not in prompt
        assert "CODEBUD_NUM_CTX" in caplog.text


def test_one_repeated_argument_becomes_one_step_per_value(monkeypatch):
    """Traced 3B plan: one file_read step with "path" three times.  json
    kept the last value; refused, the model wrote it again until its
    rounds ran out.  It asks to read three files: it becomes three steps."""
    from codebud import planner as planner_mod
    from tests.test_structured_output import _planner

    out = (
        '{"status": "ok", "plan": [{"id": "step_0", "description": "read project files", '
        '"tool": "file_read", "args": {"path": "alpha/notes.txt", "path": "papers/syllabus.md", '
        '"path": "work/todo.txt"}}, {"id": "step_1", "description": "list", "tool": "command", '
        '"args": {"cmd": "ls"}}]}'
    )
    monkeypatch.setattr(planner_mod, "call_llm", lambda *a, **k: out)
    result = _planner()._attempt("x")
    assert result["status"] == "ok"
    assert [(s["id"], s["tool"], s["args"]) for s in result["plan"]] == [
        ("step_0", "file_read", {"path": "alpha/notes.txt"}),
        ("step_1", "file_read", {"path": "papers/syllabus.md"}),
        ("step_2", "file_read", {"path": "work/todo.txt"}),
        ("step_3", "command", {"cmd": "ls"}),
    ]


def test_several_repeated_arguments_are_a_problem(monkeypatch):
    from codebud import planner as planner_mod
    from tests.test_structured_output import _planner

    out = (
        '{"status": "ok", "plan": [{"id": "step_0", "description": "w", "tool": "file_write", '
        '"args": {"path": "a", "content": "1", "path": "b", "content": "2"}}]}'
    )
    monkeypatch.setattr(planner_mod, "call_llm", lambda *a, **k: out)
    result = _planner()._attempt("x")
    assert result["status"] == "plan_invalid"
    assert 'gives "path" 2 times and "content" 2 times' in result["error"]


def test_distinct_keys_are_no_problem(monkeypatch):
    from codebud import planner as planner_mod

    obj = planner_mod.json.loads('{"a": 1, "b": 2}', object_pairs_hook=planner_mod._object)
    assert obj == {"a": 1, "b": 2} and obj.repeated == {}
