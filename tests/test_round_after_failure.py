"""A failed or refused step stops later steps that could change something;
steps that only read still run (cli/steps.py run_steps)."""

import pytest

from codebud.cli.steps import run_steps


def read(i, path):
    return {"id": i, "tool": "file_read", "args": {"path": path}}


def write(i, path):
    return {"id": i, "tool": "file_write", "args": {"path": path, "content": "x"}}


class _Executor:
    def __init__(self, agent):
        self.agent = agent

    def execute_plan(self, plan):
        step = plan["plan"][0]
        self.agent.ran.append(step["id"])
        kind = self.agent.script.get(step["id"], "ok")
        if kind == "refused":
            return {"status": "step_refused", "error": "not allowed"}
        if kind == "failed":
            return {
                "status": "step_failed",
                "result": {"stdout": "", "stderr": "no such file", "returncode": 1},
            }
        return {"status": "ok", "results": {step["id"]: {"stdout": "hi", "returncode": 0}}}


class _Agent:
    def __init__(self, script):
        self.script = script
        self.ran = []
        self.executor = _Executor(self)

    def is_harmless(self, step):
        return step["tool"] == "file_read"

    def is_powerful(self, step):
        return False

    def confirmation_reason(self, step):
        return None


def statuses(outcome):
    return [r["status"] for r in outcome.records]


def test_reads_run_after_a_failed_read():
    agent = _Agent({1: "failed"})
    steps = [read(1, "README.md"), read(2, "alpha"), read(3, "papers")]
    outcome = run_steps(agent, steps, "full-auto")
    assert agent.ran == [1, 2, 3]
    assert statuses(outcome) == ["failed", "ok", "ok"]
    assert outcome.failed and outcome.ran == 2


def test_a_write_after_a_failed_step_does_not_run():
    agent = _Agent({1: "failed"})
    outcome = run_steps(agent, [read(1, "a"), write(2, "b"), read(3, "c")], "full-auto")
    assert agent.ran == [1, 3]
    assert statuses(outcome) == ["failed", "not run", "ok"]
    assert outcome.failed


def test_a_read_after_a_refused_step_runs():
    agent = _Agent({1: "refused"})
    outcome = run_steps(agent, [write(1, "a"), read(2, "b"), write(3, "c")], "full-auto")
    assert agent.ran == [1, 2]
    assert statuses(outcome) == ["refused", "ok", "not run"]
    assert outcome.failed


def test_ask_mode_still_asks_for_the_reads_that_run(monkeypatch):
    prompts = []
    answers = iter(["y", "n", "n"])
    monkeypatch.setattr("builtins.input", lambda p="": prompts.append(p) or next(answers))
    agent = _Agent({1: "failed"})
    steps = [read(1, "a"), read(2, "b"), write(3, "c"), read(4, "d")]
    outcome = run_steps(agent, steps, "ask")
    assert agent.ran == [1]  # steps 2 and 4 declined
    assert statuses(outcome) == ["failed", "skipped", "not run", "skipped"]
    assert len(prompts) == 3  # the write after the failure is not even asked


def test_all_approved_still_covers_later_reads(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda p="": "a")
    agent = _Agent({1: "failed"})
    outcome = run_steps(agent, [read(1, "a"), read(2, "b"), read(3, "c")], "ask")
    assert agent.ran == [1, 2, 3]
    assert outcome.ran == 2


def test_a_step_not_run_records_why_and_the_observation_says_it():
    from codebud.loop import step_status

    agent = _Agent({1: "failed"})
    outcome = run_steps(agent, [read(1, "a"), write(2, "b")], "full-auto")
    assert outcome.records[1]["why"] == "step 1 failed"
    assert step_status(outcome.records[1]) == "not run (step 1 failed)"

    agent = _Agent({1: "refused"})
    outcome = run_steps(agent, [write(1, "a"), write(2, "b")], "full-auto")
    assert step_status(outcome.records[1]) == "not run (step 1 was refused)"


def test_other_not_run_statuses_are_unchanged():
    from codebud.loop import step_status

    assert step_status({"status": "not run"}) == "not run"
    assert step_status({"status": "skipped"}) == "not run (skipped by the user)"


@pytest.mark.parametrize("script", [{}, {2: "failed"}])
def test_nothing_changes_before_the_failure(script):
    agent = _Agent(script)
    run_steps(agent, [write(1, "a"), write(2, "b")], "full-auto")
    assert agent.ran == [1, 2]
