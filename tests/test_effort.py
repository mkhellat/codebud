"""
tests/test_effort.py

Effort levels (codebud/effort.py): resource budgets for a turn -- rounds,
the share of the context window step output may take, a review pass.
Covered: the budget of each level; where the level comes from (default,
config.toml, CODEBUD_EFFORT, --effort) and what an invalid value does; the
output share as a fraction of num_ctx, capped for a small window. The
review pass itself is in tests/test_agent_loop.py, /effort and sessions in
tests/test_cli.py.
"""

import logging
import os
import sys
from unittest.mock import patch

import pytest

from codebud import effort, paths, settings
from codebud.loop import LoopBudget


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("CODEBUD_EFFORT", "x")
    monkeypatch.delenv("CODEBUD_EFFORT")
    monkeypatch.delenv("CODEBUD_NUM_CTX", raising=False)
    monkeypatch.setattr(settings, "_applied", {})
    monkeypatch.setattr(settings, "_warned", set())
    return monkeypatch


def test_the_levels_and_their_budgets():
    assert effort.LEVELS == ("low", "medium", "high")
    low, medium, high = (effort.budget(n) for n in effort.LEVELS)
    assert (low.rounds, medium.rounds, high.rounds) == (3, 5, 8)
    assert (low.review, medium.review, high.review) == (False, True, True)
    assert low.output_share < medium.output_share < high.output_share
    assert low == LoopBudget()  # low is today's default


def test_output_shares_are_fractions_of_the_window(env):
    env.setenv("CODEBUD_NUM_CTX", "8192")
    at_8k = [effort.budget(n).output_chars() for n in effort.LEVELS]
    env.setenv("CODEBUD_NUM_CTX", "16384")
    at_16k = [effort.budget(n).output_chars() for n in effort.LEVELS]
    assert at_8k == sorted(at_8k) and len(set(at_8k)) == 3
    assert at_16k == [pytest.approx(2 * c, abs=1) for c in at_8k]


def test_a_small_window_caps_the_share(env):
    env.setenv("CODEBUD_NUM_CTX", "4096")
    high = effort.budget("high")
    assert high.output_chars() < int(4096 * high.output_share * 3)
    env.setenv("CODEBUD_NUM_CTX", "2048")
    assert effort.budget("high").output_chars() == 0


def test_the_default_level_is_low(env):
    assert effort.level() == "low"
    assert effort.budget().rounds == 3
    assert settings.resolve()["CODEBUD_EFFORT"] == ("low", "default")


def test_environment_sets_the_level(env):
    env.setenv("CODEBUD_EFFORT", "HIGH")
    assert effort.level() == "high"
    assert effort.budget() is effort.BUDGETS["high"]


def test_config_file_sets_the_level_and_the_environment_wins(env, tmp_path):
    env.chdir(tmp_path)
    path = paths.config_dir() / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('effort = "medium"\n')
    settings.apply()
    assert effort.level() == "medium"
    assert settings.resolve()["CODEBUD_EFFORT"] == ("medium", "user config")
    env.setenv("CODEBUD_EFFORT", "high")
    assert effort.level() == "high"


def test_a_project_file_may_set_the_level(env, tmp_path):
    env.chdir(tmp_path)
    (tmp_path / ".codebud").mkdir()
    (tmp_path / ".codebud" / "config.toml").write_text('effort = "high"\n')
    settings.apply()
    assert effort.level() == "high"


def test_an_invalid_level_warns_once_and_means_low(env, caplog):
    env.setenv("CODEBUD_EFFORT", "extreme")
    with caplog.at_level(logging.WARNING):
        assert effort.level() == "low"
        assert effort.level() == "low"
    warnings = [r for r in caplog.records if "CODEBUD_EFFORT" in r.getMessage()]
    assert len(warnings) == 1 and "extreme" in warnings[0].getMessage()


def test_the_flag_beats_the_environment_and_the_file(env, tmp_path):
    from codebud.cli import main as run_agent

    env.chdir(tmp_path)
    env.setenv("CODEBUD_EFFORT", "low")
    seen = []
    env.setattr("codebud.cli.main.cmd_run", lambda args: seen.append(effort.level()))
    with patch.object(sys, "argv", ["codebud", "run", "hi", "--effort", "high"]):
        run_agent.main()
    assert seen == ["high"] and os.environ["CODEBUD_EFFORT"] == "high"


@pytest.mark.parametrize("sub", ["run hi", "plan hi", "chat"])
def test_effort_is_accepted_by_run_plan_and_chat(sub):
    from codebud.cli.parser import build_parser

    args = build_parser().parse_args([*sub.split(), "--effort", "medium"])
    assert args.effort == "medium"
    assert build_parser().parse_args(sub.split()).effort is None
    with pytest.raises(SystemExit):
        build_parser().parse_args([*sub.split(), "--effort", "extreme"])
