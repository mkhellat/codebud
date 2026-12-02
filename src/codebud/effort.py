"""
codebud/effort.py

Effort levels: how much work one turn of the loop (codebud/loop.py) may
spend. A level is a resource budget and nothing else: how many rounds the
model gets, what share of the context window step output may take, and
whether a review pass checks the answer. It never changes what the model
is told to do or how it is told -- no content rules.

The level is the setting ``effort`` (config.toml) / CODEBUD_EFFORT, or
--effort, or /effort in a chat; low, medium or high. An invalid value is
warned about once and means low.
"""

import os

from . import settings
from .loop import LoopBudget

LEVELS = ("low", "medium", "high")
DEFAULT = "low"

# Why these numbers (num_ctx 8192, the default; shares are of num_ctx so a
# bigger window scales them):
#
#   low     3 rounds, 30% of the window for step output, no review. The
#           default: it fits a 3B model with room for the static planner
#           prompt (~1,500 tokens), project context (25% at most), history
#           and 1,024 tokens for the answer.
#   medium  5 rounds, 40%, review. More steps and bigger outputs; the
#           review is one more model call that can catch a wrong draft.
#   high    8 rounds, 50%, review. The largest share that still leaves the
#           planner prompt room for its static part, the answer reserve
#           and some history and project context (the planner trims those
#           two first, never the observations; LoopBudget.output_chars also
#           caps the share when the window is small).
#
# Rounds count only the rounds whose steps ran. A round that ran nothing (a
# refused, invalid or unusable plan) spends LoopBudget.wasted instead, 3 at
# every level (its default): it is the model's slip, not a level's depth,
# and it only has to end the loop when the model keeps slipping.
BUDGETS = {
    "low": LoopBudget(rounds=3, output_share=0.30, review=False),
    "medium": LoopBudget(rounds=5, output_share=0.40, review=True),
    "high": LoopBudget(rounds=8, output_share=0.50, review=True),
}


def level() -> str:
    """The current effort level: CODEBUD_EFFORT (set by the environment,
    config.toml, --effort or /effort), else low."""
    raw = os.environ.get("CODEBUD_EFFORT", "").strip().lower()
    if not raw:
        return DEFAULT
    if raw in LEVELS:
        return raw
    settings._warn(
        "CODEBUD_EFFORT=%r is not one of %s; using %s",
        os.environ.get("CODEBUD_EFFORT"),
        ", ".join(LEVELS),
        DEFAULT,
    )
    return DEFAULT


def budget(name: str | None = None) -> LoopBudget:
    """The LoopBudget of effort level ``name`` (default: the current one)."""
    return BUDGETS[name if name in BUDGETS else level()]


def set_level(name: str, source: str) -> None:
    """Make ``name`` the current level (``source`` as `codebud config` shows it)."""
    settings.set_value("CODEBUD_EFFORT", name, source)
