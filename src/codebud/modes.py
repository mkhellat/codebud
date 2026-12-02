"""
codebud/modes.py

Agent modes for chat (decision D1). A mode changes what the agent is
allowed to do, and is enforced by SafetyEngine and Executor rather than
only described to the model:

- ask  (default) review the plan, then approve each step
- auto           review the plan once; its steps then run without prompts,
                 except powerful commands, which still ask
- full-auto      no prompts; any program may run except what the
                 full-auto policy stops (codebud/autopolicy.py, modelled
                 on Claude Code's auto mode defaults): a soft deny runs
                 only if the request names its target or the user
                 approves it in chat, a hard deny never
- plan           plans are shown but never executed
- edit           only file tools (file_read, file_write, patch); no commands
"""

from typing import Any

MODES = ("ask", "auto", "full-auto", "plan", "edit")
DEFAULT_MODE = "ask"

# Tools permitted in edit mode.
EDIT_TOOLS = ("file_read", "file_write", "patch")


def step_allowed(mode: str, step: dict[str, Any]) -> bool:
    """Return whether ``step`` may be planned or run in ``mode``."""
    if mode == "edit":
        return step.get("tool") in EDIT_TOOLS
    return True


def prompt_note(mode: str) -> str:
    """Text added to the planner prompt for ``mode`` ('' if none).

    Only edit and full-auto add text, so the prompt (and Ollama's cached
    prefix) is unchanged in ask, auto and plan modes. Full-auto says that
    the command lists do not limit it.
    """
    if mode == "full-auto":
        return (
            "MODE: full-auto. Any program may run, not only the listed commands; "
            "still without a shell (pipes between programs work). Deleting or overwriting files "
            "that existed before this session, force pushes, sudo, undeclared package "
            "installs and similar risky steps are stopped unless the user's request names "
            "the target.\n\n"
        )
    if mode == "edit":
        return (
            f"MODE: edit. Only these tools may be used: {', '.join(EDIT_TOOLS)}. "
            'Shell commands ("command") will be rejected.\n\n'
        )
    return ""
