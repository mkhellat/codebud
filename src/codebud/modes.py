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


# What the planner prompt says in full-auto instead of the allow-lists,
# which full-auto does not enforce (the one place the stops are listed).
FULL_AUTO_RULES = (
    "Any program may run; there is no list of allowed commands. Commands run without "
    "a shell (pipes between programs work). Deleting or overwriting files that existed "
    "before this session, force pushes, sudo, undeclared package installs and similar "
    "risky steps are stopped unless the user's request names the target."
)


def safety_block(mode: str, rules: str) -> str:
    """The planner prompt's safety section for ``mode``.

    ``rules`` is the safety engine's allow-list text. It is enforced in
    every mode but full-auto, whose section says what is stopped instead.
    The text for the other modes is unchanged.
    """
    if mode == "full-auto":
        return f"SAFETY RULES (full-auto):\n{FULL_AUTO_RULES}"
    return f"SAFETY RULES (commands violating these will be rejected):\n{rules}"


def prompt_note(mode: str) -> str:
    """Text added to the planner prompt for ``mode`` ('' if none).

    Only edit and full-auto add text, so the prompt (and Ollama's cached
    prefix) is unchanged in ask, auto and plan modes. Full-auto's note is short:
    the safety section says what its policy stops.
    """
    if mode == "full-auto":
        return "MODE: full-auto: steps run without asking the user.\n\n"
    if mode == "edit":
        return (
            f"MODE: edit. Only these tools may be used: {', '.join(EDIT_TOOLS)}. "
            'Shell commands ("command") will be rejected.\n\n'
        )
    return ""
