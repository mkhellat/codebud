"""
codebud/cmdline.py

The structure of a step's command line, read the way a POSIX shell reads
it, but without a shell ever running it (steps have none: sandbox.py).

Quote-aware like a shell: quoted text is literal, so 'a|b', ">" and
"a && b" are ordinary arguments, and a backslash escapes the next
character outside single quotes. A run of unquoted | & ; < > is one
operator (|, &&, >>, >&, ...); $( and a backtick start a substitution
unless inside single quotes.

Of all that syntax, three operators are given a meaning:

- An unquoted ``|`` on its own separates the stages of a pipeline
  (stages()). Each stage is a command of its own, judged by every check
  exactly as if it were a whole step (stage_steps()), and the Sandbox
  runs the stages with their standard output and input connected by OS
  pipes, still without a shell.
- ``&&`` and ``;`` separate commands that run one after the other: the
  planner turns such a step into one step per command (split_sequences(),
  before anything is shown, judged or approved), marked with
  ``sequence``. A part after ``&&`` runs only if the part before it
  succeeded (cli/steps.py); one after ``;`` runs regardless. ``|`` binds
  tighter: ``a | b && c`` is the pipeline a | b, then c.

Every other operator (||, |&, &, >, <, 2>&1, ...) and every substitution
stays where it is, inside its stage, and the safety engine refuses it
there as it always did.

The step's ``cmd`` string is the one representation: the stages are a
pure function of it, so the stages judged are the stages run.
"""

from collections.abc import Iterator
from typing import Any

OPERATOR_CHARS = "|&;<>"
PIPE = "|"
SEQUENCE = ("&&", ";")
# Fields of a step only codebud sets: one the model wrote is dropped.
_OWN_FIELDS = ("sequence", "pipeline", "stages")


def operators(cmd: str) -> Iterator[tuple[int, int, str]]:
    """Every unquoted shell operator and substitution in ``cmd``, in
    order: (start, end, token). A substitution's token is "$(...)" or
    "`...`" and spans its opening characters only."""
    quote = ""  # "'" or '"' while inside quotes
    i = 0
    while i < len(cmd):
        ch = cmd[i]
        if ch == "\\" and quote != "'":
            i += 2
            continue
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch in OPERATOR_CHARS:
            end = i
            while end < len(cmd) and cmd[end] in OPERATOR_CHARS:
                end += 1
            yield i, end, cmd[i:end]
            i = end
            continue
        if quote != "'" and ch == "`":
            yield i, i + 1, "`...`"
        elif quote != "'" and cmd.startswith("$(", i):
            yield i, i + 2, "$(...)"
        i += 1


def split(cmd: str, separators) -> list[tuple[str | None, str]]:
    """``cmd`` cut at every unquoted operator that is exactly one of
    ``separators``: [(None, first part), (separator, next part), ...].
    The parts keep their text as written, surrounding blanks aside."""
    parts: list[tuple[str | None, str]] = []
    before: str | None = None
    start = 0
    for begin, end, token in operators(cmd):
        if token in separators:
            parts.append((before, cmd[start:begin].strip()))
            before, start = token, end
    parts.append((before, cmd[start:].strip()))
    return parts


def stages(cmd: str) -> list[str]:
    """The stages of the pipeline ``cmd``: its parts between unquoted
    ``|`` operators; ``[cmd]`` when it has none. An empty stage (``a |``,
    ``| b``) is kept, as "", for the safety engine to refuse."""
    parts = split(cmd, {PIPE})
    if len(parts) == 1:
        return [cmd]
    return [part for _, part in parts]


def stage_steps(step: dict[str, Any]) -> list[dict[str, Any]]:
    """A command ``step`` whose ``cmd`` is a pipeline, as one step per
    stage: copies whose ``args.cmd`` is the stage, with ``pipeline`` =
    {"cmd": the whole command, "stage": its number, "stages": how many}.
    Every check judges each of them as it judges a whole step. ``[step]``
    for a single command and for any other step."""
    if step.get("tool") != "command":
        return [step]
    args = step.get("args") or {}
    cmd = args.get("cmd")
    if not isinstance(cmd, str):
        return [step]
    parts = stages(cmd)
    if len(parts) == 1:
        return [step]
    count = len(parts)
    return [
        {
            **step,
            "args": {**args, "cmd": part},
            "pipeline": {"cmd": cmd, "stage": n, "stages": count},
        }
        for n, part in enumerate(parts, 1)
    ]


def stage_label(stage: dict[str, Any]) -> str:
    """How a reason names a stage: ``stage 2 of 3 (`grep -v x`)``."""
    where = stage.get("pipeline") or {}
    cmd = (stage.get("args") or {}).get("cmd", "")
    return f"stage {where.get('stage')} of {where.get('stages')} (`{cmd}`)"


def sequence(cmd: str) -> list[tuple[str | None, str]]:
    """The commands of ``cmd`` separated by unquoted ``&&`` or ``;``:
    [(None, first), ("&&" or ";", next), ...]; ``[(None, cmd)]`` when
    there is no such separator. A trailing ``;`` ends the last command
    (``ls;``), as in a shell; any other empty part is kept for the
    safety engine to refuse."""
    parts = split(cmd, SEQUENCE)
    if len(parts) == 1:
        return [(None, cmd)]
    if len(parts) > 1 and parts[-1] == (";", ""):
        parts.pop()
    if len(parts) == 1:
        return [(None, parts[0][1])]
    return parts


def split_sequences(plan: list[Any]) -> list[Any]:
    """``plan`` with every command step whose ``cmd`` has unquoted ``&&``
    or ``;`` replaced by one step per command, in order; each carries
    ``sequence`` = {"cmd": the command as planned, "part": its number,
    "parts": how many, "after": "&&", ";" or None, "of": the planned
    step's index}. Step ids are renumbered (step_0, step_1, ...) when a
    step was split. A ``sequence``, ``pipeline`` or ``stages`` the model
    wrote is dropped from every step: only codebud sets them."""
    out: list[Any] = []
    split_any = False
    for index, step in enumerate(plan):
        if not isinstance(step, dict):
            out.append(step)
            continue
        step = {k: v for k, v in step.items() if k not in _OWN_FIELDS}
        args = step.get("args")
        cmd = args.get("cmd") if isinstance(args, dict) else None
        if step.get("tool") != "command" or not isinstance(cmd, str):
            out.append(step)
            continue
        parts = sequence(cmd)
        if len(parts) == 1:
            if parts[0][1] != cmd:  # "ls;": the command without its ";"
                step = {**step, "args": {**args, "cmd": parts[0][1]}}
            out.append(step)
            continue
        split_any = True
        for number, (after, part) in enumerate(parts, 1):
            out.append(
                {
                    **step,
                    "args": {**args, "cmd": part},
                    "sequence": {
                        "cmd": cmd,
                        "part": number,
                        "parts": len(parts),
                        "after": after,
                        "of": index,
                    },
                }
            )
    if split_any:
        for number, step in enumerate(out):
            if isinstance(step, dict) and "id" in step:
                step["id"] = f"step_{number}"
    return out


def chained_to(step: dict[str, Any], before: dict[str, Any] | None) -> bool:
    """Whether ``step`` is a part after ``&&`` whose previous part is
    ``before``: it runs only if ``before`` succeeded."""
    seq = step.get("sequence")
    if not isinstance(seq, dict) or seq.get("after") != "&&" or not isinstance(before, dict):
        return False
    prev = before.get("sequence")
    return (
        isinstance(prev, dict)
        and prev.get("of") == seq.get("of")
        and prev.get("cmd") == seq.get("cmd")
        and prev.get("part") == seq.get("part", 0) - 1
    )


def same_sequence(step: dict[str, Any], other: dict[str, Any] | None) -> bool:
    """Whether ``step`` and ``other`` are parts of one planned command."""
    a = step.get("sequence")
    b = other.get("sequence") if isinstance(other, dict) else None
    return (
        isinstance(a, dict)
        and isinstance(b, dict)
        and a.get("of") == b.get("of")
        and a.get("cmd") == b.get("cmd")
    )
