"""
codebud/globbing.py

Pathname expansion for command steps, the way a POSIX shell does it, but
without a shell (steps run without one: sandbox.py).

A word with an unquoted ``*``, ``?`` or ``[...]`` is replaced by the
paths it matches, sorted; a word that matches nothing stays as written
(bash without nullglob). Quoted characters are literal: ``'*.c'`` and
``"*.c"`` are not expanded, ``"my dir"/*.c`` is (only its unquoted part
is a pattern). A file whose name starts with a dot is matched only by a
pattern component that starts with a dot. ``**`` is ``*`` (POSIX sh, no
globstar). Patterns are relative to the working directory.

What a shell would also do and this does not: brace expansion, tilde and
variable expansion. A command with shell syntax (a pipe, a redirection,
...) is not expanded at all: the safety engine refuses it as it is.
Nothing inside a directory isolation hides from steps (~/.ssh, ...) is
matched: the expansion runs outside the step's isolation.

The expansion is done once per step, right before it runs (Executor,
cli/steps.py): the step's ``cmd`` is replaced by the expanded words,
quoted (shlex.join), so the safety engine, the full-auto policy, the
registered checks, the evidence recorder and the sandbox all see, judge
and run the same argv. Expanding that command again changes nothing: its
glob characters are quoted.
"""

import glob
import itertools
import os
import shlex
from pathlib import Path
from typing import Any

# The most words a command may have after expansion.
MAX_WORDS = 10_000
# The most characters of an expanded command shown to the user.
SHOWN_CHARS = 300

_MAGIC = "*?["
_WHITESPACE = " \t\r\n"  # shlex's


class GlobError(ValueError):
    """The expansion is refused (too many words)."""


def _words(cmd: str) -> list[tuple[str, str, bool]]:
    """Split ``cmd`` like shlex.split (POSIX), keeping, for each word, its
    literal text, a glob pattern in which the quoted characters are escaped
    and whether it has an unquoted glob character.

    Raises ValueError where shlex.split would (an open quote, a trailing
    backslash)."""
    words: list[tuple[str, str, bool]] = []
    literal: list[str] = []
    pattern: list[str] = []
    magic = False
    in_word = False
    quote = ""
    i = 0

    def add(ch: str, quoted: bool) -> None:
        nonlocal magic
        literal.append(ch)
        if quoted or ch not in _MAGIC:
            pattern.append(glob.escape(ch))
        else:
            pattern.append(ch)
            magic = True

    while i < len(cmd):
        ch = cmd[i]
        if quote == "'":
            if ch == "'":
                quote = ""
            else:
                add(ch, True)
        elif quote == '"':
            if ch == '"':
                quote = ""
            elif ch == "\\" and i + 1 < len(cmd) and cmd[i + 1] in '"\\':
                i += 1
                add(cmd[i], True)
            else:
                add(ch, True)
        elif ch in _WHITESPACE:
            if in_word:
                words.append(("".join(literal), "".join(pattern), magic))
                literal, pattern, magic, in_word = [], [], False, False
        elif ch == "\\":
            if i + 1 >= len(cmd):
                raise ValueError("No escaped character")
            i += 1
            add(cmd[i], True)
            in_word = True
        elif ch in "'\"":
            quote = ch
            in_word = True
        else:
            add(ch, False)
            in_word = True
        i += 1
    if quote:
        raise ValueError("No closing quotation")
    if in_word:
        words.append(("".join(literal), "".join(pattern), magic))
    return words


def expand_argv(cmd: str, cwd: str | None = None) -> list[str]:
    """The words ``cmd`` runs with: shlex.split's, with every unquoted
    pattern replaced by its sorted matches under ``cwd`` (default: the
    working directory).

    Raises ValueError if ``cmd`` cannot be parsed, GlobError if it would
    have more than MAX_WORDS words."""
    parsed = _words(cmd)
    if [w[0] for w in parsed] != shlex.split(cmd):
        # Not split the way the sandbox splits: expand nothing.
        return shlex.split(cmd)
    argv: list[str] = []
    unseen = None
    for literal, pattern, magic in parsed:
        matches: list[str] = []
        if magic:
            if unseen is None:
                unseen = _unseen(cwd)
            left = MAX_WORDS - len(argv) + 1
            found = (m for m in glob.iglob(pattern, root_dir=cwd) if not unseen(m))
            matches = sorted(itertools.islice(found, left))
        argv.extend(matches or [literal])
        if len(argv) > MAX_WORDS:
            raise GlobError(
                f"{literal} expands to more than {MAX_WORDS} words; "
                "narrow the pattern or let the program find the files (find, grep -r)"
            )
    return argv


def _unseen(cwd: str | None):
    """A test for matches inside a directory a step never sees the content
    of (isolation.hidden_dirs: ~/.ssh, ~/.gnupg, codebud's own data, ...):
    the expansion is done outside the step's isolation, and must not list
    the names of the user's secrets for it."""
    from codebud import isolation

    base = Path(cwd or os.getcwd())
    hidden = [d for d in isolation.hidden_dirs(Path.home()) if not isolation._contains(d, base)]

    def test(match: str) -> bool:
        real = Path(os.path.realpath(base / match))
        return any(real != d and real.is_relative_to(d) for d in hidden)

    return test


def expand_command(cmd: str, cwd: str | None = None) -> str:
    """``cmd`` with its patterns expanded, quoted for shlex.split; ``cmd``
    itself if nothing was expanded, if it cannot be parsed or if it uses
    shell syntax (the safety engine refuses it as written). Raises
    GlobError like expand_argv."""
    from codebud.safety import _shell_token

    if _shell_token(cmd) is not None:
        return cmd
    try:
        parsed = _words(cmd)
    except ValueError:
        return cmd
    if not any(magic for _, _, magic in parsed):
        return cmd
    argv = expand_argv(cmd, cwd)  # parsed above: only GlobError is left
    if argv == shlex.split(cmd):
        return cmd  # no pattern matched anything
    return shlex.join(argv)


def expand_step(step: dict[str, Any], cwd: str | None = None) -> dict[str, Any]:
    """``step`` with its command expanded (a copy whose ``args.cmd`` is
    the expanded command and ``expanded_from`` the command as planned), or
    ``step`` itself when nothing changes or it is not a command. Raises
    GlobError like expand_argv."""
    if step.get("tool") != "command":
        return step
    args = step.get("args") or {}
    cmd = args.get("cmd")
    if not isinstance(cmd, str):
        return step
    expanded = expand_command(cmd, cwd)
    if expanded == cmd:
        return step
    copy = dict(step)
    copy["args"] = {**args, "cmd": expanded}
    copy["expanded_from"] = step.get("expanded_from", cmd)
    return copy


def shown(step: dict[str, Any]) -> str | None:
    """``pattern  ->  expansion`` for a step expand_step() changed (the
    expansion cut at SHOWN_CHARS), or None."""
    original = step.get("expanded_from")
    cmd = (step.get("args") or {}).get("cmd", "")
    if not original or original == cmd:
        return None
    if len(cmd) > SHOWN_CHARS:
        try:
            count = len(shlex.split(cmd))
        except ValueError:
            count = 0
        more = f" ({count} words)" if count else ""
        cmd = cmd[:SHOWN_CHARS].rstrip() + f" ...{more}"
    return f"{original}  ->  {cmd}"


def preview(step: dict[str, Any]) -> dict[str, Any]:
    """expand_step() for a check made before the step runs (a
    confirmation, a soft deny): the step itself when the expansion is
    refused, which the executor reports when it runs."""
    try:
        return expand_step(step)
    except (GlobError, OSError):
        return step
