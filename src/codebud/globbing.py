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
variable expansion. Each stage of a pipeline (a | b, cmdline.py) is
expanded as a command of its own. A command (or stage) with other shell
syntax (a redirection, &&, ...) is not expanded at all: the safety engine
refuses it as it is.
Nothing inside a directory isolation hides from steps (~/.ssh, ...) is
matched: the expansion runs outside the step's isolation.

The expansion is done once per step, right before it runs (Executor,
cli/steps.py): the step's ``cmd`` is replaced by the expanded words,
quoted (shlex.join), so the safety engine, the full-auto policy, the
registered checks, the evidence recorder and the sandbox all see, judge
and run the same argv. Expanding that command again changes nothing: its
glob characters are quoted.

A file_read step's ``path`` follows the same rules (read_matches): when
it has a glob character and no file of that literal name exists, the
step's ``args.paths`` is set to the sorted matches and ``expanded_from``
to the pattern; ``path`` keeps the pattern. Every consumer reads the
paths through read_paths(): the confinement check, the full-auto policy,
the registered checks, the recorders and approvals (whose key is the
step's args) all see the files that are read, never the pattern.
file_write and patch are never expanded: writing to a pattern is
ambiguous.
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
    shell syntax (the safety engine refuses it as written). The stages of
    a pipeline are expanded one by one and joined with `` | ``; a ``|``
    in an expanded word is quoted, so the stages stay the same. Raises
    GlobError like expand_argv."""
    from codebud import cmdline

    parts = cmdline.stages(cmd)
    if len(parts) == 1:
        return _expand_one(cmd, cwd)
    expanded = [_expand_one(part, cwd) for part in parts]
    if expanded == parts:
        return cmd
    return " | ".join(expanded)


def _expand_one(cmd: str, cwd: str | None) -> str:
    """expand_command() for one command (a pipeline's stage)."""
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


def is_pattern(path: Any) -> bool:
    """Whether a file_read ``path`` has a glob character."""
    return isinstance(path, str) and any(c in path for c in _MAGIC)


def no_match(path: str) -> str:
    """What a file_read reports for a pattern that matches no file: that,
    not "File not found" (no file of that name was looked for).  A path is
    one pattern; spaces in it are part of it, which the text says when it
    has any."""
    one = " (a path is one pattern; its spaces are part of it)" if any(
        c.isspace() for c in path
    ) else ""
    return f"no file matches the pattern `{path}`{one}"


def read_matches(path: Any, cwd: str | None = None) -> list[str] | None:
    """The files a file_read ``path`` names when it is a pattern: sorted,
    as expand_argv() matches a word (dotfiles only for a component that
    starts with a dot, nothing inside a hidden directory). None when
    ``path`` has no glob character, a file of that literal name exists or
    nothing matches (the tool then reports the literal path). A leading
    ~ is the home directory, as the tool reads it. Raises GlobError for
    more than MAX_WORDS matches."""
    if not is_pattern(path):
        return None
    pattern = os.path.expanduser(path)
    if os.path.lexists(Path(cwd or os.getcwd()) / pattern):
        return None  # a file of that literal name: read as named
    unseen = _unseen(cwd)
    found = (m for m in glob.iglob(pattern, root_dir=cwd) if not unseen(m))
    matches = sorted(itertools.islice(found, MAX_WORDS + 1))
    if len(matches) > MAX_WORDS:
        raise GlobError(f"{path} matches more than {MAX_WORDS} files; narrow the pattern")
    return matches or None


def read_paths(step: dict[str, Any]) -> list[Any]:
    """The paths a file_read ``step`` reads: its expansion (``args.paths``)
    if it has one, else its ``path`` as written."""
    args = step.get("args") or {}
    paths = args.get("paths")
    if isinstance(paths, list):
        return list(paths)
    return [args.get("path")]


def _expand_read(step: dict[str, Any], cwd: str | None) -> dict[str, Any]:
    args = step.get("args") or {}
    if "expanded_from" in step and isinstance(args.get("paths"), list):
        return step  # expanded already: what was shown and approved
    matches = read_matches(args.get("path"), cwd)
    if matches is None:
        if "paths" not in args:
            return step
        # A "paths" the step was planned with is not an expansion.
        copy = dict(step)
        copy["args"] = {k: v for k, v in args.items() if k != "paths"}
        return copy
    copy = dict(step)
    copy["args"] = {**args, "paths": matches}
    copy["expanded_from"] = args.get("path")
    return copy


def expand_step(step: dict[str, Any], cwd: str | None = None) -> dict[str, Any]:
    """``step`` with its command expanded (a copy whose ``args.cmd`` is
    the expanded command and ``expanded_from`` the command as planned), or
    ``step`` itself when nothing changes or it is not a command. A
    file_read step's pattern is expanded into ``args.paths`` (see the
    module docstring). Raises GlobError like expand_argv."""
    if step.get("tool") == "file_read":
        return _expand_read(step, cwd)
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
    if step.get("tool") == "file_read":
        paths = read_paths(step)
        if not original or not isinstance((step.get("args") or {}).get("paths"), list):
            return None
        listed = ", ".join(str(p) for p in paths)
        if len(listed) > SHOWN_CHARS:
            listed = listed[:SHOWN_CHARS].rstrip() + " ..."
        count = f"{len(paths)} match{'es' if len(paths) != 1 else ''}"
        return f"{original}  ->  {count}: {listed}"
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
