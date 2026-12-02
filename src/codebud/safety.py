"""
codebud/safety.py

This module defines the SafetyEngine class, which validates LLM-generated
steps before execution. It enforces:

- the harmless and powerful command lists (whole-word matching)
- arguments that are always refused (find -exec/-delete, python -c, ...)
- the active agent mode (see codebud/modes.py)
- in full-auto mode, the full-auto policy (codebud/autopolicy.py) in
  place of the allow-lists: any program runs unless a rule stops it

It also reports which commands are powerful (they need confirmation in
auto mode and in `codebud run`). Trusted sequences are loaded and shown to
the planner, but not enforced.

The safety engine is consulted by:
- planner.py (during plan validation)
- core.py (final plan validation)
- executor.py (may_execute(), right before each step runs)

Planning judges a command as written; right before it runs, it is judged
again with its glob patterns expanded (globbing.py), the argv that runs.

A pipeline (a | b | c, cmdline.py) is judged stage by stage: every check
here -- the mode, the allow-list and argument refusals, the catastrophic
commands, the full-auto policy, the registered checks and notices -- sees
each stage as a step of its own, and one refused stage refuses the step,
naming it. It is powerful if any stage is, harmless only if all are; the
step recorders get its ``stages``.

It does NOT:
- execute commands
- modify plans
- interact with the LLM
"""

import json
import logging
import os
import re
import shlex
from typing import Any

from . import autopolicy, cmdline, forensic, globbing, privacy
from .modes import DEFAULT_MODE, step_allowed

# The policy in effect -- yours, adjusted by the project's -- comes from
# policy.py; the file names stay importable from here.
from .policy import HARMLESS_FILE, POWERFUL_FILE, TRUSTED_SEQ_FILE  # noqa: F401

logger = logging.getLogger(__name__)


def _split(cmd: str) -> list[str]:
    """Split ``cmd`` like the Sandbox does; [] if it cannot be parsed."""
    try:
        return shlex.split(cmd)
    except ValueError:
        return []


def _shell_token(cmd: str) -> str | None:
    """The first unquoted shell operator or substitution in ``cmd``, or None.

    Quote-aware like a shell (cmdline.operators): quoted text is literal,
    so '<div>', ">" and "a && b" are ordinary arguments. A run of unquoted
    | & ; < > is one operator (|, &&, >>, >&, ...); $( and a backtick
    count unless inside single quotes. The safety engine judges a pipeline
    stage by stage (cmdline.stage_steps): a ``|`` between programs never
    reaches this; ``||`` and ``|&`` do.
    """
    for _start, _end, token in cmdline.operators(cmd):
        return token
    return None


def shell_syntax_reason(cmd: str) -> str | None:
    """Why ``cmd`` relies on a shell, which steps do not have, or None.

    An unquoted operator (&&, ;, >, 2>&1, ...) or a command substitution
    would reach the program as plain text. Call it for one command, a
    pipeline's stage: the ``|`` between stages is the Sandbox's to run.
    """
    token = _shell_token(cmd)
    if token is None:
        return None
    words = _split(cmd)
    program = _program_name(_unwrap(words)[0]) if _unwrap(words) else "the program"
    return (
        f"`{token}` would reach {program} as plain text: steps run without a shell. "
        "Pipes between programs work (a | b); otherwise use the program's own "
        "options, or separate steps."
    )


def _starts_with_words(words: list[str], entry: str) -> bool:
    """Return whether ``words`` begins with all the words of ``entry``."""
    entry_words = entry.split()
    return bool(entry_words) and words[: len(entry_words)] == entry_words


def _listed(step: dict[str, Any], entries) -> bool:
    """Whether the command of ``step`` (one command: a pipeline's stage)
    starts with one of the list ``entries``."""
    words = _split((step.get("args") or {}).get("cmd", ""))
    return bool(words) and any(_starts_with_words(words, e) for e in entries)


# Arguments that turn an allowed program into "run anything" or "delete or
# overwrite something", refused regardless of the allow-lists.
_FIND_FORBIDDEN = {
    "-exec",
    "-execdir",
    "-ok",
    "-okdir",
    "-delete",
    "-fprint",
    "-fprint0",
    "-fprintf",
    "-fls",
}
_GIT_FORBIDDEN_PREFIXES = ("--output", "--ext-diff")
_PYTHONS = {"python", "python3"}
_AWKS = {"awk", "gawk", "mawk", "nawk"}
_SEDS = {"sed", "gsed"}
# Python options that take a separate value (the value must not be mistaken
# for the script name when scanning for -c).
_PYTHON_VALUE_OPTIONS = {"-W", "-X"}


def _python_runs_inline_code(args: list[str]) -> bool:
    """Return whether the interpreter options in ``args`` include -c.

    Only the interpreter's own options are checked: they end at the first
    word that is not an option (the script) or after -m, so "-c" passed to
    a script is not refused.
    """
    i = 0
    while i < len(args):
        word = args[i]
        if not word.startswith("-") or word == "-" or word.startswith("--"):
            if word.startswith("--"):
                i += 1
                continue
            return False
        flags = word[1:]
        for pos, flag in enumerate(flags):
            if flag == "c":
                return True
            if flag == "m":
                return False
            if f"-{flag}" in _PYTHON_VALUE_OPTIONS:
                if pos == len(flags) - 1:
                    i += 1  # value is the next word
                break  # rest of this word is the option's value
        i += 1
    return False


# Options that make a program run another program or destroy data,
# refused whatever the allow-lists say. refused_arguments.json files can
# add to this (policy.refused_arguments), never take from it.
_REFUSED_FLOOR = {
    "nc": {"-e", "-c", "--exec", "--sh-exec", "--lua-exec"},
    "ncat": {"-e", "-c", "--exec", "--sh-exec", "--lua-exec"},
    "netcat": {"-e", "-c"},
    "tar": {
        "--to-command", "-I", "--use-compress-program", "--checkpoint-action",
        "-F", "--info-script", "--new-volume-script", "--rmt-command", "--rsh-command",
        "--remove-files",
    },
    "rsync": {"-e", "--rsh"},
    "sort": {"--compress-program"},
    "journalctl": {"--rotate", "--vacuum-*", "--flush", "--relinquish-var", "--sync"},
    # env -S splits one word into a whole command line, out of sight.
    "env": {"-S", "--split-string"},
}  # fmt: skip
# Programs that append arguments read from a file or stdin: what they give
# a program with refusal rules cannot be checked.
_ARGUMENT_FEEDERS = {"xargs", "parallel"}


# Versioned or distribution-specific names of programs with refusal rules:
# python3.14 is python, nc.openbsd and nc.traditional are nc.
_NAME_FAMILIES = ((re.compile(r"^python[0-9.]*$"), "python"), (re.compile(r"^nc\..+$"), "nc"))


def _program_name(word: str) -> str:
    """The name refusal rules know ``word`` by: its last path component,
    with version and distribution suffixes folded into the family."""
    name = word.rsplit("/", 1)[-1]
    for pattern, family in _NAME_FAMILIES:
        if pattern.match(name):
            return family
    return name


def _option_matches(arg: str, pattern: str) -> bool:
    """Whether the argument ``arg`` is the option ``pattern``, the way
    programs parse options: --opt, --opt=value and any abbreviation of
    --opt; -o, -ovalue and -o in a cluster of short options (-vo); -iR and
    -iRvalue; prefix* patterns."""
    stem = pattern[:-1] if pattern.endswith("*") else pattern
    if arg.startswith("--") and stem.startswith("--"):
        # getopt_long and argparse accept any unambiguous prefix of a long
        # option (tar --to-com=sh is --to-command=sh); an ambiguous one the
        # program rejects itself, so refusing every prefix is safe.
        name = arg.split("=", 1)[0]
        if len(name) > 2 and stem.startswith(name):
            return True
    if pattern.endswith("*"):
        return arg.startswith(stem)
    if pattern.startswith("--"):
        return arg == pattern or arg.startswith(pattern + "=")
    if len(pattern) == 2:
        # -e, -ve, -e/bin/sh: any short option word holding the letter. This
        # can refuse a cluster where the letter is in fact another option's
        # value (-w5e): refusing too much is the safe side.
        return arg.startswith("-") and not arg.startswith("--") and pattern[1] in arg[1:]
    return arg.startswith(pattern)


def refused_option(args: list[str], patterns) -> str | None:
    """The first argument in ``args`` that is one of the refused option
    ``patterns``, or None. Words after "--" are operands, not options."""
    for arg in args:
        if arg == "--":
            return None
        if arg.startswith("-") and len(arg) > 1:
            for pattern in patterns:
                if _option_matches(arg, pattern):
                    return arg
    return None


def _forbidden_argument(words: list[str]) -> str | None:
    """Return the argument of ``words`` this policy always refuses, if any."""
    program, args = words[0], words[1:]
    if program == "find":
        return next((arg for arg in args if arg in _FIND_FORBIDDEN), None)
    if program in _PYTHONS:
        return "-c" if _python_runs_inline_code(args) else None
    if program == "git":
        return next((arg for arg in args if arg.startswith(_GIT_FORBIDDEN_PREFIXES)), None)
    if program in _AWKS:
        return _awk_forbidden(args)
    if program in _SEDS:
        return _sed_forbidden(args)
    return None


# awk runs programs via system()/print|cmd/cmd|getline, and reads its
# program from a file with -f (so the refused source could hide there).
_AWK_CODE = re.compile(r"\b(system|print|printf)\b.*\||\|\s*getline|\bsystem\s*\(")


def _awk_forbidden(args: list[str]) -> str | None:
    if any(a == "-f" or a == "--file" or a.startswith(("-f", "--file=")) for a in args):
        return "-f (awk program read from a file)"
    program = _first_non_option(args, value_opts={"-v"})
    if program is not None and _AWK_CODE.search(program):
        return "awk program that runs a command (system/getline/pipe)"
    return None


def _sed_forbidden(args: list[str]) -> str | None:
    """A sed that runs a command (e) or writes a file (w, W, s///w), or None.

    A loose regex would refuse ordinary scripts (the `w` in `s/widget/x/`,
    an address like `/warn/`), so the script is parsed at the command
    level: addresses, regexes and replacements are skipped, and only a
    real command letter counts.
    """
    scripts = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("-e", "--expression"):
            if i + 1 < len(args):
                scripts.append(args[i + 1])
            i += 2
            continue
        if arg in ("-f", "--file") or arg.startswith(("-f", "--file=")):
            return "-f (sed script read from a file)"
        if arg.startswith(("-e", "--expression=")):
            scripts.append(arg.split("=", 1)[1] if "=" in arg else arg[2:])
        elif not arg.startswith("-"):
            scripts.append(arg)  # the first non-option is the script
            break
        i += 1
    for script in scripts:
        reason = _sed_script_forbidden(script)
        if reason:
            return reason
    return None


def _sed_script_forbidden(script: str) -> str | None:
    i, n = 0, len(script)
    while i < n:
        c = script[i]
        if c in " \t\n;":
            i += 1
            continue
        if c == "#":  # comment to end of line
            while i < n and script[i] != "\n":
                i += 1
            continue
        i = _sed_skip_address(script, i)
        if i >= n:
            break
        cmd = script[i]
        if cmd == "e":
            return "sed 'e' command (runs a shell command)"
        if cmd in "wW":
            return "sed 'w'/'W' command (writes to a file)"
        if cmd in "sy":
            end = _sed_skip_syntax(script, i)
            if cmd == "s" and _sed_s_has_w(script, i, end):
                return "sed s///w flag (writes to a file)"
            i = end
            continue
        if cmd in "aic":  # text commands: rest is their argument
            break
        i += 1
    return None


def _sed_skip_address(script: str, i: int) -> int:
    n = len(script)
    while i < n and (script[i].isdigit() or script[i] in "$+~"):
        i += 1
    while i < n and script[i] in "/\\":
        i = _sed_skip_regex(script, i)
        if i < n and script[i] == ",":
            i += 1
            while i < n and (script[i].isdigit() or script[i] in "$+~"):
                i += 1
        break
    while i < n and script[i] in " \t,!":
        i += 1
    return i


def _sed_skip_regex(script: str, i: int) -> int:
    delim = script[i]
    if delim == "\\" and i + 1 < len(script):
        delim = script[i + 1]
        i += 1
    i += 1
    while i < len(script):
        if script[i] == "\\":
            i += 2
            continue
        if script[i] == delim:
            return i + 1
        i += 1
    return i


def _sed_skip_syntax(script: str, i: int) -> int:
    """Skip a whole s/// or y/// command, returning the index after it."""
    delim = script[i + 1]
    j, seen = i + 2, 0
    while j < len(script) and seen < 2:
        if script[j] == "\\":
            j += 2
            continue
        if script[j] == delim:
            seen += 1
        j += 1
    while j < len(script) and script[j] not in ";\n":  # flags
        j += 1
    return j


def _sed_s_has_w(script: str, i: int, end: int) -> bool:
    """Whether the s/// command between its flags and ``end`` has the w flag."""
    delim = script[i + 1]
    j, seen = i + 2, 0
    while j < end and seen < 2:
        if script[j] == "\\":
            j += 2
            continue
        if script[j] == delim:
            seen += 1
        j += 1
    return "w" in script[j:end]


def _first_non_option(args: list[str], value_opts: set[str]) -> str | None:
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in value_opts:
            i += 2
            continue
        if arg.startswith("-") and arg != "-":
            i += 1
            continue
        return arg
    return None


def _file_refusal(tool: str, args: dict[str, Any]) -> str | None:
    """Why a file tool step may not touch its path (confine.py), or None.
    A file_read step whose pattern was expanded (globbing.py) is judged
    by every path it reads: one refused path refuses the step, as that
    path written literally would be."""
    from codebud import confine
    from codebud.tools.patcher import patch_target

    if tool == "patch":
        paths = [patch_target(args.get("patch") or "")]
    elif tool == "file_read":
        paths = globbing.read_paths({"args": args})
    else:
        paths = [args.get("path")]
    for path in paths:
        if not isinstance(path, str) or not path:
            continue  # a missing argument is the tool registry's to report
        try:
            if tool == "file_read":
                confine.check_read(path)
            else:
                confine.check_write(path)
        except confine.ConfinementError as exc:
            return str(exc)
    return None


# --- catastrophic commands, refused whatever the allow-list says ----------
#
# The allow-list is the main gate, but the user can widen it (their own
# policy, a trusted project, a profile), so these are refused regardless:
# commands that power the machine off, wipe a disk, or recursively delete a
# vital directory. Steps run without a shell, so the words are the parsed
# argv: no glob, ~ or $VAR is ever expanded (security review M5; this
# replaces a raw-substring check that "rm -fr /" walked past).

# Words that run the rest of the line as a command; looked through.
_WRAPPERS = {"sudo", "doas", "env", "nice", "nohup", "ionice", "timeout", "time", "command", "exec"}
_POWER = {"shutdown", "reboot", "poweroff", "halt"}
_SYSTEMCTL_POWER = {"poweroff", "reboot", "halt", "kexec", "soft-reboot"}
# Directories whose recursive deletion is catastrophic.
_VITAL = {
    "/", "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib32", "/lib64",
    "/opt", "/proc", "/root", "/run", "/sbin", "/srv", "/sys", "/usr", "/var",
    "/Users", "/System", "/Library", "/Applications",
}  # fmt: skip


def _unwrap(words: list[str]) -> list[str]:
    """``words`` with leading wrapper commands (sudo, env X=y, timeout 5, ...)
    and their options removed, so the real command is judged."""
    i = 0
    while i < len(words):
        word = words[i]
        name = word.rsplit("/", 1)[-1]
        if name in _WRAPPERS:
            i += 1
            # the wrapper's own options and arguments: -x, --x, X=y, numbers
            while i < len(words) and (
                words[i].startswith("-") or "=" in words[i] or words[i].replace(".", "").isdigit()
            ):
                i += 1
            continue
        break
    return words[i:]


def _vital(path: str) -> bool:
    """Whether deleting ``path`` recursively would be catastrophic."""
    if not path.startswith("/"):
        return False  # relative: inside the working directory (no ~ expansion)
    # normpath keeps a leading "//" (POSIX leaves it implementation-defined);
    # on the systems codebud runs on it is "/", so collapse it first.
    normal = os.path.normpath("/" + path.lstrip("/"))
    home = os.path.normpath(os.path.expanduser("~"))
    # any user's home directory, not just this one's
    homes = os.path.dirname(normal) in ("/home", "/Users")
    return normal in _VITAL or normal == home or homes


def catastrophic_reason(cmd: str) -> str | None:
    """Why ``cmd`` is refused outright, whatever the policy allows, or None."""
    words = _unwrap(_split(cmd))
    if not words:
        return None
    name = words[0].rsplit("/", 1)[-1]
    args = words[1:]
    if "--no-preserve-root" in args:
        return "--no-preserve-root is never allowed"
    if name in _POWER:
        return f"{name} would power the machine off or restart it"
    if name == "systemctl" and _SYSTEMCTL_POWER & set(args):
        return "systemctl would power the machine off or restart it"
    if name.startswith("mkfs") or name == "wipefs":
        return f"{name} would erase a file system"
    if name == "dd" and any(a.startswith("of=/dev/") for a in args):
        return "dd writing to a device would erase it"
    if name == "rm":
        recursive = any(
            a in ("--recursive", "-r", "-R")
            or (a.startswith("-") and not a.startswith("--") and ("r" in a or "R" in a))
            for a in args
        )
        targets = [a for a in args if not a.startswith("-")]
        vital = next((t for t in targets if _vital(t)), None)
        if recursive and vital:
            return f"rm would recursively delete {vital}"
    return None


POWERFUL_REASON = "Powerful command (runs code or changes files)."


def egress_reason(step: dict[str, Any]) -> str | None:
    """Why ``step`` sends data off the machine, or None.

    Such steps need a confirmation like powerful commands (phase 8, A3),
    except in full-auto mode, where they run unattended (user decision).
    """
    if step.get("tool") == "web_search":
        query = step.get("args", {}).get("query", "")
        return f'Web search: sends "{query}" to DuckDuckGo.'
    args = step.get("args", {})
    if step.get("tool") == "command" and args.get("network"):
        return f'Network: "{args.get("cmd", "")}" may reach the internet.'
    return None


# Extra checks registered by an optional layer (the security layer's scope
# check, when an engagement is active): the core asks them without
# knowing what they are. A check returns why a step is refused (or None);
# a notice returns why it must be confirmed (or None).
_STEP_CHECKS: list = []
_STEP_NOTICES: list = []
# What a registered check stands for ("engagement": the scope guard of an
# open engagement), so that a profile can require it (profiles.py).
_PROVIDES: dict = {}


def add_step_check(check, provides: str | None = None) -> None:
    _STEP_CHECKS.append(check)
    if provides:
        _PROVIDES[check] = provides


def remove_step_check(check) -> None:
    if check in _STEP_CHECKS:
        _STEP_CHECKS.remove(check)
    _PROVIDES.pop(check, None)


def provided(what: str) -> bool:
    """Whether a registered step check provides ``what``."""
    return any(_PROVIDES.get(check) == what for check in _STEP_CHECKS)


# Step recorders (the security layer's evidence log): told about every
# step the executor runs or refuses. ``recorder(event, step, result)``,
# event "start" (before the step runs: a recorder that fails then keeps
# the step from running, so nothing runs unrecorded), "done" (with its
# result) or "refused" (result: {"error": why}).
_STEP_RECORDERS: list = []


def add_step_recorder(recorder) -> None:
    _STEP_RECORDERS.append(recorder)


def remove_step_recorder(recorder) -> None:
    if recorder in _STEP_RECORDERS:
        _STEP_RECORDERS.remove(recorder)


def record_step(
    event: str, step: dict[str, Any], result: dict[str, Any] | None = None
) -> str | None:
    """Tell every recorder; the first failure, as a reason, or None. A
    pipeline's step carries ``stages``, the commands it runs; no other
    step does (a ``stages`` the model wrote is not what runs)."""
    stages = cmdline.stage_steps(step)
    step = {k: v for k, v in step.items() if k != "stages"}
    if len(stages) > 1:
        step["stages"] = [stage["args"]["cmd"] for stage in stages]
    for recorder in list(_STEP_RECORDERS):
        try:
            recorder(event, step, result)
        except Exception as exc:  # noqa: BLE001 - a failing record is reported
            return f"a step recorder failed ({type(exc).__name__}: {exc})"
    return None


def _engagement_refusal(step: dict[str, Any]) -> str | None:
    """A profile with ``engagement = true`` runs no command or web search
    unless an engagement's scope check is registered: its tools reach
    other hosts, and only that check reads which."""
    from . import profiles

    profile = profiles.active()
    if not profile.engagement or step.get("tool") not in ("command", "web_search"):
        return None
    if provided("engagement"):
        return None
    return (
        f"profile {profile.name} works only inside an open engagement, whose scope "
        "check reads every target; open the engagement first"
    )


def add_step_notice(notice) -> None:
    _STEP_NOTICES.append(notice)


def remove_step_notice(notice) -> None:
    if notice in _STEP_NOTICES:
        _STEP_NOTICES.remove(notice)


def _registered(hooks: list, step: dict[str, Any]) -> str | None:
    """The first reason a registered hook gives for ``step``. A hook that
    fails is a refusal: a broken check must never let a step through."""
    for hook in list(hooks):
        try:
            reason = hook(step)
        except Exception as exc:  # noqa: BLE001 - any failure refuses
            return f"a registered step check failed ({type(exc).__name__}: {exc})"
        if reason:
            return reason
    return None


class SafetyEngine:
    """
    Validates steps produced by the LLM planner.

    Responsibilities:
    - Load safety policies
    - Validate each step
    - Provide safety descriptions for planner prompt
    """

    # Active agent mode (see codebud/modes.py); AgentCore.set_mode() updates it.
    mode = DEFAULT_MODE

    def __init__(self):
        self.reload()
        # What the full-auto policy remembers in this session (created
        # paths, the turn's request, approvals): in memory only.
        self._auto = autopolicy.Session()

    @property
    def auto(self) -> "autopolicy.Session":
        """The session's full-auto policy state (made on first use)."""
        session = self.__dict__.get("_auto")
        if session is None:
            session = self._auto = autopolicy.Session()
        return session

    def reload(self) -> None:
        """(Re)read the policy files, e.g. after a profile switch."""
        from . import policy

        effective = policy.effective()
        self.harmless_commands = effective.harmless
        self.powerful_commands = effective.powerful
        self.trusted_sequences = effective.sequences
        self.refused = policy.refused_arguments()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate_step(self, step: dict[str, Any]) -> bool:
        """Return whether ``step`` may be planned (see refusal_reason()).

        A full-auto soft deny does not refuse a plan: the step is stopped
        when it is about to run, where the user can still approve it."""
        return self.refusal_reason(step, soft=False) is None

    def refusal_reason(self, step: dict[str, Any], *, soft: bool = True) -> str | None:
        """Return why ``step`` is refused, or None if it may run.

        Checks the agent mode, then, for commands, that the command parses,
        uses no always-refused argument and starts with an allow-list entry.
        In full-auto mode the full-auto policy replaces the allow-list and
        the argument refusals (_full_auto_refusal); ``soft`` False leaves
        out its soft denies. A pipeline's stages are judged one by one
        (_one_refusal), as whole steps. (Whether the tool exists is the
        tool registry's business.)
        """
        tool = step.get("tool")
        if not step_allowed(self.mode, step):
            return f"{tool} is not allowed in {self.mode} mode"
        engagement = _engagement_refusal(step)
        if engagement:
            return engagement
        if tool == "command" and step.get("args", {}).get("network"):
            if privacy.level() == "locked":
                return "steps that need the network are not allowed at privacy level locked"
        stages = cmdline.stage_steps(step)
        if len(stages) == 1:
            return self._one_refusal(step, soft=soft)
        # A pipeline: every stage is judged as a step of its own, by every
        # rule below; one refused stage refuses the step. A full-auto
        # approval is the whole step's (what the user was shown).
        if self.mode == "full-auto" and step.get("args", {}).get("network"):
            # ...and what flows between them must not leave (a hard deny).
            flow = autopolicy.pipeline_flow([s["args"]["cmd"] for s in stages])
            if flow:
                return flow[0].message()
        key = autopolicy.step_key(step)
        for stage in stages:
            reason = self._one_refusal(stage, soft=soft, key=key)
            if reason:
                return f"{cmdline.stage_label(stage)}: {reason}"
        return None

    def _one_refusal(
        self, step: dict[str, Any], *, soft: bool, key: str | None = None
    ) -> str | None:
        """refusal_reason() for one command (a pipeline's stage) or a step
        of another tool, after the checks of the whole step. ``key``: the
        whole step's approval key, for a stage."""
        tool = step.get("tool")
        if self.mode == "full-auto":
            return self._full_auto_refusal(step, soft=soft, key=key)
        if tool == "command":
            reason = self._command_refusal(step.get("args", {}).get("cmd", ""))
        elif tool in ("file_read", "file_write", "patch"):
            reason = _file_refusal(tool, step.get("args", {}))
        else:
            reason = None
        return reason or _registered(_STEP_CHECKS, step)

    def soft_denial(self, step: dict[str, Any]) -> str | None:
        """In full-auto mode, why ``step`` is stopped by a soft deny that
        neither the request nor an approval cleared (the user may still
        approve it); None otherwise, and in every other mode."""
        step = globbing.preview(step)
        if self.mode != "full-auto" or self.refusal_reason(step, soft=False):
            return None
        stages = cmdline.stage_steps(step)
        key = autopolicy.step_key(step)
        for stage in stages:
            verdict = self.auto.blocking(stage, key=key)
            if verdict:
                where = f"{cmdline.stage_label(stage)}: " if len(stages) > 1 else ""
                return where + verdict.message()
        return None

    def approve(self, step: dict[str, Any]) -> None:
        """The user approved ``step`` for this turn (full-auto soft deny):
        its expansion as it is now; if a pattern matches other paths when
        the step runs, the approval does not apply."""
        self.auto.approve(globbing.preview(step))

    def begin_turn(self, request: str) -> None:
        """A new user request: what a soft deny's target must be named in."""
        self.auto.begin_turn(request)

    def track_start(self, step: dict[str, Any]):
        """Before a step runs (Executor): note what it could create."""
        try:
            seen: dict[str, bool] = {}
            for stage in cmdline.stage_steps(step):
                for path, existed in self.auto.track_start(stage).items():
                    seen.setdefault(path, existed)
            return seen
        except Exception:  # noqa: BLE001 - tracking never stops a step
            logger.debug("full-auto tracking failed", exc_info=True)
            return {}

    def track_done(self, step: dict[str, Any], seen) -> None:
        """After a step ran (Executor): remember the paths it created."""
        try:
            for stage in cmdline.stage_steps(step):
                self.auto.track_done(stage, seen)
        except Exception:  # noqa: BLE001
            logger.debug("full-auto tracking failed", exc_info=True)

    def is_powerful(self, step: dict[str, Any]) -> bool:
        """Return whether ``step`` is a command on the powerful list.

        Powerful commands run code or change files (python, pytest, cp,
        sed, ...); in auto mode they still need an explicit confirmation.
        A pipeline is powerful if any of its stages is.
        """
        if step.get("tool") != "command":
            return False
        step = globbing.preview(step)
        return any(_listed(stage, self.powerful_commands) for stage in cmdline.stage_steps(step))

    def is_harmless(self, step: dict[str, Any]) -> bool:
        """Return whether ``step`` only reads: file_read, or a command on the
        harmless list that is not also powerful, needs no network and has
        no notice from a registered layer.

        In ask mode, the later rounds of a turn run such steps without
        asking (the user approved the turn's first plan); everything else
        is still asked. Whether the step may run at all is decided, as
        always, by refusal_reason() at execution. A pipeline is harmless
        only if every stage is.
        """
        tool = step.get("tool")
        step = globbing.preview(step)
        stages = cmdline.stage_steps(step)
        if any(_registered(_STEP_NOTICES, stage) for stage in stages):
            return False
        if tool == "file_read":
            return True
        args = step.get("args", {})
        if tool != "command" or args.get("network") or self.is_powerful(step):
            return False
        return all(_listed(stage, self.harmless_commands) for stage in stages)

    def confirmation_reason(self, step: dict[str, Any]) -> str | None:
        """Why ``step`` needs an explicit "y" in auto mode and `run`, or None.

        Powerful commands run code or change files; egress steps (web
        search) send data off the machine.
        """
        step = globbing.preview(step)
        stages = cmdline.stage_steps(step)
        for stage in stages:
            notice = _registered(_STEP_NOTICES, stage)
            if notice:
                return f"{cmdline.stage_label(stage)}: {notice}" if len(stages) > 1 else notice
        if self.is_powerful(step):
            return POWERFUL_REASON
        # At privacy level "trusted" egress runs without asking; safety
        # (powerful commands, the allow-list) is never lifted.
        if not privacy.egress_needs_confirmation():
            return None
        return egress_reason(step)

    def may_execute(self, step: dict[str, Any]) -> tuple[bool, str]:
        """Check, right before execution, that ``step`` may run in this mode.

        Re-validating here means a plan made in one mode cannot run after
        switching to a stricter one. A command is judged with its glob
        patterns expanded (globbing.py; the Executor expands it before
        asking, so this is the argv that runs). Returns (allowed, reason).
        """
        if self.mode == "plan":
            return False, "plan mode: steps are never executed (switch with /mode ask)"
        try:
            step = globbing.expand_step(step)
        except (globbing.GlobError, OSError) as exc:
            return False, f"refused: {exc}"
        reason = self.refusal_reason(step)
        if reason:
            return False, f"refused by the safety policy: {reason}"
        return True, ""

    def describe_rules(self) -> str:
        """
        Return a human-readable description of safety rules for the planner prompt.
        """
        return f"""
- Harmless commands: {self.harmless_commands}
- Powerful commands: {self.powerful_commands}
- Trusted sequences: {self.trusted_sequences}
- Dangerous commands are forbidden.
- Tools must be used responsibly.
"""

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ruled_programs(self) -> set[str]:
        """Program names some refusal rule applies to (family names)."""
        refused = getattr(self, "refused", {})
        return {
            "find", "python", "git", *_AWKS, *_SEDS, *_REFUSED_FLOOR, *forensic.PROGRAMS,
            *(_program_name(name) for name in refused),
        }  # fmt: skip

    def _argument_refusal(self, words: list[str]) -> str | None:
        """Why an argument of ``words`` is never allowed, or None."""
        if not words:
            return None
        shown = words[0].rsplit("/", 1)[-1]  # the name as written, for the message
        program = _program_name(words[0])  # /usr/bin/find -> find, python3.14 -> python
        args = list(words[1:])
        forbidden = _forbidden_argument([program, *args])
        if forbidden:
            return f"{shown} {forbidden} is never allowed (it can run or delete anything)"
        evidence = forensic.argument_refusal(program, args)
        if evidence:
            return f"{shown} refused: {evidence}"
        if program == "tar" and args and not args[0].startswith("-"):
            # tar's old style: a dash-less first argument is a cluster of
            # options (tar cIf a.tar . is tar -c -I -f).
            args[0] = "-" + args[0]
        floor = refused_option(args, _REFUSED_FLOOR.get(program, ()))
        if floor:
            return f"{shown} {floor} is never allowed (it can run or delete anything)"
        refused = getattr(self, "refused", {})
        added = refused_option(args, {*refused.get(program, ()), *refused.get(shown, ())})
        if added:
            return f"{shown} {added} is never allowed (refused_arguments.json)"
        return None

    def _full_auto_refusal(
        self, step: dict[str, Any], *, soft: bool, key: str | None = None
    ) -> str | None:
        """Why ``step`` may not run in full-auto mode, or None.

        What stays from the other modes: no shell syntax, catastrophic
        commands, the user's refused_arguments.json, the forensic rules,
        confine.py for the file tools and the registered checks. The
        allow-list and the built-in argument refusals give way to the
        full-auto policy (autopolicy.py): a hard deny always refuses, a
        soft deny (``soft``) unless the request named its target or the
        user approved the step (``key``: the whole step's, for a stage of
        a pipeline).
        """
        tool = step.get("tool")
        args = step.get("args", {}) or {}
        if tool == "command":
            reason = self._full_auto_command_refusal(str(args.get("cmd", "")))
        elif tool in ("file_read", "file_write", "patch"):
            reason = _file_refusal(tool, args)
        else:
            reason = None
        if reason:
            return reason
        try:
            verdict = self.auto.blocking(step, soft=False, key=key)
        except Exception as exc:  # noqa: BLE001 - a broken check refuses
            return f"the full-auto policy failed ({type(exc).__name__}: {exc})"
        if verdict:
            return verdict.message()
        registered = _registered(_STEP_CHECKS, step)
        if registered or not soft:
            return registered
        try:
            verdict = self.auto.blocking(step, key=key)
        except Exception as exc:  # noqa: BLE001
            return f"the full-auto policy failed ({type(exc).__name__}: {exc})"
        return verdict.message() if verdict else None

    def _full_auto_command_refusal(self, cmd: str) -> str | None:
        """The refusals that stay in full-auto for a command (see
        _full_auto_refusal); the rest is the full-auto policy's."""
        if not cmd.strip():
            return "the command is empty"
        words = _split(cmd)
        if not words:
            return "the command could not be parsed"
        catastrophic = catastrophic_reason(cmd)
        if catastrophic:
            return f"{catastrophic} (refused in every mode)"
        refused = getattr(self, "refused", {})
        ruled = {*forensic.PROGRAMS, *(_program_name(name) for name in refused)}
        for start in range(len(words)):
            shown = words[start].rsplit("/", 1)[-1]
            program = _program_name(words[start])
            if program not in ruled:
                continue
            args = words[start + 1 :]
            evidence = forensic.argument_refusal(program, args)
            if evidence:
                return f"{shown} refused: {evidence}"
            added = refused_option(args, {*refused.get(program, ()), *refused.get(shown, ())})
            if added:
                return f"{shown} {added} is never allowed (refused_arguments.json)"
        return shell_syntax_reason(cmd)

    def _command_refusal(self, cmd: str) -> str | None:
        """
        Judge a shell command against the harmless/powerful lists.

        Commands run without a shell (Sandbox uses shlex.split), so they
        are judged on the same parsed words: a list entry such as "cat" or
        "git log" must match the command's leading words exactly. A mere
        string prefix is not enough, so "cat" does not admit "catastrophe".
        Some arguments are refused even for listed programs (see
        _forbidden_argument), e.g. find -exec and python -c.
        Returns why the command is refused, or None.
        """
        if not cmd.strip():
            return "the command is empty"
        words = _split(cmd)
        if not words:
            return "the command could not be parsed"
        catastrophic = catastrophic_reason(cmd)
        if catastrophic:
            return f"{catastrophic} (refused whatever the allow-list says)"
        # The command, and every later word that names a program with
        # refusal rules: whatever runs its arguments as a command (timeout,
        # env, xargs, taskset, flock, strace, ...) is seen through without
        # listing them (complete mediation). A program named as data
        # followed by a refused option is refused too: erring that way
        # costs a rewritten step, the other way a bypass.
        ruled = self._ruled_programs()
        feeder = None
        for start in range(len(words)):
            name = _program_name(words[start])
            if start and name not in ruled:
                feeder = feeder or (name if name in _ARGUMENT_FEEDERS else None)
                continue
            if start and feeder:
                return (
                    f"{words[start]} run by {feeder} is never allowed: {feeder} adds "
                    "arguments from a file or input, which cannot be checked"
                )
            reason = self._argument_refusal(words[start:])
            if reason:
                return reason
            if not start and name in _ARGUMENT_FEEDERS:
                feeder = name
        no_shell = shell_syntax_reason(cmd)
        if no_shell:
            return no_shell
        allowed = (*self.harmless_commands, *self.powerful_commands)
        if not any(_starts_with_words(words, entry) for entry in allowed):
            return (
                f"{words[0]} is not on the allow-list "
                "(harmless_commands.json / powerful_commands.json)"
            )
        return None

    def _load_json(self, path: str) -> list[str]:
        """Load a JSON list from disk; warn and use [] if it is unusable."""
        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring policy file %s: %s", path, exc)
            return []
