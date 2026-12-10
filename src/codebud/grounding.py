"""
codebud/grounding.py

Does a draft answer describe a project file that no step read?

A 3B model, asked for "a summary of what the files in these directories
say", listed the directories and answered "<dir>/<file> contains ..." for
files it never opened (#78); the assessment had judged the listing enough
(#80). Asked whether a result shows a claim, the same model told supported
from unsupported claims too weakly to rely on (#64). This module checks it
without a model, from the turn's own step records:

  content_claims()  the project files whose CONTENT a text describes: the
                    file is the subject of a content verb ("<file> contains
                    / says / lists / is about ..."), a "<file>: <summary>"
                    line, or a code block attributed to it ("<file>:" or
                    "in <file>" right before a fence).  Not claims: text
                    inside code fences, proposals ("here is the corrected
                    <file>:"), negations, a file named as the object of a
                    sentence ("the directory contains a, b"), and claims
                    that a file exists.
  read_files()      the files grounded for the turn: a successful
                    file_read (a path or a glob), file_write or patch of
                    it, or a cat/head/grep/... command with it as an
                    operand, in this turn's rounds or in an earlier turn's
                    history line ("round N: file_read(x) -> exit 0; ...");
                    and the files whose excerpts were in this turn's
                    project context.
  unread_content()  the first minus the second.

Only project files count (the project's file list plus files written this
turn): a system header such as stdio.h is never a finding.  The patterns
were tuned on 152 saved answers (the first draft had 80 false flags out
of 86, the final one none; on 16 new turns it flagged nothing); the loop asks for one more round on a
finding at most once per turn (codebud/loop.py), so a wrong flag costs at
most one round.  The answer text is never changed.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shlex
from collections.abc import Iterable
from typing import Any

# ---------------------------------------------------------------------------
# Which files a turn read
# ---------------------------------------------------------------------------

# Programs that print (part of) a file's content.  For the pattern-first
# ones the first operand is the pattern or script, not a file.
_READERS = {
    "cat",
    "head",
    "tail",
    "less",
    "more",
    "grep",
    "egrep",
    "fgrep",
    "rg",
    "sed",
    "awk",
    "wc",
    "nl",
    "bat",
    "tac",
}
_PATTERN_FIRST = {"grep", "egrep", "fgrep", "rg", "sed", "awk"}
_RECURSIVE = re.compile(r"-[A-Za-z]*[rR][A-Za-z]*|--recursive|--dereference-recursive")

# A history line of loop.history_entry: "round N: <summary> -> <status>; ...".
_HISTORY_ROUND = re.compile(r"^round \d+: (.*)$")
# One step of it: summary (loop.step_summary) and status (loop._short_status).
_HISTORY_STEP = re.compile(
    r"(.*?) -> (exit -?\d+|ok|failed|refused|skipped|not run(?: \([^)]*\))?)(?:; |$)"
)
_SUMMARY = re.compile(r"^(\w+)\((.*)\)$", re.S)


def _norm(path: str) -> str:
    """A path as written, without quotes and a leading ./"""
    path = str(path).strip().strip("'\"`")
    while path.startswith("./"):
        path = path[2:]
    return os.path.normpath(path) if path else ""


def _matches(pattern: str, name: str) -> bool:
    """Whether a read of ``pattern`` (a path or a glob, relative or
    absolute) read the project file ``name``.  A glob matches segment by
    segment, as file_read expands it; only a final ``/**`` (a recursive
    grep's directory) matches any depth below it."""
    if not pattern:
        return False
    want = pattern.split("/")
    have = name.split("/")
    if want[-1] == "**" and len(have) >= len(want):
        have = [*have[: len(want) - 1], "**"]
    if os.path.isabs(pattern):
        want = want[-len(have) :] if len(want) > len(have) else want
        if len(want) != len(have):
            return False
    elif len(want) != len(have):
        return False
    return all(fnmatch.fnmatchcase(h, w) for h, w in zip(have, want, strict=True))


def _command_operands(cmd: str) -> list[str]:
    """The paths a command reads the content of (cat/head/grep/...); a
    ``cd dir`` before them in the same line is followed."""
    out: list[str] = []
    where = ""
    for part in re.split(r"\|\||&&|;|\|", cmd):
        try:
            words = shlex.split(part)
        except ValueError:
            words = part.split()
        if not words:
            continue
        if words[0] == "cd" and len(words) == 2:
            where = os.path.join(where, words[1]) if not os.path.isabs(words[1]) else words[1]
            continue
        program = os.path.basename(words[0])
        if program not in _READERS:
            continue
        operands = [w for w in words[1:] if not w.startswith("-") and not w.startswith("$")]
        if program in _PATTERN_FIRST and not any(w in ("-e", "-f") for w in words[1:]):
            operands = operands[1:]
        if program == "rg" or any(_RECURSIVE.fullmatch(w) for w in words[1:]):
            # a recursive search reads the files below a directory operand
            operands += [w.rstrip("/") + "/**" for w in operands or ["."]]
        out += [os.path.join(where, w) if where and not os.path.isabs(w) else w for w in operands]
    return out


def _step_paths(tool: str, args: dict[str, Any]) -> list[str]:
    """The paths a successful step of ``tool`` with ``args`` read or wrote."""
    if tool == "file_read":
        paths = args.get("paths")
        found = [str(p) for p in paths] if isinstance(paths, list) else []
        return [str(args.get("path", "")), *found]
    if tool == "file_write":
        return [str(args.get("path", ""))]
    if tool == "patch":
        from .tools.patcher import patch_target

        return [patch_target(str(args.get("patch") or "")) or ""]
    if tool == "command":
        return _command_operands(str(args.get("cmd", "")))
    return []


def _history_paths(text: str) -> list[str]:
    """The paths that earlier turns' history lines show read or written by
    a step that succeeded ("exit 0" or "ok")."""
    out: list[str] = []
    for line in text.splitlines():
        m = _HISTORY_ROUND.match(line)
        if not m:
            continue
        for step in _HISTORY_STEP.finditer(m.group(1)):
            summary, status = step.group(1), step.group(2)
            if status not in ("exit 0", "ok"):
                continue
            if summary.startswith("$ "):
                out += _step_paths("command", {"cmd": summary[2:]})
                continue
            tool = _SUMMARY.match(summary)
            if tool and tool.group(1) in ("file_read", "file_write", "patch"):
                # a patch's summary already names its target, as a path does
                out.append(tool.group(2))
    return out


def read_files(
    rounds: Iterable[Any],
    history_texts: Iterable[str],
    context_paths: Iterable[str],
    files: Iterable[str] = (),
) -> set[str]:
    """The files grounded for this turn: read, written or patched by a step
    of ``rounds`` (loop.Round) that succeeded, by one in the history lines
    of ``history_texts`` (the assistant's history entries), or in
    ``context_paths`` (this turn's project context).  The paths as the
    steps name them, and the ``files`` each of them (a glob too) matches."""
    paths: list[str] = []
    for r in rounds:
        for rec in getattr(r, "records", []):
            if rec.get("status") != "ok":
                continue
            step = rec.get("step") or {}
            args = step.get("args") if isinstance(step.get("args"), dict) else {}
            paths += _step_paths(str(step.get("tool", "")), args)
    for text in history_texts:
        paths += _history_paths(text)
    paths += [str(p) for p in context_paths]
    grounded = {p for p in map(_norm, paths) if p}
    files = set(files)
    grounded |= {f for f in files for p in grounded if _matches(p, f)}
    return grounded


def written_files(rounds: Iterable[Any]) -> set[str]:
    """The files a file_write or patch step of ``rounds`` wrote."""
    out = set()
    for r in rounds:
        for rec in getattr(r, "records", []):
            step = rec.get("step") or {}
            tool = str(step.get("tool", ""))
            if rec.get("status") == "ok" and tool in ("file_write", "patch"):
                args = step.get("args") if isinstance(step.get("args"), dict) else {}
                out |= {p for p in map(_norm, _step_paths(tool, args)) if p}
    return out


# ---------------------------------------------------------------------------
# Which files a text describes
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"^[ \t]*(```|~~~).*?(?:^[ \t]*\1[ \t]*$|\Z)", re.S | re.M)
_TOKEN = re.compile(r"[\w.+@~-]+(?:/[\w.+@~-]+)*")
_TRAIL = ".,;:!?)"

# A content verb with the file as its subject.
_VERB = (
    r"(?:contains?|containing|says?|saying|states?|mentions?|describes?|describing|"
    r"lists?|listing|(?:is|are) about|talks? about|discusses|covers?|outlines?|explains?|"
    r"documents|summari[sz]es|details|holds|has(?! been| not| no\b|n't)|have(?! been| not| no\b|n't)|"
    r"defines?|declares?|implements?|prints?|outputs?|returns?|computes?|calculates?|"
    r"includes?|specifies|records|reads|shows?|provides?|consists? of|sets up|tells?|"
    r"(?:is|are) (?:a |an |the )?(?:list|summary|collection|set|log|record|description) of|"
    r"notes)\b"
)
# What may stand between the file and its verb: quotes, "(...)", "file",
# adverbs, "which", and further files ("a.txt and b.txt describe ...").
_GAP = re.compile(
    r"[`*\"')\]:]*\s*(?:\([^)]*\)\s*)?"
    r"(?:(?:,|and|or|&)\s*[`*\"']*[\w./-]*[./][\w./-]*[`*\"']*\s*)*"
    r"(?:(?:,|file|script|program|document|also|mainly|primarily|only|just|currently|"
    r"simply|briefly|apparently|probably|likely|mostly|basically|essentially|itself|"
    r"which|that|still|already|actually|clearly|then|seems to|appears to)\s*)*",
    re.I,
)
_VERB_AFTER = re.compile(_GAP.pattern + "(" + _VERB + ")", re.I)
# "<file>: <summary>" (or a dash).
_SUMMARY_AFTER = re.compile(r"[`*\"']*\s*(?::|\s[-–—])\s*(\S.*)$")
# A summary that only names a type or a size is not a content claim.
_META = re.compile(
    r"^(?:(?:an?|the)\s+)?(?:(?:plain|regular|empty|hidden|binary|text|executable|"
    r"source|config|configuration|data|\w+)\s+)?"
    r"(?:file|directory|folder|script|program|binary|symlink|link)?"
    r"[\s,;()]*(?:\d[\d.,]*\s*(?:bytes?|[kmgt]i?b|lines?)\b)?[\s,;().]*$",
    re.I,
)
_LISTING = re.compile(
    r"\b(?:\d[\d.,]*\s*(?:bytes?|[kmgt]i?b)|modified|created|permissions?|owner|owned by|size)\b",
    re.I,
)
_EXISTS = re.compile(
    r"^\s*(?:exists?|is (?:listed|present|there)|are (?:listed|present)|found)\b", re.I
)
_NEGATED = re.compile(r"\b(?:not|no|none|nothing|never|empty)\b|n't\b", re.I)
_DISCLAIM = re.compile(
    r"\b(?:not (?:been )?(?:read|opened|shown|available|provided)|cannot|can't|couldn't|"
    r"could not|unable|would need to|need to read|to see (?:its|the|their) content)\b",
    re.I,
)
_PROPOSE = re.compile(
    r"\b(?:here(?:'s| is| are)|below is)\b[^.\n]*?\b(?:corrected|updated|fixed|new|"
    r"revised|modified|improved|rewritten)\b"
    r"|\b(?:corrected|revised|updated|fixed|improved|rewritten) (?:version|code|file)\b"
    r"|\b(?:you (?:can|could|should|need to|might)|let's|let me|i will|i'll|i would|"
    r"i suggest|to fix (?:this|it))\b",
    re.I,
)
_IMPERATIVE = re.compile(
    r"^\W*(?:\d+\.\s*)?(?:run|execute|compile|build|use|try|create|save|add|replace|edit|"
    r"change|open|type|install|update|modify|put|paste|copy|write)\b",
    re.I,
)
_IN_FILE = re.compile(r"(?:^|\b(?:in|inside|within|from)\s+(?:the\s+file\s+)?)[`*\"']*$", re.I)
_IN_SENTENCE = re.compile(r"\W*(?:in|inside|within)\s+(?:the\s+file\s+)?[`*\"']*", re.I)
_QUESTION = re.compile(
    r"\b(?:what|whether|if|how|which|where)\s+(?:the\s+)?(?:file\s+)?[`*\"']*$", re.I
)
_CONTENT_OF = re.compile(r"\b(?:content|contents|text) of\s+(?:the\s+file\s+)?[`*\"']*$", re.I)
_THERE = re.compile(
    r"[`*\"']*\s*,?\s*(?:there (?:is|are)|we (?:see|find)|you'll find)\b|" + _VERB, re.I
)


def _known(files: set[str]) -> dict[str, str]:
    """Name as written -> project file: every relative path, and every
    basename that only one file has."""
    names = {f: f for f in files}
    count: dict[str, int] = {}
    for f in files:
        base = f.rsplit("/", 1)[-1]
        count[base] = count.get(base, 0) + 1
    for f in files:
        base = f.rsplit("/", 1)[-1]
        if count[base] == 1:
            names.setdefault(base, f)
    return names


def _references(text: str, files: set[str]) -> list[tuple[str, int, int]]:
    """(project file, start, end) of each mention of one outside code fences."""
    names = _known(files)
    fences = [(m.start(), m.end()) for m in _FENCE.finditer(text)]
    refs = []
    for m in _TOKEN.finditer(text):
        token, start = m.group(0), m.start()
        end = start + len(token.rstrip(_TRAIL))
        token = token.rstrip(_TRAIL)
        if any(a <= start < b for a, b in fences):
            continue
        name = _norm(token)
        found = names.get(name)
        if found is None and "/" in name:  # an absolute or longer path
            parts = name.split("/")
            found = next(
                (
                    files_path
                    for i in range(1, len(parts))
                    if (files_path := "/".join(parts[i:])) in files and "/" in files_path
                ),
                None,
            )
        if found is None:
            continue
        if "/" not in name and "." not in name:
            # "data", "notes": a word, unless quoted or not all lower case
            quoted = start > 0 and text[start - 1] in "`'\"*"
            if not quoted and name.islower():
                continue
        refs.append((found, start, end))
    return refs


def _sentence(text: str, start: int) -> tuple[int, int]:
    """Bounds of the sentence (within its line) around offset ``start``."""
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", start)
    line_end = len(text) if line_end < 0 else line_end
    begin, end = line_start, line_end
    for m in re.finditer(r"[.!?](?=\s+[A-Z`\"'(*])", text[line_start:line_end]):
        stop = line_start + m.end()
        if stop <= start:
            begin = stop
        elif end == line_end:
            end = stop
    return begin, end


def _claims(text: str, start: int, end: int) -> bool:
    """Whether the mention text[start:end] of a file carries a claim about
    its content."""
    begin, stop = _sentence(text, start)
    sentence = text[begin:stop]
    before, after = text[begin:start], text[end:stop]
    if _DISCLAIM.search(sentence) or _PROPOSE.search(sentence) or _IMPERATIVE.match(sentence):
        return False
    rest = text[stop:]
    # a code block attributed to the file: "<file>:" / "in <file>:" + fence
    if re.match(r"[`*\"']*\s*:?\s*$", after) and re.match(r"\s*\n\s*(```|~~~)", rest):
        return bool(re.search(r"[`*\"']*\s*:\s*$", after) or _IN_FILE.search(before))
    # "<file>: <summary>" or "<file> - <summary>"
    summary = _SUMMARY_AFTER.match(after)
    if summary:
        said = summary.group(1).strip()
        if (
            len(said.split()) >= 3
            and not _EXISTS.match(said)
            and not _META.match(said)
            and not _NEGATED.match(said)
            and not (_LISTING.search(said) and not re.search(_VERB, said, re.I))
        ):
            return True
    # "<file>:" at the end of a line, the summary on the next one
    if re.fullmatch(r"[`*\"']*\s*:\s*", after):
        following = rest.lstrip("\n").split("\n", 1)[0]
        if len(following.split()) >= 3 and not re.match(r"\s*(```|~~~)", following):
            return True
    # "In <file>, there are ..." / "The content of <file> is ..."
    if _IN_SENTENCE.fullmatch(before) or _CONTENT_OF.search(before):
        m = _THERE.search(after) or re.match(r"[`*\"']*\s*(?:is|are)\b", after)
        if m and not _NEGATED.search(after[: m.end() + 12]):
            return True
    # "<file> contains / says / is about ...", but not "what <file> contains"
    verb = _VERB_AFTER.match(after)
    if verb and not _QUESTION.search(before):
        clause = after[: verb.end() + 12]
        return not _NEGATED.search(clause)
    return False


def content_claims(text: str, files: set[str]) -> set[str]:
    """The project files (of ``files``, relative paths) whose content
    ``text`` describes: a file named by its path, or by its basename when
    only one project file has it."""
    files = {_norm(f) for f in files if f}
    return {f for f, start, end in _references(text, files) if _claims(text, start, end)}


def unread_content(
    text: str,
    rounds: Iterable[Any],
    history_texts: Iterable[str],
    context_paths: Iterable[str],
    files: Iterable[str],
) -> list[str]:
    """The project files whose content ``text`` describes and no step read
    (content_claims minus read_files), sorted."""
    files = {_norm(f) for f in files if f}
    claimed = content_claims(text, files)
    if not claimed:
        return []
    return sorted(claimed - read_files(rounds, history_texts, context_paths, files))


# ---------------------------------------------------------------------------
# For the loop: the same, from an agent's state
# ---------------------------------------------------------------------------


def turn_unread(agent: Any, rounds: list[Any], text: str) -> list[str]:
    """unread_content for a turn of ``agent`` (core.AgentCore): the
    project's files (projectmap.project_files) and the files written this
    turn, the assistant's history entries, and the paths of the project
    context retrieved for this turn (agent.last_context)."""
    from . import projectmap
    from .rag.indexer import project_root

    try:
        files = set(projectmap.project_files(project_root()))
    except OSError:
        files = set()
    files |= written_files(rounds)
    get_history = getattr(agent, "get_history", None)
    history = get_history() if callable(get_history) else []
    assistant = [str(t.get("content", "")) for t in history if t.get("role") == "assistant"]
    context = [
        str(getattr(getattr(hit, "chunk", None), "path", "") or "")
        for hit in getattr(agent, "last_context", None) or []
    ]
    return unread_content(text, rounds, assistant, [c for c in context if c], files)
