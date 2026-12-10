"""
codebud/contradiction.py

Does a draft answer state the opposite of what this turn's own steps
showed?

A 3B model answered "The current directory is empty." after a listing of
it had printed three directories (#61, in five saved runs); "You need to
include the -lm flag" after the build with -lm had exited 0; "There is a
README.md file" after "File not found: README.md".  Asked whether a
result supports a claim, neither the 3B nor the 7B model caught these
(#64: at most 3 of 7).  Three kinds of such claims are decided by the
step records alone, without judgement, and this module checks them
without a model:

  A  emptiness    "<dir> is empty", "<dir> has no files", "there are no
                  files in <dir>": the last successful listing of that
                  directory (ls, tree, find -maxdepth) printed entries.
  B  existence    "there is a <file>", "<file> exists", "<dir> contains
                  <file>": every step on that file failed with not-found
                  and no step created it, read it or listed it.
  C  stale build  a present or future failure or obligation ("still",
     failure      "needs to", "must", "is missing", "fails", ...) with a
                  build word ("build", "compile", "link", "-lm"): the
                  turn's last build (gcc, make, cargo build, ...) of that
                  target exited 0.

Not claims: text inside code fences, questions, advice and conditions
("should", "make sure", "if ...": an offline prototype flagged "The user
should make sure README.md exists."), negations for B, past tense or a
success stated in the same sentence for C, and purpose clauses ("to
compile it yourself, ...").  Claims about what code does, or a wrong
result of a program that exited 0, are beyond the records and not
checked.

Offline, on saved runs (no model): of 123 distinct saved answers it flags
6, all real contradictions (5 "the current directory is empty" after a
listing with entries, 1 "-lm" after the -lm build exited 0); of #64's
labelled claims it flags contradicted 5/7, supported 0/15, unsupported
0/9.  The two contradicted ones missed are uncovered on purpose ("missing
the log function": no build word; what code computes).

Each finding quotes the step that decides it, labelled as the model saw
it in its observations (loop.step_summary).  The loop (codebud/loop.py,
#82) asks the answer call once more with that evidence above its
instruction, at most once per turn and shared with the content-read
check (grounding.py, #81); the answer text is never edited by code.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shlex
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from . import redact


@dataclass(frozen=True)
class Finding:
    """A claim of ``text`` that a step record contradicts: ``kind`` A
    (emptiness), B (existence) or C (stale build failure), the claim's
    sentence, and the evidence quoted from the records."""

    kind: str
    claim: str
    evidence: str


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


@dataclass
class _Step:
    label: str  # 'round K, step N: <summary>', as the observations show it
    tool: str
    args: dict[str, Any]
    ok: bool  # ran and succeeded (exit 0)
    out: str  # stdout
    err: str  # stderr
    seq_cmd: str  # the planned command when it was split (cmdline.split_sequences)


def _steps(rounds: Iterable[Any]) -> list[_Step]:
    """The steps of ``rounds`` (loop.Round) that ran, in order."""
    from .loop import step_summary  # loop imports this module

    out = []
    for r in rounds:
        for number, rec in enumerate(getattr(r, "records", []) or [], 1):
            status = rec.get("status")
            if status not in ("ok", "failed"):
                continue
            step = rec.get("step") or {}
            args = step.get("args") if isinstance(step.get("args"), dict) else {}
            result = rec.get("result") or {}
            code = result.get("returncode", 0 if status == "ok" else 1)
            seq = step.get("sequence") if isinstance(step.get("sequence"), dict) else {}
            out.append(
                _Step(
                    label=f"round {r.number}, step {number}: {step_summary(step)}",
                    tool=str(step.get("tool", "")),
                    args=args,
                    ok=status == "ok" and code == 0,
                    out=str(result.get("stdout") or ""),
                    err=str(result.get("stderr") or rec.get("error") or ""),
                    seq_cmd=str(seq.get("cmd") or ""),
                )
            )
    return out


def _words(cmd: str) -> list[str] | None:
    """The words of a simple command; None for a pipeline, a list of
    commands, a redirection, a ``cd`` or unparsable text."""
    if re.search(r"[|;&<>`]|\$\(", cmd):
        return None
    try:
        words = shlex.split(cmd)
    except ValueError:
        return None
    if not words or words[0] == "cd":
        return None
    return words


def _norm(path: str) -> str:
    """A path as written, without quotes, a leading ./ or a trailing /;
    "." for the current directory."""
    path = str(path).strip().strip("'\"`")
    while path.startswith("./"):
        path = path[2:]
    path = path.rstrip("/") if path not in ("/",) else path
    return os.path.normpath(path) if path else "."


def _mask(text: str) -> str:
    return redact.redact(text) if redact.enabled() else text


def _quote_list(names: list[str], limit: int = 8) -> str:
    shown = ", ".join(names[:limit])
    if len(names) > limit:
        shown += f" and {len(names) - limit} more"
    return shown


# ---------------------------------------------------------------------------
# Sentences
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"^[ \t]*(```|~~~).*?(?:^[ \t]*\1[ \t]*$|\Z)", re.S | re.M)
# A sentence ends at . ! ? before a space and a capital, a quote, a
# bracket or a backtick: "README.md exists." is one sentence.
_STOP = re.compile(r"(?<=[.!?])\s+(?=[A-Z`\"'(*\[])")


def _sentences(text: str) -> list[str]:
    """The sentences of ``text`` outside code fences, one line at most."""
    text = _FENCE.sub("\n", text)
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", line).strip()
        out += [s.strip() for s in _STOP.split(line) if s.strip()]
    return out


# A question: "?" at the end, or an auxiliary first ("Does README.md exist").
_QUESTION = re.compile(
    r"\?\s*\W*$|^\W*(?:does|do|did|is|are|was|were|has|have|can|could|would|should|will)\b",
    re.I,
)
# Advice, a modal, a condition or an imperative before (or in) the claim:
# "you should make sure README.md exists", "if README.md exists, ...".
_ADVICE = re.compile(
    r"\b(?:should|shouldn't|would|could|might|may|shall|make sure|be sure|ensure|"
    r"check (?:whether|if|that)|verify|you may want|consider|if|whether|unless|"
    r"in case|let's|please|recommend\w*|suggest\w*|assuming|suppose)\b",
    re.I,
)
_IMPERATIVE = re.compile(
    r"^\W*(?:make sure|be sure|ensure|check|verify|try|consider|run|add|create|use|"
    r"remember|confirm|double-check|don't|do not)\b",
    re.I,
)


def _hedged(prefix: str, sentence: str) -> bool:
    """Whether a claim is not an assertion: a question, or advice, a modal,
    a condition or an imperative in ``prefix`` (the sentence up to the end
    of the claim)."""
    return bool(_QUESTION.search(sentence) or _ADVICE.search(prefix) or _IMPERATIVE.match(sentence))


_Q = r"[`'\"*]*"  # quotes or emphasis around a name


def _name_pattern(name: str) -> str:
    """A name as written in prose: quoted or not, ./ or a trailing / allowed."""
    return rf"(?<![\w./-]){_Q}(?:\./)?{re.escape(name)}/?{_Q}(?![\w-]|\.\w)"


# ---------------------------------------------------------------------------
# A: emptiness
# ---------------------------------------------------------------------------

# The current directory, as an answer names it.
_HERE = (
    r"(?:the\s+)?(?:current\s+(?:working\s+)?(?:directory|folder)|working\s+directory|"
    r"project(?:'s)?(?:\s+(?:root|directory|folder))?|this\s+(?:directory|folder)|"
    r"root\s+(?:directory|folder))"
)
_ADVERB = r"(?:(?:completely|entirely|totally|currently|still|now|basically|actually)\s+)?"


def _empty_claims(dir_names: str) -> list[re.Pattern]:
    """The patterns of "<dir> is empty" ("is empty" forms) and "<dir> has
    no files" ("no files" forms) for the alternation ``dir_names``."""
    subject = rf"(?:{dir_names})(?:\s+(?:directory|folder|subdirectory|dir))?{_Q}"
    empty = re.compile(
        rf"{subject}\s+(?:is|appears\s+to\s+be|seems\s+to\s+be|seems)\s+{_ADVERB}empty\b", re.I
    )
    no_files = re.compile(
        rf"{subject}\s+(?:(?:has|contains|holds)\s+no\s+files"
        rf"|(?:does\s+not|doesn't)\s+(?:contain|have|hold)\s+any\s+files)\b"
        rf"|\bthere\s+are\s+no\s+files\s+(?:in|inside|within)\s+"
        rf"(?:the\s+)?(?:directory\s+|folder\s+)?{_Q}(?:{dir_names})",
        re.I,
    )
    return [empty, no_files]


_TREE_SUMMARY = re.compile(r"^(\d+) director(?:y|ies)(?:,\s*(\d+) files?)?$")


def _listing(step: _Step) -> tuple[str, list[str], list[str]] | None:
    """For a successful listing step: (the directory it listed, its
    entries, the entries known to be files); None for any other step."""
    if not step.ok or step.tool != "command" or re.search(r"(?:^|&&|;)\s*cd\b", step.seq_cmd):
        return None
    words = _words(str(step.args.get("cmd", "")))
    if not words:
        return None
    program, rest = os.path.basename(words[0]), words[1:]
    flags = [w for w in rest if w.startswith("-")]
    operands = [w for w in rest if not w.startswith("-")]
    lines = [line.rstrip() for line in step.out.splitlines() if line.strip()]
    if program == "ls":
        if len(operands) > 1 or any(re.search(r"^-[^-]*[Rd]", f) for f in flags):
            return None
        long = any(re.match(r"^-[^-]*[lgno]", f) for f in flags)
        entries, files = [], []
        for line in lines:
            line = line.strip()
            if re.match(r"^total\s+\d", line) or line.endswith(":"):
                continue
            if long:
                fields = line.split()
                if len(fields) < 2:
                    continue
                name = line.split(" -> ")[0].split()[-1]
                names = [name]
                is_file = line.startswith("-")
            else:
                names = line.split()
                is_file = None
            for name in names:
                if name in (".", ".."):
                    continue
                entries.append(name)
                plain = name.rstrip("*@=|")
                if is_file or (
                    is_file is None and not name.endswith("/") and re.search(r".\.\w+$", plain)
                ):
                    files.append(plain)
        where = _norm(operands[0]) if operands else "."
        if operands and entries == [os.path.basename(where)]:
            return None  # ls of a file prints the file
        if operands and entries and all(_norm(e) == where for e in entries):
            return None
        return where, entries, files
    if program == "tree":
        if len(operands) > 1:
            return None
        entries, files = [], []
        for line in lines[1:]:
            summary = _TREE_SUMMARY.match(line.strip())
            if summary:
                continue
            name = re.sub(r"^[\s│├└─|`\\-]+", "", line).strip()
            if name:
                entries.append(name)
                if re.search(r".\.\w+$", name):
                    files.append(name)
        return (_norm(operands[0]) if operands else "."), entries, files
    if program == "find":
        if len(operands) > 2 or any(f not in ("-maxdepth", "-mindepth") for f in flags):
            return None
        paths = [w for w in operands if not w.isdigit()]
        if len(paths) > 1 or "-maxdepth" not in flags:
            return None
        where = _norm(paths[0]) if paths else "."
        entries = [
            os.path.basename(_norm(line))
            for line in lines
            if _norm(line) != where and not line.startswith("find:")
        ]
        files = [e for e in entries if re.search(r".\.\w+$", e)]
        return where, entries, files
    return None


# Programs that may remove what a listing showed.
_REMOVERS = re.compile(r"(?:^|[\s;&|(])(?:rm|rmdir|mv|unlink|shred)\b|git\s+(?:rm|clean)|-delete\b")


def _emptiness(sentences: list[str], steps: list[_Step]) -> list[Finding]:
    last: dict[str, tuple[int, _Step, list[str], list[str]]] = {}
    for i, step in enumerate(steps):
        listed = _listing(step)
        if listed:
            where, entries, files = listed
            last[where] = (i, step, entries, files)
    found = []
    for where, (i, step, entries, files) in last.items():
        later = steps[i + 1 :]
        if any(s.tool == "command" and _REMOVERS.search(str(s.args.get("cmd", ""))) for s in later):
            continue  # it may be empty now
        if where == ".":
            names = _HERE
        else:
            names = "|".join(
                _name_pattern(n) for n in dict.fromkeys([where, os.path.basename(where)])
            )
            names = rf"(?:the\s+)?(?:(?:directory|folder)\s+)?(?:{names})"
        if len(last) == 1:  # one directory listed: "the directory" is it,
            # but not "the directory alpha."
            names = (
                rf"{names}|the\s+(?:directory|folder)"
                rf"(?!\s+{_Q}[\w./-]+{_Q}(?:[.,;:!?]|\s*$))"
            )
        empty, no_files = _empty_claims(names)
        for sentence in sentences:
            for pattern, shown in ((empty, entries), (no_files, files)):
                m = pattern.search(sentence)
                if not m or not shown or _hedged(sentence[: m.end()], sentence):
                    continue
                # "it is not true that ..." (the claim's own "doesn't
                # contain any files" is part of it)
                if re.search(r"\b(?:not|never)\b|n't\b", sentence[: m.start()], re.I):
                    continue
                found.append(
                    Finding("A", sentence, f'step "{step.label}" listed {_quote_list(shown)}')
                )
                break
    return found


# ---------------------------------------------------------------------------
# B: existence
# ---------------------------------------------------------------------------

_NOT_FOUND = [
    re.compile(r"File not found: (.+?)\s*$", re.M),  # a path may hold spaces
    re.compile(r"no file matches the pattern `([^`]+)`"),
    re.compile(r"['\"`]?([^\s:'\"`]+)['\"`]?: No such file or directory"),
]


def _not_found(step: _Step) -> list[str]:
    """The paths a failed step reports missing."""
    if step.ok:
        return []
    text = f"{step.err}\n{step.out}"
    return [_norm(m.group(1)) for p in _NOT_FOUND for m in p.finditer(text)]


def _touched(step: _Step) -> set[str]:
    """Paths a successful step read, wrote, listed or may have created:
    every word of its command (redirections included), its file paths and
    the entries a listing printed."""
    if not step.ok:
        return set()
    out: set[str] = set()
    if step.tool in ("file_read", "file_write"):
        paths = step.args.get("paths")
        out |= {str(step.args.get("path", ""))} | set(
            map(str, paths if isinstance(paths, list) else [])
        )
    elif step.tool == "patch":
        from .tools.patcher import patch_target

        out.add(patch_target(str(step.args.get("patch") or "")) or "")
    elif step.tool == "command":
        cmd = str(step.args.get("cmd", ""))
        out |= set(re.findall(r"[^\s|;&<>()'\"`=]+", cmd))
        listed = _listing(step)
        if listed:
            where = listed[0]
            out |= {e if where == "." else f"{where}/{e}" for e in listed[1]}
        elif re.match(r"\s*(?:ls|tree|find)\b", cmd):
            # any other listing (several directories): every name it printed
            out |= {w.rstrip(":/") for w in step.out.split()}
    return {_norm(p) for p in out if p}


_ROOT_WORDS = re.compile(
    r"^(?:current|project|root|this|working|repository|repo|here|codebase|workspace)$", re.I
)


def _exists_claims(name: str) -> list[re.Pattern]:
    n = _name_pattern(name)
    article = r"(?:(?:a|an|the|one)\s+)?(?:file\s+)?(?:(?:called|named)\s+)?"
    return [
        re.compile(rf"\bthere\s+(?:is|exists)\s+{article}{n}", re.I),
        re.compile(
            rf"{n}(?:\s+file)?\s+(?:exists|is\s+present|is\s+there|is\s+available|"
            rf"is\s+(?:located\s+)?(?:in|inside)\b)",
            re.I,
        ),
        re.compile(
            rf"\b(?:contains|includes|has)\s+(?:(?:[\w./-]+|{_Q}[\w./-]+{_Q}),\s+)*"
            rf"(?:and\s+)?{article}{n}",
            re.I,
        ),
    ]


_NOT_A_DIR = {
    "the",
    "a",
    "an",
    "it",
    "this",
    "that",
    "which",
    "there",
    "directory",
    "folder",
    "also",
    "only",
    "file",
    "project's",
}


def _other_dir(sentence: str, want: str) -> bool:
    """Whether ``sentence`` places the file in a directory other than
    ``want`` ("." for the current one): "in alpha", "alpha contains"."""
    places = re.findall(
        rf"\b(?:in|inside|under|within)\s+(?:the\s+)?(?:directory\s+|folder\s+)?{_Q}([\w./-]+)",
        sentence,
        re.I,
    )
    places += re.findall(
        rf"{_Q}([\w./-]+){_Q}(?:\s+(?:directory|folder))?\s+(?:contains|includes|has)\b",
        sentence,
        re.I,
    )
    for place in places:
        word = place.rstrip("/.")
        if _ROOT_WORDS.match(word) or word.lower() in _NOT_A_DIR:
            continue
        if want == "." or _norm(word) not in (want, os.path.basename(want)):
            return True
    return False


def _existence(sentences: list[str], steps: list[_Step]) -> list[Finding]:
    missing: dict[str, tuple[_Step, str]] = {}  # path -> its last not-found step, line
    for step in steps:
        for path in _not_found(step):
            rows = f"{step.err}\n{step.out}".splitlines()
            line = next((row.strip() for row in rows if path in _norm_line(row)), "")
            missing[path] = (step, line)
    if not missing:
        return []
    touched = set().union(*(_touched(s) for s in steps))
    found = []
    for path, (step, line) in missing.items():
        if any(fnmatch.fnmatchcase(t, path) for t in touched):
            continue  # read, written or listed after all (a pattern: one it matches)
        claim = _existence_claim(sentences, path, touched)
        if claim:
            ended = line or f"not found: {path}"
            found.append(Finding("B", claim, f'step "{step.label}" ended: {ended}'))
    return found


def _existence_claim(sentences: list[str], path: str, touched: set[str]) -> str:
    """The first sentence that says ``path`` (a not-found path or pattern)
    exists; "" for none."""
    where = os.path.dirname(path) or "."
    for sentence in sentences:
        if _NEGATION.search(sentence):
            continue
        for name in _claimed_names(sentence, path):
            if any(os.path.basename(t) == os.path.basename(_norm(name)) for t in touched):
                continue  # a file of that name was found elsewhere: maybe that one
            hit = next((m for p in _exists_claims(name) if (m := p.search(sentence))), None)
            if not hit or _hedged(sentence[: hit.end()], sentence):
                continue
            if "/" not in name and _other_dir(sentence, where):
                continue
            return sentence
    return ""


_NEGATION = re.compile(r"\b(?:no|not|never|none|neither|nor|without)\b|n't\b", re.I)


def _norm_line(row: str) -> str:
    """A tool's error line with its quoted paths normalised as _norm does."""
    return re.sub(r"(?<![\w/])\./", "", row)


def _claimed_names(sentence: str, path: str) -> list[str]:
    """The names in ``sentence`` that denote ``path`` (a not-found path or
    pattern): the path itself, or its basename."""
    names = []
    for token in re.findall(r"[\w.+@~/-]*[\w+@~-]", sentence):
        name = _norm(token)
        if "*" in path or "?" in path or "[" in path:
            # the whole pattern: "alpha/*" matching nothing says nothing
            # of a "notes.txt" elsewhere
            if "." in name and fnmatch.fnmatchcase(name, path):
                names.append(token)
        elif name == path or ("/" not in name and name == os.path.basename(path) and "." in name):
            names.append(token)
    return list(dict.fromkeys(names))


# ---------------------------------------------------------------------------
# C: a build failure said to remain after the last build succeeded
# ---------------------------------------------------------------------------

_BUILD_ONE = {"gcc", "cc", "clang", "g++", "c++", "clang++", "make", "javac", "tsc"}
_BUILD_TWO = {("cargo", "build"), ("go", "build"), ("cmake", "--build")}


def _build(step: _Step) -> list[str] | None:
    """For a build step: the names it builds (its -o output, its sources,
    a make target), [] when none is named; None for any other step."""
    if step.tool != "command":
        return None
    cmd = str(step.args.get("cmd", ""))
    if re.search(r"[|;<>`]|\|\||\$\(", cmd):
        return None
    for part in cmd.split("&&"):
        try:
            words = shlex.split(part)
        except ValueError:
            return None
        if not words:
            continue
        program = os.path.basename(words[0])
        two = tuple(words[:2]) in _BUILD_TWO
        if program in _BUILD_ONE or two:
            names = []
            for i, w in enumerate(words[2 if two else 1 :], 2 if two else 1):
                if w == "-o" and i + 1 < len(words):
                    names.append(os.path.basename(words[i + 1]))
                elif not w.startswith("-") and (words[i - 1] != "-o"):
                    names.append(os.path.basename(w))
            return names
    return None


_STALE = re.compile(
    r"\b(?:still|has\s+to|have\s+to|needs?\s+to|must|(?:is|are)\s+missing|"
    r"(?:is|are)\s+not\s+recogni[sz]ed|not\s+recogni[sz]ed|fails|cannot\s+find|can't\s+find)\b",
    re.I,
)
# "-lm": \b does not precede "-".  Not "a linked list".
_BUILD_WORD = re.compile(
    r"\b(?:build|building|built|compil\w*|link\w*)\b(?!\s+lists?\b)|(?<!ls )(?<![\w-])-l\w+",
    re.I,
)
_PAST = re.compile(
    r"\b(?:was|were|had|failed|at\s+first|earlier|initially|previously)\b"
    r"|\b(?:I|we)\s+(?:\w+ed|built|ran)\b",
    re.I,
)
_NOW_OK = re.compile(
    r"\b(?:now|successfully|succeeded|succeeds|compiles|builds|works|worked|fixed|resolved)\b",
    re.I,
)
# "To compile it yourself, you need -lm": how to build, not a failure.
# Only a purpose clause that opens the sentence: T8's "To fix this, you
# need to include the -lm flag when compiling the program." is a claim.
_PURPOSE = re.compile(r"^\W*(?:in\s+order\s+)?to\s+(?:compile|build|link)\b", re.I)


def _names_step(sentence: str, label: str) -> bool:
    """Whether ``sentence`` names the step labelled ``label`` ("round K,
    step N: ..."): "step N" (and "round K", when it names a round)."""
    m = re.match(r"round (\d+), step (\d+):", label)
    if not m:
        return False
    steps = re.findall(r"\bstep\s+(\d+)\b", sentence, re.I)
    rounds = re.findall(r"\bround\s+(\d+)\b", sentence, re.I)
    if not steps and not rounds:
        return False
    return (not steps or m.group(2) in steps) and (not rounds or m.group(1) in rounds)


def _stale_build(sentences: list[str], steps: list[_Step]) -> list[Finding]:
    builds = [(s, names) for s in steps if (names := _build(s)) is not None]
    if not builds:
        return []
    found = []
    for sentence in sentences:
        if not (_STALE.search(sentence) and _BUILD_WORD.search(sentence)):
            continue
        if _hedged(sentence, sentence) or _PAST.search(sentence) or _NOW_OK.search(sentence):
            continue
        if _PURPOSE.search(sentence):
            continue
        # The last build the sentence points at: a step it names ("the gcc
        # command in step 2" is about that step, not the last one; a step
        # or round that is no build leaves it unclear), else a target it
        # names, else the turn's last build.
        if re.search(r"\b(?:step|round)\s+\d+\b", sentence, re.I):
            named = [s for s, _ in builds if _names_step(sentence, s.label)]
            if not named:
                continue
        else:
            named = [
                s
                for s, names in builds
                if any(re.search(_name_pattern(n), sentence) for n in names if n)
            ]
        step = (named or [s for s, _ in builds])[-1]
        if step.ok:
            found.append(Finding("C", sentence, f'step "{step.label}" exited 0'))
    return found


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------


def contradictions(text: str, rounds: Iterable[Any]) -> list[Finding]:
    """The claims of ``text`` that the step records of ``rounds``
    (loop.Round) contradict, kinds A, B and C, each with its evidence."""
    steps = _steps(rounds)
    if not steps or not text:
        return []
    sentences = _sentences(text)
    return [
        *_emptiness(sentences, steps),
        *_existence(sentences, steps),
        *_stale_build(sentences, steps),
    ]


def note(findings: Iterable[Finding]) -> str:
    """The evidence of ``findings`` for the answer call's NOTE block: one
    line each, without repeats, secrets masked (as in the observations)."""
    lines = dict.fromkeys(f.evidence for f in findings)
    return "\n".join(_mask(f"{line}.") for line in lines)
