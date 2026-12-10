"""
tests/test_grounding.py

The model-free check that a draft answer describes only project files a
step read (codebud/grounding.py, #78): which mentions are content claims,
which steps ground a file (this turn's records, earlier turns' history
lines, the project context).  The loop's use of it (one more round on a
finding, once per turn; the final answer delivered unchanged with its
findings recorded) is tested in tests/test_agent_loop.py.
"""

import pytest

from codebud.grounding import content_claims, read_files, unread_content
from codebud.loop import Round, history_entry

FILES = {"alpha/notes.txt", "alpha/plan.md", "beta/todo.txt", "src/main.c", "Makefile"}
CLAIM = "alpha/notes.txt contains notes about the trip to the coast."


def _rec(tool, status="ok", code=0, **args):
    record = {"step": {"id": "s", "tool": tool, "args": args}, "status": status}
    if status in ("ok", "failed"):
        record["result"] = {"stdout": "", "stderr": "", "returncode": code}
    return record


def _rounds(*records):
    return [Round(1, [r["step"] for r in records], records=list(records))]


def _unread(text, rounds=(), history=(), context=(), files=FILES):
    return unread_content(text, list(rounds), list(history), list(context), set(files))


# -- what grounds a file ------------------------------------------------------


def test_a_listing_only_is_flagged():
    rounds = _rounds(_rec("command", cmd="ls -R alpha beta"))
    assert _unread(CLAIM, rounds) == ["alpha/notes.txt"]


def test_a_file_read_grounds_it():
    assert _unread(CLAIM, _rounds(_rec("file_read", path="alpha/notes.txt"))) == []


def test_a_glob_read_grounds_what_it_matches():
    assert _unread(CLAIM, _rounds(_rec("file_read", path="alpha/*.txt"))) == []
    # one segment per *, as file_read expands it
    assert _unread(CLAIM, _rounds(_rec("file_read", path="*.txt"))) == ["alpha/notes.txt"]


def test_a_failed_read_is_flagged():
    rounds = _rounds(_rec("file_read", status="failed", code=1, path="alpha/notes.txt"))
    assert _unread(CLAIM, rounds) == ["alpha/notes.txt"]


def test_a_refused_or_skipped_read_is_flagged():
    for status in ("refused", "skipped", "not run"):
        rounds = _rounds(_rec("file_read", status=status, path="alpha/notes.txt"))
        assert _unread(CLAIM, rounds) == ["alpha/notes.txt"]


@pytest.mark.parametrize(
    "cmd",
    [
        "cat alpha/notes.txt",
        "head -n 5 alpha/notes.txt",
        "grep -n trip alpha/notes.txt",
        "cd alpha && cat notes.txt",
        "cat alpha/*.txt | wc -l",
        "cat ./alpha/notes.txt",
        "grep -rn trip alpha",
        "grep -R trip .",
        "rg trip",
    ],
)
def test_a_reading_command_grounds_its_operands(cmd):
    assert _unread(CLAIM, _rounds(_rec("command", cmd=cmd))) == []


def test_a_grep_pattern_is_not_a_file():
    rounds = _rounds(_rec("command", cmd="grep alpha/notes.txt beta/todo.txt"))
    assert _unread(CLAIM, rounds) == ["alpha/notes.txt"]


def test_a_recursive_grep_grounds_only_its_directory():
    rounds = _rounds(_rec("command", cmd="grep -rn trip beta"))
    assert _unread(CLAIM, rounds) == ["alpha/notes.txt"]


def test_a_listing_with_a_reader_name_in_a_path_grounds_nothing():
    rounds = _rounds(_rec("command", cmd="ls -R alpha/cat"))
    assert _unread(CLAIM, rounds) == ["alpha/notes.txt"]


def test_a_file_written_this_turn_is_grounded():
    rounds = _rounds(_rec("file_write", path="alpha/notes.txt", content="x"))
    assert _unread(CLAIM, rounds) == []


def test_a_patch_grounds_its_target():
    patch = "--- a/alpha/notes.txt\n+++ b/alpha/notes.txt\n@@ -1 +1 @@\n-a\n+b\n"
    assert _unread(CLAIM, _rounds(_rec("patch", patch=patch))) == []


def test_a_read_in_the_history_is_grounded():
    earlier = history_entry(_rounds(_rec("file_read", path="alpha/notes.txt")), "It is notes.")
    assert earlier.startswith("round 1: file_read(alpha/notes.txt) -> exit 0")
    assert _unread(CLAIM, history=[earlier]) == []


def test_a_write_or_cat_in_the_history_is_grounded():
    write = history_entry(_rounds(_rec("file_write", path="alpha/notes.txt", content="x")))
    cat = history_entry(_rounds(_rec("command", cmd="cat alpha/notes.txt")))
    assert _unread(CLAIM, history=[write]) == []
    assert _unread(CLAIM, history=[cat]) == []


def test_a_failed_read_in_the_history_is_not_grounded():
    failed = history_entry(
        _rounds(
            _rec("command", cmd="ls alpha"),
            _rec("file_read", status="failed", code=1, path="alpha/notes.txt"),
        )
    )
    assert "-> exit 1" in failed
    assert _unread(CLAIM, history=[failed]) == ["alpha/notes.txt"]


def test_a_context_excerpt_is_grounded():
    assert _unread(CLAIM, context=["alpha/notes.txt"]) == []


def test_read_files_names_the_files_a_glob_matched():
    found = read_files(_rounds(_rec("file_read", path="alpha/*")), [], [], FILES)
    assert {"alpha/notes.txt", "alpha/plan.md"} <= found
    assert "beta/todo.txt" not in found


# -- what is a content claim -------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        CLAIM,
        "Here is a summary:\n- alpha/notes.txt contains notes about the trip.",
        "- **alpha/notes.txt**: notes about the trip to the coast",
        "In alpha/notes.txt, there are three tasks for the week.",
        "The content of alpha/notes.txt is a short poem.",
        "alpha/notes.txt and beta/todo.txt list the tasks.",
        "The code in src/main.c:\n```c\nint main(void) { return 0; }\n```",
        "notes.txt describes the trip.",  # a basename only one file has
        "/srv/project/alpha/notes.txt says hello.",
    ],
)
def test_content_claims(text):
    assert content_claims(text, FILES)


@pytest.mark.parametrize(
    "text",
    [
        # proposals and code
        "Here is the corrected main.c:\n```c\nint main(void) { return 0; }\n```",
        "```\nalpha/notes.txt contains notes\n```",
        "Run it:\n```sh\ncat alpha/notes.txt\n```",
        # the file as the object of a directory sentence
        "The directory contains a.txt and b.txt.",
        "The directory alpha contains notes.txt and plan.md.",
        "Files: alpha/notes.txt, alpha/plan.md, beta/todo.txt.",
        # not a project file
        "#include <stdio.h>\nstdio.h contains the declaration of printf.",
        # negations and existence
        "alpha/notes.txt does not contain any tasks.",
        "alpha/notes.txt exists.",
        "- alpha/notes.txt: a text file",
        "- alpha/notes.txt - 120 bytes, modified Monday",
        # disclaimed
        "I could not read alpha/notes.txt, so I cannot say what it contains.",
        # the request restated
        "You asked what alpha/notes.txt contains.",
    ],
)
def test_not_content_claims(text):
    assert content_claims(text, FILES) == set()


def test_a_basename_two_files_share_is_not_matched():
    files = {"alpha/notes.txt", "beta/notes.txt"}
    assert content_claims("notes.txt contains notes.", files) == set()
    assert content_claims("beta/notes.txt contains notes.", files) == {"beta/notes.txt"}


def test_the_reported_case_is_flagged():
    """#78: after only a listing, "<dir>/<file> contains ..." for each file."""
    text = (
        "Here is a summary of the files:\n\n"
        "1. alpha/notes.txt contains notes about the trip.\n"
        "2. alpha/plan.md describes the plan for next week.\n"
        "3. beta/todo.txt lists open tasks.\n"
    )
    rounds = _rounds(_rec("command", cmd="ls -R"))
    assert _unread(text, rounds) == ["alpha/notes.txt", "alpha/plan.md", "beta/todo.txt"]
