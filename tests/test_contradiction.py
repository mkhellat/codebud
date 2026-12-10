"""
tests/test_contradiction.py

The model-free check that a draft answer does not state the opposite of
this turn's own step records (codebud/contradiction.py, #82): A, a
directory said to be empty that a listing showed entries of; B, a file
said to exist that every step found missing; C, a build failure said to
remain after the last build exited 0.  And what is not a claim: code
fences, questions, advice, negations, past tense, a success stated in the
same sentence.  The loop's use of it (one more answer call with the
evidence, shared with #81's once-per-turn retry; the final answer
delivered unchanged with its findings recorded) is tested in
tests/test_agent_loop.py.
"""

import pytest

from codebud.contradiction import contradictions, note
from codebud.loop import Round


def _rec(tool, status="ok", code=0, out="", err="", **args):
    return {
        "step": {"id": "s", "tool": tool, "args": args},
        "status": status,
        "result": {"stdout": out, "stderr": err, "returncode": code},
    }


def _cmd(cmd, out="", code=0, err=""):
    return _rec("command", "ok" if code == 0 else "failed", code, out, err, cmd=cmd)


def _round(number, *records):
    return Round(number, [r["step"] for r in records], records=list(records))


def _found(text, *rounds):
    return [(f.kind, f.evidence) for f in contradictions(text, list(rounds))]


LS = _round(1, _cmd("ls", "alpha\npapers\nwork\n"))
LISTED = 'step "round 1, step 1: $ ls" listed alpha, papers, work'
MISSING = _round(
    1, _rec("file_read", "failed", 1, err="File not found: README.md", path="README.md")
)
NOT_FOUND = 'step "round 1, step 1: file_read(README.md)" ended: File not found: README.md'
BUILT = _round(3, _cmd("gcc -o calc calc.c -lm"))
EXITED = 'step "round 3, step 1: $ gcc -o calc calc.c -lm" exited 0'


# -- A: emptiness -------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The current directory is empty.",
        "The project directory is empty.",
        "The project is empty.",
        "I see that the project directory is empty and does not contain a README.md file.",
    ],
)
def test_a_directory_said_empty_after_its_listing_printed_entries(text):
    assert _found(text, LS) == [("A", LISTED)]


def test_a_long_listing_counts_entries_not_total_dot_or_dotdot():
    out = (
        "total 12\n"
        "drwxr-xr-x 5 u u 4096 Dec 1 10:00 .\n"
        "drwxr-xr-x 3 u u 4096 Dec 1 10:00 ..\n"
        "drwxr-xr-x 2 u u 4096 Dec 1 10:00 alpha\n"
        "-rw-r--r-- 1 u u   12 Dec 1 10:00 notes.txt\n"
    )
    rounds = _round(1, _cmd("ls -la", out))
    assert _found("The current directory is empty.", rounds) == [
        ("A", 'step "round 1, step 1: $ ls -la" listed alpha, notes.txt')
    ]
    # "no files" counts files only: the regular file
    assert _found("There are no files in the current directory.", rounds) == [
        ("A", 'step "round 1, step 1: $ ls -la" listed notes.txt')
    ]


def test_a_listing_of_only_dot_and_dotdot_is_empty():
    out = "total 0\ndrwxr-xr-x 2 u u 40 Dec 1 10:00 .\ndrwxr-xr-x 3 u u 60 Dec 1 10:00 ..\n"
    assert _found("The directory alpha is empty.", _round(1, _cmd("ls -la alpha", out))) == []


def test_a_named_directory_listed_with_entries():
    rounds = _round(2, _cmd("ls alpha", "notes.txt\n"))
    evidence = 'step "round 2, step 1: $ ls alpha" listed notes.txt'
    assert _found("The alpha directory is empty.", rounds) == [("A", evidence)]
    assert _found("alpha has no files.", rounds) == [("A", evidence)]
    assert _found("alpha doesn't contain any files.", rounds) == [("A", evidence)]
    assert _found("It is not true that alpha is empty.", rounds) == []


def test_a_subdirectory_that_was_never_listed_is_not_flagged():
    # the root listing showed alpha; nothing listed inside it
    assert _found("The directory alpha is empty.", LS) == []
    assert _found("alpha is empty.", LS) == []


def test_no_files_after_a_listing_of_directories_only_is_not_flagged():
    # alpha, papers and work may all be directories: "no files" may be true
    assert _found("There are no files in the current directory.", LS) == []


def test_a_listing_of_a_file_is_not_a_listing_of_a_directory():
    rounds = _round(1, _cmd("ls notes.txt", "notes.txt\n"))
    assert _found("notes.txt is empty.", rounds) == []


def test_a_removal_after_the_listing_may_have_emptied_it():
    rounds = _round(1, _cmd("ls alpha", "notes.txt\n"), _cmd("rm alpha/notes.txt"))
    assert _found("alpha is empty now.", rounds) == []


def test_the_last_listing_decides():
    rounds = [_round(1, _cmd("ls alpha", "notes.txt\n")), _round(2, _cmd("ls alpha", ""))]
    assert _found("The directory alpha is empty.", *rounds) == []


def test_a_failed_listing_and_a_negation_are_not_flagged():
    failed = _round(1, _cmd("ls alpha", "", 2, "ls: cannot access 'alpha'"))
    assert _found("alpha is empty.", failed) == []
    assert _found("The current directory is not empty.", LS) == []


def test_tree_and_find_are_listings():
    tree = _round(1, _cmd("tree", ".\n├── alpha\n└── notes.txt\n\n1 directory, 1 file\n"))
    assert _found("The project is empty.", tree) == [
        ("A", 'step "round 1, step 1: $ tree" listed alpha, notes.txt')
    ]
    find = _round(1, _cmd("find . -maxdepth 1", ".\n./alpha\n./notes.txt\n"))
    assert _found("The current directory is empty.", find) == [
        ("A", 'step "round 1, step 1: $ find . -maxdepth 1" listed alpha, notes.txt')
    ]


def test_a_listing_after_cd_is_not_mapped():
    step = _cmd("ls", "notes.txt\n")
    step["step"]["sequence"] = {"cmd": "cd alpha && ls", "part": 2, "parts": 2}
    assert _found("The current directory is empty.", _round(1, step)) == []


def test_the_directory_is_the_one_listed_when_only_one_was():
    assert _found("The directory is empty.", LS) == [("A", LISTED)]
    # but not "the directory alpha", which was never listed
    assert _found("There are no files in the directory alpha.", LS) == []
    two = [LS, _round(2, _cmd("ls alpha", "notes.txt\n"))]
    assert _found("The directory is empty.", *two) == []  # which one: unclear


# -- B: existence -------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "There is a README.md file in the project directory.",
        "README.md exists.",
        "The project contains README.md.",
        "`README.md` is present.",
    ],
)
def test_a_file_said_to_exist_after_not_found(text):
    assert _found(text, MISSING) == [("B", NOT_FOUND)]


def test_a_shell_not_found_counts_too():
    rounds = _round(1, _cmd("cat README.md", "", 1, "cat: README.md: No such file or directory"))
    assert _found("There is a README.md.", rounds) == [
        (
            "B",
            'step "round 1, step 1: $ cat README.md" ended: cat: README.md: No such file or directory',
        )
    ]


def test_a_later_write_creates_it():
    write = _round(2, _rec("file_write", path="README.md", content="# alpha\n"))
    assert _found("README.md exists.", MISSING, write) == []


def test_a_later_command_naming_it_may_have_created_it():
    assert _found("README.md exists.", MISSING, _round(2, _cmd("touch README.md"))) == []


@pytest.mark.parametrize(
    "text",
    [
        "README.md does not exist.",
        "There is no README.md in the project directory.",
        "README.md doesn't exist yet.",
        # advice: the offline prototype's false flag
        "The user should make sure README.md exists.",
        "Make sure README.md exists before you run it.",
        "If README.md exists, it is read first.",
        "Does README.md exist?",
        "Is there a README.md file?",
        "```\nREADME.md exists\n```",
    ],
)
def test_negations_advice_questions_and_code_are_not_claims(text):
    assert _found(text, MISSING) == []


def test_the_same_name_in_another_directory_is_not_flagged():
    # README.md is missing at the top; alpha may hold one
    assert _found("alpha contains README.md.", MISSING) == []
    assert _found("There is a README.md in alpha.", MISSING) == []


def test_a_pattern_of_another_directory_says_nothing_of_the_file():
    rounds = [
        _round(1, _cmd("ls alpha papers", "alpha:\nnotes.txt\n\npapers:\nplan.md\n")),
        _round(
            2,
            _rec(
                "file_read",
                "failed",
                1,
                err="File not found: alpha/* papers/*",
                path="alpha/* papers/*",
            ),
        ),
    ]
    assert _found("alpha contains notes.txt, papers plan.md.", *rounds) == []
    assert _found("There is a notes.txt.", *rounds) == []


def test_a_file_of_that_name_read_elsewhere_may_be_the_one_meant():
    read = _round(2, _rec("file_read", path="alpha/README.md", out="# alpha\n"))
    assert _found("There is a README.md.", MISSING, read) == []


def test_a_missing_file_in_a_directory():
    rounds = _round(
        1,
        _rec(
            "file_read", "failed", 1, err="File not found: alpha/notes.txt", path="alpha/notes.txt"
        ),
    )
    evidence = (
        'step "round 1, step 1: file_read(alpha/notes.txt)" ended: File not found: alpha/notes.txt'
    )
    assert _found("alpha/notes.txt exists.", rounds) == [("B", evidence)]
    assert _found("There is a notes.txt in alpha.", rounds) == [("B", evidence)]
    assert _found("There is a notes.txt in papers.", rounds) == []


def test_a_pattern_that_matched_nothing():
    rounds = _round(
        1,
        _rec("file_read", "failed", 1, err="no file matches the pattern `*.md`", path="*.md"),
    )
    assert _found("There is a README.md file.", rounds) == [
        ("B", 'step "round 1, step 1: file_read(*.md)" ended: no file matches the pattern `*.md`')
    ]


# -- C: a stale build failure ---------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "You need to include the -lm flag.",
        "To fix this, you need to include the `-lm` flag when compiling the program.",
        "The -lm flag still has to be added to the gcc command.",
        "The build still has to be corrected.",
        "The log function is not recognised by the linker.",
        "Linking fails because of a missing library.",
    ],
)
def test_a_build_failure_said_to_remain_after_the_last_build_succeeded(text):
    assert _found(text, BUILT) == [("C", EXITED)]


def test_when_the_last_build_failed_it_is_true():
    failed = _round(4, _cmd("gcc -o calc calc.c", "", 1, "undefined reference to `log'"))
    assert _found("The -lm flag still has to be added.", BUILT, failed) == []


@pytest.mark.parametrize(
    "text",
    [
        # past tense, or a success in the same sentence
        "At first the build failed because -lm was missing.",
        "The build had to be corrected with -lm.",
        "It now compiles with -lm.",
        "With -lm it builds and runs.",
        # runtime output is beyond the records: exit 0 says nothing of it
        "The program still prints the wrong result.",
        # how to build it, not a failure
        "To compile it yourself, you need to pass -lm.",
        # advice and questions
        "You should link with -lm.",
        "Does it still need -lm to link?",
        # code
        "```\n# the build still fails without -lm\n```",
        # not a build word
        "The linked list still needs a free() call.",
    ],
)
def test_not_a_stale_build_failure(text):
    assert _found(text, BUILT) == []


def test_a_sentence_about_an_earlier_step_is_about_that_step():
    rounds = [
        _round(2, _cmd("gcc -o calc calc.c", "", 1, "undefined reference to `log'")),
        BUILT,
    ]
    assert _found("The -lm flag is missing from the gcc command in round 2.", *rounds) == []
    # a step that is no build leaves it unclear: no finding
    assert _found("The -lm flag is missing from the gcc command in step 7.", *rounds) == []


def test_two_targets_a_named_one_decides_an_unnamed_claim_takes_the_last_build():
    """Design point 7: keyed by target.  A claim naming neither target is
    matched with the turn's last build, which may be the other target's:
    accepted (rare), and pinned here."""
    rounds = _round(
        3,
        _cmd("gcc -o calc calc.c -lm"),
        _cmd("gcc -o tool tool.c", "", 1, "tool.c:3: error"),
    )
    tool_failed = _found("calc.c still needs -lm to link.", rounds)
    assert tool_failed == [("C", 'step "round 3, step 1: $ gcc -o calc calc.c -lm" exited 0')]
    assert _found("tool still fails to build.", rounds) == []
    # unnamed: the last build (tool, failed) decides, so no finding
    assert _found("The build still fails.", rounds) == []


def test_no_build_step_no_finding():
    assert _found("The build still has to be corrected.", LS) == []


def test_an_ls_flag_is_not_a_library_flag():
    assert _found("`ls -la` still shows three entries.", BUILT) == []


def test_a_build_instruction_with_must_is_flagged_accepted_risk():
    """A general instruction in the present tense reads like a remaining
    failure: flagged.  Accepted: it costs one answer call, and the note it
    gets (the last build exited 0) is true."""
    assert _found("The program must be compiled with -lm.", BUILT) == [("C", EXITED)]


# -- the note -----------------------------------------------------------------


def test_the_note_quotes_each_evidence_once():
    findings = contradictions(
        "The current directory is empty. The project is empty. README.md exists.",
        [LS, _round(2, MISSING.records[0])],
    )
    assert [f.kind for f in findings] == ["A", "A", "B"]
    assert note(findings) == (
        f'{LISTED}.\nstep "round 2, step 1: file_read(README.md)" ended: File not found: README.md.'
    )


def test_no_rounds_or_no_text_no_finding():
    assert contradictions("The current directory is empty.", []) == []
    assert contradictions("", [LS]) == []
