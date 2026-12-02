"""
tests/test_globbing.py

Glob patterns in command steps are expanded like a POSIX shell would,
without a shell (codebud/globbing.py), once, right before the step runs;
every security consumer -- the allow-list, the catastrophic backstop, the
full-auto policy, the registered checks (an engagement's scope guard),
the evidence recorder -- judges the expanded argv, and the sandbox runs
that same argv.
"""

import shlex

import pytest

from codebud import globbing, safety
from codebud.executor import Executor
from codebud.safety import POWERFUL_REASON, SafetyEngine


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A working directory with directories, files and dotfiles."""
    root = tmp_path / "proj"
    root.mkdir()
    for name in ("alpha", "papers", "work", ".hidden", "my dir"):
        (root / name).mkdir()
    for name in ("b.c", "a.c", ".x.c", "notes.txt"):
        (root / name).touch()
    (root / "my dir" / "in.txt").touch()
    monkeypatch.chdir(root)
    return root


@pytest.fixture(autouse=True)
def clean_hooks(monkeypatch):
    monkeypatch.setattr(safety, "_STEP_CHECKS", [])
    monkeypatch.setattr(safety, "_STEP_NOTICES", [])
    monkeypatch.setattr(safety, "_STEP_RECORDERS", [])


def cmd(text):
    return {"id": "step_1", "description": "d", "tool": "command", "args": {"cmd": text}}


# --- semantics ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, argv",
    [
        ("ls -d */", ["ls", "-d", "alpha/", "my dir/", "papers/", "work/"]),
        ("ls *.c", ["ls", "a.c", "b.c"]),  # sorted, no dotfile
        ("ls .*.c", ["ls", ".x.c"]),  # a leading dot matches dotfiles
        ("ls [ab]*", ["ls", "a.c", "alpha", "b.c"]),
        ("ls ?.c", ["ls", "a.c", "b.c"]),
        ("ls **", ["ls", "a.c", "alpha", "b.c", "my dir", "notes.txt", "papers", "work"]),
        ("ls '*.c'", ["ls", "*.c"]),  # quoted: literal
        ('ls "*.c"', ["ls", "*.c"]),
        ("ls \\*.c", ["ls", "*.c"]),  # escaped: literal
        ("ls '*'.c", ["ls", "*.c"]),  # the quoted part is literal
        ('ls "my dir"/*', ["ls", "my dir/in.txt"]),  # the unquoted part expands
        ("ls *.none", ["ls", "*.none"]),  # no match: as written
        ("ls ~/*.none {a,b}.c $HOME", ["ls", "~/*.none", "{a,b}.c", "$HOME"]),
        ("echo hello", ["echo", "hello"]),
        ("echo ''", ["echo", ""]),
    ],
)
def test_expansion_semantics(tree, text, argv):
    assert globbing.expand_argv(text) == argv
    assert shlex.split(globbing.expand_command(text)) == argv


def test_absolute_patterns_expand_to_absolute_paths(tree, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "k.txt").touch()
    assert globbing.expand_argv(f"cat {tmp_path}/out/*.txt") == ["cat", f"{tmp_path}/out/k.txt"]


def test_secrets_hidden_from_steps_are_not_listed(tree, tmp_path, monkeypatch):
    """The expansion runs outside the step's isolation; it must not hand
    the step the names inside ~/.ssh, which the step cannot see."""
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_ed25519").touch()
    (home / "notes.md").touch()
    monkeypatch.setenv("HOME", str(home))
    assert globbing.expand_argv(f"ls {home}/.ssh/*") == ["ls", f"{home}/.ssh/*"]
    assert globbing.expand_argv(f"ls -d {home}/.*") == ["ls", "-d", f"{home}/.ssh"]
    assert globbing.expand_argv(f"ls {home}/*") == ["ls", f"{home}/notes.md"]


def test_unchanged_commands_keep_their_text(tree):
    for text in ("ls '*.c'", "ls *.none", "grep -n 'a b' x", "ls *.c | wc -l", "ls 'open"):
        assert globbing.expand_command(text) == text


def test_shell_syntax_is_not_expanded(tree):
    """Refused as written, not turned into a quoted '|' argument."""
    step = cmd("ls *.c | wc -l")
    assert globbing.expand_step(step) is step
    engine = SafetyEngine()
    ok, reason = engine.may_execute(step)
    assert not ok and "without a shell" in reason


def test_expanding_twice_changes_nothing(tree):
    (tree / "[odd]*?").touch()
    once = globbing.expand_command("ls *")
    assert globbing.expand_command(once) == once
    step = globbing.expand_step(cmd("ls *"))
    assert globbing.expand_step(step) is step


def test_file_names_with_shell_characters_stay_words(tree):
    for name in ("$(reboot)", "a;b", "x|y", "`id`", "it's"):
        (tree / name).touch()
    expanded = globbing.expand_command("ls *")
    assert safety.shell_syntax_reason(expanded) is None
    assert {"$(reboot)", "a;b", "x|y", "`id`", "it's"} <= set(shlex.split(expanded))


def test_the_expansion_count_is_capped(tree, monkeypatch):
    monkeypatch.setattr(globbing, "MAX_WORDS", 3)
    with pytest.raises(globbing.GlobError, match="more than 3 words"):
        globbing.expand_argv("ls *")
    ok, reason = SafetyEngine().may_execute(cmd("ls *"))
    assert not ok and "more than 3 words" in reason


def test_a_capped_expansion_is_refused_by_the_executor(tree, monkeypatch):
    monkeypatch.setattr(globbing, "MAX_WORDS", 3)
    ran, recorded = [], []
    safety.add_step_recorder(lambda event, step, result: recorded.append((event, result)))
    result = _executor(SafetyEngine(), ran).execute_plan({"plan": [cmd("ls *")]})
    assert result["status"] == "step_refused" and "more than 3 words" in result["error"]
    assert ran == [] and recorded[0][0] == "refused"


# --- display ----------------------------------------------------------------------------


def test_the_display_shows_pattern_and_expansion(tree):
    from codebud.cli.display import step_target

    step = globbing.expand_step(cmd("ls -d */"))
    assert step_target(step) == "ls -d */  ->  ls -d alpha/ 'my dir/' papers/ work/"
    assert step_target(cmd("ls -d */")) == "ls -d */"  # the plan: as written
    assert globbing.shown(cmd("ls")) is None


def test_the_display_of_a_huge_expansion_is_cut(tree):
    for i in range(200):
        (tree / f"file{i:03}.log").touch()
    shown = globbing.shown(globbing.expand_step(cmd("rm *.log")))
    assert shown.startswith("rm *.log  ->  rm file000.log")
    assert shown.endswith("... (201 words)") and len(shown) < globbing.SHOWN_CHARS + 50


# --- every consumer judges the expanded argv ---------------------------------------------


def _executor(engine, ran):
    class Tool:
        def run(self, args):
            ran.append(args["cmd"])
            return {"stdout": "", "stderr": "", "returncode": 0}

    class Registry:
        def get(self, name):
            return Tool()

    class Memory:
        def add_snapshot(self, step, result):
            pass

    return Executor(Registry(), object(), Memory(), safety=engine)


def _full_auto():
    engine = SafetyEngine()
    engine.mode = "full-auto"
    engine.begin_turn("clean up the logs")
    return engine


def test_full_auto_soft_denies_a_glob_over_pre_existing_files(tree):
    (tree / "a.log").touch()
    (tree / "b.log").touch()
    engine, ran = _full_auto(), []
    step = cmd("rm *.log")
    assert engine.validate_step(step)  # planning judges the pattern
    ok, reason = engine.may_execute(step)
    assert not ok and "Irreversible Local Destruction" in reason
    result = _executor(engine, ran).execute_plan({"plan": [step]})
    assert result["status"] == "step_refused" and ran == []


def test_full_auto_runs_a_glob_that_matches_nothing(tree):
    engine, ran = _full_auto(), []
    result = _executor(engine, ran).execute_plan({"plan": [cmd("rm *.log")]})
    assert result["status"] == "ok" and ran == ["rm *.log"]


def test_an_approval_covers_only_the_expansion_it_saw(tree):
    (tree / "a.log").touch()
    engine = _full_auto()
    step = cmd("rm *.log")
    engine.approve(step)
    assert engine.may_execute(step) == (True, "")
    (tree / "b.log").touch()  # the pattern now reaches another file
    ok, reason = engine.may_execute(step)
    assert not ok and "Irreversible Local Destruction" in reason


def test_a_glob_reaching_outside_the_project_is_judged_by_its_paths(tree, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "keep.txt").write_text("x")
    engine = _full_auto()
    ok, reason = engine.may_execute(cmd(f"rm {outside}/*.txt"))
    assert not ok and str(outside / "keep.txt") in reason


def test_the_catastrophic_backstop_sees_the_expansion(tree):
    """rm -rf /* is not "/" as written; expanded, it names /bin, /etc..."""
    for mode in ("ask", "full-auto"):
        engine = SafetyEngine()
        engine.mode = mode
        ok, reason = engine.may_execute(cmd("rm -rf /*"))
        assert not ok and "would recursively delete" in reason


def test_the_allow_list_judges_the_expanded_arguments(tree):
    """find * is fine as written; a file named -delete makes it find -delete."""
    (tree / "-delete").touch()
    engine = SafetyEngine()
    engine.mode = "ask"
    engine.harmless_commands = ["find", "ls"]
    engine.powerful_commands = []
    assert engine.validate_step(cmd("find *"))
    ok, reason = engine.may_execute(cmd("find *"))
    assert not ok and "-delete is never allowed" in reason


def test_confirmation_sees_the_expanded_command(tree):
    (tree / "push").touch()
    engine = SafetyEngine()
    engine.mode = "auto"
    engine.harmless_commands = ["git status"]
    engine.powerful_commands = ["git push"]
    step = cmd("git pu*")
    assert engine.is_powerful(step)
    assert engine.confirmation_reason(step) == POWERFUL_REASON
    assert not engine.is_harmless(cmd("git stat*"))  # no such file: as written


def test_registered_checks_and_recorders_see_the_expansion(tree):
    checked, recorded, ran = [], [], []
    safety.add_step_check(lambda step: checked.append(step["args"]["cmd"]) or None)
    safety.add_step_recorder(lambda event, step, result: recorded.append((event, step)))
    engine = SafetyEngine()
    engine.mode = "ask"
    engine.harmless_commands = ["ls"]
    result = _executor(engine, ran).execute_plan({"plan": [cmd("ls *.c")]})
    assert result["status"] == "ok"
    assert ran == ["ls a.c b.c"] and checked == ["ls a.c b.c"]
    assert [e for e, _ in recorded] == ["start", "done"]
    for _event, step in recorded:
        assert step["args"]["cmd"] == "ls a.c b.c" and step["expanded_from"] == "ls *.c"


def test_the_sandbox_runs_the_expanded_argv(tree):
    from codebud.sandbox import Sandbox
    from codebud.tools.tool_registry import ToolRegistry

    engine = SafetyEngine()
    engine.mode = "ask"
    engine.harmless_commands = ["ls"]

    class Memory:
        def add_snapshot(self, step, result):
            pass

    sandbox = Sandbox(timeout=30)
    executor = Executor(ToolRegistry(sandbox), sandbox, Memory(), safety=engine)
    result = executor.execute_plan({"plan": [cmd("ls -d */")]})
    assert result["status"] == "ok", result
    out = result["results"]["step_1"]["stdout"].split("\n")
    assert out[:4] == ["alpha/", "my dir/", "papers/", "work/"]


def test_run_steps_shows_asks_about_and_runs_the_same_expansion(tree, monkeypatch, capsys):
    from codebud.cli.steps import run_steps

    (tree / "a.log").touch()
    engine, ran = _full_auto(), []
    answers = ["y"]
    monkeypatch.setattr("builtins.input", lambda prompt="": answers.pop(0))

    class Agent:
        safety = engine
        executor = _executor(engine, ran)

        def get_mode(self):
            return "full-auto"

        def is_powerful(self, step):
            return engine.is_powerful(step)

        def is_harmless(self, step):
            return engine.is_harmless(step)

        def confirmation_reason(self, step):
            return engine.confirmation_reason(step)

        def soft_denial(self, step):
            return engine.soft_denial(step)

        def approve_step(self, step):
            engine.approve(step)

    outcome = run_steps(Agent(), [cmd("rm *.log")], "full-auto", ask_soft=True)
    assert outcome.records[0]["status"] == "ok" and ran == ["rm a.log"]
    assert "rm *.log  ->  rm a.log" in capsys.readouterr().err
