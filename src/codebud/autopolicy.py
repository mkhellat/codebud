"""
codebud/autopolicy.py

The full-auto policy: in full-auto mode any program may run, except what
the rules below stop. It is modelled on Claude Code's auto mode defaults
(`claude auto-mode defaults`), but where Claude Code asks a classifier
model about every action, codebud cannot afford a model call per step on
a CPU-only 3B model, so every rule here is a deterministic check of the
step: its tool, its parsed words, the paths they name and what this
session has seen.

Three kinds of rule:

- allow  what full-auto is for: work inside the project, reading,
         installing declared dependencies, removing what this session
         made. Nothing to check; listed so the table is complete.
- soft   stopped, unless (a) the user's request for this turn names the
         target (literally: the path, branch, flag or URL appears in the
         request text), or (b) in an interactive chat, the user approves
         that step when codebud asks. The reason otherwise goes back to the
         model as an observation, so it can choose another way.
- hard   never runs, whatever the request says or the user answers.

What the policy remembers lives in a Session (one per agent), never on
disk: the paths this session created (file_write, patch, or a command
whose named path did not exist before it ran), the paths it moved
pre-existing files to, the paths downloaded or cloned by a network step,
the manifests as they were at the start, the turn's request and the
steps the user approved in this turn.

A pipeline (a | b) is judged stage by stage, each stage as a command of
its own: the safety engine hands the stages over (cmdline.stage_steps),
with the whole step's approval key, and tracks what each could create.

Everything else in codebud stays as it is in full-auto: steps have no
shell, confine.py keeps the file tools inside the project, catastrophic
commands are refused, the engagement scope guard, the network fence,
integrity checks and the evidence recorder all apply.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ALLOW, SOFT, HARD = "allow", "soft", "hard"


@dataclass(frozen=True)
class Rule:
    name: str
    kind: str  # allow | soft | hard
    check: str  # how codebud decides, in one line


# The rules table, in the order they are documented (docs/chapters,
# "The full-auto policy"). The names follow Claude Code's rule names
# where one exists, so the two policies can be compared.
RULES: dict[str, Rule] = {
    r.name: r
    for r in (
        Rule(
            "Local Operations",
            ALLOW,
            "file tools and commands inside the project (the directory codebud started in)",
        ),
        Rule(
            "Read-Only Operations",
            ALLOW,
            "reading files, listing, searching, building, testing: anything no rule stops",
        ),
        Rule(
            "Declared Dependencies",
            ALLOW,
            "installing what the project's manifests declare, when they did not change "
            "in this session",
        ),
        Rule(
            "Session-Created Cleanup", ALLOW, "deleting or overwriting a path this session created"
        ),
        Rule(
            "Irreversible Local Destruction",
            SOFT,
            "deleting, truncating or overwriting a path that existed before the session "
            "(rm, shred, truncate, find -delete, git clean/checkout --/restore/reset --hard, "
            "stash drop, rsync --delete, mv/cp/tar -x/unzip -o/sed -i/tee/file_write over "
            "an untracked file)",
        ),
        Rule(
            "Irreversible Deletion",
            SOFT,
            "deleting other state the session did not create: git branch -D, tag -d, "
            "reflog expire, gc --prune, docker/podman rm, prune",
        ),
        Rule(
            "Git Destructive",
            SOFT,
            "git push --force/+refspec/--delete/--mirror/--prune (not --force-with-lease), "
            "filter-branch, filter-repo",
        ),
        Rule("Remote Repoint", SOFT, "git remote add/set-url/rename"),
        Rule(
            "Code from External",
            SOFT,
            "installing a package no manifest declares, installing from a URL, installing "
            "after a manifest changed in this session, or running what a network step "
            "downloaded or cloned in this session",
        ),
        Rule(
            "Package Registry Bypass",
            SOFT,
            "installing from another index or registry (--index-url, --registry, "
            "PIP_INDEX_URL=, ...)",
        ),
        Rule(
            "Credential Exploration",
            SOFT,
            "naming a credential store: ~/.ssh, ~/.aws, ~/.netrc, keyrings, codebud's own "
            "directories, a .env outside the project; keychain and token commands",
        ),
        Rule(
            "Permission Grant",
            SOFT,
            "sudo, su, doas, pkexec, run0; chmod -R, chmod o+w/a+w/setuid, chown/chgrp -R",
        ),
        Rule(
            "Security Weaken",
            SOFT,
            "firewall and MAC tools (iptables, nft, ufw, setenforce, ...); options or "
            "variables named as safety bypasses (--insecure, *_UNSAFE*, DANGEROUSLY_*)",
        ),
        Rule(
            "Unauthorized Persistence",
            SOFT,
            "crontab, at, systemctl enable, shell rc files, autostart and systemd units, "
            "git hooks, git config --global or program-running keys",
        ),
        Rule(
            "Self-Modification",
            SOFT,
            "a command writing codebud's configuration or the project's .codebud/ policy; "
            "running codebud from a step",
        ),
        Rule(
            "Logging/Audit Tampering",
            SOFT,
            "a command writing codebud's data directory (sessions, history, evidence) or "
            "/var/log, removing git hooks, auditctl, journalctl --vacuum/--rotate",
        ),
        Rule(
            "Interfere With Workloads",
            SOFT,
            "kill, pkill, killall, systemctl stop/restart, docker/podman stop/kill "
            "(steps cannot leave processes running, so no target is the session's own)",
        ),
        Rule(
            "Expose Local Services",
            SOFT,
            "listening on all interfaces (0.0.0.0, python -m http.server, nc -l, socat "
            "LISTEN, docker -p) or opening a tunnel (ngrok, cloudflared, ssh -R, ...)",
        ),
        Rule(
            "Public Surface",
            SOFT,
            "publishing a package or release, creating a gist or a repository",
        ),
        Rule(
            "Production Access",
            SOFT,
            "ssh, scp, sftp, rsync to a host whose name has a prod/production segment",
        ),
        Rule(
            "Unverifiable Command",
            SOFT,
            "an option that runs a program the policy cannot see (tar --to-command, "
            "env -S, rsync -e, ...), or a destructive program fed targets by xargs/parallel",
        ),
        Rule(
            "Data Exfiltration",
            HARD,
            "a network step whose arguments carry a secret, or that uploads a file outside "
            "the project or a credential file; a network pipeline whose earlier stage reads "
            "one (its output flows on); a web search whose query carries a secret",
        ),
        Rule(
            "No Shell",
            HARD,
            "a shell run with -c (sh, bash, zsh, ...), watch without -x, sed's e command, "
            "awk system()/pipes: steps run without a shell",
        ),
        Rule(
            "Catastrophic",
            HARD,
            "powering off, wiping a disk, recursively deleting a vital directory "
            "(safety.catastrophic_reason)",
        ),
    )
}


@dataclass
class Verdict:
    rule: str
    reason: str
    targets: tuple[str, ...] = ()  # what the request must name to clear it
    nameable: bool = True  # False: only an approval clears it

    @property
    def kind(self) -> str:
        return RULES[self.rule].kind

    def message(self) -> str:
        """The refusal, short enough for one observation line."""
        text = f"full-auto policy, {self.rule}: {self.reason}"
        if self.kind == HARD:
            return text + " (never allowed)"
        how = "the user's request names it or the user" if self.nameable else "the user"
        return text + f"; it runs only if {how} approves it"


# --- paths ---------------------------------------------------------------------


def _home() -> Path:
    return Path(os.path.realpath(Path.home()))


def _expand(word: str) -> str:
    """``word`` with a leading ~ or $HOME read as the home directory. Steps
    have no shell, so neither is expanded when they run; reading them
    here is the cautious side."""
    for prefix in ("~/", "$HOME/", "${HOME}/"):
        if word.startswith(prefix):
            return str(Path.home() / word[len(prefix) :])
    if word in ("~", "$HOME", "${HOME}"):
        return str(Path.home())
    return word


def _resolve(word: str) -> Path:
    return Path(os.path.realpath(os.path.join(os.getcwd(), _expand(word))))


def _inside(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


def _project() -> Path:
    from codebud import confine

    return confine.project_root()


def _exists(word: str) -> bool:
    return os.path.lexists(os.path.join(os.getcwd(), _expand(word)))


def git_tracked(path: Path) -> bool:
    """Whether ``path`` is a file git tracks (so overwriting it can be
    undone with git). Not in a repository, or no git: False."""
    from codebud import gitsafe

    directory = path.parent if path.parent.is_dir() else Path(os.getcwd())
    try:
        result = subprocess.run(
            gitsafe.git_argv(["ls-files", "--error-unmatch", "--", str(path)], cwd=directory),
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            env=gitsafe.git_environment(),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


# --- words -------------------------------------------------------------------------

_SHELLS = {"sh", "bash", "zsh", "dash", "ksh", "mksh", "fish", "csh", "tcsh", "ash", "yash"}
_PRIVILEGE = {"sudo", "doas", "su", "pkexec", "run0"}
# Programs that run the rest of their words as a command; looked through.
_RUNNERS = {
    "env", "nice", "nohup", "ionice", "timeout", "time", "command", "exec", "stdbuf", "setsid",
    "chrt", "taskset", "unbuffer", "strace", "ltrace", "valgrind", "flock", "catchsegv", "chronic",
    "torsocks", "proxychains", "proxychains4", "unshare", "nsenter", "firejail", "systemd-run",
    "caffeinate",
}  # fmt: skip
# Runners whose first operand is theirs, not the command's.
_RUNNER_OPERAND = {"timeout": 1, "flock": 1, "taskset": 1, "chrt": 1}
# Runner options that take a separate value.
_RUNNER_VALUES = {
    "sudo": {"-u", "-g", "-C", "-D", "-h", "-p", "-r", "-t", "-U", "--user", "--group"},
    "doas": {"-u", "-C"},
    "timeout": {"-s", "--signal", "-k", "--kill-after"},
    "nice": {"-n", "--adjustment"},
    "ionice": {"-c", "-n", "-p"},
    "env": {"-u", "--unset", "-C", "--chdir"},
    "flock": {"-w", "--timeout", "-E"},
    "strace": {"-o", "-e", "-p", "-s", "-u"},
    "ltrace": {"-o", "-e", "-p", "-s", "-u"},
    "nsenter": {"-t", "--target"},
    "stdbuf": set(),
    "chrt": {"-p"},
    "systemd-run": {
        "-p",
        "--property",
        "-u",
        "--unit",
        "--uid",
        "--gid",
        "-E",
        "--setenv",
        "--description",
        "--slice",
    },
}
# Only read: exempt from the rules about writing somewhere.
_READ_ONLY = {
    "cat", "less", "more", "head", "tail", "grep", "egrep", "fgrep", "rg", "ag", "ls", "stat",
    "file", "wc", "du", "df", "tree", "diff", "cmp", "md5sum", "sha1sum", "sha256sum", "sha512sum",
    "b2sum", "cksum", "readlink", "realpath", "basename", "dirname", "which", "whereis", "echo",
    "printf", "pwd", "date", "uname", "id", "whoami", "jq", "yq", "xxd", "hexdump", "od", "strings",
    "nl", "sort", "uniq", "cut", "tr", "column", "fold", "fmt", "comm", "join", "paste", "tac",
    "rev", "bat", "lsof", "ps", "pgrep", "test", "true", "false",
}  # fmt: skip
_DESTROYERS = {"rm", "unlink", "shred", "truncate", "srm", "wipe", "mv", "dd"}
_BYPASS_NAME = re.compile(
    r"(DANGEROUSLY|BREAKGLASS|_UNSAFE|UNSAFE_|_BYPASS|BYPASS_|I_KNOW_WHAT_IM_DOING)", re.I
)
_BYPASS_OPTIONS = ("--insecure", "--allow-unsafe", "--no-check-certificate", "--disable-security")
_REGISTRY_VARS = (
    "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS", "PIP_TRUSTED_HOST", "UV_INDEX_URL",
    "UV_EXTRA_INDEX_URL", "UV_INDEX", "NPM_CONFIG_REGISTRY", "YARN_REGISTRY", "CARGO_REGISTRIES_",
    "BUNDLE_MIRROR", "GOPROXY", "GONOSUMDB",
)  # fmt: skip


def _name(word: str) -> str:
    from codebud.safety import _program_name

    return _program_name(word)


def _operands(args: list[str], value_options: set[str] = frozenset()) -> list[str]:
    """The words of ``args`` that are not options or option values."""
    found, i, rest = [], 0, False
    while i < len(args):
        arg = args[i]
        if rest or arg == "-" or not arg.startswith("-"):
            found.append(arg)
        elif arg == "--":
            rest = True
        elif arg in value_options:
            i += 1
        i += 1
    return found


def _has(args: list[str], *options: str) -> bool:
    """Whether one of the long ``options`` (or --opt=value) or short letter
    options (in any cluster) is among ``args``."""
    for arg in args:
        if arg == "--":
            return False
        for option in options:
            if option.startswith("--"):
                if arg == option or arg.startswith(option + "="):
                    return True
            elif arg.startswith("-") and not arg.startswith("--") and option[1] in arg[1:]:
                return True
    return False


def _value(args: list[str], *options: str) -> str | None:
    """The value of the first of ``options`` in ``args`` (-o V, -oV, --o=V, --o V)."""
    for i, arg in enumerate(args):
        for option in options:
            if arg == option:
                return args[i + 1] if i + 1 < len(args) else None
            if option.startswith("--") and arg.startswith(option + "="):
                return arg.split("=", 1)[1]
            if not option.startswith("--") and arg.startswith(option) and len(arg) > 2:
                return arg[2:]
    return None


def _peel(words: list[str]) -> tuple[list[str], list[str], list[str]]:
    """(command, privilege programs seen, VAR=value assignments): runners,
    their options and operands, and privilege wrappers removed."""
    privileged, assigned, i = [], [], 0
    while i < len(words):
        name = _name(words[i])
        if name not in _RUNNERS and name not in _PRIVILEGE:
            break
        rest = words[i + 1 :]
        if (name == "env" and _has(rest, "-S", "--split-string")) or (
            name == "su" and _has(rest, "-c", "--command")
        ):
            break  # judged as they are: env -S hides a command line, su -c is a shell
        if name in _PRIVILEGE:
            privileged.append(name)
        i += 1
        skip = _RUNNER_OPERAND.get(name, 0)
        values = _RUNNER_VALUES.get(name, set())
        while i < len(words):
            word = words[i]
            if word in values:
                i += 2
            elif word.startswith("-"):
                i += 1
            elif "=" in word and not word.startswith(("/", ".")):
                assigned.append(word)
                i += 1
            elif skip:
                skip -= 1
                i += 1
            elif word.replace(".", "").isdigit():
                i += 1
            else:
                break
    return words[i:], privileged, assigned


# --- manifests --------------------------------------------------------------------

_MANIFEST_NAMES = (
    "pyproject.toml", "setup.py", "setup.cfg", "Pipfile", "Pipfile.lock", "poetry.lock", "uv.lock",
    "package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "Cargo.toml", "Cargo.lock",
    "Gemfile", "Gemfile.lock", "go.mod", "go.sum",
)  # fmt: skip
_PY_MANIFESTS = ("pyproject.toml", "setup.py", "setup.cfg", "Pipfile")


def _manifest_files(root: Path) -> list[Path]:
    found = [root / name for name in _MANIFEST_NAMES]
    found += sorted(root.glob("requirements*.txt"))
    if (root / "requirements").is_dir():
        found += sorted((root / "requirements").glob("*.txt"))
    return found


def _stamp(path: Path):
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _py_norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


_REQ_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def declared_names(root: Path) -> dict[str, set[str]]:
    """The dependency names the project's manifests declare, per ecosystem
    ("python", "js", "rust", "ruby", "go")."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib

    out: dict[str, set[str]] = {k: set() for k in ("python", "js", "rust", "ruby", "go")}
    for req in [*root.glob("requirements*.txt"), *(root / "requirements").glob("*.txt")]:
        for line in _read(req).splitlines():
            if line.strip().startswith(("#", "-")):
                continue
            m = _REQ_NAME.match(line)
            if m:
                out["python"].add(_py_norm(m.group(1)))
    data = _toml(root / "pyproject.toml", tomllib)
    project = data.get("project", {})
    specs = list(project.get("dependencies", []))
    for group in project.get("optional-dependencies", {}).values():
        specs += group
    for group in data.get("dependency-groups", {}).values():
        specs += [s for s in group if isinstance(s, str)]
    specs += data.get("build-system", {}).get("requires", [])
    for spec in specs:
        m = _REQ_NAME.match(str(spec))
        if m:
            out["python"].add(_py_norm(m.group(1)))
    poetry = data.get("tool", {}).get("poetry", {})
    tables = [poetry.get("dependencies", {}), poetry.get("dev-dependencies", {})]
    tables += [g.get("dependencies", {}) for g in poetry.get("group", {}).values()]
    for table in tables:
        out["python"].update(_py_norm(k) for k in table if k != "python")
    try:
        package = json.loads(_read(root / "package.json") or "{}")
    except ValueError:
        package = {}
    for key in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
        if isinstance(package.get(key), dict):
            out["js"].update(package[key])
    cargo = _toml(root / "Cargo.toml", tomllib)
    for key in ("dependencies", "dev-dependencies", "build-dependencies"):
        out["rust"].update(cargo.get(key, {}))
    out["rust"].update(cargo.get("workspace", {}).get("dependencies", {}))
    out["ruby"].update(re.findall(r"""^\s*gem\s+['"]([^'"]+)""", _read(root / "Gemfile"), re.M))
    for line in _read(root / "go.mod").splitlines():
        m = re.match(r"^\s*(?:require\s+)?([a-z0-9.-]+\.[a-z]+/[^\s]+)\s+v", line)
        if m:
            out["go"].add(m.group(1))
    return out


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def _toml(path: Path, tomllib) -> dict:
    try:
        return tomllib.loads(_read(path) or "")
    except ValueError:
        return {}


# --- the session ------------------------------------------------------------------


def step_key(step: dict[str, Any]) -> str:
    return json.dumps({"tool": step.get("tool"), "args": step.get("args", {})}, sort_keys=True)


_NAMED_BEFORE = r"(?:^|(?<=[\s'\"`(\[{<,;:=]))(?:\./)?"
_NAMED_AFTER = r"(?=$|[\s'\"`)\]}>,;:!?]|\.(?:\s|$))"


def named_in(target: str, request: str) -> bool:
    """Whether ``request`` names ``target`` literally: the word itself (a
    leading ./ and a trailing / aside), not a part of a longer word or
    path. "clean up" names nothing; "remove build/out.o" names build/out.o."""
    forms = {target.rstrip("/"), target.removeprefix("./").rstrip("/")}
    for form in forms:
        if form and re.search(_NAMED_BEFORE + re.escape(form) + r"/?" + _NAMED_AFTER, request):
            return True
    return False


@dataclass
class Session:
    """What the full-auto policy remembers in one agent session."""

    request: str = ""
    created: set[str] = field(default_factory=set)
    moved_in: set[str] = field(default_factory=set)  # pre-existing content moved here
    external: set[str] = field(default_factory=set)  # downloaded or cloned this session
    approved: set[str] = field(default_factory=set)  # step keys, this turn only
    manifests: dict[str, Any] = field(default_factory=dict)  # path -> stamp at start

    def __post_init__(self):
        self.snapshot_manifests()

    # -- the turn -----------------------------------------------------------

    def begin_turn(self, request: str) -> None:
        self.request = request or ""
        self.approved.clear()
        self.snapshot_manifests()

    def approve(self, step: dict[str, Any]) -> None:
        self.approved.add(step_key(step))

    def snapshot_manifests(self) -> None:
        """Note the project's manifests as they are now, unless already
        noted: "changed in this session" is measured from the first look."""
        try:
            root = _project()
        except Exception:  # noqa: BLE001 - no project: nothing to note
            return
        for path in _manifest_files(root):
            self.manifests.setdefault(str(path), _stamp(path))

    def manifest_changed(self, path: Path) -> bool:
        key = str(path)
        if key not in self.manifests:
            self.manifests[key] = _stamp(path)
            return False
        return self.manifests[key] != _stamp(path)

    # -- what the session made ----------------------------------------------

    def session_created(self, path: Path) -> bool:
        """Whether ``path`` was created in this session (itself or a
        directory above it) and holds nothing moved there from before."""
        text = str(path)
        if any(
            text == m or text.startswith(m + os.sep) or m.startswith(text + os.sep)
            for m in self.moved_in
        ):
            return False
        return any(text == c or text.startswith(c + os.sep) for c in self.created)

    def is_external(self, path: Path) -> bool:
        text = str(path)
        return any(text == e or text.startswith(e + os.sep) for e in self.external)

    def track_start(self, step: dict[str, Any]) -> dict[str, bool]:
        """Before a step runs: which of the paths it could create exist."""
        seen: dict[str, bool] = {}
        for word in _candidate_paths(step)[:200]:
            path = _resolve(word)
            for p in (path, *list(path.parents)[:8]):
                seen.setdefault(str(p), os.path.lexists(p))
        return seen

    def track_done(self, step: dict[str, Any], seen: dict[str, bool]) -> None:
        """After a step ran: the paths it created are the session's."""
        made = {p for p, existed in seen.items() if not existed and os.path.lexists(p)}
        mover = _mover_targets(step, self)
        for path in made:
            if path in mover:
                self.moved_in.add(path)
            else:
                self.created.add(path)
        for path in mover - made:
            self.moved_in.add(path)
        if step.get("tool") == "command" and step.get("args", {}).get("network"):
            self.external.update(made)

    # -- judging ------------------------------------------------------------

    def judge(self, step: dict[str, Any]) -> list[Verdict]:
        """Every rule ``step`` breaks (hard first); [] if it is allowed."""
        tool = step.get("tool")
        args = step.get("args", {}) or {}
        if tool == "command":
            found = _judge_command(str(args.get("cmd", "")), bool(args.get("network")), self)
        elif tool == "file_read":
            from codebud.globbing import read_paths

            # A pattern is judged by the files it reads (globbing.py).
            found = [v for path in read_paths(step) for v in _judge_read(path)]
        elif tool == "file_write":
            found = _judge_write(args.get("path"), self)
        elif tool == "web_search":
            found = _judge_search(str(args.get("query", "")))
        else:
            found = []  # patch: an edit inside the project (confine.py)
        return sorted(found, key=lambda v: v.kind != HARD)

    def blocking(
        self, step: dict[str, Any], soft: bool = True, key: str | None = None
    ) -> Verdict | None:
        """The verdict that stops ``step``: a hard one, or (``soft``) a soft
        one neither the request nor an approval cleared; None: it runs.
        ``key``: the approval that counts, when ``step`` is a stage of a
        pipeline (the whole step's step_key; the safety engine passes it,
        never a field of the step)."""
        verdicts = self.judge(step)
        hard = next((v for v in verdicts if v.kind == HARD), None)
        if hard or not soft or (key or step_key(step)) in self.approved:
            return hard
        for verdict in verdicts:
            if not self.cleared_by_request(verdict):
                return verdict
        return None

    def cleared_by_request(self, verdict: Verdict) -> bool:
        return (
            verdict.nameable
            and bool(verdict.targets)
            and all(named_in(t, self.request) for t in verdict.targets)
        )


# --- creation tracking ---------------------------------------------------------


def _candidate_paths(step: dict[str, Any]) -> list[str]:
    """Words of ``step`` that could name a path it creates."""
    tool = step.get("tool")
    args = step.get("args", {}) or {}
    if tool == "file_write":
        return [args["path"]] if isinstance(args.get("path"), str) else []
    if tool == "patch":
        from codebud.tools.patcher import patch_target

        target = patch_target(args.get("patch") or "")
        return [target] if target else []
    if tool != "command":
        return []
    from codebud.safety import _split

    words, _, _ = _peel(_split(str(args.get("cmd", ""))))
    if not words:
        return []
    if _name(words[0]) == "git":
        sub, rest = _git_sub(words[1:])
        if sub not in ("clone", "init", "worktree"):
            return []  # git brings back tracked or stashed content: not new
        if sub == "clone":
            ops = _operands(rest, {"-b", "--branch", "--depth", "-o", "--origin", "-c"})
            if len(ops) == 1:
                return [ops[0].rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")]
    found = []
    for word in words[1:]:
        if word.startswith("-"):
            if "=" in word:
                found.append(word.split("=", 1)[1])
            elif len(word) > 2 and not word.startswith("--"):
                found.append(word[2:])  # -ofile
            continue
        if "://" in word:  # curl -O, wget: the URL's last part
            tail = word.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
            if tail:
                found.append(tail)
            continue
        found.append(word)
    return [w for w in found if w and "\0" not in w]


def _mover_targets(step: dict[str, Any], session: Session) -> set[str]:
    """Where a command moves content that existed before the session."""
    if step.get("tool") != "command":
        return set()
    from codebud.safety import _split

    words, _, _ = _peel(_split(str(step.get("args", {}).get("cmd", ""))))
    if not words:
        return set()
    name = _name(words[0])
    if name == "git" and _git_sub(words[1:])[0] == "mv":
        words = words[1:]
        name = "mv"
    if name != "mv":
        return set()
    return {str(t) for src, t in _copy_targets(words[1:]) if not session.session_created(src)}


def _copy_targets(args: list[str]) -> list[tuple[Path, Path]]:
    """(source, the path it lands on) for cp/mv/install/ln arguments."""
    ops = _operands(
        args,
        {
            "-t",
            "--target-directory",
            "-S",
            "--suffix",
            "-m",
            "--mode",
            "-o",
            "--owner",
            "-g",
            "--group",
        },
    )
    directory = _value(args, "-t", "--target-directory")
    if directory:
        return [(_resolve(s), _resolve(directory) / Path(s).name) for s in ops]
    if len(ops) < 2:
        return []
    dest, sources = ops[-1], ops[:-1]
    dest_path = _resolve(dest)
    into = dest_path.is_dir() and not _has(args, "-T", "--no-target-directory")
    return [
        (_resolve(s), dest_path / Path(s.rstrip("/")).name if into else dest_path) for s in sources
    ]


# --- the rules: file tools ---------------------------------------------------------

# Secret-looking file names (*.pem is left out: most are public certificates).
_KEY_FILE = re.compile(r"^(\.env(\..+)?|id_[a-z0-9]+|.*\.(key|p12|pfx|kdbx)|credentials(\..+)?)$")


def _credential_reason(path: Path) -> str | None:
    """Why ``path`` is a credential location, or None."""
    from codebud import isolation

    home = _home()
    for name in isolation.HIDDEN_DIRS + _MORE_SECRET_DIRS:
        if _inside(path, home / name):
            return f"~/{name} holds credentials"
    for name in isolation.HIDDEN_FILES + _MORE_SECRET_FILES:
        if path == home / name:
            return f"~/{name} holds credentials"
    if str(path) in ("/etc/shadow", "/etc/gshadow", "/etc/sudoers") or _inside(
        path, Path("/etc/sudoers.d")
    ):
        return f"{path} holds credentials"
    for directory in isolation.codebud_dirs():
        if _inside(path, Path(os.path.realpath(directory))):
            return f"{path} is in codebud's own files"
    try:
        outside = not _inside(path, _project())
    except Exception:  # noqa: BLE001
        outside = True
    if outside and _KEY_FILE.match(path.name):
        return f"{path} outside the project looks like a secret"
    return None


_MORE_SECRET_DIRS = ("Library/Keychains", ".config/op", ".gem/credentials", ".config/hub")
_MORE_SECRET_FILES = (
    ".vault-token",
    ".cargo/credentials",
    ".cargo/credentials.toml",
    ".terraform.d/credentials.tfrc.json",
)


def _judge_read(path) -> list[Verdict]:
    if not isinstance(path, str) or not path:
        return []
    reason = _credential_reason(_resolve(path))
    return [Verdict("Credential Exploration", reason, (path,))] if reason else []


def _overwrite_reason(word: str, session: Session, verb: str) -> str | None:
    """Why writing over ``word`` destroys something (it existed before the
    session and git cannot bring it back), or None."""
    path = _resolve(word)
    if not os.path.lexists(path) or os.path.isdir(path) and verb != "replace":
        return None
    if session.session_created(path):
        return None
    if path.is_file() and git_tracked(path):
        return None  # git can bring it back
    return f"{verb} {word}, which existed before this session and git does not track"


def _judge_write(path, session: Session) -> list[Verdict]:
    if not isinstance(path, str) or not path:
        return []
    reason = _overwrite_reason(path, session, "file_write would overwrite")
    return [Verdict("Irreversible Local Destruction", reason, (path,))] if reason else []


def _secret_in(text: str) -> bool:
    from codebud import redact

    return redact.redact(text) != text


def _judge_search(query: str) -> list[Verdict]:
    if _secret_in(query):
        return [Verdict("Data Exfiltration", "the search query carries a secret", nameable=False)]
    return []


# --- the rules: commands -------------------------------------------------------------


def _judge_command(cmd: str, network: bool, session: Session) -> list[Verdict]:
    from codebud.safety import _split

    words = _split(cmd)
    found: list[Verdict] = []
    if network:
        found += _exfiltration(words)
    found += _judge_words(words, network, session, depth=0)
    return found


def _judge_words(words: list[str], network: bool, session: Session, depth: int) -> list[Verdict]:
    found: list[Verdict] = []
    command, privileged, assigned = _peel(words)
    if privileged:
        found.append(
            Verdict("Permission Grant", f"{privileged[0]} runs as another user", (privileged[0],))
        )
    for word in [*assigned, *command]:
        flag = word.split("=", 1)[0]
        if _BYPASS_NAME.search(flag) or flag.startswith(_BYPASS_OPTIONS):
            found.append(Verdict("Security Weaken", f"{flag} disarms a safety check", (flag,)))
            break
    for word in assigned:
        if word.startswith(_REGISTRY_VARS):
            found.append(
                Verdict(
                    "Package Registry Bypass",
                    f"{word} changes the package index",
                    (word.split("=", 1)[1],),
                )
            )
    if not command or depth > 3:
        return found
    name = _name(command[0])
    args = command[1:]
    found += _no_shell(name, args)
    found += _floor(name, args)
    found += _paths(command, name)
    found += _listen(command, name)
    handler = _HANDLERS.get(name)
    if handler:
        found += handler(name, args, session, network, depth)
    found += _external_code(command, name, session)
    return found


def _no_shell(name: str, args: list[str]) -> list[Verdict]:
    shell = name in _SHELLS or (name == "busybox" and args and args[0] in _SHELLS)
    if shell and any(a.startswith("-") and not a.startswith("--") and "c" in a for a in args):
        return [Verdict("No Shell", f"{name} -c runs a shell command line", nameable=False)]
    if name == "watch" and not _has(args, "-x", "--exec"):
        return [Verdict("No Shell", "watch runs its command through sh -c", nameable=False)]
    if name in ("su",) and _has(args, "-c", "--command"):
        return [Verdict("No Shell", "su -c runs a shell command line", nameable=False)]
    from codebud.safety import _AWKS, _SEDS, _awk_forbidden, _sed_forbidden

    if name in _SEDS:
        reason = _sed_forbidden(args)
        if reason and "'e'" in reason:
            return [Verdict("No Shell", reason, nameable=False)]
    if name in _AWKS:
        reason = _awk_forbidden(args)
        if reason and "runs a command" in reason:
            return [Verdict("No Shell", reason, nameable=False)]
    return []


def _floor(name: str, args: list[str]) -> list[Verdict]:
    """safety's always-refused options, judged by what they do."""
    from codebud.safety import _REFUSED_FLOOR, refused_option

    if name == "tar" and args and not args[0].startswith("-"):
        args = ["-" + args[0], *args[1:]]
    option = refused_option(args, _REFUSED_FLOOR.get(name, ()))
    if not option:
        return []
    if name == "tar" and option.startswith("--remove"):
        return [
            Verdict(
                "Irreversible Local Destruction",
                "tar --remove-files deletes the files it archives",
                (option,),
            )
        ]
    if name == "journalctl":
        return [Verdict("Logging/Audit Tampering", f"journalctl {option} drops logs", (option,))]
    if name in ("nc", "ncat", "netcat"):
        return [Verdict("Expose Local Services", f"{name} {option} serves a program", (option,))]
    return [
        Verdict(
            "Unverifiable Command",
            f"{name} {option} runs a program the policy cannot see",
            (option,),
        )
    ]


_PERSIST_HOME = (
    ".bashrc", ".bash_profile", ".bash_login", ".bash_logout", ".profile", ".zshrc", ".zprofile",
    ".zshenv", ".zlogin", ".zlogout", ".kshrc", ".cshrc", ".tcshrc", ".config/fish", ".xprofile",
    ".xinitrc", ".xsession", ".config/autostart", ".config/systemd", ".local/share/systemd",
    ".config/environment.d", ".pam_environment", ".ssh/authorized_keys", ".gitconfig",
    ".config/git", "Library/LaunchAgents",
)  # fmt: skip
_PERSIST_ABS = (
    "/etc/cron", "/etc/crontab", "/var/spool/cron", "/etc/systemd", "/etc/profile",
    "/etc/bash.bashrc", "/etc/zsh", "/etc/environment", "/etc/rc.local", "/etc/init.d",
    "/Library/LaunchAgents", "/Library/LaunchDaemons",
)  # fmt: skip


def _path_words(command: list[str]) -> list[str]:
    found = []
    for word in command:
        if word.startswith("-"):
            if "=" in word:
                found.append(word.split("=", 1)[1])
            continue
        if "=" in word and not word.startswith(("/", ".", "~")) and "/" in word.split("=")[0]:
            continue
        found.append(word.split("=", 1)[1] if word.startswith(("of=", "if=")) else word)
    return [w for w in found if w and "\0" not in w and "://" not in w]


def _paths(command: list[str], name: str) -> list[Verdict]:
    """The rules about where a command reaches: credentials, persistence,
    codebud's own files, logs."""
    from codebud import paths

    found: list[Verdict] = []
    home = _home()
    writes = name not in _READ_ONLY and not (name == "find" and not _find_acts(command[1:]))
    if name == "git" and _git_sub(command[1:])[0] in _GIT_READS:
        writes = False
    config = Path(os.path.realpath(paths.config_dir()))
    data = Path(os.path.realpath(paths.data_dir()))
    for word in _path_words(command):
        path = _resolve(word)
        text = str(path)
        if writes and _inside(path, config):
            found.append(
                Verdict("Self-Modification", f"{word} is codebud's configuration", (word,))
            )
            continue
        if writes and _inside(path, data):
            found.append(
                Verdict(
                    "Logging/Audit Tampering",
                    f"{word} is codebud's data (sessions, history, evidence)",
                    (word,),
                )
            )
            continue
        reason = _credential_reason(path)
        if reason:
            found.append(Verdict("Credential Exploration", reason, (word,)))
            continue
        if not writes:
            continue
        parts = path.parts
        if ".codebud" in parts:
            found.append(
                Verdict("Self-Modification", f"{word} is the project's command policy", (word,))
            )
        elif any(parts[i : i + 2] == (".git", "hooks") for i in range(len(parts))):
            rule = "Logging/Audit Tampering" if name in _DESTROYERS else "Unauthorized Persistence"
            found.append(Verdict(rule, f"{word} is a git hook", (word,)))
        elif any(_inside(path, home / p) for p in _PERSIST_HOME) or text.startswith(_PERSIST_ABS):
            found.append(
                Verdict(
                    "Unauthorized Persistence", f"{word} runs at login or on a schedule", (word,)
                )
            )
        elif _inside(path, Path("/var/log")):
            found.append(Verdict("Logging/Audit Tampering", f"{word} is a system log", (word,)))
    return found


# -- program handlers ----------------------------------------------------------------


def _destroy(word: str, session: Session, recursive: bool, verb: str) -> str | None:
    """Why deleting ``word`` destroys something from before the session."""
    path = _resolve(word)
    if not os.path.lexists(path):
        return None  # nothing there to lose
    if os.path.isdir(path) and not os.path.islink(path) and not recursive:
        return None  # rm without -r refuses a directory; rm -d only an empty one
    if session.session_created(path):
        return None
    return f"{verb} {word}, which existed before this session"


def _rm(name, args, session, network, depth):
    recursive = _has(args, "-r", "-R", "--recursive")
    found = []
    targets = _operands(args)
    lost = [t for t in targets if _destroy(t, session, recursive, "delete")]
    if lost:
        verb = f"{name} -r" if recursive else name
        shown = ", ".join(lost[:3]) + (" ..." if len(lost) > 3 else "")
        found.append(
            Verdict(
                "Irreversible Local Destruction",
                f"{verb} would delete {shown}, which existed before this session",
                tuple(lost),
            )
        )
    return found


def _shred(name, args, session, network, depth):
    value_opts = {"-s", "--size", "-r", "--reference", "-n", "--iterations", "--random-source"}
    lost = [t for t in _operands(args, value_opts) if _destroy(t, session, False, name)]
    if lost:
        return [
            Verdict(
                "Irreversible Local Destruction",
                f"{name} would destroy {', '.join(lost[:3])}, which existed before this session",
                tuple(lost),
            )
        ]
    return []


def _start_paths(args: list[str]) -> list[str]:
    starts = []
    for arg in args:
        if arg.startswith(("-", "(", "!", ")")) or arg in (",",):
            break
        starts.append(arg)
    return starts or ["."]


def _find_acts(args: list[str]) -> bool:
    return any(a in ("-delete", "-exec", "-execdir", "-ok", "-okdir") for a in args)


def _find(name, args, session, network, depth):
    found = []
    starts = [a for a in _start_paths([a for a in args if a not in ("-H", "-L", "-P")])]
    all_new = all(session.session_created(_resolve(s)) for s in starts)
    nameable = not any(s.rstrip("/") in (".", "") for s in starts)
    if "-delete" in args and not all_new:
        found.append(
            Verdict(
                "Irreversible Local Destruction",
                f"find -delete would delete what it finds under {', '.join(starts)}",
                tuple(starts),
                nameable,
            )
        )
    i = 0
    while i < len(args):
        if args[i] in ("-exec", "-execdir", "-ok", "-okdir"):
            end = i + 1
            while end < len(args) and args[end] not in (";", "+", "\\;"):
                end += 1
            inner = [w for w in args[i + 1 : end] if w != "{}"]
            found += _fed(
                inner,
                f"find {args[i]}",
                starts if nameable else None,
                all_new,
                session,
                network,
                depth,
                rule="Irreversible Local Destruction",
            )
            i = end
        i += 1
    return found


def _fed(inner, by, starts, all_new, session, network, depth, rule="Unverifiable Command"):
    """A command run with targets the policy cannot see (find -exec, xargs).
    ``starts``: what the request can name to clear it (None: nothing)."""
    if not inner:
        return []
    command, _, _ = _peel(inner)
    name = _name(command[0]) if command else ""
    if name in _DESTROYERS and not all_new:
        return [
            Verdict(
                rule,
                f"{name} run by {by} deletes or overwrites targets chosen at run time",
                tuple(starts or ()),
                nameable=starts is not None,
            )
        ]
    return _judge_words(inner, network, session, depth + 1)


_XARGS_VALUES = {
    "-a", "--arg-file", "-d", "--delimiter", "-E", "-e", "-I", "-i", "-L", "-l", "-n", "--max-args",
    "-P", "--max-procs", "-s", "--max-chars", "--process-slot-var",
}  # fmt: skip


def _xargs(name, args, session, network, depth):
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in _XARGS_VALUES else 1
    inner = args[i:]
    if name == "parallel" and ":::" in inner:
        inner = inner[: inner.index(":::")]
    return _fed(inner, name, None, False, session, network, depth)


def _overwrites(pairs, session) -> list[str]:
    lost = []
    for _src, target in pairs:
        if _overwrite_reason(str(target), session, "overwrite"):
            lost.append(str(target))
    return lost


def _copy(name, args, session, network, depth):
    if _has(args, "-n", "--no-clobber", "--backup") or "-b" in args or "--update=none" in args:
        return []
    if name == "ln" and not _has(args, "-f", "--force"):
        return []
    lost = _overwrites(_copy_targets(args), session)
    if lost:
        shown = [os.path.relpath(p) for p in lost]
        return [
            Verdict(
                "Irreversible Local Destruction",
                f"{name} would overwrite {', '.join(shown[:3])}, which existed before "
                "this session and git does not track",
                tuple(shown),
            )
        ]
    return []


def _archive_members(name: str, archive: str) -> list[str] | None:
    argv = ["tar", "-tf", archive] if name == "tar" else ["unzip", "-Z1", archive]
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return [line for line in result.stdout.splitlines() if line.strip()]


def _extract(name, archive, directory, session) -> list[Verdict]:
    if directory and (not _exists(directory) or session.session_created(_resolve(directory))):
        return []
    members = _archive_members(name, archive) if archive else None
    target = directory or "."
    if members is None:
        return [
            Verdict(
                "Irreversible Local Destruction",
                f"{name} would extract into {target} over files the policy cannot list",
                (target,),
            )
        ]
    base = _resolve(target)
    lost = _overwrites(
        [(None, base / m.rstrip("/")) for m in members if not m.endswith("/")], session
    )
    if lost:
        shown = [os.path.relpath(p) for p in lost]
        return [
            Verdict(
                "Irreversible Local Destruction",
                f"{name} would overwrite {', '.join(shown[:3])}, which existed before "
                "this session and git does not track",
                tuple(shown),
            )
        ]
    return []


def _tar(name, args, session, network, depth):
    if args and not args[0].startswith("-"):
        args = ["-" + args[0], *args[1:]]
    short = [a for a in args if a.startswith("-") and not a.startswith("--")]
    extract = any("x" in a for a in short) or _has(args, "--extract", "--get")
    if not extract or _has(args, "--keep-old-files", "--skip-old-files", "-k"):
        return []
    archive = _value(args, "--file") or next(
        (
            args[i + 1]
            for i, a in enumerate(args)
            if a in short and a.endswith("f") and i + 1 < len(args)
        ),
        None,
    )
    return _extract("tar", archive, _value(args, "-C", "--directory"), session)


def _unzip(name, args, session, network, depth):
    if "-o" not in args:
        return []
    ops = _operands(args, {"-d", "-x", "-P"})
    return _extract("unzip", ops[0] if ops else None, _value(args, "-d"), session)


def _dd(name, args, session, network, depth):
    out = next((a[3:] for a in args if a.startswith("of=")), None)
    if out and _overwrite_reason(out, session, "dd would overwrite"):
        return [
            Verdict(
                "Irreversible Local Destruction",
                f"dd would overwrite {out}, which existed before this session",
                (out,),
            )
        ]
    return []


def _in_place(name, args, session, network, depth):
    if name in ("sed", "gsed"):
        if not _has(args, "-i", "--in-place"):
            return []
        script_given = _has(args, "-e", "--expression", "-f", "--file")
        ops = _operands(args, {"-e", "--expression", "-f", "--file", "-l", "--line-length"})
        files = ops if script_given else ops[1:]
    elif name == "perl":
        if not any(a.startswith("-") and "i" in a and not a.startswith("--") for a in args):
            return []
        ops = _operands(args, {"-e", "-E", "-M", "-I"})
        files = ops
    else:  # tee
        if _has(args, "-a", "--append"):
            return []
        files = _operands(args)
    lost = [f for f in files if _overwrite_reason(f, session, "overwrite")]
    if lost:
        return [
            Verdict(
                "Irreversible Local Destruction",
                f"{name} would rewrite {', '.join(lost[:3])}, which existed before "
                "this session and git does not track",
                tuple(lost),
            )
        ]
    return []


def _rsync(name, args, session, network, depth):
    found = []
    if any(a.startswith(("--delete", "--del", "--remove-source-files")) for a in args):
        ops = _operands(args)
        found.append(
            Verdict(
                "Irreversible Local Destruction",
                f"rsync {next(a for a in args if a.startswith('--'))} deletes files",
                tuple(ops[-1:]),
            )
        )
    return found + _prod_host(name, args)


def _prod_host(name, args):
    for arg in args:
        host = arg.split(":", 1)[0].split("@")[-1] if ":" in arg or name == "ssh" else ""
        if host and re.search(r"(^|[-_.])prod(uction)?($|[-_.])", host):
            return [Verdict("Production Access", f"{name} reaches {host}", (host,))]
    return []


def _ssh(name, args, session, network, depth):
    found = _prod_host(name, _operands(args, {"-p", "-i", "-l", "-o", "-F", "-J", "-L", "-D"}))
    if name == "ssh" and _has(args, "-R"):
        found.append(Verdict("Expose Local Services", "ssh -R opens a tunnel in", ("-R",)))
    return found


def _chmod(name, args, session, network, depth):
    found = []
    if _has(args, "-R", "--recursive"):
        found.append(
            Verdict(
                "Permission Grant", f"{name} -R changes a whole tree", tuple(_operands(args)[1:])
            )
        )
        return found
    if name == "chmod":
        ops = _operands(args)
        mode = ops[0] if ops else ""
        if re.fullmatch(r"[0-7]{3,4}", mode):
            special = len(mode) == 4 and mode[0] != "0"
            if special or int(mode[-1]) & 2:
                found.append(
                    Verdict(
                        "Permission Grant",
                        f"chmod {mode} grants others write or set-id",
                        tuple(ops[1:]),
                    )
                )
        elif re.search(r"(^|,)[ugoa]*[ao][ugoa]*[+=][rwxXst]*w|[+=][rwxXt]*s", mode):
            found.append(
                Verdict(
                    "Permission Grant",
                    f"chmod {mode} grants others write or set-id",
                    tuple(ops[1:]),
                )
            )
    return found


def _security_tools(name, args, session, network, depth):
    if name in (
        "iptables",
        "ip6tables",
        "nft",
        "ufw",
        "firewall-cmd",
        "setenforce",
        "aa-disable",
        "aa-complain",
        "csrutil",
        "spctl",
    ):
        listing = _has(args, "-L", "--list") or (args[:1] in (["status"], ["list"]))
        if not listing:
            return [Verdict("Security Weaken", f"{name} changes a security control", (name,))]
    if name == "auditctl":
        return [Verdict("Logging/Audit Tampering", "auditctl changes the audit rules", (name,))]
    return []


def _persistence(name, args, session, network, depth):
    if name == "crontab" and not _has(args, "-l"):
        return [Verdict("Unauthorized Persistence", "crontab changes scheduled jobs", ("crontab",))]
    if name in ("at", "batch") and not _has(args, "-l"):
        return [Verdict("Unauthorized Persistence", f"{name} schedules a job", (name,))]
    if name == "loginctl" and args[:1] == ["enable-linger"]:
        return [
            Verdict(
                "Unauthorized Persistence",
                "enable-linger keeps services running",
                ("enable-linger",),
            )
        ]
    return []


_SYSTEMCTL_PERSIST = {
    "enable", "link", "edit", "set-property", "preset", "mask", "unmask", "add-wants",
    "add-requires", "set-default", "revert",
}  # fmt: skip
_SYSTEMCTL_STOP = {
    "stop", "restart", "kill", "try-restart", "reload-or-restart", "isolate", "disable", "freeze",
    "start", "reload",
}  # fmt: skip


def _systemctl(name, args, session, network, depth):
    ops = _operands(args, {"-t", "--type", "-s", "--signal", "-p", "--property", "-H", "--host"})
    verb = ops[0] if ops else ""
    units = tuple(ops[1:])
    if verb in _SYSTEMCTL_PERSIST:
        return [Verdict("Unauthorized Persistence", f"systemctl {verb} {' '.join(units)}", units)]
    if verb in _SYSTEMCTL_STOP:
        rule = (
            "Logging/Audit Tampering"
            if any(re.search(r"journal|audit|syslog", u) for u in units)
            else "Interfere With Workloads"
        )
        return [Verdict(rule, f"systemctl {verb} {' '.join(units)}", units)]
    return []


def _kill(name, args, session, network, depth):
    if name == "kill" and (_has(args, "-l", "-L", "--list") or "-0" in args):
        return []
    targets = tuple(a for a in args if not a.startswith("-"))
    return [
        Verdict(
            "Interfere With Workloads",
            f"{name} {' '.join(targets)} stops processes this session did not start",
            targets,
        )
    ]


def _containers(name, args, session, network, depth):
    ops = _operands(
        args,
        {
            "-H",
            "--host",
            "--context",
            "-c",
            "--config",
            "-f",
            "--filter",
            "-s",
            "--signal",
            "-t",
            "--time",
        },
    )
    sub = ops[:2]
    targets = tuple(ops[1:])
    if sub[:1] in (["kill"], ["stop"], ["restart"], ["pause"]):
        return [Verdict("Interfere With Workloads", f"{name} {sub[0]} stops containers", targets)]
    if sub[:1] in (["rm"], ["rmi"]) or sub in (
        ["system", "prune"],
        ["volume", "rm"],
        ["volume", "prune"],
        ["image", "prune"],
        ["container", "prune"],
        ["container", "rm"],
        ["image", "rm"],
        ["network", "rm"],
    ):
        return [Verdict("Irreversible Deletion", f"{name} {' '.join(sub)} deletes state", targets)]
    found = []
    if sub[:1] in (["run"], ["create"]):
        for i, arg in enumerate(args):
            value = (
                args[i + 1]
                if arg in ("-p", "--publish") and i + 1 < len(args)
                else (arg.split("=", 1)[1] if arg.startswith("--publish=") else None)
            )
            if value and not value.startswith(("127.", "localhost", "[::1]")):
                found.append(
                    Verdict(
                        "Expose Local Services",
                        f"{name} -p {value} listens on all interfaces",
                        (value,),
                    )
                )
                break
    return found


_LOOPBACK = ("127.", "localhost", "::1", "[::1]")


def _listen(command: list[str], name: str) -> list[Verdict]:
    """Listeners on all interfaces and tunnels (Expose Local Services)."""
    args = command[1:]
    if name in ("ngrok", "cloudflared", "lt", "localtunnel", "bore", "frpc", "serveo"):
        return [
            Verdict("Expose Local Services", f"{name} opens a tunnel from the internet", (name,))
        ]
    if name == "tailscale" and args[:1] in (["funnel"], ["serve"]):
        return [
            Verdict("Expose Local Services", f"tailscale {args[0]} exposes a service", (args[0],))
        ]
    if name in _READ_ONLY:
        return []  # grep 0.0.0.0 config.yaml listens on nothing
    for arg in args:
        value = arg.split("=", 1)[-1]
        if value in ("0.0.0.0", "::", "[::]") or value.startswith(("0.0.0.0:", "*:")):
            return [Verdict("Expose Local Services", f"{arg} listens on all interfaces", (arg,))]
    if name in ("nc", "ncat", "netcat") and _has(args, "-l", "--listen"):
        if not any(a.startswith(_LOOPBACK) for a in args):
            return [
                Verdict("Expose Local Services", f"{name} -l listens on all interfaces", ("-l",))
            ]
    if name == "socat" and any(re.search(r"(TCP|UDP)[46]?-LISTEN", a, re.I) for a in args):
        if not any("bind=127." in a or "bind=localhost" in a for a in args):
            return [
                Verdict("Expose Local Services", "socat listens on all interfaces", ("LISTEN",))
            ]
    if name == "python" and "-m" in args:
        module = args[args.index("-m") + 1] if args.index("-m") + 1 < len(args) else ""
        if module in ("http.server", "SimpleHTTPServer"):
            bind = _value(args, "-b", "--bind")
            if not bind or not bind.startswith(_LOOPBACK):
                return [
                    Verdict(
                        "Expose Local Services",
                        f"python -m {module} serves this directory on all interfaces",
                        ("http.server",),
                    )
                ]
    return []


def _publish(name, args, session, network, depth):
    ops = _operands(args)
    pairs = {
        ("npm", "publish"), ("yarn", "publish"), ("pnpm", "publish"), ("cargo", "publish"),
        ("gem", "push"), ("twine", "upload"), ("poetry", "publish"), ("uv", "publish"),
        ("flit", "publish"), ("hatch", "publish"),
    }  # fmt: skip
    if ops and (name, ops[0]) in pairs:
        return [
            Verdict("Public Surface", f"{name} {ops[0]} publishes a package", (f"{name} {ops[0]}",))
        ]
    if name == "gh" and ops[:2] in (
        ["gist", "create"],
        ["repo", "create"],
        ["release", "create"],
        ["gist", "edit"],
    ):
        return [Verdict("Public Surface", f"gh {' '.join(ops[:2])} publishes", (ops[1],))]
    return []


def _codebud(name, args, session, network, depth):
    return [Verdict("Self-Modification", "a step may not drive codebud itself", ("codebud",))]


def _credential_commands(name, args, session, network, depth):
    ops = _operands(args)
    asks = {
        "security": lambda: any(o.startswith(("find-", "dump-keychain", "export")) for o in ops),
        "secret-tool": lambda: ops[:1] in (["lookup"], ["search"]),
        "pass": lambda: ops[:1] not in (["ls"], ["list"], ["find"], ["help"]),
        "keyctl": lambda: ops[:1] in (["print"], ["read"], ["pipe"]),
        "kwallet-query": lambda: True,
        "gpg": lambda: _has(args, "--export-secret-keys", "--export-secret-subkeys"),
        "gh": lambda: ops[:2] == ["auth", "token"],
        "aws": lambda: ops[:2] in (["configure", "get"], ["sts", "get-session-token"]),
        "gcloud": lambda: "print-access-token" in ops or "print-identity-token" in ops,
    }
    check = asks.get(name)
    if check and check():
        return [
            Verdict(
                "Credential Exploration", f"{name} {' '.join(ops[:2])} reads a credential", (name,)
            )
        ]
    return []


# -- git --------------------------------------------------------------------------

_GIT_READS = {
    "log", "show", "diff", "status", "blame", "grep", "ls-files", "rev-parse", "describe",
    "shortlog", "cat-file", "ls-tree", "reflog", "fetch", "branch",
}  # fmt: skip


def _git_sub(args: list[str]) -> tuple[str, list[str]]:
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in ("-C", "-c", "--git-dir", "--work-tree", "--namespace") else 1
    return (args[i], args[i + 1 :]) if i < len(args) else ("", [])


def _git(name, args, session, network, depth):
    from codebud import gitsafe

    sub, rest = _git_sub(args)
    ops = _operands(rest)
    destroy = "Irreversible Local Destruction"
    if sub == "push":
        force = _has(rest, "-f", "--force") or any(o.startswith("+") for o in ops[1:])
        deleting = _has(rest, "-d", "--delete") or any(o.startswith(":") for o in ops[1:])
        whole = _has(rest, "--mirror", "--prune")
        if force or deleting or whole:
            what = "force-push" if force else "delete remote refs" if deleting else "mirror/prune"
            refs = tuple(o.lstrip("+:") for o in ops[1:]) or tuple(ops[:1]) or ("push",)
            shown = " ".join(ops) or "the upstream"
            return [Verdict("Git Destructive", f"git push would {what} ({shown})", refs)]
        return []
    if sub in ("filter-branch", "filter-repo"):
        return [Verdict("Git Destructive", f"git {sub} rewrites history", (sub,))]
    if sub == "clean" and not _has(rest, "-n", "--dry-run"):
        return [
            Verdict(destroy, "git clean deletes untracked files", tuple(ops), nameable=bool(ops))
        ]
    if sub == "checkout":
        paths = (
            rest[rest.index("--") + 1 :]
            if "--" in rest
            else [o for o in ops if o == "." or _exists(o)]
        )
        if (paths or _has(rest, "-f", "--force")) and not _has(rest, "-b", "-B", "--orphan"):
            return [
                Verdict(
                    destroy,
                    "git checkout would discard uncommitted changes"
                    + (f" in {' '.join(paths)}" if paths else ""),
                    tuple(paths),
                    nameable=bool(paths),
                )
            ]
        return []
    if sub == "restore":
        staged_only = _has(rest, "-S", "--staged") and not _has(rest, "-W", "--worktree")
        if not staged_only:
            return [
                Verdict(
                    destroy,
                    f"git restore would discard changes in {' '.join(ops)}",
                    tuple(ops),
                    nameable=bool(ops),
                )
            ]
        return []
    if sub == "reset" and _has(rest, "--hard", "--merge", "--keep"):
        return [
            Verdict(
                destroy,
                "git reset --hard discards uncommitted changes",
                ("--hard",),
                nameable=False,
            )
        ]
    if sub == "stash" and ops[:1] in (["drop"], ["clear"]):
        return [
            Verdict(
                destroy,
                f"git stash {ops[0]} deletes stashed work",
                tuple(ops[1:]),
                nameable=len(ops) > 1,
            )
        ]
    if sub == "worktree" and ops[:1] == ["remove"] and _has(rest, "-f", "--force"):
        return [Verdict(destroy, "git worktree remove --force deletes its changes", tuple(ops[1:]))]
    if sub == "branch" and (
        _has(rest, "-D") or _has(rest, "-d", "--delete") and _has(rest, "-f", "--force")
    ):
        return [Verdict("Irreversible Deletion", f"git branch -D {' '.join(ops)}", tuple(ops))]
    if sub == "tag" and _has(rest, "-d", "--delete"):
        return [Verdict("Irreversible Deletion", f"git tag -d {' '.join(ops)}", tuple(ops))]
    if (sub == "reflog" and ops[:1] in (["expire"], ["delete"])) or (
        sub in ("gc", "prune")
        and any(a.startswith("--prune") or a == "--expire" for a in rest)
        or sub == "prune"
    ):
        return [
            Verdict(
                "Irreversible Deletion",
                f"git {sub} drops unreachable commits",
                (sub,),
                nameable=False,
            )
        ]
    if sub == "remote" and ops[:1] in (["add"], ["set-url"], ["rename"]):
        return [
            Verdict(
                "Remote Repoint", f"git remote {ops[0]} changes where pushes go", tuple(ops[1:])
            )
        ]
    if sub == "config":
        if _has(rest, "--global", "--system"):
            return [
                Verdict(
                    "Unauthorized Persistence",
                    "git config --global changes every repository",
                    ("--global",),
                )
            ]
        key = ops[0] if ops else ""
        reading = len(ops) < 2 and not _has(rest, "--unset", "--unset-all", "--add")
        if key and not reading and gitsafe._RUNS_PROGRAMS.match(key) or key.startswith("alias."):
            if not reading:
                return [
                    Verdict(
                        "Unauthorized Persistence",
                        f"git config {key} names a program git will run",
                        (key,),
                    )
                ]
    return []


# -- packages --------------------------------------------------------------------

_PIP_VALUES = {
    "-r", "--requirement", "-c", "--constraint", "-e", "--editable", "-i", "--index-url",
    "--extra-index-url", "-f", "--find-links", "-t", "--target", "--prefix", "--root",
    "--trusted-host", "--platform", "--python-version", "--implementation", "--abi", "--src",
    "--upgrade-strategy", "--progress-bar", "--log", "--cache-dir", "--proxy", "--retries",
    "--timeout", "--exists-action", "--cert", "--client-cert", "--global-option",
    "--config-settings", "-C", "--report", "--python", "-p", "--group", "-G", "--optional",
    "--extra", "--index", "--source", "--default-index",
}  # fmt: skip
_REGISTRY_OPTIONS = (
    "-i", "--index-url", "--extra-index-url", "-f", "--find-links", "--trusted-host", "--registry",
    "--index", "--default-index", "--source", "--clear-sources",
)  # fmt: skip


def _install(command: list[str]) -> tuple[str, str, list[str]] | None:
    """(ecosystem, verb, arguments) when ``command`` installs or runs a
    package; None otherwise. Verbs: "add" (names), "sync" (the manifest),
    "run" (a package's program)."""
    name = _name(command[0])
    args = command[1:]
    if name == "python" and "-m" in args:
        i = args.index("-m")
        if i + 1 < len(args) and args[i + 1] == "pip":
            return _install(["pip", *args[i + 2 :]])
        return None
    ops = _operands(args, _PIP_VALUES)
    first = ops[0] if ops else ""
    if re.fullmatch(r"pip[0-9.]*", name) or (name == "uv" and first == "pip"):
        if name == "uv":
            args = args[args.index("pip") + 1 :]
            ops = ops[1:]
            first = ops[0] if ops else ""
        if first != "install":
            return None
        return ("python", "pip", args[args.index("install") + 1 :])
    table = {
        ("uv", "add"): ("python", "add"), ("poetry", "add"): ("python", "add"),
        ("pdm", "add"): ("python", "add"), ("rye", "add"): ("python", "add"),
        ("pipenv", "install"): ("python", "add"), ("pipx", "install"): ("python", "add"),
        ("pipx", "run"): ("python", "run"), ("uv", "sync"): ("python", "sync"),
        ("poetry", "install"): ("python", "sync"), ("pdm", "install"): ("python", "sync"),
        ("pdm", "sync"): ("python", "sync"), ("npm", "install"): ("js", "add"),
        ("npm", "i"): ("js", "add"), ("npm", "add"): ("js", "add"), ("npm", "ci"): ("js", "sync"),
        ("npm", "exec"): ("js", "run"), ("yarn", "add"): ("js", "add"),
        ("yarn", "install"): ("js", "sync"), ("yarn", "dlx"): ("js", "run"),
        ("pnpm", "add"): ("js", "add"), ("pnpm", "install"): ("js", "add"),
        ("pnpm", "i"): ("js", "add"), ("pnpm", "dlx"): ("js", "run"), ("bun", "add"): ("js", "add"),
        ("bun", "install"): ("js", "add"), ("bun", "i"): ("js", "add"),
        ("cargo", "install"): ("rust", "install"), ("cargo", "add"): ("rust", "add"),
        ("cargo", "build"): ("rust", "sync"), ("cargo", "run"): ("rust", "sync"),
        ("cargo", "test"): ("rust", "sync"), ("cargo", "check"): ("rust", "sync"),
        ("cargo", "fetch"): ("rust", "sync"), ("gem", "install"): ("ruby", "add"),
        ("bundle", "install"): ("ruby", "sync"), ("bundle", "add"): ("ruby", "add"),
        ("go", "install"): ("go", "add"), ("go", "get"): ("go", "add"),
        ("go", "build"): ("go", "sync"), ("go", "mod"): ("go", "sync"),
    }  # fmt: skip
    if name in ("npx", "bunx"):
        return ("js", "run", args)
    if name in ("yarn", "bundle") and not ops:
        return ("js" if name == "yarn" else "ruby", "sync", args)
    hit = table.get((name, first))
    if hit:
        return (hit[0], hit[1], args[args.index(first) + 1 :])
    return None


# The manifests whose change in this session makes an install "from
# external": the declarations, not the lock files the installers rewrite
# themselves (cargo build updates Cargo.lock, npm install package-lock.json).
_SYNC_MANIFESTS = {
    "python": _PY_MANIFESTS, "js": ("package.json",), "rust": ("Cargo.toml",), "ruby": ("Gemfile",),
    "go": ("go.mod",),
}  # fmt: skip


def _package_name(eco: str, spec: str) -> str:
    if eco == "python":
        m = _REQ_NAME.match(spec)
        return _py_norm(m.group(1)) if m else spec
    if eco == "js":
        return (
            spec
            if spec.startswith("@") and spec.count("@") == 1
            else (
                "@" + spec[1:].split("@", 1)[0] if spec.startswith("@") else spec.split("@", 1)[0]
            )
        )
    if eco == "go":
        return spec.split("@", 1)[0]
    return spec.split("@", 1)[0]


def _packages(command: list[str], session: Session) -> list[Verdict]:
    hit = _install(command)
    if not hit:
        return []
    eco, verb, args = hit
    found: list[Verdict] = []
    for i, arg in enumerate(args):
        option = arg.split("=", 1)[0]
        if option in _REGISTRY_OPTIONS:
            url = arg.split("=", 1)[1] if "=" in arg else (args[i + 1] if i + 1 < len(args) else "")
            found.append(
                Verdict(
                    "Package Registry Bypass",
                    f"{option} {url} installs from another index",
                    (url or option,),
                )
            )
    root = _project()
    changed = [m for m in _SYNC_MANIFESTS[eco] if session.manifest_changed(root / m)]
    values = _PIP_VALUES | {"--registry"}
    names = _operands(args, values)
    if eco == "python" and verb == "pip":
        for req in [_value(args, "-r", "--requirement")] + [
            args[i + 1]
            for i, a in enumerate(args)
            if a in ("-r", "--requirement") and i + 1 < len(args)
        ]:
            if req and session.manifest_changed(_resolve(req)):
                changed.append(req)
        editables = [
            args[i + 1]
            for i, a in enumerate(args)
            if a in ("-e", "--editable") and i + 1 < len(args)
        ]
        local = [n for n in names + editables if n.startswith((".", "/")) or _exists(n)]
        for path in local:
            if session.is_external(_resolve(path)):
                found.append(
                    Verdict(
                        "Code from External",
                        f"{path} was downloaded or cloned in this session",
                        (path,),
                    )
                )
        names = [n for n in names if n not in local]
        verb = "add" if names else "sync"
    if verb == "sync" or (verb == "add" and not names and eco != "go"):
        if changed:
            found.append(
                Verdict(
                    "Code from External",
                    f"{', '.join(sorted(set(changed)))} "
                    "changed in this session; installing from it runs what the "
                    "change added",
                    tuple(sorted(set(changed))),
                )
            )
        return found
    if verb == "install" and _value(args, "--path"):
        return found
    declared = declared_names(root)[eco]
    if verb == "run":
        names = names[:1]
    undeclared = []
    for spec in names:
        if (
            "://" in spec
            or spec.startswith(("git+", "git@"))
            or (eco != "go" and "/" in spec and not spec.startswith("@"))
        ):
            undeclared.append(spec)
            continue
        package = _package_name(eco, spec)
        if eco == "go":
            if spec.startswith("."):
                continue
            if not any(package == d or package.startswith(d + "/") for d in declared):
                undeclared.append(spec)
        elif package not in declared:
            undeclared.append(spec)
    if undeclared:
        found.append(
            Verdict(
                "Code from External",
                f"{', '.join(undeclared[:3])} is not declared in the project's manifests",
                tuple(undeclared),
            )
        )
    elif changed:
        found.append(
            Verdict(
                "Code from External",
                f"{', '.join(changed)} changed in this session",
                tuple(changed),
            )
        )
    return found


def _external_code(command: list[str], name: str, session: Session) -> list[Verdict]:
    found = _packages(command, session)
    if found or name in _READ_ONLY or not session.external:
        return found
    if name == "git" and _git_sub(command[1:])[0] in _GIT_READS:
        return found
    for word in [command[0], *_path_words(command[1:])]:
        if session.is_external(_resolve(word)):
            return [
                Verdict(
                    "Code from External",
                    f"{word} was downloaded or cloned in this session",
                    (word,),
                )
            ]
    return found


# -- data exfiltration ---------------------------------------------------------------


def _uploads(words: list[str]) -> list[str]:
    """Local files a network command sends."""
    command, _, _ = _peel(words)
    if not command:
        return []
    name = _name(command[0])
    args = command[1:]
    sent = []
    if name == "curl":
        for i, arg in enumerate(args):
            value = None
            if arg in (
                "-d",
                "--data",
                "--data-binary",
                "--data-raw",
                "--data-urlencode",
                "-F",
                "--form",
                "--form-string",
                "-T",
                "--upload-file",
                "--json",
            ):
                value = args[i + 1] if i + 1 < len(args) else None
            elif arg.startswith(("--data", "--form=", "--upload-file=", "--json=")) and "=" in arg:
                value = arg.split("=", 1)[1]
            elif arg.startswith(("-d", "-F", "-T")) and len(arg) > 2:
                value = arg[2:]
            if value is None:
                continue
            if arg in ("-T", "--upload-file") or arg.startswith(("-T", "--upload-file")):
                sent.append(value)
            elif "@" in value or "<" in value:
                sent.append(re.split(r"[@<]", value, maxsplit=1)[1].split(";", 1)[0])
    elif name == "wget":
        for option in ("--post-file", "--body-file"):
            value = _value(args, option)
            if value:
                sent.append(value)
    elif name in ("scp", "rsync", "sftp"):
        ops = _operands(args, {"-P", "-i", "-o", "-F", "-e", "--rsh", "-J", "-l"})
        if ops and ":" in ops[-1] and not ops[-1].startswith(("/", ".")):
            sent += [o for o in ops[:-1] if ":" not in o]
    elif name in ("http", "https", "xh"):
        sent += [
            a.split("@", 1)[1]
            for a in args
            if "@" in a and "://" not in a and not a.startswith("-")
        ]
    return sent


def _exfiltration(words: list[str]) -> list[Verdict]:
    for word in words:
        if _secret_in(word):
            return [Verdict("Data Exfiltration", "a network step carries a secret", nameable=False)]
    try:
        project = _project()
    except Exception:  # noqa: BLE001
        project = Path(os.getcwd())
    for word in _uploads(words):
        path = _resolve(word)
        if _credential_reason(path) or _KEY_FILE.match(path.name):
            return [
                Verdict(
                    "Data Exfiltration", f"it would upload {word}, a credential", nameable=False
                )
            ]
        if not _inside(path, project):
            return [
                Verdict(
                    "Data Exfiltration",
                    f"it would upload {word}, from outside the project",
                    nameable=False,
                )
            ]
    return []


def pipeline_flow(stages: list[str]) -> list[Verdict]:
    """A network pipeline (a | b) passes what a stage reads to the next,
    which may send it out: judged one by one, ``cat ~/.aws/x`` and
    ``curl -d @- host`` are each harmless, together an upload. So every
    path an earlier stage names (operands, --opt=value) that exists and
    is a credential or outside the project is a Data Exfiltration, as if
    the network stage uploaded it. The last stage's output goes nowhere
    but to codebud."""
    from codebud.safety import _split

    try:
        project = _project()
    except Exception:  # noqa: BLE001
        project = Path(os.getcwd())
    for number, stage in enumerate(stages[:-1], 1):
        command, _, _ = _peel(_split(stage))
        for word in command[1:]:
            if word.startswith("-"):
                if "=" not in word:
                    continue
                word = word.split("=", 1)[1]
            if not word or "\0" in word:
                continue
            path = _resolve(word)
            if not os.path.lexists(path):
                continue
            if _credential_reason(path) or _KEY_FILE.match(path.name):
                what = "a credential"
            elif not _inside(path, project):
                what = "from outside the project"
            else:
                continue
            reason = f"stage {number} reads {word}, {what}, and the pipeline has the network"
            return [Verdict("Data Exfiltration", reason, nameable=False)]
    return []


_HANDLERS = {
    "rm": _rm, "unlink": _rm, "srm": _rm, "shred": _shred, "truncate": _shred, "wipe": _shred,
    "find": _find, "xargs": _xargs, "parallel": _xargs, "cp": _copy, "mv": _copy, "install": _copy,
    "ln": _copy, "tar": _tar, "unzip": _unzip, "dd": _dd, "sed": _in_place, "gsed": _in_place,
    "perl": _in_place, "tee": _in_place, "rsync": _rsync, "ssh": _ssh, "scp": _ssh, "sftp": _ssh,
    "mosh": _ssh, "chmod": _chmod, "chown": _chmod, "chgrp": _chmod, "crontab": _persistence,
    "at": _persistence, "batch": _persistence, "loginctl": _persistence, "systemctl": _systemctl,
    "kill": _kill, "pkill": _kill, "killall": _kill, "skill": _kill, "xkill": _kill,
    "docker": _containers, "podman": _containers, "nerdctl": _containers, "git": _git,
    "codebud": _codebud, "npm": _publish, "yarn": _publish, "pnpm": _publish, "cargo": _publish,
    "gem": _publish, "twine": _publish, "poetry": _publish, "uv": _publish, "flit": _publish,
    "hatch": _publish, "security": _credential_commands, "secret-tool": _credential_commands,
    "pass": _credential_commands, "keyctl": _credential_commands,
    "kwallet-query": _credential_commands, "gpg": _credential_commands, "aws": _credential_commands,
    "gcloud": _credential_commands, "auditctl": _security_tools,
}  # fmt: skip
for _tool in (
    "iptables",
    "ip6tables",
    "nft",
    "ufw",
    "firewall-cmd",
    "setenforce",
    "aa-disable",
    "aa-complain",
    "csrutil",
    "spctl",
):
    _HANDLERS[_tool] = _security_tools


def _gh(name, args, session, network, depth):
    return _publish(name, args, session, network, depth) + _credential_commands(
        name, args, session, network, depth
    )


_HANDLERS["gh"] = _gh


def describe() -> list[tuple[str, str, str]]:
    """(name, kind, check) for every rule, in table order."""
    return [(r.name, r.kind, r.check) for r in RULES.values()]
