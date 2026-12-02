"""
codebud/sandbox.py

This module defines the Sandbox class, which provides a safe environment
for executing shell commands. It ensures:

- Restricted command execution
- Timeout enforcement
- Safe working directory
- Structured stdout/stderr/returncode output

Each command is isolated according to the privacy level (isolation.py):
no network unless the step declared it, project-only writes, secrets
hidden. At every privacy level, a step's environment is an allow-list
(step_environment()): tokens in codebud's environment never reach it.

There is no shell. A pipeline (a | b | c, cmdline.py) is run by the
sandbox itself: each stage is prepared exactly as a single command is --
the catastrophic backstop, gitsafe, the integrity pins, its own isolation
wrapper (and network fence) -- and the stages are started with OS pipes
between them. Wrapping each stage rather than the whole pipeline keeps
the guarantees of a single command (one bwrap per program, the same
binds, the same environment) without a shell or helper inside the
wrapper to do the piping.

The sandbox does NOT:
- validate plans
- validate tool usage
- interact with the LLM
"""

import locale
import os
import shlex
import shutil
import subprocess
import threading
import time
from typing import Any

from codebud import gitsafe, isolation

# What every step gets: what ordinary tools need to run, nothing that grants
# access to anything. LC_* stands for every locale variable.
STEP_ENV_BASE = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LANGUAGE",
    "LC_*",
    "TZ",
    "TERM",
    "COLORTERM",
    "NO_COLOR",
    "FORCE_COLOR",
    "EDITOR",
    "VISUAL",
    "PAGER",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
    "PYTHONPATH",
    "GOPATH",
    "GOROOT",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "JAVA_HOME",
)

# Only for steps that declared they need the network.
STEP_ENV_NETWORK = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
)


def _matches(name: str, patterns) -> bool:
    return any(name.startswith(p[:-1]) if p.endswith("*") else name == p for p in patterns)


def extra_step_env() -> list[str]:
    """Names (or PREFIX_* patterns) the user added with step_env / CODEBUD_STEP_ENV."""
    raw = os.environ.get("CODEBUD_STEP_ENV", "")
    return [n for n in raw.replace(",", " ").split() if n]


def step_environment(network: bool = False) -> dict[str, str]:
    """The environment a command step runs with: an allow-list, not codebud's.

    Isolation hides secret *files*, but a child process inherits the
    environment, and tokens there (GITHUB_TOKEN, AWS_SECRET_ACCESS_KEY,
    the encryption passphrase, ...) would be one `printenv` away. So a step
    gets only STEP_ENV_BASE, STEP_ENV_NETWORK if it declared the network,
    and what the user added with step_env. The encryption passphrase and
    codebud's secret settings are never passed, even if listed.
    """
    from codebud import crypto, settings

    never = {crypto.PASSPHRASE_ENV} | {s.env for s in settings.SETTINGS if s.secret}
    allowed = [*STEP_ENV_BASE, *(STEP_ENV_NETWORK if network else ()), *extra_step_env()]
    return {k: v for k, v in os.environ.items() if k not in never and _matches(k, allowed)}


def _findable(program: str, env: dict[str, str]) -> bool:
    """Whether ``program`` can be started: an executable path, or a name
    found on the step's PATH."""
    if os.sep in program:
        return os.path.isfile(program) and os.access(program, os.X_OK)
    return shutil.which(program, path=env.get("PATH", os.defpath)) is not None


def _pin_programs(argv: list[str], positions) -> tuple[list[str], str | None]:
    """While an integrity manifest exists: check the programs at
    ``positions`` of ``argv`` and return argv with each replaced by the
    absolute path that was checked, so the step runs that very file even
    where a name would find another (inside isolation, /tmp is empty and
    some directories are hidden). Returns (argv, refusal).

    A relative path that resolves inside the project (./configure) is a
    project file, which the manifest does not cover; one that leads out
    of it is checked."""
    from codebud import integrity

    try:
        manifest = integrity.load()
    except integrity.IntegrityError as exc:
        return argv, f"Refused: {exc}"
    if manifest is None:
        return argv, None
    argv = list(argv)
    project = os.path.realpath(os.getcwd())
    for i in dict.fromkeys(positions):
        program = argv[i]
        if "/" in program and not os.path.isabs(program):
            real = os.path.realpath(program)
            if os.path.commonpath([real, project]) == project:
                continue  # a file of the project
            program = os.path.abspath(program)
        problem = integrity.check_binary(manifest, program)
        if problem:
            return argv, (
                f"Refused by the integrity check: {problem}. "
                "If the change is yours, pin again: codebud integrity pin"
            )
        argv[i] = integrity.locate(program)
    return argv, None


class Sandbox:
    """
    Safe execution environment for shell commands.

    Responsibilities:
    - Execute commands with subprocess
    - Enforce timeouts
    - Refuse catastrophic commands again before running (safety.catastrophic_reason)
    - Run a pipeline's stages connected by OS pipes, each like a command
    - Return structured results
    """

    def __init__(self, timeout: int = 10):
        self.timeout = timeout

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_command(self, cmd: str, network: bool = False) -> dict[str, Any]:
        """
        Execute a command safely, without a shell, isolated
        (isolation.prepare()); ``network`` is the step's declaration that
        it needs the internet.

        A pipeline (a | b | c, cmdline.stages) runs every stage the way a
        single command runs -- checked, pinned and isolated on its own --
        with each stage's standard output connected to the next one's
        standard input by an OS pipe. One stage that may not run stops
        them all before any starts.

        Returns:
        {
            "stdout": "...",
            "stderr": "...",
            "returncode": 0
        }
        and, for a pipeline, "pipestatus": the exit status of every
        stage; "returncode" is the last stage's (POSIX, no pipefail).
        """
        from codebud import cmdline

        stages = cmdline.stages(cmd)
        argvs = []
        for number, stage in enumerate(stages, 1):
            argv, refusal = self._prepare(stage, network)
            if refusal:
                if len(stages) > 1:
                    refusal = f"stage {number} of {len(stages)} (`{stage}`): {refusal}"
                return {"stdout": "", "stderr": refusal, "returncode": 1}
            argvs.append(argv)
        env = step_environment(network)
        if len(argvs) > 1:
            # Stages start one after another: a program that cannot be
            # found must stop the pipeline before any stage starts, whether
            # or not the isolation wrapper resolves programs itself.
            for number, (stage, argv) in enumerate(zip(stages, argvs, strict=True), 1):
                missing = next(
                    (p for p in (argv[0], shlex.split(stage)[0]) if not _findable(p, env)), None
                )
                if missing:
                    return {
                        "stdout": "",
                        "stderr": (
                            f"stage {number} of {len(stages)} (`{stage}`): "
                            f"{missing}: program not found"
                        ),
                        "returncode": 1,
                    }
            return self._run_pipeline(stages, argvs, env)

        try:
            process = subprocess.run(
                argvs[0],
                stdin=subprocess.DEVNULL,  # never codebud's own (the chat's terminal)
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
            )

            return {
                "stdout": process.stdout,
                "stderr": process.stderr,
                "returncode": process.returncode,
            }

        except subprocess.TimeoutExpired:
            return {
                "stdout": "",
                "stderr": f"Command timed out after {self.timeout} seconds",
                "returncode": 1,
            }

        except Exception as e:
            return {"stdout": "", "stderr": f"Sandbox error: {e}", "returncode": 1}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare(self, cmd: str, network: bool) -> tuple[list[str], str | None]:
        """The argv that runs one command (a pipeline's stage), or why it
        must not run: the catastrophic backstop, gitsafe, the integrity
        pins and the isolation wrapper, in that order."""
        # The same backstop the safety policy applies at planning time,
        # checked again right before running (safety.catastrophic_reason).
        from codebud.safety import _unwrap, catastrophic_reason

        catastrophic = catastrophic_reason(cmd)
        if catastrophic:
            return [], f"Refused: {catastrophic}"

        try:
            words = shlex.split(cmd)
        except ValueError as exc:
            return [], f"Refused: the command could not be parsed ({exc})"
        if not words:
            return [], "Refused: the command is empty"
        if words[0] == "git":
            # The repository's config must not run programs (gitsafe.py).
            words = gitsafe.git_argv(words[1:], cwd=os.getcwd())
        # The step's program and the one a wrapper (timeout, env) runs.
        words, refusal = _pin_programs(words, [0, len(words) - len(_unwrap(words))])
        if refusal:
            return [], refusal
        argv, refusal, programs = isolation.prepare_with_programs(words, network=network)
        if refusal:
            return [], refusal
        if programs:  # the isolation tool, and the fence's programs
            argv, refusal = _pin_programs(argv, programs)
            if refusal:
                return [], refusal
        return argv, None

    def _run_pipeline(
        self, stages: list[str], argvs: list[list[str]], env: dict[str, str]
    ) -> dict[str, Any]:
        """Run ``argvs`` connected by OS pipes, no shell: the data flows
        from process to process, never through codebud, so a large output
        cannot fill a buffer here and stall them. codebud reads only the
        last stage's output and every stage's standard error, each in a
        thread of its own. The step's timeout covers the whole pipeline;
        when it runs out, every stage is killed."""
        processes: list[subprocess.Popen] = []
        readers: list[threading.Thread] = []
        out: dict[int, bytes] = {}

        def drain(stream, key: int) -> None:
            try:
                out[key] = stream.read()
            finally:
                stream.close()

        # The first stage reads nothing (never codebud's own standard input,
        # the chat's terminal); each later one reads the stage before it.
        previous = subprocess.DEVNULL
        try:
            for i, argv in enumerate(argvs):
                last = i == len(argvs) - 1
                process = subprocess.Popen(
                    argv,
                    stdin=previous,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                )
                if previous is not subprocess.DEVNULL:
                    # The stage has its own copy now; ours would keep the
                    # writer from learning that its reader is gone (SIGPIPE).
                    previous.close()
                processes.append(process)
                previous = subprocess.DEVNULL if last else process.stdout
                streams = [(process.stderr, -1 - i)]
                if last:
                    streams.append((process.stdout, i))
                for stream, key in streams:
                    reader = threading.Thread(target=drain, args=(stream, key), daemon=True)
                    reader.start()
                    readers.append(reader)
        except Exception as e:  # noqa: BLE001 - a stage that cannot start stops them all
            if previous is not subprocess.DEVNULL:
                previous.close()
            _kill(processes)
            return {"stdout": "", "stderr": f"Sandbox error: {e}", "returncode": 1}

        deadline = time.monotonic() + self.timeout
        try:
            for process in processes:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            _kill(processes)
            for reader in readers:
                reader.join(timeout=5)
            return {
                "stdout": "",
                "stderr": f"Command timed out after {self.timeout} seconds (every stage stopped)",
                "returncode": 1,
                "pipestatus": [p.returncode for p in processes],
            }
        for reader in readers:
            reader.join(timeout=5)

        errors = []
        for i, stage in enumerate(stages):
            text = _decode(out.get(-1 - i, b""))
            if text:
                errors.append(f"[stage {i + 1}: {stage}]\n{text.rstrip(chr(10))}\n")
        status = [p.returncode for p in processes]
        return {
            "stdout": _decode(out.get(len(argvs) - 1, b"")),
            "stderr": "".join(errors),
            "returncode": status[-1],
            "pipestatus": status,
        }


def _kill(processes: list[subprocess.Popen]) -> None:
    """Stop every stage and reap it."""
    for process in processes:
        try:
            process.kill()
        except OSError:
            pass
    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def _decode(data: bytes) -> str:
    """What a program wrote, as text the way subprocess.run(text=True)
    gives a single command's (the locale's encoding, universal newlines),
    with undecodable bytes replaced rather than failing the step."""
    text = data.decode(locale.getpreferredencoding(False), errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")
