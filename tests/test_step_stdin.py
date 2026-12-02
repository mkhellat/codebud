"""
tests/test_step_stdin.py

A step never reads codebud's own standard input. In a chat that is the
user's terminal: a step like `cat` or `wc -l` with no file argument would
block the chat until the step timeout. Steps get an empty standard input.
"""

import os
import shutil
import threading

import pytest

from codebud.sandbox import Sandbox


@pytest.fixture
def stdin_pipe():
    """Replace the process's fd 0 with a pipe holding data; yield the data."""
    saved = os.dup(0)
    r, w = os.pipe()
    os.write(w, b"SECRET-FROM-CODEBUD-STDIN\n")
    os.dup2(r, 0)
    try:
        yield b"SECRET-FROM-CODEBUD-STDIN\n"
    finally:
        os.dup2(saved, 0)
        for fd in (saved, r, w):
            os.close(fd)


def _run(cmd):
    box = Sandbox(timeout=10)
    result = {}
    t = threading.Thread(target=lambda: result.update(box.run_command(cmd)))
    t.start()
    t.join(15)
    assert not t.is_alive(), "the step blocked"
    return result


@pytest.mark.skipif(not shutil.which("cat"), reason="needs cat")
def test_single_command_does_not_read_codebud_stdin(stdin_pipe):
    result = _run("cat")
    assert result["returncode"] == 0
    assert result["stdout"] == ""
    assert os.read(0, 100) == stdin_pipe  # still there, unread


@pytest.mark.skipif(not shutil.which("cat"), reason="needs cat")
def test_pipeline_first_stage_does_not_read_codebud_stdin(stdin_pipe):
    result = _run("cat | cat")
    assert result["returncode"] == 0
    assert result["stdout"] == ""
    assert os.read(0, 100) == stdin_pipe


@pytest.mark.skipif(not shutil.which("wc"), reason="needs wc")
def test_wc_without_file_counts_zero(stdin_pipe):
    assert _run("wc -l")["stdout"].split() == ["0"]


@pytest.mark.skipif(not shutil.which("sort"), reason="needs sort")
def test_later_stage_still_reads_previous_stage(stdin_pipe):
    result = _run("echo b | sort")
    assert result["stdout"].strip() == "b"
