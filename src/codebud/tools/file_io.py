"""
codebud/tools/file_io.py

This module defines two tools:

1. FileWriteTool  (tool name: "file_write")
   - Creates or overwrites a file with the given content, inside the
     project only (confine.py).

2. FileReadTool   (tool name: "file_read")
   - Reads the content of a file and returns it in stdout; never
     codebud's own files or the user's secret files (confine.py). A
     glob pattern reads every file it matches, each under a
     ``==> path <==`` header (globbing.py), each confined on its own.

Both tools follow the Cursor-style tool contract:
{
    "stdout": "...",
    "stderr": "...",
    "returncode": 0
}
"""

import os
from typing import Any

from codebud import confine, globbing


class FileWriteTool:
    """
    Create or overwrite a file.

    Args:
    {
        "path": "path/to/file",
        "content": "file content"
    }
    """

    description = "Create or overwrite a file."
    usage_hint = (
        'Required: "path" (str). Use for new files or full rewrites. Give only the path and a '
        "description: the content is written for you, from the request and the results."
    )
    required_args = ("path",)  # content defaults to ""

    def run(self, args: dict[str, Any]) -> dict[str, Any]:
        path = args.get("path")
        content = args.get("content", "")

        if not path:
            return {"stdout": "", "stderr": "Missing required argument: path", "returncode": 1}

        try:
            target = confine.check_write(path)  # inside the project only
        except confine.ConfinementError as e:
            return {"stdout": "", "stderr": str(e), "returncode": 1}

        try:
            os.makedirs(target.parent, exist_ok=True)
            with confine.open_for_write(target) as f:
                f.write(content)

            return {
                "stdout": f"Wrote {len(content)} bytes to {target}",
                "stderr": "",
                "returncode": 0,
            }

        except Exception as e:
            return {"stdout": "", "stderr": f"FileWriteTool error: {e}", "returncode": 1}


class FileReadTool:
    """
    Read a file and return its content in stdout.

    Args:
    {
        "path": "path/to/file"
    }
    """

    description = (
        "Read a file and return its content. The path may be a glob pattern "
        "(notes/*.txt, src/*/main.py): every file it matches is read."
    )
    usage_hint = (
        'Required: "path" (str). A named file, or a glob pattern to read every '
        "file it matches; never a directory."
    )
    required_args = ("path",)

    def run(self, args: dict[str, Any]) -> dict[str, Any]:
        path = args.get("path")

        if not path:
            return {"stdout": "", "stderr": "Missing required argument: path", "returncode": 1}

        # A pattern is read file by file (globbing.py): the expansion the
        # safety checks judged (args["paths"], set by the executor), or,
        # when the tool is run on its own, the pattern expanded here.
        paths = args.get("paths")
        if not isinstance(paths, list):
            try:
                paths = globbing.read_matches(path)
            except (globbing.GlobError, OSError) as e:
                return {"stdout": "", "stderr": f"FileReadTool error: {e}", "returncode": 1}
        if paths is not None:
            return self._read_many([str(p) for p in paths])
        return self._read_one(path)

    def _read_many(self, paths: list[str]) -> dict[str, Any]:
        """Each of ``paths`` under a ``==> path <==`` header, as head does
        with several files; a directory is skipped, a refused or unreadable
        file shows its error under its header."""
        parts: list[str] = []
        read: list[str] = []
        skipped: list[str] = []
        sizes: dict[str, int] = {}
        for p in paths:
            if os.path.isdir(p):
                skipped.append(p)
                parts.append(f"==> {p} <==\n(a directory: skipped)\n")
                continue
            result = self._read_one(p, sizes)
            if result["returncode"] == 0:
                content = result["stdout"]
                end = "" if not content or content.endswith("\n") else "\n"
                parts.append(f"==> {p} <==\n{content}{end}")
                read.append(f"{p} ({sizes[p]:,} bytes)")
            else:
                parts.append(f"==> {p} <==\n{result['stderr']}\n")
        failed = len(paths) - len(read) - len(skipped)
        note = f"{len(read)} file{'' if len(read) == 1 else 's'}" + (
            ": " + ", ".join(read) if read else ""
        )
        if skipped:
            note += f"; {len(skipped)} director{'y' if len(skipped) == 1 else 'ies'} skipped"
        if failed:
            note += f"; {failed} not read"
        return {
            "stdout": "\n".join(parts),
            "stderr": "" if read else "no file matched by the pattern could be read",
            "returncode": 0 if read else 1,
            "note": note,
        }

    def _read_one(self, path: str, sizes: dict[str, int] | None = None) -> dict[str, Any]:
        """``path``'s content (confined: confine.py); its size in bytes
        goes into ``sizes`` when given."""
        try:
            source = confine.check_read(path)  # never codebud's or secret files
        except confine.ConfinementError as e:
            return {"stdout": "", "stderr": str(e), "returncode": 1}

        if not source.exists():
            # A pattern reaches here only when it matched nothing.
            missing = globbing.no_match(path) if globbing.is_pattern(path) else f"File not found: {path}"
            return {"stdout": "", "stderr": missing, "returncode": 1}

        try:
            with confine.open_for_read(source) as f:
                size = os.fstat(f.fileno()).st_size
                content = f.read()

            # The size is a fact for whoever sees only part of the output.
            # Lines are counted from the content already read (one pass,
            # no second read).
            lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
            note = f"file size: {size:,} bytes, {lines:,} lines"
            result = {"stdout": content, "stderr": "", "returncode": 0, "note": note}
            if sizes is not None:
                sizes[path] = size
            return result

        # The file is opened through a descriptor (confine.py), so the
        # error names that number, not the file: name the step's path.
        except IsADirectoryError:
            return {"stdout": "", "stderr": f"{path} is a directory", "returncode": 1}
        except OSError as e:
            reason = e.strerror or str(e)
            return {
                "stdout": "",
                "stderr": f"FileReadTool error: {path}: {reason}",
                "returncode": 1,
            }
        except Exception as e:
            return {"stdout": "", "stderr": f"FileReadTool error: {path}: {e}", "returncode": 1}
