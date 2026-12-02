"""
codebud/executor.py

This module defines the Executor class, which runs a Cursor-style linear plan.
The executor:

1. Receives a validated plan from the planner
2. Executes each step sequentially, its glob patterns expanded first
   (globbing.py) and checked again by the SafetyEngine as expanded
3. Calls the appropriate tool from the tool registry
4. Captures stdout, stderr, returncode, and metadata
5. Stores memory snapshots
6. Stops on the first error
7. Returns a structured result object

The executor does NOT:
- generate plans
- decide safety rules (it only asks the SafetyEngine, when given one,
  whether each step may run in the current mode)
- interact with the LLM
- handle UI logic
"""

from typing import Any

from codebud import globbing
from codebud import safety as _safety


class Executor:
    """
    Executes a linear plan step-by-step.

    Dependencies:
    - tool_registry: maps tool names → tool classes
    - sandbox: safe execution environment
    - memory_store: stores timeline snapshots
    """

    def __init__(self, tool_registry, sandbox, memory_store, safety=None):
        self.tool_registry = tool_registry
        self.sandbox = sandbox
        self.memory = memory_store
        self.safety = safety

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute_plan(self, plan_output: dict[str, Any]) -> dict[str, Any]:
        """
        Execute a validated plan.

        Returns:
        {
            "status": "ok",
            "results": {
                "step_0": {
                    "stdout": "...",
                    "stderr": "",
                    "returncode": 0,
                    "metadata": {...}
                },
                ...
            }
        }

        Or on error:
        {
            "status": "step_error",
            "error": "Command failed",
            "step": {...}
        }
        """

        plan = plan_output.get("plan", [])
        results = {}

        for step in plan:
            # Glob patterns are expanded here, once, right before the step
            # runs: everything after this -- the safety checks, the
            # recorders, the tool -- sees and runs the same argv
            # (globbing.py). A step already expanded (cli/steps.py, which
            # shows the expansion first) is left as it is.
            try:
                step = globbing.expand_step(step)
            except (globbing.GlobError, OSError) as exc:
                reason = f"refused: {exc}"
                _safety.record_step("refused", step, {"error": reason})
                return {"status": "step_refused", "error": reason, "step": step}

            step_id = step["id"]
            tool_name = step["tool"]
            args = step["args"]

            if self.safety is not None:
                allowed, reason = self.safety.may_execute(step)
                if not allowed:
                    _safety.record_step("refused", step, {"error": reason})
                    return {"status": "step_refused", "error": reason, "step": step}

            # A step that cannot be recorded does not run (step recorders,
            # safety.py: the evidence log of an engagement).
            unrecorded = _safety.record_step("start", step)
            if unrecorded:
                return {"status": "step_refused", "error": unrecorded, "step": step}

            tool = self.tool_registry.get(tool_name)
            # What the step could create: the full-auto policy lets the
            # session delete what it made itself (autopolicy.py).
            track = getattr(self.safety, "track_start", None)
            seen = track(step) if track else None

            # Execute the tool
            try:
                tool_result = tool.run(args)
            except Exception as e:
                self._track_done(step, seen)
                _safety.record_step("done", step, {"error": f"crashed: {e}"})
                return {
                    "status": "step_error",
                    "error": f"Tool '{tool_name}' crashed: {e}",
                    "step": step,
                }

            self._track_done(step, seen)

            # Validate tool result structure
            if not self._validate_tool_result(tool_result):
                _safety.record_step("done", step, {"error": "malformed result"})
                return {
                    "status": "step_error",
                    "error": f"Tool '{tool_name}' returned malformed result",
                    "step": step,
                }

            # Store result
            results[step_id] = {
                "stdout": tool_result.get("stdout", ""),
                "stderr": tool_result.get("stderr", ""),
                "returncode": tool_result.get("returncode", 0),
                "metadata": {"description": step["description"], "tool": tool_name, "args": args},
            }
            if "pipestatus" in tool_result:  # a pipeline: every stage's exit status
                results[step_id]["pipestatus"] = tool_result["pipestatus"]

            # Add memory snapshot
            self.memory.add_snapshot(step, results[step_id])
            # Recorded after it ran; a failure here is reported with the step.
            late = _safety.record_step("done", step, results[step_id])
            if late:
                results[step_id]["stderr"] += f"\ncodebud: {late}"

            # Stop on error
            if tool_result.get("returncode", 0) != 0:
                return {
                    "status": "step_error",
                    "error": f"Step '{step_id}' failed",
                    "step": step,
                    "result": results[step_id],  # its output: why it failed
                }

        return {"status": "ok", "results": results}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _track_done(self, step: dict[str, Any], seen) -> None:
        if seen is not None:
            self.safety.track_done(step, seen)

    def _validate_tool_result(self, result: dict[str, Any]) -> bool:
        """
        Ensures tool results follow the contract:

        {
            "stdout": "...",
            "stderr": "...",
            "returncode": 0
        }
        """
        if not isinstance(result, dict):
            return False

        if "stdout" not in result:
            return False
        if "stderr" not in result:
            return False
        if "returncode" not in result:
            return False

        return True
