"""
codebud/core.py

This module defines the AgentCore class, the central orchestrator of the
privacy-first, local coding agent. It coordinates:

- LLM-driven planning
- Step execution
- Safety validation
- Memory timeline snapshots
- Tool registry access
- Sandbox execution
- Regeneration logic

AgentCore.run_turn(message, execute) plays a user turn as the bounded
rounds of the turn loop (codebud/loop.py); handle_user_message(message)
only plans (round 1: a plan, a chat reply or an error, nothing runs). The
CLI drives everything else through the public methods.

This file contains no UI logic. It is purely the internal agent brain.
"""

import json
import logging
import os
import secrets
from collections.abc import Callable
from typing import Any

from . import loop
from .executor import Executor
from .llm_stub import (
    LLMUnavailable,
    ModelHeartbeat,
    backend,
    call_llm_answer,
    call_llm_assess,
    call_llm_content,
    call_llm_missing,
    call_llm_plain,
    call_llm_review,
    call_llm_revision,
    list_models,
    num_ctx,
    prewarm_model,
    summarize_conversation,
    warm_model_sync,
)
from .loop import step_summary
from .memory import MemoryStore
from .modes import MODES
from .planner import LLMPlanner
from .rag.context import context_block, retrieve
from .rag.context import enabled as rag_enabled
from .safety import SafetyEngine
from .sandbox import Sandbox
from .tools.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)


def model_integrity_problem(model: str) -> str | None:
    """Why ``model`` may not be used while an integrity manifest exists
    (not pinned, digest changed, Ollama unreachable, damaged manifest),
    or None -- for a model taken into use mid-session: /model, /rag on,
    codebud index."""
    from . import integrity, llm_stub

    try:
        manifest = integrity.load()
    except integrity.IntegrityError as exc:
        return str(exc)
    if manifest is None:
        return None
    digests = llm_stub.model_digests()
    if digests is None:
        return "cannot reach Ollama to check the model digests"
    problems = integrity.check_models(manifest, [model], digests)
    return problems[0] if problems else None



def project_files_block() -> str:
    """The PROJECT FILES block for the current project ("" if it cannot
    be listed): its file names within a share of the context window."""
    from . import projectmap
    from .llm_stub import num_ctx
    from .rag.indexer import project_root

    try:
        names = projectmap.project_files(project_root())
    except OSError as exc:
        logger.info("No project file list: %s", exc)
        return ""
    return projectmap.block(names, int(num_ctx() * projectmap.MAP_SHARE))

class AgentCore:
    """
    The central orchestrator of the agent.

    Responsibilities:
    - Receive user messages
    - Ask the LLM to generate a plan
    - Validate the plan
    - Execute steps (when requested)
    - Store memory snapshots
    """

    def __init__(self):
        # Initialize subsystems
        self.sandbox = Sandbox()
        self.tool_registry = ToolRegistry(self.sandbox)
        self.safety = SafetyEngine()
        self.memory = MemoryStore()
        self.planner = LLMPlanner(self.tool_registry, self.safety)
        self.executor = Executor(self.tool_registry, self.sandbox, self.memory, safety=self.safety)

        # Store last user message for regeneration
        self.last_user_message = None
        # Project-index chunks retrieved for the last request (phase 9), and
        # whether to retrieve at all (CODEBUD_RAG, --no-rag, /rag on|off).
        self.last_context: list = []
        self.context_tag: str = ""
        self.project_files: str = ""  # the PROJECT FILES block of the turn
        self._rag = rag_enabled()

        # Rolling conversation history: list of {"role": "user"|"assistant", "content": str}
        self._history: list[dict[str, str]] = []

        # Start loading the model immediately so it's ready before the first request
        prewarm_model()

        # Keep the Ollama model loaded for the lifetime of this session
        self._heartbeat = ModelHeartbeat()
        self._heartbeat.start()

    def close(self) -> None:
        """End the session.  Stops the heartbeat so Ollama can unload the model."""
        self._heartbeat.stop()

    def __del__(self) -> None:
        self.close()

    # ----------------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------------

    def run_turn(
        self,
        message: str,
        execute: Callable[[int, list[dict[str, Any]], bool], loop.RoundResult],
        *,
        think: Callable | None = None,
        notice: Callable[[str], None] | None = None,
        budget: loop.LoopBudget | None = None,
    ) -> loop.TurnResult:
        """Play one user turn: bounded rounds of plan -> run -> observe,
        ending with the model's reply (codebud/loop.py run_turn).

        ``execute(round_number, steps, first)`` approves and runs a round's
        steps and returns a loop.RoundResult; codebud.cli.steps.RoundRunner
        is the one the CLI uses. Every step still goes through the executor
        and so the safety engine, the scope guard, integrity and the
        evidence recorder.
        """
        return loop.run_turn(self, message, execute, think=think, notice=notice, budget=budget)

    def handle_user_message(
        self,
        message: str,
        on_chunk: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Plan ``message`` without running anything: the turn's first round
        only (`codebud plan`, plan mode, evaluation scripts).

        Returns the plan, {"status": "chat_reply", "reply": ...}, or an
        error (plan_refused, plan_invalid, plan_error, llm_unavailable).
        ``on_chunk`` is forwarded to the LLM backend to drive a live
        progress indicator in the CLI without coupling display logic to
        this class.
        """
        self.begin_turn(message)
        plan_output = self.plan_round(message, on_chunk=on_chunk)
        status = plan_output.get("status")

        # The mode or the safety policy forbids this plan, or the model's
        # steps miss required arguments: report it rather than chatting.
        if status not in ("ok", "reply"):
            self.end_turn(str(plan_output.get("error", status)))
            return plan_output

        # The request needs no step: the planner answered it directly.
        if status == "reply":
            reply = plan_output["reply"]
            self.end_turn(reply)
            return {"status": "chat_reply", "reply": reply}

        # Validate plan structure
        if not self._validate_plan(plan_output):
            self.end_turn("plan_error: malformed plan")
            return {"status": "plan_error", "error": "Planner returned malformed plan"}

        # Record a compact assistant turn so the model sees what it planned.
        # It is built from what each step does (its tool and target), not
        # from the model's free-text description: text injected into a
        # description must not carry into later prompts or /compact
        # summaries (security review M1).
        step_summaries = ", ".join(step_summary(s) for s in plan_output.get("plan", []))
        self.end_turn(f"planned: {step_summaries}")
        return plan_output

    # -- the turn loop's primitives (codebud/loop.py) ----------------------

    def begin_turn(self, message: str) -> None:
        """Start a turn: retrieve project context, record the request."""
        self.last_user_message = message
        # The full-auto policy clears a soft deny whose target this request
        # names (autopolicy.py).
        self.safety.begin_turn(message)
        # Project context from the index, if the project has one (phase 9).
        self.last_context = retrieve(message, history=self._history) if self._rag else []
        # The project's files by name (projectmap.py): computed once per
        # turn, so every round of the turn shows the same block.
        self.project_files = project_files_block()
        # One fence tag for the whole turn: the context block then reads the
        # same in every round, and Ollama's prompt cache can reuse it.
        self.context_tag = secrets.token_hex(6)
        self._history.append({"role": "user", "content": message})

    def plan_round(
        self,
        request: str,
        observations: str = "",
        *,
        on_chunk: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """One model call of the turn: the planner prompt with the history
        before this turn, the project context, ``observations`` (this
        turn's step results so far) and ``request``.

        Unusable output (a plan_error) is not retried: the loop records it
        as a round the model sees next time.  Only the OpenAI backend,
        which is sent no schema and may answer in prose, still gets a
        plain-text reply when the first round gives no usable JSON.
        """
        plan_output = self.planner.generate_plan(
            request,
            on_chunk=on_chunk,
            history=self._history[:-1],  # exclude this turn's request
            context_hits=self.last_context,
            observations=observations,
            context_tag=self.context_tag or None,
            project_files=self.project_files,
        )
        if plan_output.get("status") == "ok":
            try:
                self._write_contents(plan_output["plan"], request, observations, on_chunk)
            except LLMUnavailable as exc:
                return {"status": "llm_unavailable", "error": str(exc)}
            return plan_output
        if plan_output.get("status") != "plan_error" or observations or backend() != "openai":
            return plan_output
        try:
            reply = call_llm_plain(
                request,
                history=self._history[:-1],
                on_chunk=on_chunk,
                context_block=context_block(self.last_context, tag=self.context_tag or None),
                mode=self.safety.mode,
            )
        except LLMUnavailable as exc:
            return {"status": "llm_unavailable", "error": str(exc)}
        return {"status": "reply", "reply": reply or "(no reply)"}

    def _write_contents(
        self,
        steps: list[dict[str, Any]],
        request: str,
        observations: str,
        on_chunk: Callable[[str], None] | None = None,
    ) -> None:
        """Give every file_write step of a plan its content, written as plain
        text by its own call (llm_stub.call_llm_content); content the model
        put in the plan's JSON is replaced.  Done before the plan is shown,
        approved or checked, so all of that sees the content that runs."""
        for step in steps:
            if step.get("tool") != "file_write" or not isinstance(step.get("args"), dict):
                continue
            args = step["args"]
            args["content"] = call_llm_content(
                request,
                observations,
                str(args.get("path", "")),
                str(step.get("description", "")),
                history=self._history[:-1],
                on_chunk=on_chunk,
                mode=self.safety.mode,
            )

    def assess_round(
        self,
        request: str,
        observations: str,
        *,
        final: bool = False,
        note: str = "",
        on_chunk: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """After a round's steps ran: an answer-shaped model call (not the
        planner prompt) that decides, as JSON, whether the observations
        answer the request; if they do, a second call writes the answer as
        plain text ({"status": "answer", "answer"}); if not, a second, plain
        call says what is still missing ({"status": "more", "missing"}).
        ``final``: no decision, only the plain answer.  ``note``: for the
        plain answer, step results a draft answer contradicted
        (contradiction.py), shown above its instruction.  Unusable output
        is {"status": "assess_error"}."""
        history = self._history[:-1]
        mode = self.safety.mode
        try:
            if not final:
                raw = call_llm_assess(
                    request, observations, history=history, on_chunk=on_chunk, mode=mode
                )
                try:
                    out = json.loads(raw)
                except Exception:
                    return {"status": "assess_error", "error": "LLM returned invalid JSON"}
                if not isinstance(out, dict) or out.get("status") not in ("answer", "more"):
                    return {"status": "assess_error", "error": "LLM returned an unusable assessment"}
                if out["status"] == "more":
                    note = call_llm_missing(
                        request, observations, history=history, on_chunk=on_chunk, mode=mode
                    )
                    if note:
                        return {"status": "more", "missing": note}
                    return {"status": "assess_error", "error": "the model's note was empty"}
            text = call_llm_answer(
                request, observations, history=history, on_chunk=on_chunk, mode=mode, note=note
            )
        except LLMUnavailable as exc:
            return {"status": "llm_unavailable", "error": str(exc)}
        if not text:
            return {"status": "assess_error", "error": "the model's answer was empty"}
        return {"status": "answer", "answer": text}

    def review_round(
        self,
        request: str,
        observations: str,
        draft: str,
        *,
        on_chunk: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """The review pass: one model call that checks ``draft`` against
        the observations. Returns {"status": "confirmed"}, {"status":
        "revised", "answer"} (the answer from a second, plain-text call),
        {"status": "more", "missing"}, or
        {"status": "review_error"} for unusable output (the caller keeps
        the draft) or {"status": "llm_unavailable"}."""
        try:
            raw = call_llm_review(
                request,
                observations,
                draft,
                history=self._history[:-1],
                on_chunk=on_chunk,
                mode=self.safety.mode,
            )
        except LLMUnavailable as exc:
            return {"status": "llm_unavailable", "error": str(exc)}
        try:
            out = json.loads(raw)
        except Exception:
            return {"status": "review_error", "error": "LLM returned invalid JSON"}
        if isinstance(out, dict):
            status = out.get("status")
            if status == "confirmed":
                return {"status": "confirmed"}
            if status == "revised":
                try:
                    text = call_llm_revision(
                        request,
                        observations,
                        draft,
                        history=self._history[:-1],
                        on_chunk=on_chunk,
                        mode=self.safety.mode,
                    )
                except LLMUnavailable as exc:
                    return {"status": "llm_unavailable", "error": str(exc)}
                if text:
                    return {"status": "revised", "answer": text}
            if status == "more" and str(out.get("missing") or "").strip():
                return {"status": "more", "missing": str(out["missing"])}
        return {"status": "review_error", "error": "LLM returned an unusable review"}

    def end_turn(self, content: str) -> None:
        """End a turn: record the assistant's entry (loop.history_entry)."""
        self._history.append({"role": "assistant", "content": content})

    def clear_history(self) -> None:
        """Wipe the conversation history (used by /clear in chat mode)."""
        self._history.clear()

    def get_history(self) -> list[dict[str, str]]:
        """Return a copy of the conversation history (used by /history in chat mode)."""
        return list(self._history)

    def restore_history(self, history: list[dict[str, str]]) -> None:
        """Replace the conversation history (used by chat --resume)."""
        self._history[:] = list(history)

    def is_powerful(self, step: dict[str, Any]) -> bool:
        """Return whether ``step`` runs code or changes files."""
        return self.safety.is_powerful(step)

    def confirmation_reason(self, step: dict[str, Any]) -> str | None:
        """Why ``step`` needs a "y" in auto mode and `run` (None: it does not)."""
        return self.safety.confirmation_reason(step)

    def soft_denial(self, step: dict[str, Any]) -> str | None:
        """Why the full-auto policy stops ``step`` unless the user approves
        it (None: it is not stopped, or not by a soft deny)."""
        return self.safety.soft_denial(step)

    def approve_step(self, step: dict[str, Any]) -> None:
        """The user approved a soft-denied ``step`` for this turn."""
        self.safety.approve(step)

    def is_harmless(self, step: dict[str, Any]) -> bool:
        """Whether ``step`` only reads (file_read, a harmless-list command):
        in ask mode, later rounds of a turn run such steps without asking."""
        return self.safety.is_harmless(step)

    def get_rag(self) -> bool:
        """Whether requests get project context from the index."""
        return self._rag

    def set_rag(self, on: bool) -> None:
        """Turn project context on or off for this session (/rag on|off)."""
        self._rag = on

    def get_mode(self) -> str:
        """Return the active agent mode (see codebud/modes.py)."""
        return self.safety.mode

    def set_mode(self, mode: str) -> tuple[bool, str]:
        """Switch the agent mode; the SafetyEngine enforces it from now on."""
        if mode not in MODES:
            return False, f"Unknown mode '{mode}'. Choose one of: {', '.join(MODES)}."
        self.safety.mode = mode
        return True, f"Mode: {mode}"

    def reload_policy(self) -> None:
        """Re-read the policy files (after a profile switch)."""
        self.safety.reload()

    def get_model(self) -> str:
        """Return the active OLLAMA_MODEL, or '' if unset."""
        return os.environ.get("OLLAMA_MODEL", "")

    def set_model(
        self,
        model: str,
        on_chunk: Callable[[str], None] | None = None,
    ) -> tuple[bool, str]:
        """Switch the active model and warm it before returning.

        Validates the model is actually downloaded (never auto-pulls — the
        user must run `ollama pull <name>` themselves), then blocks on a
        synchronous streamed warmup call so the model is loaded before the
        next real request. on_chunk is forwarded to drive a live progress
        indicator the same way handle_user_message does.

        Returns (success, message). On failure OLLAMA_MODEL is left
        unchanged so a bad switch doesn't break an otherwise-working session.
        """
        available = list_models()
        if not available:
            return False, "Could not reach Ollama to verify available models."
        if model not in available:
            return False, f"Model '{model}' is not downloaded. Run: ollama pull {model}"
        problem = model_integrity_problem(model)
        if problem:
            return False, f"Not switching: {problem} (codebud integrity pin --model {model})"

        previous = os.environ.get("OLLAMA_MODEL")
        os.environ["OLLAMA_MODEL"] = model
        if not warm_model_sync(model, on_chunk=on_chunk):
            if previous is not None:
                os.environ["OLLAMA_MODEL"] = previous
            else:
                os.environ.pop("OLLAMA_MODEL", None)
            return False, f"Failed to warm up '{model}'; kept using the previous model."
        return True, f"Switched to '{model}'."

    def context_usage(self) -> tuple[int, int]:
        """Return (estimated tokens of the next planner prompt, context window).

        Used by chat to tell the user when the conversation is filling the
        context window, before the planner has to start dropping old turns.
        """
        tokens = self.planner.estimate_prompt_tokens(self._history, self.last_context)
        return tokens, num_ctx()

    def compact_history(
        self,
        keep_last: int = 2,
        on_chunk: Callable[[str], None] | None = None,
    ) -> tuple[bool, str]:
        """Replace all but the last ``keep_last`` history entries with a summary.

        Used by /compact in chat mode to shrink a long conversation. The
        summary is stored as a single {"role": "summary"} entry, which the
        planner renders like any other turn. If the model returns no summary,
        history is left unchanged. Returns (success, message).
        """
        older = self._history[:-keep_last] if keep_last else list(self._history)
        if len(older) < 2:
            return False, "Nothing to compact yet."
        summary = summarize_conversation(older, on_chunk=on_chunk)
        if not summary.strip():
            return False, "Could not get a summary from the model; history unchanged."
        recent = self._history[len(older) :]
        before = sum(len(t["content"]) for t in older)
        self._history[:] = [{"role": "summary", "content": summary}, *recent]
        return True, (
            f"Compacted {len(older)} entries ({before} chars) into a "
            f"{len(summary)}-char summary; kept the last {len(recent)}."
        )

    def undo_last_turn(self) -> bool:
        """Remove the last user+assistant turn pair (used by /undo in chat mode).

        Returns True if a turn pair was removed, False if history was cleared
        instead because fewer than two entries remained.
        """
        if len(self._history) >= 2:
            self._history.pop()
            self._history.pop()
            return True
        self._history.clear()
        return False

    def _validate_plan(self, plan_output: dict[str, Any]) -> bool:
        """
        Ensures the plan follows the Cursor-style contract:

        {
            "status": "ok",
            "plan": [
                {
                    "id": "step_0",
                    "description": "...",
                    "tool": "file_write",
                    "args": {...}
                },
                ...
            ]
        }
        """
        plan = plan_output.get("plan")
        if not isinstance(plan, list):
            return False

        for step in plan:
            if not isinstance(step, dict):
                return False
            if "id" not in step:
                return False
            if "description" not in step:
                return False
            if "tool" not in step:
                return False
            if "args" not in step:
                return False

            # Validate tool exists
            if not self.tool_registry.has(step["tool"]):
                return False

            # Validate safety
            if not self.safety.validate_step(step):
                return False

        return True
