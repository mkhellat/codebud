"""
codebud/loop.py

The turn loop. A user request no longer gets one plan and one answer: it
becomes a bounded sequence of rounds. In every round the model gets the
same prompt shape -- the planner prompt (whose static part Ollama keeps
cached) with this turn's observations so far -- and answers with exactly
one of:

  {"status": "reply", "reply": ...}       the turn ends with this reply
  {"status": "ok", "plan": [steps]}       the steps run (approved as the
                                          mode says); their results become
                                          observations for the next round

A plan the safety policy or the mode refuses, or one that is invalid, is
not run: why it was refused becomes an observation too, so the model can
correct itself in the next round -- whatever the reason was.

After each round whose steps ran, an ASSESS call with an answer-shaped
prompt (identity, history, observations, request; not the planner prompt)
decides: {"status": "answer", "answer"} ends the turn with that text, or
{"status": "more", "missing"} lets the next planner round run, with the
model's own "still missing" words added to the observations of the next
planner round only. Such a note is the model's earlier text, not tool
output, and a model echoes it, so the assess, final and review prompts
never carry it, and a round after the next does not either.

Only a round whose steps ran spends the rounds budget. A round that ran
nothing (a refused, invalid or unusable plan) spends a separate, fixed
allowance (LoopBudget.wasted), so a refusal does not take the place of a
round that would have read the files, and the loop still ends.

The turn stops on a reply or an answer; when either budget is spent;
or when a round's plan is identical to an earlier one of the same turn (no
progress). In the last two cases one final answer call (same answer-shaped
prompt, answer-only schema) answers from the observations it has.

At medium and high effort (codebud/effort.py: LoopBudget.review) a draft
answer from an assessment or the final call is reviewed once: one more
answer-shaped call with the draft added decides {"status": "confirmed"}
(the draft stands), {"status": "revised", "answer"} (that answer
replaces it) or {"status": "more", "missing"} (when a round remains, the
missing text joins the next planner round's observations and the loop goes on; the next draft
is reviewed again, so at most once per round; otherwise the draft stands).
An unusable review keeps the draft. The final call's answer is reviewed
too, but its "more" never starts a round.

Before a draft answer (an assessment's, or the planner's reply) is
reviewed or delivered, it is checked without a model (codebud/grounding.py,
#78): a project file whose content it describes must have been read,
written or patched by a step that succeeded, in this turn or an earlier
one, or been in this turn's project context. If not, the draft is not
delivered: the next planner round is told "still missing: a read of
<files>". At most once per turn, so a wrong finding costs one round at
most; the final call's answer is delivered unchanged, its findings only
recorded (TurnResult.unread).

A draft that passes that check is checked, again without a model, for
claims the turn's own step records contradict (codebud/contradiction.py,
#82): a directory said to be empty that a listing showed entries of, a
file said to exist that every step found missing, a build failure said to
remain after the last build exited 0. If so, the answer call is asked
once more, with the deciding step results quoted above its instruction,
and its answer becomes the draft; no planner round is started, since the
evidence is already in the observations. The two checks share one retry
per turn: after either has used it, findings are only recorded
(TurnResult.contradicted), as they are for the final call's answer.

The loop only decides; it neither prints nor asks. The caller passes
``execute`` (approve and run one round's steps: codebud.cli.steps
RoundRunner) and, optionally, ``think`` (wrap a model call, e.g. in a
progress indicator) and ``notice`` (tell the user about a round that did
not run).

The history gets one compact entry per turn: a line per round built from
each step's tool and target and its status -- never the model's
free-text description (security review M1) and never step output --
followed by the reply.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import contradiction, grounding, redact
from .llm_stub import num_ctx

# Control characters in a step's target, written as they are in the
# plan's JSON: a summary stays one line (nothing in a target can start a
# new line of the prompt), and stays exact.  It was shortened to 80
# characters with its whitespace squeezed, and a small model copied the
# shortened text into its next plan: a command cut inside a quote
# ("could not be parsed") or with its \n turned into a space (traced
# 2026-12-02).
_ONE_LINE = str.maketrans({"\n": "\\n", "\r": "\\r", "\t": "\\t"})


def _exact(text: Any) -> str:
    """``text`` on one line, every character kept."""
    return str(text).translate(_ONE_LINE)

# Planner statuses for a plan that was not run, and how the history
# names them.
_NOT_RUN = {"plan_refused": "refused", "plan_invalid": "invalid", "plan_error": "error"}

# Said to the user (and recorded) when the final call still did not reply.
FALLBACK_REPLY = (
    "No answer: the rounds for this request ran out before the model replied. "
    "The steps that ran and their output are shown above."
)


def step_summary(step: dict[str, Any]) -> str:
    """``tool(target)`` for a plan step, from its arguments: the path of a
    file tool, a patch's target file, a search query; a command as a
    terminal shows it, ``$ cmd``.  Asked "what is the command to ...", a
    3B model answered with the label itself, "command(du -sh .)"; shown as
    "$ du -sh ." it answered "du -sh" (traced 2026-12-03)."""
    from .tools.patcher import patch_target

    args = step.get("args") if isinstance(step.get("args"), dict) else {}
    tool = str(step.get("tool", "?"))
    if tool in ("file_read", "file_write"):
        target = args.get("path", "")
    elif tool == "patch":
        target = patch_target(str(args.get("patch") or "")) or ""
    elif tool == "command":
        target = args.get("cmd", "")
    elif tool == "web_search":
        target = args.get("query", "")
    else:
        target = ""
    if tool == "command":
        return f"$ {_exact(target)}"
    return f"{tool}({_exact(target)})"


# ---------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------

# Conservative characters per token, as the planner's estimate uses.
_CHARS_PER_TOKEN = 3

# One output longer than its cap keeps its head and tail in this ratio.
_HEAD = 2000
_TAIL = 800
_PER_STEP = _HEAD + _TAIL
_ERROR_LIMIT = 300

# Tokens of a prompt that observations cannot have: the planner prompt's
# static part (~1,500), the answer reserve (1,024) and room for the request.
_FIXED_TOKENS = 3000


@dataclass(frozen=True)
class LoopBudget:
    """How much one turn may use: model rounds that may run steps, the
    rounds that ran nothing it tolerates besides (``wasted``: a refused,
    invalid or unusable plan; such a round is not counted in ``rounds``),
    the share of the context window (num_ctx) the observations may take, and
    whether a review pass checks the answer (codebud/effort.py has the
    levels).

    The default fits a 3B model at num_ctx 8192: the planner prompt's
    static part is ~1,500 tokens, retrieved project context at most 25%,
    the observations 30% (~7,300 characters), and 1,024 tokens stay free
    for the answer, leaving room for the conversation history. Effort
    levels are other values of this object.
    """

    rounds: int = 3
    wasted: int = 3
    output_share: float = 0.30
    review: bool = False

    def output_chars(self) -> int:
        """Characters of step output the observations may hold: the share
        of num_ctx, but never so much that the planner prompt's fixed part
        (_FIXED_TOKENS) no longer fits beside it."""
        window = num_ctx()
        tokens = min(window * self.output_share, window - _FIXED_TOKENS)
        return max(0, int(tokens * _CHARS_PER_TOKEN))

    def per_step_chars(self) -> int:
        """Most characters one step's output may keep: a larger budget
        lets one big output keep more, not only more outputs."""
        return max(_PER_STEP, self.output_chars() // 3)


# ---------------------------------------------------------------------------
# What a turn is made of
# ---------------------------------------------------------------------------


@dataclass
class Round:
    """One round of a turn: the plan the model gave and what came of it.

    ``records`` (when the steps were offered to run) has one entry per
    step, in order: {"step", "status": ok | failed | skipped | refused |
    unconfirmed | "not run", "result": stdout/stderr/returncode when it
    ran, "error": text when refused or crashed, "why": for a step not run
    because an earlier one failed or was refused}. ``refusal`` (when the plan
    was not run at all) is the planner's status -- plan_refused,
    plan_invalid, plan_error (output that was not a complete plan, in
    any round) -- and ``error`` says why.
    """

    number: int
    steps: list[dict[str, Any]] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    refusal: str = ""
    error: str = ""


@dataclass
class RoundResult:
    """What ``execute`` reports for one round.

    ``stop``: the user ended the turn (quit). ``revision``: not None when
    the user asked, at the first plan, for a new one; the text is their
    note ("" for none). The round is then planned again.
    """

    records: list[dict[str, Any]] = field(default_factory=list)
    stop: bool = False
    revision: str | None = None


@dataclass
class TurnResult:
    """How a turn ended.

    status: "reply" (the model replied), "fallback" (it did not reply in
    the final call; ``reply`` is FALLBACK_REPLY), "stopped" (the user
    ended the turn before anything ran), or "llm_unavailable" (``error``
    says why).
    """

    status: str = "reply"
    reply: str = ""
    error: str = ""
    rounds: list[Round] = field(default_factory=list)
    # Project files the delivered answer describes and no step read
    # (grounding.py), when it was delivered anyway: the check had already
    # asked for its one round this turn, or no round was left.
    unread: list[str] = field(default_factory=list)
    # The step results the delivered answer contradicts (contradiction.py:
    # the evidence of each finding), when it was delivered anyway: the
    # turn's one check retry was used, or it is the final call's answer.
    contradicted: list[str] = field(default_factory=list)

    def records(self) -> list[dict[str, Any]]:
        """Every step record of the turn, round after round."""
        return [record for r in self.rounds for record in r.records]


# ---------------------------------------------------------------------------
# Observations: what the model sees of the steps run so far
# ---------------------------------------------------------------------------


def _cut(text: str, cap: int) -> str:
    """``text`` limited to about ``cap`` characters: head and tail kept
    (2/3 and 1/3 of the cap) with a marker for what was cut, and first a
    plain statement of how much of the whole is shown."""
    if len(text) <= cap:
        return text
    head = cap * _HEAD // _PER_STEP
    tail = cap - head
    cut = len(text) - head - tail
    shown = f"(showing the first {head:,} and the last {tail:,} of {len(text):,} characters)"
    return f"{shown}\n{text[:head]}\n[... {cut} characters cut ...]\n{text[len(text) - tail :]}"


def _fair_caps(sizes: list[int], total: int, per_step: int = _PER_STEP) -> list[int]:
    """A character cap per output: none above ``per_step``, and the caps sum
    to at most ``total``. Small outputs keep all they have; what they leave
    unused is shared equally among the larger ones, so the cut falls on the
    largest outputs first."""
    caps = [0] * len(sizes)
    left = total
    pending = sorted(range(len(sizes)), key=lambda i: sizes[i])
    while pending:
        share = min(per_step, left // len(pending))
        i = pending.pop(0)
        caps[i] = min(sizes[i], share)
        left -= caps[i]
    return caps


def _one_line(text: object, limit: int = _ERROR_LIMIT) -> str:
    return " ".join(str(text or "").split())[:limit]


def step_status(record: dict[str, Any]) -> str:
    """The ``-> ...`` part of a step line, for the model."""
    status = record.get("status")
    result = record.get("result") or {}
    if status in ("ok", "failed") and "returncode" in result:
        stages = result.get("pipestatus")
        if isinstance(stages, list) and len(stages) > 1:  # a pipeline
            return f"exit {result['returncode']} (stages: {' '.join(map(str, stages))})"
        return f"exit {result['returncode']}"
    if status == "ok":
        return "ok"
    error = _one_line(record.get("error"))
    if status == "refused":
        return f"refused: {error}"
    if status == "failed":
        return f"failed: {error}"
    if status == "skipped":
        return "not run (skipped by the user)"
    if status == "unconfirmed":
        return "not run (no one to confirm it)"
    if record.get("why"):
        return f"not run ({record['why']})"
    return "not run"


def _split_note(step: dict[str, Any], number: int) -> str:
    """For the first part of a planned `a && b` / `a ; b`: that it ran as
    separate steps (cmdline.split_sequences); "" otherwise."""
    seq = step.get("sequence")
    if not isinstance(seq, dict) or seq.get("part") != 1:
        return ""
    last = number + int(seq.get("parts", 1)) - 1
    cmd = _exact(seq.get("cmd", ""))
    return (
        f"  (steps {number}-{last} are the planned command `{cmd}`, run as separate "
        "steps: after && only if the step before succeeded, after ; regardless)"
    )


def _output(record: dict[str, Any]) -> str:
    result = record.get("result") or {}
    text = str(result.get("stdout") or "").strip("\n")
    if result.get("stderr"):
        text += "\n[stderr]\n" + str(result["stderr"]).strip("\n")
    written = _written(record)
    if written:
        text += "\n" + written
    return text.strip("\n")


def _written(record: dict[str, Any]) -> str:
    """For a file_write or patch step that succeeded, what it put in the
    file: the content written, or the patch applied.  The tool says only
    "Wrote N bytes to path"; a 3B model that wrote a program could not see
    it, judged the program missing, wrote the file again in every round
    and finally answered with code from memory that was not in the file
    (traced 2026-12-03).  Bounded with the other outputs (_fair_caps)."""
    if record.get("status") != "ok":
        return ""
    step = record.get("step") or {}
    args = step.get("args") if isinstance(step.get("args"), dict) else {}
    if step.get("tool") == "file_write" and isinstance(args.get("content"), str):
        return "the file now holds:\n" + args["content"].rstrip("\n")
    if step.get("tool") == "patch" and isinstance(args.get("patch"), str):
        return "the patch applied:\n" + args["patch"].rstrip("\n")
    return ""


def format_observations(rounds: list[Round], budget: LoopBudget | None = None) -> str:
    """The rounds so far as text for the model: per step a ``round K, step
    N: tool(target) -> status`` line and its output (stdout, stderr)
    indented; per plan that was not run a ``round K: plan not run: why``
    line. Secrets are masked (the backend may be remote).

    Bounded by ``budget``: the outputs of all rounds together keep at most
    its output_chars, one output at most its per_step_chars (head and tail
    kept); the largest outputs are cut first (_fair_caps). "" when there
    is nothing to show.
    """
    budget = budget or LoopBudget()
    mask = redact.redact if redact.enabled() else (lambda text: text)
    entries = [(r, rec) for r in rounds for rec in r.records]
    texts = [mask(_output(rec)) for _r, rec in entries]
    caps = _fair_caps([len(t) for t in texts], budget.output_chars(), budget.per_step_chars())
    outputs = {
        id(rec): (text, cap) for (_r, rec), text, cap in zip(entries, texts, caps, strict=True)
    }
    lines = []
    for r in rounds:
        if r.refusal:
            lines.append(mask(f"round {r.number}: plan not run: {_one_line(r.error)}"))
            continue
        for number, rec in enumerate(r.records, 1):
            summary = step_summary(rec.get("step") or {})
            text, cap = outputs[id(rec)]
            status = step_status(rec)
            if rec.get("status") == "ok" and status.startswith("exit 0") and not text:
                # A silent success looked unfinished to a 3B model (2026-12-08).
                status = "exit 0 (succeeded; it printed nothing)" + status[len("exit 0") :]
            lines.append(mask(f"round {r.number}, step {number}: {summary} -> {status}"))
            split = _split_note(rec.get("step") or {}, number)
            if split:  # `a && b` planned as one step, run as several
                lines.append(mask(split))
            note = (rec.get("result") or {}).get("note")
            if note:  # a fact the tool states about its output (file size)
                lines.append(f"  ({mask(str(note))})")
            if text:
                lines.extend(f"  {row}" for row in _cut(text, cap).splitlines())
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The history entry
# ---------------------------------------------------------------------------


def _short_status(record: dict[str, Any]) -> str:
    """A step's status for the history: no error text, no output."""
    status = record.get("status")
    result = record.get("result") or {}
    if status in ("ok", "failed") and "returncode" in result:
        return f"exit {result['returncode']}"
    if status in ("ok", "failed", "refused", "skipped"):
        return str(status)
    return "not run"


def history_entry(rounds: list[Round], tail: str = "") -> str:
    """The assistant's history entry for a turn: one line per round from
    each step's tool and target and status, then ``tail`` (the reply)."""
    lines = []
    for r in rounds:
        if r.refusal:
            state = f"not run (plan {_NOT_RUN.get(r.refusal, 'not run')})"
            parts = [f"{step_summary(s)} -> {state}" for s in r.steps] or [f"no plan ({state})"]
        else:
            parts = [
                f"{step_summary(rec.get('step') or {})} -> {_short_status(rec)}"
                for rec in r.records
            ]
        lines.append(f"round {r.number}: " + "; ".join(parts))
    if tail:
        lines.append(tail)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


def _plan_key(steps: list[dict[str, Any]]) -> str:
    """The plan without its ids and descriptions: two plans that do the
    same steps are the same plan."""
    return json.dumps(
        [[s.get("tool"), s.get("args")] for s in steps if isinstance(s, dict)],
        sort_keys=True,
        default=str,
    )


def _ran_rounds(rounds: list[Round]) -> int:
    """Rounds whose steps were run: the ones that spend ``budget.rounds``."""
    return sum(1 for r in rounds if not r.refusal)


def _something_ran(rounds: list[Round]) -> bool:
    return any(rec.get("status") in ("ok", "failed") for r in rounds for rec in r.records)


def run_turn(
    agent,
    message: str,
    execute: Callable[[int, list[dict[str, Any]], bool], RoundResult],
    *,
    think: Callable[[str, Callable], dict[str, Any]] | None = None,
    notice: Callable[[str], None] | None = None,
    budget: LoopBudget | None = None,
) -> TurnResult:
    """Play one user turn with ``agent`` (AgentCore: begin_turn,
    plan_round, end_turn).

    ``execute(round_number, steps, first)`` approves and runs one round's
    steps; ``first`` is True for the first plan of the turn the user sees
    (ask mode approves it; later rounds run read-only steps unasked).
    ``think(label, call)`` runs ``call(on_chunk)``, the model call, e.g.
    under a progress indicator labelled "round 2". ``notice(text)`` is
    told about a round whose plan did not run.

    Only rounds whose steps ran count against ``budget.rounds``; a round
    whose plan was refused, invalid or unusable counts against
    ``budget.wasted``. The loop goes on while both have room.
    """
    if budget is None:
        from . import effort  # imported here: effort imports this module

        budget = effort.budget()
    think = think or (lambda _label, call: call(None))
    notice = notice or (lambda _text: None)
    agent.begin_turn(message)
    turn = TurnResult()
    state = {"request": message}

    # The model's own "still missing" note after the last round. It is not
    # tool output, and the model echoes it, so only the planner round it
    # asked for sees it (see observations()).
    pending: list[str] = []

    def observations(with_note: bool = False) -> str:
        text = format_observations(turn.rounds, budget)
        return "\n".join([text, *pending]) if with_note and pending else text

    def ask() -> dict[str, Any]:
        label = f"round {len(turn.rounds) + 1}"
        obs = observations(with_note=True)
        return think(
            label,
            lambda on_chunk: agent.plan_round(state["request"], obs, on_chunk=on_chunk),
        )

    def assess(final: bool) -> dict[str, Any]:
        label = "final reply" if final else "checking the results"
        obs = observations()
        return think(
            label,
            lambda on_chunk: agent.assess_round(
                state["request"], obs, final=final, on_chunk=on_chunk
            ),
        )

    def review(draft: str) -> dict[str, Any]:
        obs = observations()
        return think(
            "reviewing the answer",
            lambda on_chunk: agent.review_round(state["request"], obs, draft, on_chunk=on_chunk),
        )

    # The checks of a draft (grounding.py, contradiction.py) share one
    # retry per turn: state["check_retry_used"].

    def unread(text: str) -> bool:
        """Whether ``text`` describes project files no step read, found
        while the turn's check retry is unused: the next planner round is
        then asked for the reads (grounding.py).  Later findings are only
        recorded."""
        found = grounding.turn_unread(agent, turn.rounds, text)
        if found and not state.get("check_retry_used"):
            state["check_retry_used"] = True
            after = f"after round {turn.rounds[-1].number}" if turn.rounds else "before any round"
            pending[:] = [f"{after}, still missing: {_unread_note(found)}"]
            return True
        turn.unread = found
        return False

    def contradicted(text: str) -> str:
        """``text``, or, when it states what this turn's step results
        contradict and the turn's check retry is unused, the answer call's
        answer asked for once more with those results quoted above its
        instruction (contradiction.py).  A failed or empty retry keeps
        ``text``.  Findings in what is returned are recorded."""
        found = contradiction.contradictions(text, turn.rounds)
        if found and not state.get("check_retry_used"):
            state["check_retry_used"] = True
            obs, note = observations(), contradiction.note(found)
            again = think(
                "checking the answer",
                lambda on_chunk: agent.assess_round(
                    state["request"], obs, final=True, note=note, on_chunk=on_chunk
                ),
            )
            if again.get("status") == "answer" and str(again.get("answer", "")).strip():
                text = str(again["answer"])
                found = contradiction.contradictions(text, turn.rounds)
                turn.unread = grounding.turn_unread(agent, turn.rounds, text)
        turn.contradicted = [f.evidence for f in found]
        return text

    seen: list[str] = []
    presented = False
    while (
        _ran_rounds(turn.rounds) < budget.rounds
        and len(turn.rounds) - _ran_rounds(turn.rounds) < budget.wasted
    ):
        out = ask()
        status = out.get("status")
        if status == "reply":
            reply = str(out.get("reply", ""))
            if unread(reply):
                continue  # not delivered: the next round is asked for the reads
            return _finish(agent, turn, "reply", reply=contradicted(reply))
        if status == "llm_unavailable":
            return _finish(agent, turn, str(status), error=str(out.get("error", "")))
        number = len(turn.rounds) + 1
        steps = out.get("plan") if isinstance(out.get("plan"), list) else []
        key = _plan_key(steps)
        if steps and key in seen:
            notice(f"Round {number}: the same plan as an earlier round; asking for an answer.")
            break
        seen.append(key)
        if status != "ok":
            error = str(out.get("error", "the plan was not usable"))
            turn.rounds.append(Round(number, steps, refusal=str(status), error=error))
            pending.clear()
            notice(f"Round {number}: {error} (the model sees this in the next round)")
            continue
        result = execute(number, steps, not presented)
        presented = True
        if result.revision is not None:
            note = result.revision
            state["request"] = message if not note else f"{message} (revision note: {note})"
            presented = False
            seen.remove(key)
            continue
        turn.rounds.append(Round(number, steps, records=result.records))
        pending.clear()
        if result.stop:
            if not _something_ran(turn.rounds):
                return _finish(agent, turn, "stopped")
            break
        if _ran_rounds(turn.rounds) >= budget.rounds:
            break  # the final call below is the assessment of the last round
        if _changed_files(result.records):
            # A change is checked before the turn can end: the next round
            # is asked for a check (the model picks it: build, run, tests).
            pending[:] = [f"after round {number}, still missing: {CHECK_NOTE}"]
            continue
        verdict = assess(final=False)
        if verdict.get("status") == "answer":
            draft = str(verdict.get("answer", ""))
            if unread(draft):
                continue  # rounds remain: the loop's condition
            draft = contradicted(draft)
            if not budget.review:
                return _finish(agent, turn, "reply", reply=draft)
            checked = review(draft)
            if checked.get("status") == "more":  # rounds remain: the loop's condition
                pending[:] = [
                    f"after round {number}, the draft answer was found lacking: "
                    f"{_one_line(checked['missing'])}"
                ]
                continue
            return _finish(agent, turn, "reply", reply=_reviewed(draft, checked))
        if verdict.get("status") == "llm_unavailable":
            return _finish(agent, turn, "llm_unavailable", error=str(verdict.get("error", "")))
        if verdict.get("status") == "more":
            pending[:] = [f"after round {number}, still missing: {_one_line(verdict['missing'])}"]
    return _final_round(agent, turn, assess, review if budget.review else None)


def _unread_note(files: list[str]) -> str:
    """What the planner round after a draft that describes unread project
    files is told is missing (grounding.py, #78)."""
    return f"a read of {', '.join(files)} (the draft answer describes them; no step read them)"


# Asked of the round after one that wrote or patched a file.  A 3B model
# did not check code it wrote -- not from a rule, an example or the
# assessment -- and answered with a C file that did not compile; with this
# note it planned "gcc -o log_calc log_calc.c" and ran the program
# (measured 2026-12-03).
CHECK_NOTE = "a check that the change works (build it, run it or run its tests)"


def _changed_files(records: list[dict[str, Any]]) -> bool:
    """Whether a file_write or patch step of these records succeeded."""
    return any(
        rec.get("status") == "ok"
        and (rec.get("step") or {}).get("tool") in ("file_write", "patch")
        for rec in records
    )


def _reviewed(draft: str, checked: dict[str, Any]) -> str:
    """The answer after a review: the revised one, else (confirmed, "more"
    with no round left, or an unusable review) the draft."""
    if checked.get("status") == "revised":
        return str(checked["answer"])
    return draft


def _final_round(agent, turn: TurnResult, assess, review=None) -> TurnResult:
    """The last call: the answer-shaped prompt, only an answer possible.
    With ``review``, the answer is reviewed once; a review that asks for
    more cannot start a round here (the rounds are spent, or the model
    made no progress), so the draft stands."""
    out = assess(final=True)
    status = out.get("status")
    if status == "answer":
        draft = str(out.get("answer", ""))
        if review is not None:
            draft = _reviewed(draft, review(draft))
        # No round is left to read a file the answer describes: it is
        # delivered as it is (changing it would filter the model's output),
        # and the finding is recorded.
        turn.unread = grounding.turn_unread(agent, turn.rounds, draft)
        turn.contradicted = [f.evidence for f in contradiction.contradictions(draft, turn.rounds)]
        return _finish(agent, turn, "reply", reply=draft)
    if status == "llm_unavailable":
        return _finish(agent, turn, "llm_unavailable", error=str(out.get("error", "")))
    return _finish(agent, turn, "fallback", reply=FALLBACK_REPLY)


def _finish(
    agent, turn: TurnResult, status: str, *, reply: str = "", error: str = ""
) -> TurnResult:
    turn.status, turn.reply, turn.error = status, reply, error
    agent.end_turn(history_entry(turn.rounds, reply or error))
    return turn
