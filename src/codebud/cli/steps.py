"""
codebud/cli/steps.py

Running a round's steps one by one -- shared by `codebud run`, `codebud
plan --execute` and `codebud chat`, which used to have a copy each.

How much is asked depends on the approval policy:

- "ask"        every step: "Execute step N? [y/N/a(all)/q(quit)]"; "a" runs
               the rest without asking, "q" stops (chat in ask/edit mode,
               run -i). In a later round of a turn (``later``), read-only
               steps (AgentCore.is_harmless) run without asking: the user
               approved the turn's first plan; every other step is asked.
- "auto"       steps run unprompted, except those with a confirmation
               reason -- powerful commands, web searches -- which ask
               "Run it? [y/N]" (chat in auto mode, run)
- "full-auto"  nothing is asked (chat in full-auto mode, run --yes,
               plan --execute --yes)

Whatever the policy, a step the full-auto policy stops with a soft deny
(AgentCore.soft_denial, autopolicy.py) is asked about when ``ask_soft``:
"Run it anyway? [y/N]" -- chat always, run only with -i. A "y" approves
that step for this turn; otherwise the executor refuses it and the model
sees why. Unattended runs never ask.

Each step's glob patterns are expanded before it is shown (globbing.py);
the header shows ``pattern  ->  expansion``, and the confirmations, the
soft deny and the executor all judge the expanded command.

After a step fails or is refused, the steps after it that could change
something do not run; steps that only read (AgentCore.is_harmless) still
do, since they cost nothing and may explain the failure.

A planned `a && b` or `a ; b` arrives as one step per command (cmdline.
split_sequences). A part after `&&` runs only if the part before it ran
and succeeded -- even a step that only reads: `&&` is the plan's own
condition, stronger than the rule above. A part after `;` runs whatever
became of the parts before it in the same command; a failure of another
step still stops it as above. The model sees
all of it in the next round of the turn (codebud/loop.py). RoundRunner is the turn loop's
``execute``: it shows each round's plan, asks for the first plan's review
when the caller wants one, runs the steps and adds them up for the caller.
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from codebud import cmdline, globbing, privacy
from codebud.cli.display import (
    print_plan,
    print_round,
    print_status,
    print_step_header,
    print_step_result,
    print_warning,
)
from codebud.cli.errors import print_error
from codebud.loop import RoundResult
from codebud.safety import egress_reason

POLICIES = ("ask", "auto", "full-auto")


@dataclass
class StepsOutcome:
    ran: int = 0
    failed: bool = False  # a step failed or was refused (later steps that change things did not run)
    unconfirmed: int = 0  # needed a "y" but nobody could answer (no terminal)
    changed_files: bool = False  # a step could have changed project files
    aborted: bool = False  # the user answered "q": the turn stops
    last_output: dict[str, Any] | None = None
    outputs: list[dict[str, Any]] = field(default_factory=list)
    # One entry per step, in order: {"step": the step dict, "status": ok |
    # failed | skipped | refused | unconfirmed | "not run", "result":
    # stdout/stderr/returncode when it ran, "error": text when refused or
    # crashed, "why": for a step not run after an earlier one failed, "step N
    # failed" or "step N was refused"}. They become the turn loop's observations.
    records: list[dict[str, Any]] = field(default_factory=list)

    def add(self, other: "StepsOutcome") -> None:
        """Add one round's outcome to this (a turn's) total."""
        self.ran += other.ran
        self.failed |= other.failed
        self.unconfirmed += other.unconfirmed
        self.changed_files |= other.changed_files
        self.aborted |= other.aborted
        if other.last_output is not None:
            self.last_output = other.last_output
        self.outputs.extend(other.outputs)
        self.records.extend(other.records)


def policy_for_mode(mode: str) -> str:
    """The approval policy for a chat mode (plan mode never gets here)."""
    return mode if mode in ("auto", "full-auto") else "ask"


def _may_change_files(agent, step: dict) -> bool:
    if step.get("tool") in ("file_write", "patch") or agent.is_powerful(step):
        return True
    # full-auto runs programs on no list: any command that does not only
    # read could change files.
    full_auto = getattr(agent, "get_mode", lambda: "")() == "full-auto"
    harmless = getattr(agent, "is_harmless", None)
    return full_auto and step.get("tool") == "command" and not (harmless and harmless(step))


def _ask(prompt: str) -> str | None:
    """The answer, lower-cased; None if nobody can answer (end of input)."""
    try:
        return input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        return None


def run_steps(
    agent,
    steps: list[dict],
    policy: str,
    *,
    later: bool = False,
    verbose: bool = False,
    full_output: bool = False,
    ask_soft: bool | None = None,
) -> StepsOutcome:
    """Approve and execute ``steps`` in order under ``policy``.

    ``later``: these are a later round of a turn whose first plan the user
    approved; in ask mode its read-only steps run without asking.
    ``ask_soft``: ask about a full-auto soft deny (default: unless the
    policy is "full-auto", i.e. unattended).
    """
    if ask_soft is None:
        ask_soft = policy != "full-auto"
    if policy not in POLICIES:
        raise ValueError(f"unknown approval policy: {policy}")
    outcome = StepsOutcome()
    outcome.records = [{"step": step, "status": "not run"} for step in steps]
    ask_each = policy == "ask"
    all_approved = False  # "a" in ask mode: the rest run without asking...
    failures: list[tuple[int, bool, dict]] = []  # (number, refused, step), in order
    for number, step in enumerate(steps, 1):
        # Its glob patterns expanded now, once: what is shown, asked about
        # and approved is the argv that runs (the executor leaves an
        # expanded step as it is). A refused expansion is left to the
        # executor, which says why.
        step = globbing.preview(step)
        print_step_header(number, step)
        record = outcome.records[number - 1]

        # `a && b`: b runs only if a ran and succeeded, even if b only reads.
        before = steps[number - 2] if number > 1 else None
        if cmdline.chained_to(step, before):
            status = outcome.records[number - 2].get("status")
            if status != "ok":
                record["why"] = f"step {number - 1} " + _WHY.get(status, "did not run")
                print_status(f"-- not run: {record['why']}; && runs a part only after a success")
                continue

        # After a failure, a step that could change something does not run
        # (it may depend on the failed one); a step that only reads does.
        # A part after `;` does not depend on the parts before it.
        broke = next(
            (
                (n, refused)
                for n, refused, failed in failures
                if not cmdline.same_sequence(step, failed)
            ),
            None,
        )
        if broke and not agent.is_harmless(step):
            record["why"] = f"step {broke[0]} " + ("was refused" if broke[1] else "failed")
            print_status(f"-- not run: {record['why']}; steps that change things do not run after it")
            continue

        # ...except a step that sends data off the machine, which is still
        # confirmed (unless privacy is trusted), as the docs promise.
        egress = all_approved and privacy.egress_needs_confirmation() and egress_reason(step)
        if egress:
            print_warning(egress)
            answer = _ask("  Send it? [y/N] ")
            if answer is None or not answer.startswith("y"):
                outcome.unconfirmed += answer is None
                record["status"] = "unconfirmed" if answer is None else "skipped"
                print_status("-- skipped")
                continue

        if ask_each and not (later and agent.is_harmless(step)):
            answer = _ask(f"  Execute step {number}? [y/N/a(all)/q(quit)] ")
            if answer is None or answer == "q":
                print_status("-- aborted")
                outcome.aborted = True
                break
            if answer == "a":
                ask_each = False  # this step and the rest run without asking
                all_approved = True
            elif not answer.startswith("y"):
                record["status"] = "skipped"
                print_status("-- skipped")
                continue
        elif policy == "auto":
            reason = agent.confirmation_reason(step)
            if reason:
                print_warning(reason)
                answer = _ask("  Run it? [y/N] ")
                if answer is None:
                    outcome.unconfirmed += 1
                    record["status"] = "unconfirmed"
                    print_status("-- not run: no one to confirm")
                    continue
                if not answer.startswith("y"):
                    record["status"] = "skipped"
                    print_status("-- skipped")
                    continue

        _approve_soft_denial(agent, step, ask_soft)
        result = agent.executor.execute_plan({"status": "ok", "plan": [step]})
        outcome.changed_files |= _may_change_files(agent, step)
        if result.get("status") != "ok":
            failed = result.get("result")
            if failed is not None:  # the step ran and failed: show its output
                print_step_result(failed, verbose=verbose, full=full_output)
                outcome.last_output = failed
                outcome.outputs.append(failed)
                record.update(status="failed", result=failed)
                print_status(f"-- step {number} failed; later steps that change files did not run")
            else:  # refused or crashed before producing output
                label = "Refused" if result.get("status") == "step_refused" else "Step error"
                error = str(result.get("error") or result)
                print_error(error, label=label)
                refused = result.get("status") == "step_refused"
                record.update(status="refused" if refused else "failed", error=error)
            outcome.failed = True
            failures.append((number, record["status"] == "refused", step))
            continue
        out = result["results"].get(step["id"], {})
        print_step_result(out, verbose=verbose, full=full_output)
        outcome.ran += 1
        record.update(status="ok", result=out)
        outcome.last_output = out
        outcome.outputs.append(out)
    return outcome


# Why a part after `&&` did not run, by the status of the part before it.
_WHY = {"failed": "failed", "refused": "was refused"}


def _approve_soft_denial(agent, step: dict, ask_soft: bool) -> None:
    """Ask about a full-auto soft deny; a "y" approves the step. A step
    left unapproved is refused by the executor, which records why."""
    soft_denial = getattr(agent, "soft_denial", None)
    reason = soft_denial(step) if soft_denial else None
    if not reason:
        return
    if not ask_soft:
        return  # the executor refuses it and says why
    print_warning(reason)
    answer = _ask("  Run it anyway? [y/N] ")
    if answer is not None and answer.startswith("y"):
        agent.approve_step(step)


# What a review of the turn's first plan answers: "run", "skip", or
# ("revise", note).
Review = Callable[[dict[str, Any]], "str | tuple[str, str]"]


class RoundRunner:
    """The turn loop's ``execute`` for the CLI (and scripts): shows each
    round's plan, runs its steps under ``policy``, and keeps the turn's
    total in ``outcome``.

    ``review``, if given, is asked about the turn's first plan before it
    runs (chat's "Run this plan? [y/N/r(evise)]"); later rounds are not
    reviewed. ``last_plan`` is the last plan shown (chat's /plan).
    """

    def __init__(
        self,
        agent,
        policy: str,
        *,
        review: Review | None = None,
        verbose: bool = False,
        full_output: bool = False,
        ask_soft: bool | None = None,
    ):
        self.agent = agent
        self.policy = policy
        self.ask_soft = ask_soft
        self.review = review
        self.verbose = verbose
        self.full_output = full_output
        self.outcome = StepsOutcome()
        self.last_plan: dict[str, Any] | None = None

    def __call__(self, number: int, steps: list[dict], first: bool) -> RoundResult:
        plan = {"status": "ok", "plan": steps}
        self.last_plan = plan
        if number == 1:
            print_plan(plan, verbose=self.verbose)
        else:
            print_round(number, plan, verbose=self.verbose)
        if first and self.review is not None:
            verdict = self.review(plan)
            if isinstance(verdict, tuple):
                return RoundResult(revision=verdict[1])
            if verdict != "run":
                print_status("-- skipped")
                return RoundResult(
                    records=[{"step": s, "status": "skipped"} for s in steps], stop=True
                )
        outcome = run_steps(
            self.agent,
            steps,
            self.policy,
            later=not first,
            verbose=self.verbose,
            full_output=self.full_output,
            ask_soft=self.ask_soft,
        )
        self.outcome.add(outcome)
        return RoundResult(records=outcome.records, stop=outcome.aborted)
