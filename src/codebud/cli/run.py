"""
codebud/cli/run.py

The one-shot subcommands: `codebud run` (the turn loop: plan, run, look
at the results, reply) and `codebud plan` (round 1's plan only; --execute
plays the turn like run, --json prints the plan).
"""

import json
import sys

from codebud.cli import common
from codebud.cli.steps import RoundRunner


def cmd_run(args):
    if not common.apply_model_override(args):
        sys.exit(1)

    agent = common.make_agent()
    try:
        # -i asks before every step of the first plan (later rounds only
        # for steps that are not read-only); otherwise steps run unprompted
        # except powerful ones and web searches, which need a "y" unless
        # --yes (or a full-auto profile).
        if args.interactive:
            policy = "ask"
        else:
            policy = "full-auto" if common.unattended(args) else "auto"
        _play_turn(agent, args, policy)
    finally:
        agent.close()


def cmd_plan(args):
    from codebud.cli.display import ProgressIndicator, print_plan
    from codebud.cli.errors import print_error

    if args.execute and args.json:
        print("--execute and --json cannot be combined.", file=sys.stderr)
        sys.exit(2)

    if not common.apply_model_override(args):
        sys.exit(1)

    agent = common.make_agent()
    try:
        if args.execute:
            # Same rules as run: powerful steps and web searches need a "y"
            # unless --yes (or a full-auto profile).
            _play_turn(agent, args, "full-auto" if common.unattended(args) else "auto")
            return

        prog = ProgressIndicator(no_progress=common.no_progress(args))
        prog.start()
        try:
            plan = agent.handle_user_message(args.message, on_chunk=prog.on_chunk)
        finally:
            prog.stop()

        if plan.get("status") == "chat_reply":
            print(common.reply_text(plan.get("reply", "")), flush=True)
            return

        if plan.get("status") != "ok":
            err = plan.get("error", "unknown error")
            print_error(err, label="Plan error")
            sys.exit(1)

        if args.json:
            print(json.dumps(plan, indent=2))
            return

        print_plan(plan, verbose=args.verbose)
    finally:
        agent.close()


def _play_turn(agent, args, policy: str) -> None:
    """Run the turn loop for args.message; each round's steps and their
    output go to stderr as they run, the final reply to stdout."""
    from codebud.cli.errors import print_error

    runner = RoundRunner(agent, policy, verbose=args.verbose, full_output=True)
    turn = agent.run_turn(
        args.message,
        runner,
        think=common.thinker(args),
        notice=common.print_notice,
    )
    if turn.status in ("reply", "fallback"):
        if turn.reply:
            print(common.reply_text(turn.reply), flush=True)
        if turn.status == "fallback":
            sys.exit(1)  # no answer was produced: a script must see a failure
    elif turn.status != "stopped":
        print_error(turn.error or "unknown error", label="Plan error")
        sys.exit(1)
    _exit_on_failure(runner.outcome)


def _exit_on_failure(outcome) -> None:
    """Exit 1 if a step failed, or a step was left unrun for want of a "y"."""
    from codebud.cli.display import print_warning

    if outcome.failed:
        sys.exit(1)
    if outcome.unconfirmed:
        print_warning(
            f"{outcome.unconfirmed} step(s) were not run because no one could confirm them "
            "(powerful commands, web search). Re-run with --yes to allow them unattended."
        )
        sys.exit(1)
