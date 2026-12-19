from __future__ import annotations

import argparse
import sys

from logitgate.cli.commands.common import EXIT_BACKEND_ERROR, EXIT_OK, cli_error
from logitgate.cli.style import (
    _Style,
    _use_color,
    render_snapshot_report,
)
from logitgate.exceptions import BackendError
from logitgate.snapshot import VerdictSnapshot


def _cmd_explain(args: argparse.Namespace) -> int:
    if args.max_tokens is not None and (
        isinstance(args.max_tokens, bool) or args.max_tokens < 1
    ):
        return cli_error("Error: --max-tokens must be >= 1")

    try:
        snapshot = VerdictSnapshot.load(args.snapshot_path)
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
        return cli_error(f"Error loading snapshot from '{args.snapshot_path}': {exc}")

    style = _Style(_use_color(args.color, sys.stdout), sys.stdout)

    if args.offline:
        if args.json:
            print(snapshot.verdict.model_dump_json(indent=2))
        else:
            print(
                render_snapshot_report(
                    snapshot,
                    style,
                    replay_note="Replay skipped (--offline). Re-run without --offline for a Layer-2 critique.",
                )
            )
        return EXIT_OK

    try:
        verdict = snapshot.explain(
            backend=args.backend,
            model=args.model,
            max_tokens=args.max_tokens,
            think=not args.no_think,
        )
    except BackendError as exc:
        if not args.json:
            print(
                render_snapshot_report(
                    snapshot, style, replay_note="Replay failed; see error below."
                )
            )
        return cli_error(
            f"error: {exc}\nTip: `logitgate explain --offline {args.snapshot_path}` shows diagnostics without a model.",
            exit_code=EXIT_BACKEND_ERROR,
        )
    except TypeError as exc:
        return cli_error(f"error: {exc}")

    if args.json:
        print(verdict.model_dump_json(indent=2))
    else:
        print(render_snapshot_report(snapshot, style, replay=verdict))
    return EXIT_OK
