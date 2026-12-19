from __future__ import annotations

import argparse
import contextlib
import json

from logitgate.cascade import Cascade
from logitgate.cli.commands.common import (
    EXIT_FAILED,
    EXIT_OK,
    cli_error,
    read_candidate_input,
    resolve_cli_cache,
)
from logitgate.cli.style import print_section_rule, sanitize_terminal_text
from logitgate.gates.judge_gate import JudgeGate
from logitgate.gates.logit_gate import LogitGate
from logitgate.streaming import StreamGuard
from logitgate.telemetry.sinks import JsonlTelemetrySink


def _cmd_stream(args: argparse.Namespace) -> int:
    if isinstance(args.chunk_size, bool) or args.chunk_size < 1:
        return cli_error("Error: --chunk-size must be >= 1")

    raw_text = read_candidate_input(
        args,
        missing_message="Error: Either --candidate, --file, or piped stdin must be provided.",
    )
    if raw_text is None:
        return EXIT_FAILED

    chunks = (
        [raw_text[i : i + args.chunk_size] for i in range(0, len(raw_text), args.chunk_size)]
        if raw_text
        else []
    )

    with contextlib.ExitStack() as stack:
        telemetry_out = getattr(args, "telemetry_out", None)
        sink = JsonlTelemetrySink(telemetry_out) if telemetry_out else None
        if sink is not None:
            stack.callback(sink.close)

        cache_obj = resolve_cli_cache(args.cache)
        if cache_obj is not None:
            stack.callback(cache_obj.close)

        has_judge = bool(args.judge_backend or args.judge_model)
        logit_gate = LogitGate(
            rubric=args.rubric,
            backend=args.backend,
            model=args.model,
            pass_threshold=args.threshold,
            fail_threshold=args.fail_threshold,
            profile=args.profile,
            distillation_bundle=getattr(args, "bundle", None),
            save_on_fail=False,
            telemetry_sink=sink if not has_judge else False,
            cache=cache_obj if not has_judge else False,
        )
        stack.callback(logit_gate.backend.close)

        target_gate: Cascade | LogitGate
        if has_judge:
            judge_gate = JudgeGate(
                rubric=None,
                backend=args.judge_backend or args.backend,
                model=args.judge_model or args.model,
                trigger="on_ambiguous_only",
                save_on_fail=False,
                telemetry_sink=False,
                cache=False,
            )
            stack.callback(judge_gate.backend.close)
            target_gate = Cascade(
                [logit_gate, judge_gate],
                telemetry_sink=sink,
                cache=cache_obj,
            )
        else:
            target_gate = logit_gate

        guard = StreamGuard(
            target_gate,
            min_chars=args.min_chars,
            stride_chars=args.stride_chars,
            clause_boundary=not args.no_clause_boundary,
            consecutive_failures=args.consecutive_failures,
            delivery=args.delivery,
            raise_on_abort=False,
            telemetry_sink=sink,
        )
        stream_handle = guard.stream(chunks)
        yielded_parts = list(stream_handle)
        summary = stream_handle.summary
        if summary is None:
            raise RuntimeError("Stream execution finished without producing a summary.")

    yielded_text = "".join(yielded_parts)
    if args.json:
        payload = {
            **summary.to_dict(),
            "yielded_text": yielded_text,
        }
        print(json.dumps(payload, indent=2))
    else:
        if not args.quiet_stream and yielded_text:
            print(sanitize_terminal_text(yielded_text))
            print_section_rule(char="-")
        status_label = (
            "PASSED"
            if summary.passed
            else ("ABORTED_MID_STREAM" if summary.aborted_mid_stream else "FAILED")
        )
        print(f"Stream Status: {status_label}")
        print(f"Delivery Mode: {args.delivery}")
        print(
            f"Chunks: {summary.chunks_yielded}/{summary.total_chunks_seen} yielded "
            f"({summary.chars_yielded}/{summary.chars_seen} chars)"
        )
        print(
            f"Checks Executed: {summary.checks_executed} "
            f"({summary.total_gate_latency_ms:.2f}ms total gate latency)"
        )
        if summary.final_verdict and summary.final_verdict.reason:
            print(f"Reason: {sanitize_terminal_text(summary.final_verdict.reason)}")

    return EXIT_OK if summary.passed else EXIT_FAILED
