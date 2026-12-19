from __future__ import annotations

import argparse
import contextlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from logitgate.cache import VerdictCache
from logitgate.cascade import Cascade
from logitgate.cli.commands.common import (
    EXIT_FAILED,
    EXIT_OK,
    cli_error,
    read_candidate_input,
    resolve_cli_cache,
)
from logitgate.cli.style import sanitize_terminal_text
from logitgate.exceptions import ConfigurationError
from logitgate.gates.ast_gate import ASTGate
from logitgate.gates.base import BaseGate
from logitgate.gates.logit_gate import (
    ChoiceGate,
    LogitGate,
    MultiRubricGate,
    ScoreGate,
)
from logitgate.models import Verdict
from logitgate.telemetry.sinks import JsonlTelemetrySink


def _load_candidate(args: argparse.Namespace) -> str | None:
    return read_candidate_input(
        args,
        missing_message="Error: Either --candidate or --file must be specified.",
    )


def _normalize_rubrics(args: argparse.Namespace) -> list[str]:
    raw_rubric = getattr(args, "rubric", None)
    if isinstance(raw_rubric, str):
        return [raw_rubric]
    if isinstance(raw_rubric, (list, tuple)):
        return list(raw_rubric)
    if raw_rubric is not None:
        return [str(raw_rubric)]
    return []


def _load_contexts(args: argparse.Namespace) -> tuple[bool, str | list[str] | None]:
    contexts: list[str] = []
    if getattr(args, "context", None):
        contexts.extend(args.context)
    if getattr(args, "context_file", None):
        from logitgate.telemetry.sinks import read_regular_text_nofollow

        try:
            cf_text = read_regular_text_nofollow(
                Path(args.context_file),
                max_bytes=16 * 1024 * 1024,
                label="Context file",
            )
            contexts.append(cf_text)
        except Exception as exc:
            cli_error(f"Error reading context file '{args.context_file}': {exc}")
            return False, None

    if len(contexts) == 1:
        return True, contexts[0]
    if len(contexts) > 1:
        return True, contexts
    return True, None


def _parse_choices(
    raw_choice: Sequence[str] | None,
    expected_choice: str | None,
) -> dict[str, str]:
    parsed_choices: dict[str, str] = {}
    if not raw_choice:
        return parsed_choices
    for item in raw_choice:
        if "=" not in item:
            raise ConfigurationError(
                f"Invalid --choice '{item}'. Expected KEY=TEXT format (e.g. A='Approve')"
            )
        k, v = item.split("=", 1)
        k = k.strip()
        v = v.strip()
        if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
            v = v[1:-1].strip()
        if not k:
            raise ConfigurationError(f"Choice option key cannot be empty in '{item}'")
        if not v:
            raise ConfigurationError(f"Choice option description cannot be empty in '{item}'")
        parsed_choices[k] = v
    if len(parsed_choices) < 2:
        raise ConfigurationError(
            f"ChoiceGate requires at least 2 options, got {len(parsed_choices)}"
        )
    if expected_choice and expected_choice not in parsed_choices:
        raise ConfigurationError(
            f"--expected-choice '{expected_choice}' is not one of the provided options: {list(parsed_choices.keys())}"
        )
    return parsed_choices


def _build_eval_gate(
    args: argparse.Namespace,
    *,
    rubrics_list: list[str],
    parsed_choices: dict[str, str],
    final_context: str | list[str] | None,
    is_tool_call: bool,
    is_choice: bool,
    is_score: bool,
    is_multi_rubric: bool,
    score_min: int,
    score_max: int,
    has_ast: bool,
    sink: JsonlTelemetrySink | None,
    cache_obj: VerdictCache | None,
) -> BaseGate:
    rubric_single = rubrics_list[0] if rubrics_list else ""
    gate_sink = sink if not has_ast else None
    gate_cache: VerdictCache | bool | None = cache_obj if not has_ast else False
    on_unsupported: Any = getattr(args, "on_unsupported_logprobs", "raise")
    sidecar_backend = getattr(args, "sidecar_backend", None)
    query = getattr(args, "query", None)

    if is_tool_call:
        from logitgate.gates.tool_call_gate import ToolCallGate

        return ToolCallGate(
            allowed_tools=getattr(args, "allowed_tool", None),
            allowed_roots=getattr(args, "allowed_root", None),
            allowed_hosts=getattr(args, "allowed_host", None),
            check_intent=bool(rubrics_list),
            intent_rubric=rubrics_list[0] if rubrics_list else None,
            user_intent=query,
            backend=args.backend,
            model=args.model,
            pass_threshold=args.threshold,
            fail_threshold=args.fail_threshold,
            on_unsupported_logprobs=on_unsupported,
            sidecar_backend=sidecar_backend,
            telemetry_sink=gate_sink,
            cache=gate_cache,
        )

    if is_choice:
        expected_choice = getattr(args, "expected_choice", None)
        return ChoiceGate(
            question=rubric_single,
            options=parsed_choices,
            pass_choices=[expected_choice] if expected_choice else None,
            backend=args.backend,
            model=args.model,
            min_confidence=getattr(args, "min_confidence", None),
            min_margin=getattr(args, "min_margin", None),
            profile=args.profile,
            context=final_context,
            query=query,
            on_unsupported_logprobs=on_unsupported,
            sidecar_backend=sidecar_backend,
            telemetry_sink=gate_sink,
            cache=gate_cache,
        )

    if is_score:
        score_th = getattr(args, "score_threshold", None)
        if score_th is None:
            score_th = args.threshold
        return ScoreGate(
            rubric=rubric_single,
            min_score=score_min,
            max_score=score_max,
            pass_threshold=score_th,
            fail_threshold=args.fail_threshold,
            backend=args.backend,
            model=args.model,
            profile=args.profile,
            context=final_context,
            query=query,
            on_unsupported_logprobs=on_unsupported,
            sidecar_backend=sidecar_backend,
            telemetry_sink=gate_sink,
            cache=gate_cache,
        )

    if is_multi_rubric:
        return MultiRubricGate(
            rubrics=rubrics_list,
            aggregation=getattr(args, "aggregation", "all") or "all",
            backend=args.backend,
            model=args.model,
            pass_threshold=args.threshold,
            fail_threshold=args.fail_threshold,
            profile=args.profile,
            distillation_bundle=getattr(args, "bundle", None),
            context=final_context,
            query=query,
            on_unsupported_logprobs=on_unsupported,
            sidecar_backend=sidecar_backend,
            telemetry_sink=gate_sink,
            cache=gate_cache,
        )

    return LogitGate(
        rubric=rubric_single,
        backend=args.backend,
        model=args.model,
        pass_threshold=args.threshold,
        fail_threshold=args.fail_threshold,
        profile=args.profile,
        distillation_bundle=getattr(args, "bundle", None),
        context=final_context,
        query=query,
        on_unsupported_logprobs=on_unsupported,
        sidecar_backend=sidecar_backend,
        telemetry_sink=gate_sink,
        cache=gate_cache,
    )


def _extract_score_distribution(verdict: Verdict) -> dict[str, float]:
    for trace in reversed(verdict.traces):
        if "token_probabilities" in trace.metadata:
            raw: dict[str, float] = trace.metadata["token_probabilities"]
            return raw
    return {}


def _render_eval_output(
    args: argparse.Namespace,
    verdict: Verdict,
    *,
    is_choice: bool,
    is_score: bool,
) -> None:
    score_dist = _extract_score_distribution(verdict) if is_score else {}

    if args.json:
        if is_choice or is_score:
            payload: dict[str, Any] = verdict.model_dump(mode="json")
            if is_choice:
                payload["choice"] = verdict.choice
                payload["choice_probabilities"] = verdict.choice_probabilities or {}
            elif is_score:
                payload["score"] = verdict.score
                payload["score_distribution"] = score_dist
            print(json.dumps(payload, indent=2))
        else:
            print(verdict.model_dump_json(indent=2))
        return

    verdict_str = verdict.status.value.upper()
    print(f"Verdict: {verdict_str} (status: {verdict.status.value})")
    if verdict.probability is not None:
        print(f"Confidence: {verdict.probability:.4f}")
    if is_choice:
        if verdict.choice is not None:
            print(f"Choice: {sanitize_terminal_text(str(verdict.choice))}")
        if verdict.choice_probabilities:
            probs_str = ", ".join(
                f"{sanitize_terminal_text(k)}={p:.4f}"
                for k, p in verdict.choice_probabilities.items()
            )
            print(f"Choice Probabilities: {probs_str}")
    elif is_score:
        if verdict.score is not None:
            print(f"Score: {verdict.score:.4f}")
        if score_dist:
            dist_str = ", ".join(
                f"{sanitize_terminal_text(str(k))}={p:.4f}" for k, p in score_dist.items()
            )
            print(f"Score Distribution: {dist_str}")
    print(f"Triggered Layer: {sanitize_terminal_text(verdict.triggered_layer or '')}")
    print(f"Total Latency: {verdict.total_latency_ms:.2f}ms")
    if verdict.reason:
        print(f"Reason: {sanitize_terminal_text(verdict.reason)}")


def _close_gate(gate: BaseGate) -> None:
    if hasattr(gate, "close"):
        gate.close()
        return
    backend = getattr(gate, "backend", None)
    if backend is not None:
        backend.close()


def _cmd_eval(args: argparse.Namespace) -> int:
    candidate = _load_candidate(args)
    if candidate is None:
        return EXIT_FAILED

    rubrics_list = _normalize_rubrics(args)
    is_tool_call = bool(getattr(args, "tool_call", False))
    if not rubrics_list and not is_tool_call:
        return cli_error("Error: --rubric is required unless --tool-call is specified.")

    ok, final_context = _load_contexts(args)
    if not ok:
        return EXIT_FAILED

    raw_choice = getattr(args, "choice", None)
    is_choice = bool(raw_choice)
    score_min_raw = getattr(args, "score_min", None)
    score_max_raw = getattr(args, "score_max", None)
    is_score = score_min_raw is not None or score_max_raw is not None
    is_multi_rubric = len(rubrics_list) >= 2

    if is_tool_call and (is_choice or is_score):
        raise ConfigurationError("Cannot combine --tool-call with --choice or --score-min/--score-max")
    if is_tool_call and is_multi_rubric:
        raise ConfigurationError("Cannot combine --tool-call with multiple --rubric criteria")
    if is_choice and is_score:
        raise ConfigurationError("Cannot combine --choice with --score-min or --score-max")
    if is_choice and is_multi_rubric:
        raise ConfigurationError("Cannot combine --choice with multiple --rubric criteria")
    if is_score and is_multi_rubric:
        raise ConfigurationError(
            "Cannot combine --score-min/--score-max with multiple --rubric criteria"
        )

    parsed_choices = (
        _parse_choices(raw_choice, getattr(args, "expected_choice", None)) if is_choice else {}
    )

    score_min = 1
    score_max = 5
    if is_score:
        score_min = score_min_raw if score_min_raw is not None else 1
        score_max = score_max_raw if score_max_raw is not None else 5
        if score_min >= score_max:
            raise ConfigurationError(
                f"--score-min ({score_min}) must be strictly less than --score-max ({score_max})"
            )

    has_ast = bool(getattr(args, "ast_syntax", False) or getattr(args, "normalize", False))
    with contextlib.ExitStack() as stack:
        telemetry_out = getattr(args, "telemetry_out", None)
        sink = JsonlTelemetrySink(telemetry_out) if telemetry_out else None
        if sink is not None:
            stack.callback(sink.close)

        cache_obj = resolve_cli_cache(getattr(args, "cache", None))
        if cache_obj is not None:
            stack.callback(cache_obj.close)

        target_gate = _build_eval_gate(
            args,
            rubrics_list=rubrics_list,
            parsed_choices=parsed_choices,
            final_context=final_context,
            is_tool_call=is_tool_call,
            is_choice=is_choice,
            is_score=is_score,
            is_multi_rubric=is_multi_rubric,
            score_min=score_min,
            score_max=score_max,
            has_ast=has_ast,
            sink=sink,
            cache_obj=cache_obj,
        )
        stack.callback(_close_gate, target_gate)

        evaluator: Cascade | BaseGate
        if has_ast:
            evaluator = Cascade(
                [
                    ASTGate(
                        syntax=args.ast_syntax,
                        normalize=getattr(args, "normalize", False),
                        cache=False,
                    ),
                    target_gate,
                ],
                telemetry_sink=sink,
                cache=cache_obj,
            )
        else:
            evaluator = target_gate

        verdict = evaluator.evaluate(candidate)

    _render_eval_output(args, verdict, is_choice=is_choice, is_score=is_score)
    return EXIT_OK if verdict.passed else EXIT_FAILED
