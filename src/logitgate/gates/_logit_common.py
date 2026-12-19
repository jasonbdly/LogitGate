"""Shared logit-gate query dispatch, sidecar fallback, and lazy auto-calibration helpers."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from logitgate.backends.base import LogitBackend, infer_backend_spec, resolve_logit_backend
from logitgate.calibration.lifecycle import (
    TopLogprobs,
    _lazy_calibrate_async,
    _lazy_calibrate_sync,
    _resolve_warm_prefix,
)
from logitgate.config import LogitGateDefaults, is_temperature_configured
from logitgate.exceptions import ConfigurationError, UnsupportedLogprobsError
from logitgate.models import DecisionStatus, LayerTrace, Verdict

UnsupportedLogprobsPolicy = Literal["raise", "escalate", "sidecar"]


@dataclass(frozen=True, slots=True)
class LogprobQueryOutcome:
    """Result of executing first-token logprob queries with optional sidecar fallback."""

    top_logprobs: list[TopLogprobs]
    sidecar_used: bool
    sidecar_spec: str | None
    effective_temp: float

    @property
    def top_fwd(self) -> TopLogprobs:
        return self.top_logprobs[0]

    @property
    def top_rev(self) -> TopLogprobs | None:
        return self.top_logprobs[1] if len(self.top_logprobs) > 1 else None


def close_owned_resources(*owned_pairs: tuple[bool, Any]) -> None:
    """Safely closes any owned resources created before an ``__init__`` failure."""
    for owns, resource in owned_pairs:
        if owns and resource is not None and hasattr(resource, "close"):
            with contextlib.suppress(Exception):
                resource.close()


def validate_rag_context_and_query(context: Any, query: Any) -> None:
    """Validates optional RAG ``context`` and ``query`` arguments."""
    if context is not None:
        if isinstance(context, bool):
            raise ConfigurationError("context cannot be a boolean")
        if not isinstance(context, (str, Sequence)):
            raise ConfigurationError(
                f"context must be a string, sequence of strings, or None, got {type(context).__name__}"
            )
        if isinstance(context, Sequence) and not isinstance(context, str):
            for idx, chunk in enumerate(context):
                if isinstance(chunk, bool):
                    raise ConfigurationError(
                        f"context chunk at index {idx} cannot be a boolean"
                    )
                if not isinstance(chunk, (str, Mapping)) and not hasattr(chunk, "__dict__"):
                    raise ConfigurationError(
                        f"context chunk at index {idx} must be a string or structured object, "
                        f"got {type(chunk).__name__}"
                    )
    if query is not None and (isinstance(query, bool) or not isinstance(query, str)):
        raise ConfigurationError(f"query must be a string or None, got {type(query).__name__}")


def resolve_rag_kwargs(
    kwargs: Mapping[str, Any],
    default_context: Any,
    default_query: Any,
) -> tuple[Any, Any]:
    """Resolves and validates per-call RAG ``context`` and ``query`` overrides."""
    eff_context = kwargs.get("context", default_context) if "context" in kwargs else default_context
    eff_query = kwargs.get("query", default_query) if "query" in kwargs else default_query
    validate_rag_context_and_query(eff_context, eff_query)
    return eff_context, eff_query


def validate_unsupported_logprobs_policy(
    policy: Any,
    sidecar_backend: Any,
) -> UnsupportedLogprobsPolicy:
    """Validates ``on_unsupported_logprobs`` and its required ``sidecar_backend``."""
    if policy not in ("raise", "escalate", "sidecar"):
        raise ConfigurationError(
            f"Invalid on_unsupported_logprobs '{policy}'. "
            f"Must be one of ['raise', 'escalate', 'sidecar']"
        )
    if policy == "sidecar" and sidecar_backend is None:
        raise ConfigurationError(
            "sidecar_backend is required when on_unsupported_logprobs='sidecar'"
        )
    return cast(UnsupportedLogprobsPolicy, policy)


def _get_logit_gate_module() -> Any:
    return sys.modules.get("logitgate.gates.logit_gate")


def resolve_logit_backend_via_gate(backend_spec: Any, **kwargs: Any) -> LogitBackend:
    """Resolves a logit backend, honoring monkeypatches on ``logitgate.gates.logit_gate``."""
    mod = _get_logit_gate_module()
    fn = getattr(mod, "resolve_logit_backend", None) if mod is not None else None
    if fn is not None:
        return cast(LogitBackend, fn(backend_spec, **kwargs))
    return resolve_logit_backend(backend_spec, **kwargs)


def lazy_calibrate_sync_via_gate(
    model_name: str,
    backend: LogitBackend,
    *,
    binary: bool,
) -> float:
    """Runs sync lazy calibration, honoring monkeypatches on ``logitgate.gates.logit_gate``."""
    mod = _get_logit_gate_module()
    fn = getattr(mod, "_lazy_calibrate_sync", None) if mod is not None else None
    if fn is not None:
        return cast(float, fn(model_name, backend, binary=binary))
    return _lazy_calibrate_sync(model_name, backend, binary=binary)


async def lazy_calibrate_async_via_gate(
    model_name: str,
    backend: LogitBackend,
    *,
    binary: bool,
) -> float:
    """Runs async lazy calibration, honoring monkeypatches on ``logitgate.gates.logit_gate``."""
    mod = _get_logit_gate_module()
    fn = getattr(mod, "_lazy_calibrate_async", None) if mod is not None else None
    if fn is not None:
        return cast(float, await fn(model_name, backend, binary=binary))
    return await _lazy_calibrate_async(model_name, backend, binary=binary)


def ensure_gate_calibrated(
    gate: Any,
    *,
    binary: bool,
    calibrate_fn: Callable[[str, LogitBackend], float] | None = None,
) -> None:
    """Thread-safe lazy temperature auto-calibration on first synchronous evaluation."""
    if not gate._needs_lazy_calibration or not gate.model:
        return
    with gate._calibration_lock:
        if not gate._needs_lazy_calibration:
            return
        if not LogitGateDefaults.auto_calibrate or is_temperature_configured():
            gate._needs_lazy_calibration = False
            return
        if calibrate_fn is not None:
            gate.logit_temperature = calibrate_fn(gate.model, gate.backend)
        else:
            gate.logit_temperature = lazy_calibrate_sync_via_gate(
                gate.model, gate.backend, binary=binary
            )
        gate._needs_lazy_calibration = False


async def aensure_gate_calibrated(
    gate: Any,
    *,
    binary: bool,
    calibrate_fn: Callable[[str, LogitBackend], Awaitable[float]] | None = None,
) -> None:
    """Async lazy temperature auto-calibration on first asynchronous evaluation."""
    if not gate._needs_lazy_calibration or not gate.model:
        return
    if not LogitGateDefaults.auto_calibrate or is_temperature_configured():
        gate._needs_lazy_calibration = False
        return
    if calibrate_fn is not None:
        temp = await calibrate_fn(gate.model, gate.backend)
    else:
        temp = await lazy_calibrate_async_via_gate(gate.model, gate.backend, binary=binary)
    with gate._calibration_lock:
        gate.logit_temperature = temp
        gate._needs_lazy_calibration = False


async def aquery_prompts_with_warmup(
    backend: LogitBackend,
    prompts: Sequence[str],
    *,
    top_k: int,
    allowed_tokens: Sequence[str],
    warm_prefix: bool | None,
) -> list[TopLogprobs]:
    """Queries ``prompts`` asynchronously with optional sequential prefix warmup."""
    tokens = list(allowed_tokens)
    if len(prompts) == 1:
        return [
            await backend.aquery_top_logprobs(prompts[0], top_k=top_k, allowed_tokens=tokens)
        ]
    if _resolve_warm_prefix(warm_prefix, backend):
        first = await backend.aquery_top_logprobs(prompts[0], top_k=top_k, allowed_tokens=tokens)
        if len(prompts) == 2:
            second = await backend.aquery_top_logprobs(
                prompts[1], top_k=top_k, allowed_tokens=tokens
            )
            return [first, second]
        rest = list(
            await asyncio.gather(
                *(
                    backend.aquery_top_logprobs(p, top_k=top_k, allowed_tokens=tokens)
                    for p in prompts[1:]
                )
            )
        )
        return [first, *rest]
    return list(
        await asyncio.gather(
            *(backend.aquery_top_logprobs(p, top_k=top_k, allowed_tokens=tokens) for p in prompts)
        )
    )


def _require_sidecar(
    sidecar_backend: LogitBackend | None,
    *,
    cause: BaseException | None = None,
) -> LogitBackend:
    if sidecar_backend is None:
        err = ConfigurationError(
            "sidecar_backend is required when on_unsupported_logprobs='sidecar'"
        )
        if cause is not None:
            raise err from cause
        raise err
    return sidecar_backend


def _check_backend_supports_logprobs(
    backend: LogitBackend,
    on_unsupported_logprobs: UnsupportedLogprobsPolicy,
) -> bool:
    """Returns ``True`` if primary backend may be queried; raises if policy forbids fallback."""
    if getattr(backend, "supports_logprobs", True) is not False:
        return True
    if on_unsupported_logprobs == "raise":
        raise UnsupportedLogprobsError(
            f"Backend '{getattr(backend, 'model', 'unknown')}' does not support logprobs."
        )
    if on_unsupported_logprobs == "escalate":
        raise UnsupportedLogprobsError("Backend does not support logprobs")
    return False


def execute_logprob_queries(
    backend: LogitBackend,
    prompts: Sequence[str],
    *,
    top_k: int,
    allowed_tokens: Sequence[str],
    on_unsupported_logprobs: UnsupportedLogprobsPolicy,
    sidecar_backend: LogitBackend | None,
    logit_temperature: float,
    sidecar_temperature: float,
    query_fn: Callable[[str], TopLogprobs] | None = None,
) -> LogprobQueryOutcome:
    """Executes synchronous first-token logprob queries with optional sidecar fallback."""
    tokens = list(allowed_tokens)

    def _run_sidecar(cause: BaseException | None = None) -> LogprobQueryOutcome:
        sb = _require_sidecar(sidecar_backend, cause=cause)
        top_list = [sb.query_top_logprobs(p, top_k=top_k, allowed_tokens=tokens) for p in prompts]
        return LogprobQueryOutcome(
            top_logprobs=top_list,
            sidecar_used=True,
            sidecar_spec=infer_backend_spec(sb),
            effective_temp=sidecar_temperature,
        )

    if not _check_backend_supports_logprobs(backend, on_unsupported_logprobs):
        return _run_sidecar()

    try:
        if query_fn is not None:
            top_list = [query_fn(p) for p in prompts]
        else:
            top_list = [
                backend.query_top_logprobs(p, top_k=top_k, allowed_tokens=tokens)
                for p in prompts
            ]
        return LogprobQueryOutcome(
            top_logprobs=top_list,
            sidecar_used=False,
            sidecar_spec=None,
            effective_temp=logit_temperature,
        )
    except UnsupportedLogprobsError as exc:
        if on_unsupported_logprobs in ("raise", "escalate"):
            raise
        return _run_sidecar(cause=exc)


async def aexecute_logprob_queries(
    backend: LogitBackend,
    prompts: Sequence[str],
    *,
    top_k: int,
    allowed_tokens: Sequence[str],
    warm_prefix: bool | None,
    on_unsupported_logprobs: UnsupportedLogprobsPolicy,
    sidecar_backend: LogitBackend | None,
    logit_temperature: float,
    sidecar_temperature: float,
    aquery_prompts_fn: Callable[[Sequence[str]], Awaitable[list[TopLogprobs]]] | None = None,
) -> LogprobQueryOutcome:
    """Executes asynchronous first-token logprob queries with warmup and sidecar fallback."""

    async def _run_sidecar(cause: BaseException | None = None) -> LogprobQueryOutcome:
        sb = _require_sidecar(sidecar_backend, cause=cause)
        top_list = await aquery_prompts_with_warmup(
            sb,
            prompts,
            top_k=top_k,
            allowed_tokens=allowed_tokens,
            warm_prefix=warm_prefix,
        )
        return LogprobQueryOutcome(
            top_logprobs=top_list,
            sidecar_used=True,
            sidecar_spec=infer_backend_spec(sb),
            effective_temp=sidecar_temperature,
        )

    if not _check_backend_supports_logprobs(backend, on_unsupported_logprobs):
        return await _run_sidecar()

    try:
        if aquery_prompts_fn is not None:
            top_list = await aquery_prompts_fn(prompts)
        else:
            top_list = await aquery_prompts_with_warmup(
                backend,
                prompts,
                top_k=top_k,
                allowed_tokens=allowed_tokens,
                warm_prefix=warm_prefix,
            )
        return LogprobQueryOutcome(
            top_logprobs=top_list,
            sidecar_used=False,
            sidecar_spec=None,
            effective_temp=logit_temperature,
        )
    except UnsupportedLogprobsError as exc:
        if on_unsupported_logprobs in ("raise", "escalate"):
            raise
        return await _run_sidecar(cause=exc)


def build_escalate_unsupported_verdict(
    layer_name: str,
    exc_msg: str,
    t0: float,
    *,
    extra_verdict_fields: Mapping[str, Any] | None = None,
) -> Verdict:
    """Constructs an AMBIGUOUS escalation verdict when a backend lacks logprobs."""
    latency = (time.perf_counter() - t0) * 1000.0
    reason = f"[{layer_name}] Backend does not support logprobs; escalating ({exc_msg})"
    trace = LayerTrace(
        layer_name=layer_name,
        status=DecisionStatus.AMBIGUOUS,
        latency_ms=latency,
        tokens_generated=0,
        metadata={
            "abstained_reason": "unsupported_logprobs",
            "fallback_policy": "escalate",
        },
    )
    fields: dict[str, Any] = {
        "passed": False,
        "status": DecisionStatus.AMBIGUOUS,
        "probability": None,
        "triggered_layer": layer_name,
        "total_latency_ms": latency,
        "total_tokens_generated": 0,
        "reason": reason,
        "traces": [trace],
    }
    if extra_verdict_fields:
        fields.update(extra_verdict_fields)
    return Verdict(**fields)


__all__ = [
    "LogprobQueryOutcome",
    "UnsupportedLogprobsPolicy",
    "aensure_gate_calibrated",
    "aexecute_logprob_queries",
    "aquery_prompts_with_warmup",
    "build_escalate_unsupported_verdict",
    "close_owned_resources",
    "ensure_gate_calibrated",
    "execute_logprob_queries",
    "lazy_calibrate_async_via_gate",
    "lazy_calibrate_sync_via_gate",
    "resolve_logit_backend_via_gate",
    "resolve_rag_kwargs",
    "validate_rag_context_and_query",
    "validate_unsupported_logprobs_policy",
]
