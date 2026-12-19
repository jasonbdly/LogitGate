from __future__ import annotations

import abc
import asyncio
import contextlib
import sys
import time
from collections.abc import (
    AsyncIterable,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from typing import TYPE_CHECKING, Any, Literal, TypeVar

if sys.version_info >= (3, 11):
    from typing import Self
else:
    from typing_extensions import Self

from logitgate.exceptions import ConfigurationError
from logitgate.models import DecisionStatus, LayerTrace, Verdict

if TYPE_CHECKING:
    from logitgate.cascade import Cascade
    from logitgate.streaming import AsyncGuardedStream, GuardedStream

_T_Stream = TypeVar("_T_Stream")

EscalationPolicy = Literal["on_ambiguous_or_fail", "on_ambiguous_only", "adjudicate", "always"]
BatchErrorPolicy = Literal["raise", "abstain", "fail"]

TIER_DETERMINISTIC = 0
TIER_LOGIT = 1
TIER_GENERATIVE = 2


def _make_batch_error_verdict(
    gate: BaseGate,
    exc: Exception,
    on_error: BatchErrorPolicy,
    t0: float,
) -> Verdict:
    latency = (time.perf_counter() - t0) * 1000.0
    err_msg = f"{type(exc).__name__}: {exc}"
    status = DecisionStatus.AMBIGUOUS if on_error == "abstain" else DecisionStatus.FAILED
    trace = LayerTrace(
        layer_name=gate.name,
        status=status,
        latency_ms=latency,
        diagnostic_report=err_msg,
        failure_code="BATCH_EVAL_ERROR" if on_error == "fail" else None,
        metadata={"abstained_reason": err_msg} if on_error == "abstain" else {},
    )
    return Verdict(
        status=status,
        passed=False,
        probability=0.0 if on_error == "fail" else None,
        triggered_layer=gate.name,
        total_latency_ms=latency,
        total_tokens_generated=0,
        reason=err_msg,
        traces=[trace],
    )


def _safe_close(obj: Any) -> None:
    if hasattr(obj, "close"):
        with contextlib.suppress(Exception):
            obj.close()


async def _safe_aclose(obj: Any) -> None:
    if hasattr(obj, "aclose"):
        with contextlib.suppress(Exception):
            await obj.aclose()
    elif hasattr(obj, "close"):
        with contextlib.suppress(Exception):
            obj.close()


class BaseGate(abc.ABC):
    """Abstract base class for all evaluation gates and cascaded routing layers.

    All gates support composition via the `>>` and `|` operators to construct
    multi-layer decision pipelines (e.g., `ASTGate >> LogitGate >> JudgeGate`).
    """

    name: str = "BaseGate"
    layer_tier: int = TIER_LOGIT
    can_fast_path: bool = True
    can_override_fail: bool = False
    escalation_policy: EscalationPolicy = "on_ambiguous_or_fail"

    @abc.abstractmethod
    def evaluate(self, candidate: Any, **kwargs: Any) -> Verdict:
        """Evaluates the candidate artifact synchronously.

        Args:
            candidate: Artifact to evaluate (string, dict, code, or structured object).
            **kwargs: Additional layer-specific evaluation parameters.

        Returns:
            Verdict containing decision status, latency, tokens, and telemetry traces.
        """

    async def aevaluate(self, candidate: Any, **kwargs: Any) -> Verdict:
        """Evaluates the candidate artifact asynchronously.

        The default offloads `evaluate` to the loop's thread pool so a blocking custom gate
        never stalls the event loop. Gates with native async I/O should override this.

        Args:
            candidate: Artifact to evaluate (string, dict, code, or structured object).
            **kwargs: Additional layer-specific evaluation parameters.

        Returns:
            Verdict containing decision status, latency, tokens, and telemetry traces.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: self.evaluate(candidate, **kwargs))

    def evaluate_batch(
        self,
        candidates: Sequence[Any],
        *,
        on_error: BatchErrorPolicy = "raise",
        **kwargs: Any,
    ) -> list[Verdict]:
        """Evaluates a batch of candidates synchronously with fault isolation.

        Args:
            candidates: Sequence of candidate artifacts to evaluate.
            on_error: Error policy when evaluation of an item raises an exception:
                - 'raise': propagate the exception immediately.
                - 'abstain': record an ABSTAINED verdict for that item and continue.
                - 'fail': record a FAILED verdict for that item and continue.
            **kwargs: Extra evaluation parameters passed to `evaluate`.

        Returns:
            List of verdicts in the same order as candidates.
        """
        if on_error not in ("raise", "abstain", "fail"):
            raise ConfigurationError(
                f"on_error must be one of 'raise', 'abstain', or 'fail', got {on_error!r}"
            )
        results: list[Verdict] = []
        for cand in candidates:
            t0 = time.perf_counter()
            if on_error == "raise":
                results.append(self.evaluate(cand, **kwargs))
            else:
                try:
                    results.append(self.evaluate(cand, **kwargs))
                except Exception as exc:
                    results.append(_make_batch_error_verdict(self, exc, on_error, t0))
        return results

    async def aevaluate_batch(
        self,
        candidates: Sequence[Any],
        *,
        max_concurrency: int | None = None,
        on_error: BatchErrorPolicy = "raise",
        **kwargs: Any,
    ) -> list[Verdict]:
        """Evaluates a batch of candidates asynchronously with fault isolation and concurrency control.

        Args:
            candidates: Sequence of candidate artifacts to evaluate.
            max_concurrency: Maximum number of concurrent evaluation tasks (>= 1 or None).
            on_error: Error policy when evaluation of an item raises an exception:
                - 'raise': propagate the exception immediately.
                - 'abstain': record an ABSTAINED verdict for that item and continue.
                - 'fail': record a FAILED verdict for that item and continue.
            **kwargs: Extra evaluation parameters passed to `aevaluate`.

        Returns:
            List of verdicts in the same order as candidates.
        """
        if on_error not in ("raise", "abstain", "fail"):
            raise ConfigurationError(
                f"on_error must be one of 'raise', 'abstain', or 'fail', got {on_error!r}"
            )
        if (
            max_concurrency is not None
            and (
                isinstance(max_concurrency, bool)
                or not isinstance(max_concurrency, int)
                or max_concurrency < 1
            )
        ):
            raise ConfigurationError(
                f"max_concurrency must be an integer >= 1 or None, got {max_concurrency!r}"
            )
        if not candidates:
            return []

        async def _eval_one(cand: Any) -> Verdict:
            t0 = time.perf_counter()
            if on_error == "raise":
                return await self.aevaluate(cand, **kwargs)
            try:
                return await self.aevaluate(cand, **kwargs)
            except Exception as exc:
                return _make_batch_error_verdict(self, exc, on_error, t0)

        if max_concurrency is not None:
            sem = asyncio.Semaphore(max_concurrency)

            async def _sem_eval(cand: Any) -> Verdict:
                async with sem:
                    return await _eval_one(cand)

            return list(await asyncio.gather(*[_sem_eval(c) for c in candidates]))
        return list(await asyncio.gather(*[_eval_one(c) for c in candidates]))

    def _iter_owned_resources(self) -> list[Any]:
        """Collects unique owned child gates, backends, caches, and sinks for teardown."""
        resources: list[Any] = []
        seen: set[int] = set()

        def _add(obj: Any) -> None:
            if obj is not None and id(obj) not in seen:
                seen.add(id(obj))
                resources.append(obj)

        for attr, default_owned in (
            ("rank_gate", True),
            ("pre_gate", False),
            ("post_gate", False),
            ("_gate", True),
        ):
            if getattr(self, f"_owns_{attr.lstrip('_')}", default_owned):
                _add(getattr(self, attr, None))

        if getattr(self, "_owns_gates", True):
            for child in getattr(self, "gates", ()) or ():
                _add(child)

        for flag, attr in (
            ("_owns_backend", "backend"),
            ("_owns_sidecar_backend", "sidecar_backend"),
            ("_owns_cache", "cache"),
            ("_owns_sink", "telemetry_sink"),
        ):
            if getattr(self, flag, False):
                _add(getattr(self, attr, None))

        return resources

    def close(self) -> None:
        """Safely close any owned resources (backend, sidecar, cache, sink, child gates). Idempotent."""
        if getattr(self, "_is_closed", False):
            return
        self._is_closed = True
        for resource in self._iter_owned_resources():
            _safe_close(resource)

    async def aclose(self) -> None:
        """Safely and asynchronously close any owned resources. Idempotent."""
        if getattr(self, "_is_closed", False):
            return
        self._is_closed = True
        for resource in self._iter_owned_resources():
            await _safe_aclose(resource)

    def _finalize_verdict(
        self,
        verdict: Verdict,
        candidate: Any,
        *,
        call_kwargs: Mapping[str, Any] | None = None,
        rubric_text: str | None = None,
        cache_hit: bool = False,
        has_normalized: bool = False,
        normalized_artifact: Any = None,
        store_in_cache: bool = True,
        emit_telemetry: bool = True,
        save_snapshot: bool = True,
        fast_pathed: bool = False,
        escalated: bool = False,
        teacher_model: str | None = None,
        teacher_passed: bool | None = None,
        model_override: str | None = None,
        backend_override: Any = None,
    ) -> Verdict:
        """Single exit path for cache writes, telemetry emission, and failure snapshots."""
        kwargs_dict: dict[str, Any] = dict(call_kwargs) if call_kwargs else {}

        if store_in_cache and not cache_hit:
            from logitgate.cache import store_cached_verdict

            store_cached_verdict(
                self,
                candidate,
                verdict,
                gate_cache=getattr(self, "cache", None),
                call_kwargs=kwargs_dict,
                has_normalized=has_normalized,
                normalized_artifact=normalized_artifact,
            )

        if emit_telemetry:
            from logitgate.telemetry.sinks import emit_verdict_telemetry

            telem_kwargs = kwargs_dict
            if cache_hit:
                raw_tags = kwargs_dict.get("telemetry_tags")
                merged_tags = dict(raw_tags) if isinstance(raw_tags, Mapping) else {}
                merged_tags["cache_hit"] = "true"
                telem_kwargs = {**kwargs_dict, "telemetry_tags": merged_tags}

            eff_backend = backend_override if backend_override is not None else getattr(self, "backend", None)
            eff_model = model_override if model_override is not None else getattr(eff_backend, "model", None)
            verdict = emit_verdict_telemetry(
                verdict,
                candidate=candidate,
                gate_name=self.name,
                gate_type=type(self).__name__,
                rubric=rubric_text,
                model=eff_model,
                backend=eff_backend,
                gate_sink=getattr(self, "telemetry_sink", None),
                call_kwargs=telem_kwargs,
                fast_pathed=fast_pathed,
                escalated=escalated,
                teacher_model=teacher_model,
                teacher_passed=teacher_passed,
            )

        if save_snapshot:
            from logitgate.snapshot import persist_failure_snapshot

            eff_save = kwargs_dict.get("save_on_fail")
            if eff_save is None:
                eff_save = getattr(self, "save_on_fail", None)
            verdict = persist_failure_snapshot(
                verdict,
                candidate=candidate,
                rubric=rubric_text,
                gate_type=type(self).__name__,
                gate_config=self.replay_config(),
                save_on_fail=eff_save,
                test_name=kwargs_dict.get("test_name"),
                snapshot_dir=kwargs_dict.get("snapshot_dir"),
            )

        return verdict

    def cache_fingerprint(self) -> dict[str, Any] | None:
        """Optional polymorphic cache fingerprint override; returns ``None`` to use default."""
        return None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        await self.aclose()

    def replay_config(self) -> dict[str, Any] | None:
        """Returns the gate constructor config needed to replay this gate from a snapshot."""
        return None

    def as_conditional_edge(
        self,
        pass_node: str | None = None,
        fail_node: str | None = None,
        state_key: str = "content",
        ambiguous_node: str | None = None,
        node_mapping: Mapping[str, str] | None = None,
    ) -> Callable[[Mapping[str, Any] | Any], str]:
        """Wraps this gate as a synchronous LangGraph conditional edge routing callable."""
        from logitgate.integrations.langgraph import as_conditional_edge

        return as_conditional_edge(
            self,
            pass_node=pass_node,
            fail_node=fail_node,
            state_key=state_key,
            ambiguous_node=ambiguous_node,
            node_mapping=node_mapping,
        )

    def as_async_conditional_edge(
        self,
        pass_node: str | None = None,
        fail_node: str | None = None,
        state_key: str = "content",
        ambiguous_node: str | None = None,
        node_mapping: Mapping[str, str] | None = None,
    ) -> Callable[[Mapping[str, Any] | Any], Awaitable[str]]:
        """Wraps this gate as an asynchronous LangGraph conditional edge routing callable."""
        from logitgate.integrations.langgraph import as_async_conditional_edge

        return as_async_conditional_edge(
            self,
            pass_node=pass_node,
            fail_node=fail_node,
            state_key=state_key,
            ambiguous_node=ambiguous_node,
            node_mapping=node_mapping,
        )

    def guard_stream(
        self, source: Iterable[_T_Stream], **guard_kwargs: Any
    ) -> GuardedStream[_T_Stream]:
        """Wraps a synchronous chunk stream with `StreamGuard` using this gate."""
        from logitgate.streaming import guard_stream

        return guard_stream(source, self, **guard_kwargs)

    def aguard_stream(
        self, source: AsyncIterable[_T_Stream], **guard_kwargs: Any
    ) -> AsyncGuardedStream[_T_Stream]:
        """Wraps an asynchronous chunk stream with `StreamGuard` using this gate."""
        from logitgate.streaming import aguard_stream

        return aguard_stream(source, self, **guard_kwargs)

    def __call__(self, candidate: Any, **kwargs: Any) -> Verdict:
        """Evaluates the candidate artifact synchronously (callable shorthand for `evaluate`)."""
        return self.evaluate(candidate, **kwargs)

    def __rshift__(self, other: BaseGate) -> Cascade:
        """Chains this gate with another gate into a cascaded routing pipeline."""
        from logitgate.cascade import Cascade

        if isinstance(self, Cascade) and isinstance(other, Cascade):
            eff_sink = (
                self.telemetry_sink if self.telemetry_sink is not None else other.telemetry_sink
            )
            eff_cache = self.cache if self.cache is not None else other.cache
            return Cascade(
                gates=list(self.gates) + list(other.gates),
                name=self.name,
                fuse_logits=self.fuse_logits,
                prior_weight=self.prior_weight,
                telemetry_sink=eff_sink,
                cache=eff_cache,
            )
        if isinstance(self, Cascade):
            return Cascade(
                gates=[*list(self.gates), other],
                name=self.name,
                fuse_logits=self.fuse_logits,
                prior_weight=self.prior_weight,
                telemetry_sink=self.telemetry_sink,
                cache=self.cache,
            )
        if isinstance(other, Cascade):
            return Cascade(
                gates=[self, *list(other.gates)],
                fuse_logits=other.fuse_logits,
                prior_weight=other.prior_weight,
                telemetry_sink=other.telemetry_sink,
                cache=other.cache,
            )
        return Cascade(gates=[self, other])

    def __or__(self, other: BaseGate) -> Cascade:
        """Alias for `>>` allowing pipeline chaining with pipe syntax."""
        return self.__rshift__(other)
