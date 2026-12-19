from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from logitgate.backends.base import LogitBackend
from logitgate.exceptions import ConfigurationError
from logitgate.gates._logit_common import (
    UnsupportedLogprobsPolicy,
    resolve_rag_kwargs,
    validate_rag_context_and_query,
)
from logitgate.gates.base import BaseGate
from logitgate.models import DecisionStatus, LayerTrace, Verdict

if TYPE_CHECKING:
    from logitgate.calibration.adaptive import AdaptiveConformalController
    from logitgate.calibration.profile import CalibrationProfile
    from logitgate.distill.anchor_bank import DistilledAnchorBank
    from logitgate.distill.bundle import DistillationBundle
    from logitgate.distill.meta_calibrator import LogitMetaCalibrator
    from logitgate.gates.logit_gate import LogitGate

MultiRubricAggregation = Literal["all", "any", "mean"]


class MultiRubricGate(BaseGate):
    """Checks several atomic rubrics against one candidate and aggregates their verdicts.

    Prefer this to one compound rubric ("is it typed AND documented AND safe?"). A compound
    question blends independent signals into one logit, and a strong "yes" on two criteria can
    mask a "no" on the third. Here each rubric gets its own debiased read, and all reads share
    the candidate's KV-cache prefix (see `LogitGate.evaluate_rubrics`).

    Aggregation modes:
        - ``"all"`` (default): weakest-link — any FAILED gives FAILED, else any AMBIGUOUS gives
          AMBIGUOUS, else PASSED; probability is the minimum across rubrics.
        - ``"any"``: passes if any rubric passes; otherwise AMBIGUOUS if any is AMBIGUOUS, else
          FAILED; probability is the maximum across rubrics.
        - ``"mean"``: averages rubric probabilities (``mean_prob``); PASSED if
          ``mean_prob >= pass_threshold``, FAILED if ``mean_prob <= fail_threshold``, else
          AMBIGUOUS.

    One trace per rubric is recorded (``metadata["rubric"]``), so ``logitgate explain`` shows
    which criterion failed. Inside a ``Cascade``, a downstream ``JudgeGate`` inherits all
    rubrics as a bulleted list.

    Args:
        rubrics: Atomic yes/no criteria, one question each.
        name: Identifier for this gate instance.
        aggregation: How to combine per-rubric verdicts (``"all"``, ``"any"``, or ``"mean"``).
        **options: Any ``LogitGate`` option (backend, model, pass_threshold,
            fail_threshold, symmetric_debiasing, logit_temperature, preset...).
    """

    def __init__(
        self,
        rubrics: Sequence[str],
        name: str = "MultiRubricGate",
        *,
        aggregation: MultiRubricAggregation = "all",
        context: str | Sequence[str] | None = None,
        query: str | None = None,
        on_unsupported_logprobs: UnsupportedLogprobsPolicy = "raise",
        sidecar_backend: str | LogitBackend | None = None,
        sidecar_model: str | None = None,
        fail_fast: bool = False,
        **options: Any,
    ) -> None:
        if not isinstance(fail_fast, bool):
            raise ConfigurationError(f"fail_fast must be a bool, got {fail_fast!r}")
        if aggregation not in ("all", "any", "mean"):
            raise ConfigurationError(
                f"Invalid aggregation '{aggregation}'. Must be one of ['all', 'any', 'mean']"
            )
        if isinstance(rubrics, (str, bytes)):
            raise ConfigurationError(
                "MultiRubricGate rubrics must be a sequence of strings, not a single string"
            )
        cleaned = [r.strip() for r in rubrics if isinstance(r, str) and r.strip()]
        if len(cleaned) != len(rubrics) or not cleaned:
            raise ConfigurationError("MultiRubricGate needs one or more non-empty rubric strings")
        validate_rag_context_and_query(context, query)
        self.rubrics = cleaned
        self.name = name
        self.aggregation: MultiRubricAggregation = aggregation
        self.fail_fast = fail_fast
        self.context = context
        self.query = query
        self.on_unsupported_logprobs = on_unsupported_logprobs
        from logitgate.gates.logit_gate import LogitGate

        self._gate = LogitGate(
            rubric=cleaned[0],
            name=name,
            context=context,
            query=query,
            on_unsupported_logprobs=on_unsupported_logprobs,
            sidecar_backend=sidecar_backend,
            sidecar_model=sidecar_model,
            **options,
        )
        self.save_on_fail = self._gate.save_on_fail
        self._owns_backend = False
        self._owns_cache = False
        self._owns_sink = False

    def evaluate(self, candidate: Any, **kwargs: Any) -> Verdict:
        from logitgate.cache import lookup_cached_verdict

        call_kwargs = self._resolve_rag_kwargs(kwargs)
        self._gate._ensure_calibrated()
        hit = lookup_cached_verdict(
            self, candidate, gate_cache=self.cache, call_kwargs=call_kwargs
        )
        if hit is not None:
            return self._finalize_verdict(
                hit,
                candidate,
                call_kwargs=call_kwargs,
                rubric_text=self.rubric,
                cache_hit=True,
                model_override=self.model,
            )
        t0 = time.perf_counter()
        verdicts = self._evaluate_each_resolved(candidate, call_kwargs)
        verdict = self._aggregate(verdicts, t0)
        return self._finalize_verdict(
            verdict,
            candidate,
            call_kwargs=call_kwargs,
            rubric_text=self.rubric,
            model_override=self.model,
        )

    async def aevaluate(self, candidate: Any, **kwargs: Any) -> Verdict:
        from logitgate.cache import lookup_cached_verdict

        call_kwargs = self._resolve_rag_kwargs(kwargs)
        await self._gate._aensure_calibrated()
        hit = lookup_cached_verdict(
            self, candidate, gate_cache=self.cache, call_kwargs=call_kwargs
        )
        if hit is not None:
            return self._finalize_verdict(
                hit,
                candidate,
                call_kwargs=call_kwargs,
                rubric_text=self.rubric,
                cache_hit=True,
                model_override=self.model,
            )
        t0 = time.perf_counter()
        verdicts = await self._aevaluate_each_resolved(candidate, call_kwargs)
        verdict = self._aggregate(verdicts, t0)
        return self._finalize_verdict(
            verdict,
            candidate,
            call_kwargs=call_kwargs,
            rubric_text=self.rubric,
            model_override=self.model,
        )

    def evaluate_each(self, candidate: Any, **kwargs: Any) -> list[Verdict]:
        """Per-rubric verdicts, in ``rubrics`` order."""
        call_kwargs = self._resolve_rag_kwargs(kwargs)
        return self._evaluate_each_resolved(candidate, call_kwargs)

    async def aevaluate_each(self, candidate: Any, **kwargs: Any) -> list[Verdict]:
        """Async per-rubric verdicts, in ``rubrics`` order."""
        call_kwargs = self._resolve_rag_kwargs(kwargs)
        return await self._aevaluate_each_resolved(candidate, call_kwargs)

    @property
    def sidecar_backend(self) -> LogitBackend | None:
        return self._gate.sidecar_backend

    @property
    def sidecar_model(self) -> str | None:
        return self._gate.sidecar_model

    @property
    def gates(self) -> list[LogitGate]:
        return [self._gate]

    @property
    def rubric(self) -> str:
        """All criteria as one bulleted rubric, the form a downstream judge receives."""
        return "\n".join(f"- {r}" for r in self.rubrics)

    @property
    def backend(self) -> LogitBackend:
        return self._gate.backend

    @property
    def model(self) -> str | None:
        return self._gate.model

    @property
    def logit_temperature(self) -> float:
        return self._gate.logit_temperature

    @property
    def pass_threshold(self) -> float:
        return self._gate.pass_threshold

    @property
    def fail_threshold(self) -> float:
        return self._gate.fail_threshold

    @property
    def symmetric_debiasing(self) -> bool:
        return self._gate.symmetric_debiasing

    @property
    def warm_prefix(self) -> bool | None:
        return self._gate.warm_prefix

    @property
    def profile(self) -> CalibrationProfile | None:
        return self._gate.profile

    @property
    def adaptive_controller(self) -> AdaptiveConformalController | None:
        return self._gate.adaptive_controller

    @property
    def anchor_bank(self) -> DistilledAnchorBank | None:
        return self._gate.anchor_bank

    @property
    def meta_calibrator(self) -> LogitMetaCalibrator | None:
        return self._gate.meta_calibrator

    @property
    def distillation_bundle(self) -> DistillationBundle | None:
        return self._gate.distillation_bundle

    @property
    def telemetry_sink(self) -> Any:
        return self._gate.telemetry_sink

    @property
    def cache(self) -> Any:
        return self._gate.cache

    @cache.setter
    def cache(self, val: Any) -> None:
        self._gate.cache = val

    def __repr__(self) -> str:
        return f"MultiRubricGate(rubrics={len(self.rubrics)}, backend={self.backend!r})"

    def replay_config(self) -> dict[str, Any]:
        config = {k: v for k, v in self._gate.replay_config().items() if k != "rubric"}
        return {
            **config,
            "gate_type": "MultiRubricGate",
            "rubrics": list(self.rubrics),
            "aggregation": self.aggregation,
            "fail_fast": self.fail_fast,
        }

    def _resolve_rag_kwargs(self, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        eff_context, eff_query = resolve_rag_kwargs(kwargs, self.context, self.query)
        return {**kwargs, "context": eff_context, "query": eff_query}

    def _evaluate_each_resolved(
        self, candidate: Any, call_kwargs: Mapping[str, Any]
    ) -> list[Verdict]:
        return self._gate.evaluate_rubrics(
            candidate, self.rubrics, fail_fast=self.fail_fast, **call_kwargs
        )

    async def _aevaluate_each_resolved(
        self, candidate: Any, call_kwargs: Mapping[str, Any]
    ) -> list[Verdict]:
        return await self._gate.aevaluate_rubrics(
            candidate, self.rubrics, fail_fast=self.fail_fast, **call_kwargs
        )

    def _aggregate(self, verdicts: Sequence[Verdict], t0: float) -> Verdict:
        traces: list[LayerTrace] = []
        for i, (rubric, v) in enumerate(zip(self.rubrics, verdicts, strict=False)):
            traces.extend(
                trace.model_copy(
                    update={
                        "layer_name": f"{self.name}[{i}]",
                        "metadata": {**trace.metadata, "rubric": rubric},
                    }
                )
                for trace in v.traces
            )
        statuses = {v.status for v in verdicts}
        probs = [v.probability for v in verdicts if v.probability is not None]

        if self.aggregation == "all":
            if DecisionStatus.FAILED in statuses:
                status = DecisionStatus.FAILED
            elif DecisionStatus.AMBIGUOUS in statuses:
                status = DecisionStatus.AMBIGUOUS
            else:
                status = DecisionStatus.PASSED
            agg_prob: float | None = min(probs) if probs else None
        elif self.aggregation == "any":
            if DecisionStatus.PASSED in statuses:
                status = DecisionStatus.PASSED
            elif DecisionStatus.AMBIGUOUS in statuses:
                status = DecisionStatus.AMBIGUOUS
            else:
                status = DecisionStatus.FAILED
            agg_prob = max(probs) if probs else None
        else:  # "mean"
            if not probs:
                status = DecisionStatus.AMBIGUOUS
                agg_prob = None
            else:
                mean_prob = round(sum(probs) / len(probs), 4)
                agg_prob = mean_prob
                if mean_prob >= self.pass_threshold:
                    status = DecisionStatus.PASSED
                elif mean_prob <= self.fail_threshold:
                    status = DecisionStatus.FAILED
                else:
                    status = DecisionStatus.AMBIGUOUS

        if self._gate.adaptive_controller is not None and traces:
            traces[0] = traces[0].model_copy(
                update={"metadata": {**traces[0].metadata, "raw_l1_status": status.value}}
            )

        unresolved = [
            f"{v.status.value.upper()} {rubric!r} (P={v.probability:.4f})"
            for rubric, v in zip(self.rubrics, verdicts, strict=False)
            if not v.passed and v.probability is not None
        ]
        total = len(self.rubrics)
        evaluated = len(verdicts)
        passed_count = sum(v.passed for v in verdicts)
        if evaluated < total:
            reason = f"{passed_count}/{total} rubrics passed (short-circuited at {evaluated}/{total})"
        else:
            reason = f"{passed_count}/{total} rubrics passed"
        if self.aggregation == "mean" and agg_prob is not None:
            reason += f" (mean_prob={agg_prob:.4f})"
        if unresolved:
            reason += "; " + "; ".join(unresolved)
        return Verdict(
            passed=status == DecisionStatus.PASSED,
            status=status,
            probability=agg_prob,
            triggered_layer=self.name,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            total_tokens_generated=0,
            reason=reason,
            traces=traces,
        )


__all__ = ["MultiRubricAggregation", "MultiRubricGate"]
