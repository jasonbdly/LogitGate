from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from logitgate.backends.base import LogitBackend
from logitgate.calibration.lifecycle import (
    TopLogprobs,
    _permuted_key_indices,
    _resolve_gate_temperature,
    _validate_optional_bool,
    _validate_optional_unit_float,
    _warn_if_profile_model_mismatch,
)
from logitgate.config import get_default_model
from logitgate.debiasing.inversion import compile_choice_prompt
from logitgate.debiasing.softmax import (
    extract_token_logprob,
    has_any_target_token,
    has_finite_logprobs,
    log_softmax,
)
from logitgate.debiasing.softmax import (
    softmax_probabilities as _softmax,
)
from logitgate.exceptions import BackendError, ConfigurationError, UnsupportedLogprobsError
from logitgate.gates._logit_common import (
    LogprobQueryOutcome,
    UnsupportedLogprobsPolicy,
    aensure_gate_calibrated,
    aexecute_logprob_queries,
    build_escalate_unsupported_verdict,
    close_owned_resources,
    ensure_gate_calibrated,
    execute_logprob_queries,
    lazy_calibrate_async_via_gate,
    lazy_calibrate_sync_via_gate,
    resolve_logit_backend_via_gate,
    resolve_rag_kwargs,
    validate_rag_context_and_query,
    validate_unsupported_logprobs_policy,
)
from logitgate.gates.base import BaseGate
from logitgate.models import DecisionStatus, LayerTrace, Verdict

if TYPE_CHECKING:
    from logitgate.calibration.profile import CalibrationProfile


def _resolve_logit_backend(*args: Any, **kwargs: Any) -> LogitBackend:
    return resolve_logit_backend_via_gate(*args, **kwargs)


def _lazy_calibrate_sync(model_name: str, backend: LogitBackend, *, binary: bool) -> float:
    return lazy_calibrate_sync_via_gate(model_name, backend, binary=binary)


async def _lazy_calibrate_async(model_name: str, backend: LogitBackend, *, binary: bool) -> float:
    return await lazy_calibrate_async_via_gate(model_name, backend, binary=binary)


def _validate_pass_choices(
    pass_choices: Sequence[str] | None,
    normalized_options: Mapping[str, str],
) -> tuple[str, ...] | None:
    if pass_choices is None:
        return None
    if isinstance(pass_choices, (str, bytes)) or not isinstance(pass_choices, Sequence):
        raise ConfigurationError(
            "pass_choices must be a non-empty sequence of option key strings, not a single string"
        )
    if len(pass_choices) == 0:
        raise ConfigurationError("pass_choices must contain at least one valid option key")
    upper_to_key = {k.upper(): k for k in normalized_options}
    canonical: list[str] = []
    seen: set[str] = set()
    for item in pass_choices:
        if not isinstance(item, str) or not item.strip():
            raise ConfigurationError(
                f"Each entry in pass_choices must be a non-empty string, got {item!r}"
            )
        key_upper = item.strip().upper()
        if key_upper not in upper_to_key:
            raise ConfigurationError(
                f"pass_choices entry {item!r} is not a valid option key; "
                f"expected one of {list(normalized_options.keys())}"
            )
        canon_key = upper_to_key[key_upper]
        if canon_key not in seen:
            seen.add(canon_key)
            canonical.append(canon_key)
    return tuple(canonical)


class ChoiceGate(BaseGate):
    """Discrete K-ary categorical decision and routing gate.

    Evaluates K discrete options from first-token logits, cancelling label order
    and position bias via symmetric permutation debiasing (Zheng et al., 2023).

    Args:
        question: Decision question or routing prompt.
        options: Mapping of option tokens (e.g., 'A', 'B', 'C') to their descriptions.
        backend: Backend instance or specifier URI.
        model: Optional model identifier string for the backend.
        symmetric_debiasing: When True, queries options in multiple label permutations
            and averages logprobs before softmax normalization.
        permutation_mode: Multi-option debiasing schedule ('derangement',
            'cyclic', or 'reverse').
        query_first: When True, compiles prompt with question and candidate first.
        logit_temperature: Temperature scaling factor, 'auto' to calibrate via
            micro-probes, or None to use global/model-calibrated defaults (lazy-calibrating
            unknown BYO models when auto_calibrate=True).
        name: Identifier for this gate instance.
        pass_choices: Optional sequence of option keys considered passing; when provided,
            selecting a key outside ``pass_choices`` yields ``FAILED`` (abstention cutoffs
            ``min_confidence`` / ``min_margin`` still take precedence).
        min_confidence: Optional minimum top-choice probability required to avoid abstaining (AMBIGUOUS).
        min_margin: Optional minimum top-2 probability margin required to avoid abstaining (AMBIGUOUS).
        profile: Optional CalibrationProfile (or path to JSON) supplying calibrated
            multiclass temperature and selective confidence/margin cutoffs.

    Raises:
        ConfigurationError: If question is empty, options has fewer than 2 items,
            pass_choices contains unknown keys, or logit_temperature <= 0.
    """

    def __init__(
        self,
        question: str,
        options: Mapping[str, str],
        backend: str | LogitBackend | None = None,
        model: str | None = None,
        symmetric_debiasing: bool | None = True,
        permutation_mode: Literal["derangement", "cyclic", "reverse"] = "derangement",
        query_first: bool = True,
        logit_temperature: float | Literal["auto"] | None = None,
        name: str = "ChoiceGate",
        *,
        pass_choices: Sequence[str] | None = None,
        context: str | Sequence[str] | None = None,
        query: str | None = None,
        on_unsupported_logprobs: UnsupportedLogprobsPolicy = "raise",
        sidecar_backend: str | LogitBackend | None = None,
        sidecar_model: str | None = None,
        min_confidence: float | None = None,
        min_margin: float | None = None,
        save_on_fail: bool | None = None,
        warm_prefix: bool | None = None,
        profile: CalibrationProfile | str | Path | None = None,
        telemetry_sink: Any = None,
        cache: Any = None,
    ) -> None:
        from logitgate.cache import resolve_verdict_cache
        from logitgate.calibration.profile import resolve_calibration_profile
        from logitgate.telemetry.sinks import resolve_telemetry_sink

        loaded_profile = resolve_calibration_profile(profile)
        if not isinstance(question, str) or not question.strip():
            raise ConfigurationError("question cannot be empty or whitespace")
        if permutation_mode not in ("derangement", "cyclic", "reverse"):
            raise ConfigurationError(
                f"Invalid permutation_mode '{permutation_mode}'. "
                f"Must be one of ['derangement', 'cyclic', 'reverse']"
            )
        if not isinstance(options, Mapping) or len(options) < 2:
            raise ConfigurationError(
                f"ChoiceGate requires at least 2 options, got "
                f"{len(options) if isinstance(options, Mapping) else type(options).__name__}"
            )
        invalid_keys = [k for k in options if not isinstance(k, str) or len(k.strip()) != 1]
        if invalid_keys:
            raise ConfigurationError(
                f"ChoiceGate option keys must be single characters (e.g. 'A', 'B', 'C'), got: {invalid_keys}"
            )
        raw_min_conf = (
            min_confidence
            if min_confidence is not None
            else (loaded_profile.choice_min_confidence if loaded_profile is not None else None)
        )
        raw_min_margin = (
            min_margin
            if min_margin is not None
            else (loaded_profile.choice_min_margin if loaded_profile is not None else None)
        )
        effective_min_conf = _validate_optional_unit_float("min_confidence", raw_min_conf)
        effective_min_margin = _validate_optional_unit_float("min_margin", raw_min_margin)
        effective_save_on_fail = _validate_optional_bool("save_on_fail", save_on_fail)
        effective_warm_prefix = _validate_optional_bool("warm_prefix", warm_prefix)

        normalized_options: dict[str, str] = {}
        seen_upper: set[str] = set()
        for k, v in options.items():
            if not isinstance(v, str) or not v.strip():
                raise ConfigurationError(
                    f"ChoiceGate option description for '{k}' must be a non-empty string"
                )
            k_clean = k.strip()
            k_upper = k_clean.upper()
            if k_upper in seen_upper:
                raise ConfigurationError(
                    f"ChoiceGate option keys must be case-insensitively unique, "
                    f"got duplicate for '{k_clean}'"
                )
            seen_upper.add(k_upper)
            normalized_options[k_clean] = v

        validated_pass_choices = _validate_pass_choices(pass_choices, normalized_options)
        validate_rag_context_and_query(context, query)
        validated_policy = validate_unsupported_logprobs_policy(
            on_unsupported_logprobs, sidecar_backend
        )

        owns_sink = isinstance(telemetry_sink, str) or hasattr(telemetry_sink, "__fspath__")
        owns_cache = isinstance(cache, (str, Path))
        owns_backend = not isinstance(backend, LogitBackend)
        owns_sidecar = False
        resolved_sink: Any = None
        resolved_backend: LogitBackend | None = None
        resolved_sidecar: LogitBackend | None = None
        resolved_cache: Any = None
        eff_sidecar_model: str | None = None
        sidecar_temp = 1.0
        try:
            resolved_sink = resolve_telemetry_sink(telemetry_sink)
            resolved_backend = _resolve_logit_backend(backend, model=model)
            if sidecar_backend is not None:
                owns_sidecar = not isinstance(sidecar_backend, LogitBackend)
                resolved_sidecar = _resolve_logit_backend(sidecar_backend, model=sidecar_model)
                eff_sidecar_model = (
                    sidecar_model
                    or getattr(resolved_sidecar, "model", None)
                    or getattr(resolved_sidecar, "model_name", None)
                    or get_default_model()
                )
                sidecar_temp, _ = _resolve_gate_temperature(
                    None,
                    eff_sidecar_model,
                    resolved_sidecar,
                    loaded_profile,
                    binary=False,
                )

            effective_model = (
                model
                or getattr(resolved_backend, "model", None)
                or getattr(resolved_backend, "model_name", None)
                or get_default_model()
            )
            effective_temp, needs_lazy = _resolve_gate_temperature(
                logit_temperature,
                effective_model,
                resolved_backend,
                loaded_profile,
                binary=False,
            )
            resolved_cache = resolve_verdict_cache(cache)
        except BaseException:
            close_owned_resources(
                (owns_backend, resolved_backend),
                (owns_sidecar, resolved_sidecar),
                (owns_cache, resolved_cache),
                (owns_sink, resolved_sink),
            )
            raise

        _warn_if_profile_model_mismatch(loaded_profile, effective_model, name)
        self.backend = resolved_backend
        self.model = effective_model
        self.profile = loaded_profile
        self.question = question.strip()
        self.options = normalized_options
        self.pass_choices = validated_pass_choices
        self._pass_choices_set = (
            frozenset(validated_pass_choices) if validated_pass_choices is not None else None
        )
        self.symmetric_debiasing = True if symmetric_debiasing is None else bool(symmetric_debiasing)
        self.permutation_mode = permutation_mode
        self.query_first = query_first
        self.logit_temperature = effective_temp
        self.context = context
        self.query = query
        self.on_unsupported_logprobs: UnsupportedLogprobsPolicy = validated_policy
        self.sidecar_backend = resolved_sidecar
        self.sidecar_model = eff_sidecar_model
        self.sidecar_temperature = sidecar_temp
        self._owns_sidecar_backend = owns_sidecar
        self._needs_lazy_calibration = needs_lazy
        self._calibration_lock = threading.Lock()
        self.min_confidence = effective_min_conf
        self.min_margin = effective_min_margin
        self.save_on_fail = effective_save_on_fail
        self.warm_prefix = effective_warm_prefix
        self.telemetry_sink = resolved_sink
        self.cache = resolved_cache
        self.name = name
        self._owns_backend = owns_backend
        self._owns_cache = owns_cache
        self._owns_sink = owns_sink

    def evaluate(self, candidate: Any, **kwargs: Any) -> Verdict:
        from logitgate.cache import lookup_cached_verdict

        eff_context, eff_query = resolve_rag_kwargs(kwargs, self.context, self.query)
        self._ensure_calibrated()
        hit = lookup_cached_verdict(
            self, candidate, gate_cache=self.cache, call_kwargs=kwargs
        )
        if hit is not None:
            return self._finalize_verdict(
                hit,
                candidate,
                call_kwargs=kwargs,
                rubric_text=self.question,
                cache_hit=True,
                model_override=self.model,
            )
        t0 = time.perf_counter()
        keys = list(self.options)
        top_k = max(10, 2 * len(keys))
        nonce = secrets.token_hex(8)
        prompts = self._choice_prompts_list(
            candidate, boundary_nonce=nonce, context=eff_context, query=eff_query
        )
        try:
            outcome = self._execute_queries(prompts, keys, top_k)
        except UnsupportedLogprobsError as exc:
            if self.on_unsupported_logprobs == "escalate":
                return self._escalate_unsupported(candidate, str(exc), t0, kwargs)
            raise
        verdict = self._verdict_from_logprobs_list(
            outcome.top_logprobs,
            t0,
            sidecar_used=outcome.sidecar_used,
            sidecar_spec=outcome.sidecar_spec,
            effective_temp=outcome.effective_temp,
        )
        return self._finalize_verdict(
            verdict,
            candidate,
            call_kwargs=kwargs,
            rubric_text=self.question,
            model_override=self.model,
        )

    async def aevaluate(self, candidate: Any, **kwargs: Any) -> Verdict:
        from logitgate.cache import lookup_cached_verdict

        eff_context, eff_query = resolve_rag_kwargs(kwargs, self.context, self.query)
        await self._aensure_calibrated()
        hit = lookup_cached_verdict(
            self, candidate, gate_cache=self.cache, call_kwargs=kwargs
        )
        if hit is not None:
            return self._finalize_verdict(
                hit,
                candidate,
                call_kwargs=kwargs,
                rubric_text=self.question,
                cache_hit=True,
                model_override=self.model,
            )
        t0 = time.perf_counter()
        keys = list(self.options)
        top_k = max(10, 2 * len(keys))
        nonce = secrets.token_hex(8)
        prompts = self._choice_prompts_list(
            candidate, boundary_nonce=nonce, context=eff_context, query=eff_query
        )
        try:
            outcome = await self._aexecute_queries(prompts, keys, top_k)
        except UnsupportedLogprobsError as exc:
            if self.on_unsupported_logprobs == "escalate":
                return self._escalate_unsupported(candidate, str(exc), t0, kwargs)
            raise
        verdict = self._verdict_from_logprobs_list(
            outcome.top_logprobs,
            t0,
            sidecar_used=outcome.sidecar_used,
            sidecar_spec=outcome.sidecar_spec,
            effective_temp=outcome.effective_temp,
        )
        return self._finalize_verdict(
            verdict,
            candidate,
            call_kwargs=kwargs,
            rubric_text=self.question,
            model_override=self.model,
        )

    @property
    def calibration_profile(self) -> CalibrationProfile | None:
        return self.profile

    def replay_config(self) -> dict[str, Any]:
        from logitgate.backends.base import infer_backend_spec

        config: dict[str, Any] = {
            "gate_type": "ChoiceGate",
            "question": self.question,
            "options": dict(self.options),
            "backend": infer_backend_spec(self.backend),
            "symmetric_debiasing": self.symmetric_debiasing,
            "permutation_mode": self.permutation_mode,
            "query_first": self.query_first,
            "logit_temperature": self.logit_temperature,
            "name": self.name,
        }
        if self.pass_choices is not None:
            config["pass_choices"] = list(self.pass_choices)
        if self.context is not None:
            config["context"] = self.context
        if self.query is not None:
            config["query"] = self.query
        if self.on_unsupported_logprobs != "raise":
            config["on_unsupported_logprobs"] = self.on_unsupported_logprobs
        if self.sidecar_backend is not None:
            config["sidecar_backend"] = infer_backend_spec(self.sidecar_backend)
        if self.sidecar_model is not None:
            config["sidecar_model"] = self.sidecar_model
        if self.min_confidence is not None:
            config["min_confidence"] = self.min_confidence
        if self.min_margin is not None:
            config["min_margin"] = self.min_margin
        if self.warm_prefix is not None:
            config["warm_prefix"] = self.warm_prefix
        model = (
            self.model
            or getattr(self.backend, "model", None)
            or getattr(self.backend, "model_name", None)
        )
        if model:
            config["model"] = model
        if self.calibration_profile is not None:
            config["calibration_profile"] = self.calibration_profile.model_dump(mode="json")
        return config

    def __repr__(self) -> str:
        q_repr = repr(self.question[:40] + "..." if len(self.question) > 40 else self.question)
        return (
            f"ChoiceGate(question={q_repr}, options={list(self.options.keys())!r}, "
            f"backend={self.backend!r})"
        )

    def _permuted_key_indices(self) -> list[list[int]]:
        """Returns the list of pass permutations where perm[i] is the key index assigned to option i."""
        return _permuted_key_indices(
            len(self.options),
            symmetric_debiasing=self.symmetric_debiasing,
            permutation_mode=self.permutation_mode,
        )

    def _choice_prompts_list(
        self,
        candidate: Any,
        *,
        boundary_nonce: str | None = None,
        context: str | Sequence[str] | None = None,
        query: str | None = None,
    ) -> list[str]:
        keys = list(self.options.keys())
        values = list(self.options.values())
        n = len(keys)
        prompts: list[str] = []
        for perm in self._permuted_key_indices():
            slot_to_desc: dict[str, str] = {}
            for key_idx in range(n):
                opt_idx = perm.index(key_idx)
                slot_to_desc[keys[key_idx]] = values[opt_idx]
            prompts.append(
                compile_choice_prompt(
                    question=self.question,
                    candidate=candidate,
                    options=slot_to_desc,
                    query_first=self.query_first,
                    boundary_nonce=boundary_nonce,
                    context=context,
                    query=query,
                )
            )
        return prompts

    def _choice_prompts(
        self,
        candidate: Any,
        *,
        context: str | Sequence[str] | None = None,
        query: str | None = None,
    ) -> tuple[str, str | None]:
        prompts = self._choice_prompts_list(candidate, context=context, query=query)
        return prompts[0], (prompts[1] if len(prompts) > 1 else None)

    def _escalate_unsupported(
        self,
        candidate: Any,
        exc_msg: str,
        t0: float,
        kwargs: Mapping[str, Any],
    ) -> Verdict:
        verdict = build_escalate_unsupported_verdict(
            self.name,
            exc_msg,
            t0,
            extra_verdict_fields={"choice": None, "choice_probabilities": None},
        )
        return self._finalize_verdict(
            verdict,
            candidate,
            call_kwargs=kwargs,
            rubric_text=self.question,
            model_override=self.model,
        )

    def _execute_queries(
        self, prompts: list[str], keys: list[str], top_k: int
    ) -> LogprobQueryOutcome:
        return execute_logprob_queries(
            self.backend,
            prompts,
            top_k=top_k,
            allowed_tokens=keys,
            on_unsupported_logprobs=self.on_unsupported_logprobs,
            sidecar_backend=self.sidecar_backend,
            logit_temperature=self.logit_temperature,
            sidecar_temperature=self.sidecar_temperature,
        )

    async def _aexecute_queries(
        self, prompts: list[str], keys: list[str], top_k: int
    ) -> LogprobQueryOutcome:
        return await aexecute_logprob_queries(
            self.backend,
            prompts,
            top_k=top_k,
            allowed_tokens=keys,
            warm_prefix=self.warm_prefix,
            on_unsupported_logprobs=self.on_unsupported_logprobs,
            sidecar_backend=self.sidecar_backend,
            logit_temperature=self.logit_temperature,
            sidecar_temperature=self.sidecar_temperature,
        )

    def _verdict_from_logprobs_list(
        self,
        top_list: list[TopLogprobs],
        t0: float,
        *,
        sidecar_used: bool = False,
        sidecar_spec: str | None = None,
        effective_temp: float | None = None,
    ) -> Verdict:
        if not top_list or any(not has_finite_logprobs(top) for top in top_list):
            raise BackendError(
                "Backend returned no token log-probabilities (top_logprobs is empty). "
                "Ensure the model and inference server support logprobs."
            )
        keys = list(self.options)
        perms = self._permuted_key_indices()[: len(top_list)]
        accum = {k: 0.0 for k in keys}
        for top, perm in zip(top_list, perms, strict=True):
            # In this pass, option i sits under keys[perm[i]]
            pass_log_probs = log_softmax(
                [extract_token_logprob(top, keys[perm[i]]) for i in range(len(keys))]
            )
            for k, lp in zip(keys, pass_log_probs, strict=True):
                accum[k] += lp / float(len(perms))

        used_temp = max(
            effective_temp if effective_temp is not None else self.logit_temperature, 1e-6
        )
        choice_probs = _softmax(accum, used_temp)
        best_choice, max_prob = max(choice_probs.items(), key=lambda kv: kv[1])
        prob_rounded = round(max_prob, 4)
        rounded = {k: round(v, 4) for k, v in choice_probs.items()}
        sorted_probs = sorted(choice_probs.values(), reverse=True)
        margin = round(sorted_probs[0] - sorted_probs[1], 4) if len(sorted_probs) >= 2 else 1.0
        latency = (time.perf_counter() - t0) * 1000.0

        all_have_targets = all(has_any_target_token(top, keys) for top in top_list)
        abstained_reason: str | None = None
        if not all_have_targets:
            status = DecisionStatus.AMBIGUOUS
            passed = False
            selected_choice: str | None = None
            abstained_reason = "unobserved_target_tokens"
            reason = "ChoiceGate abstained (AMBIGUOUS): unobserved_target_tokens"
        elif self.min_confidence is not None and prob_rounded < self.min_confidence:
            status = DecisionStatus.AMBIGUOUS
            passed = False
            selected_choice = best_choice
            abstained_reason = (
                f"below_min_confidence ({prob_rounded:.4f} < {self.min_confidence:.4f})"
            )
            reason = (
                f"ChoiceGate abstained on '{best_choice}' "
                f"(P={prob_rounded:.4f} < min_confidence={self.min_confidence:.4f})"
            )
        elif self.min_margin is not None and margin < self.min_margin:
            status = DecisionStatus.AMBIGUOUS
            passed = False
            selected_choice = best_choice
            abstained_reason = f"below_min_margin ({margin:.4f} < {self.min_margin:.4f})"
            reason = (
                f"ChoiceGate abstained on '{best_choice}' "
                f"(margin={margin:.4f} < min_margin={self.min_margin:.4f})"
            )
        elif self._pass_choices_set is not None:
            passed = best_choice in self._pass_choices_set
            status = DecisionStatus.PASSED if passed else DecisionStatus.FAILED
            selected_choice = best_choice
            if passed:
                reason = f"ChoiceGate selected '{best_choice}' with P={max_prob:.4f}"
            else:
                reason = (
                    f"ChoiceGate selected '{best_choice}' with P={max_prob:.4f} "
                    f"(not in pass_choices={list(self.pass_choices or ())})"
                )
        else:
            status = DecisionStatus.PASSED
            passed = True
            selected_choice = best_choice
            reason = f"ChoiceGate selected '{best_choice}' with P={max_prob:.4f}"

        meta: dict[str, Any] = {
            "choice_probabilities": rounded,
            "permutation_mode": self.permutation_mode,
            "top2_margin": margin,
        }
        if sidecar_used:
            meta["sidecar_used"] = True
            if sidecar_spec is not None:
                meta["sidecar_backend"] = sidecar_spec
        if abstained_reason is not None:
            meta["abstained_reason"] = abstained_reason

        trace = LayerTrace(
            layer_name=self.name,
            status=status,
            latency_ms=latency,
            calibrated_prob=prob_rounded,
            metadata=meta,
        )
        return Verdict(
            passed=passed,
            status=status,
            probability=prob_rounded,
            choice=selected_choice,
            choice_probabilities=rounded,
            triggered_layer=self.name,
            total_latency_ms=latency,
            total_tokens_generated=0,
            reason=reason,
            traces=[trace],
        )

    def _verdict_from_logprobs(
        self, top_fwd: TopLogprobs, top_rev: TopLogprobs | None, t0: float
    ) -> Verdict:
        top_list = [top_fwd] if top_rev is None else [top_fwd, top_rev]
        return self._verdict_from_logprobs_list(top_list, t0)

    def _ensure_calibrated(self) -> None:
        ensure_gate_calibrated(
            self,
            binary=False,
            calibrate_fn=lambda m, b: _lazy_calibrate_sync(m, b, binary=False),
        )

    async def _aensure_calibrated(self) -> None:
        await aensure_gate_calibrated(
            self,
            binary=False,
            calibrate_fn=lambda m, b: _lazy_calibrate_async(m, b, binary=False),
        )


__all__ = ["ChoiceGate"]
