from __future__ import annotations

import asyncio
import math
import secrets
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from logitgate._validation import require_bool, require_non_empty_str, require_positive_float
from logitgate.backends.base import LogitBackend, infer_backend_spec, resolve_logit_backend
from logitgate.calibration.lifecycle import (
    TopLogprobs,
    _ensure_logprobs_present,
    _lazy_calibrate_async,
    _lazy_calibrate_sync,
    _permuted_key_indices,
    _resolve_gate_temperature,
    _resolve_warm_prefix,
    _validate_optional_bool,
    _validate_optional_unit_float,
    _warn_if_profile_model_mismatch,
)
from logitgate.config import get_default_model
from logitgate.debiasing.inversion import (
    compile_listwise_rank_prompt,
    compile_pairwise_prompt,
)
from logitgate.debiasing.permutation import compute_shannon_entropy
from logitgate.debiasing.softmax import (
    compute_binary_log_odds,
    extract_token_logprob,
    has_any_target_token,
)
from logitgate.debiasing.softmax import (
    softmax_probabilities as _softmax,
)
from logitgate.exceptions import BackendError, ConfigurationError, UnsupportedLogprobsError
from logitgate.gates.base import BaseGate
from logitgate.gates.logit_gate import UnsupportedLogprobsPolicy, _validate_rag_context_and_query
from logitgate.models import DecisionStatus, LayerTrace, Verdict

if TYPE_CHECKING:
    from logitgate.calibration.profile import CalibrationProfile
    from logitgate.gates.best_of_n import BestOfNGate


def _get_rg_mod() -> Any:
    return sys.modules.get("logitgate.gates.rank_gate")


def _call_lazy_calibrate_sync(model_name: str, backend: LogitBackend, *, binary: bool) -> float:
    mod = _get_rg_mod()
    fn = getattr(mod, "_lazy_calibrate_sync", _lazy_calibrate_sync) if mod else _lazy_calibrate_sync
    return fn(model_name, backend, binary=binary)


async def _call_lazy_calibrate_async(model_name: str, backend: LogitBackend, *, binary: bool) -> float:
    mod = _get_rg_mod()
    fn = getattr(mod, "_lazy_calibrate_async", _lazy_calibrate_async) if mod else _lazy_calibrate_async
    return await fn(model_name, backend, binary=binary)


def _call_resolve_logit_backend(backend_spec: Any, **kwargs: Any) -> LogitBackend:
    mod = _get_rg_mod()
    fn = getattr(mod, "resolve_logit_backend", resolve_logit_backend) if mod else resolve_logit_backend
    return cast(LogitBackend, fn(backend_spec, **kwargs))


RankMode = Literal["auto", "pairwise", "listwise", "round_robin", "tournament"]
PermutationMode = Literal["derangement", "cyclic", "reverse"]

_VALID_RANK_MODES = frozenset({"auto", "pairwise", "listwise", "round_robin", "tournament"})
_VALID_PERM_MODES = frozenset({"derangement", "cyclic", "reverse"})
_VALID_UNSUPPORTED_POLICIES = frozenset({"raise", "escalate", "sidecar"})


@dataclass(frozen=True, slots=True)
class BestOfNResult:
    """Structured result returned by `RankGate.rank` and `BestOfNGate.select`."""

    winner: Any | None
    winner_key: str | None
    winner_index: int | None
    ranking: tuple[str, ...]
    choice_probabilities: dict[str, float]
    verdict: Verdict
    surviving_keys: tuple[str, ...]

    def __bool__(self) -> bool:
        return self.verdict.passed


RankResult = BestOfNResult


@dataclass(frozen=True, slots=True)
class PairScore:
    """Debiased pairwise comparison score between two candidates."""

    debiased_log_odds: float
    positional_bias: float
    has_target_tokens: bool
    forward_log_odds: float
    reverse_log_odds: float | None
    forward_prob: float
    reverse_prob: float | None


@dataclass(frozen=True, slots=True)
class _BatchQueryResult:
    """Result of executing a batch of logprob queries, including sidecar metadata."""

    top_list: list[TopLogprobs]
    sidecar_used: bool = False
    sidecar_spec: str | None = None
    effective_temp: float | None = None


def _normalize_context(context: Any) -> str | Sequence[str] | None:
    _validate_rag_context_and_query(context, None)
    if context is None:
        return None
    if isinstance(context, str):
        stripped = context.strip()
        return stripped or None
    return cast(Sequence[str], context)


def _normalize_query(query: Any) -> str | None:
    _validate_rag_context_and_query(None, query)
    if query is None:
        return None
    stripped = str(query).strip()
    return stripped or None


def _normalize_candidates(candidates: Any) -> list[tuple[str, Any]]:
    """Normalizes a Sequence or Mapping of >= 2 candidates into ``[(key, value), ...]``."""
    if isinstance(candidates, (str, bytes, bytearray)):
        raise ConfigurationError(
            "candidates must be a sequence or mapping of >= 2 candidate artifacts, not a single string/bytes."
        )
    if isinstance(candidates, Mapping):
        if len(candidates) < 2:
            raise ConfigurationError(f"Ranking requires at least 2 candidates, got {len(candidates)}")
        out: list[tuple[str, Any]] = []
        seen: set[str] = set()
        for raw_key, value in candidates.items():
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise ConfigurationError(
                    f"Mapping candidate keys must be non-empty strings, got {raw_key!r}"
                )
            key = raw_key.strip()
            if key in seen:
                raise ConfigurationError(
                    f"Mapping candidate keys must be unique after stripping whitespace, got duplicate {key!r}"
                )
            seen.add(key)
            out.append((key, value))
        return out
    if isinstance(candidates, Sequence):
        if len(candidates) < 2:
            raise ConfigurationError(f"Ranking requires at least 2 candidates, got {len(candidates)}")
        return [(str(i), cand) for i, cand in enumerate(candidates)]
    raise ConfigurationError(
        f"candidates must be a Sequence or Mapping of >= 2 items, got {type(candidates).__name__}"
    )


def _score_pair_from_logprobs(
    top_fwd: TopLogprobs,
    top_rev: TopLogprobs | None,
) -> PairScore:
    """Computes symmetric debiased log-odds ``log(P(i > j) / P(j > i))`` for one pair."""
    _ensure_logprobs_present(top_fwd, top_rev)
    fwd_has = has_any_target_token(top_fwd, ("A", "B"))
    rev_has = True if top_rev is None else has_any_target_token(top_rev, ("A", "B"))
    delta_1, p_fwd = compute_binary_log_odds(top_fwd, pass_token="A", fail_token="B")
    if top_rev is not None:
        delta_2, p_rev = compute_binary_log_odds(top_rev, pass_token="B", fail_token="A")
        debiased_lo = max(-100.0, min(100.0, 0.5 * (delta_1 + delta_2)))
        pos_bias = min(100.0, 0.5 * abs(delta_1 - delta_2))
        return PairScore(
            debiased_log_odds=debiased_lo,
            positional_bias=pos_bias,
            has_target_tokens=fwd_has and rev_has,
            forward_log_odds=delta_1,
            reverse_log_odds=delta_2,
            forward_prob=p_fwd,
            reverse_prob=p_rev,
        )
    return PairScore(
        debiased_log_odds=max(-100.0, min(100.0, delta_1)),
        positional_bias=0.0,
        has_target_tokens=fwd_has,
        forward_log_odds=delta_1,
        reverse_log_odds=None,
        forward_prob=p_fwd,
        reverse_prob=None,
    )


def _advance_tournament_round(
    active: Sequence[int],
    round_pairs: Sequence[tuple[int, int]],
    round_tops: Sequence[TopLogprobs],
    *,
    step: int,
    tree_edges: list[tuple[int, int, float]],
    match_biases: list[float],
    all_have_targets: bool,
) -> tuple[list[int], bool]:
    """Scores one tournament round's matchups and returns ``(next_round_indices, all_have_targets)``."""
    next_round: list[int] = []
    for idx, (i, j) in enumerate(round_pairs):
        top_fwd = round_tops[idx * step]
        top_rev = round_tops[idx * step + 1] if step == 2 else None
        pair = _score_pair_from_logprobs(top_fwd, top_rev)
        match_biases.append(pair.positional_bias)
        all_have_targets = all_have_targets and pair.has_target_tokens
        w_idx, l_idx = (i, j) if pair.debiased_log_odds >= 0.0 else (j, i)
        tree_edges.append((w_idx, l_idx, abs(pair.debiased_log_odds)))
        next_round.append(w_idx)
    if len(active) % 2 == 1:
        next_round.append(active[-1])
    return next_round, all_have_targets


class RankGate(BaseGate):
    """Zero-token preference ranking gate with symmetric positional swap debiasing.

    Compares ``N >= 2`` candidate artifacts against an evaluation rubric using first-token
    log-probabilities (`max_tokens=1`) across four scalable regimes:

    - ``pairwise`` (N = 2): symmetric A/B swap cancellation.
    - ``listwise`` (2 <= N <= 10): single-token slot softmax with derangement/cyclic/reverse
      permutations.
    - ``round_robin`` (2 <= N <= 16): all N*(N-1)/2 pairwise comparisons with Hodge / Bradley-Terry
      centered log-worths and cycle-inconsistency residual diagnostics.
    - ``tournament`` (2 <= N <= 32): single-elimination bracket with swapped matches, odd-N byes,
      and champion-rooted tree log-worth estimation.
    - ``auto``: selects ``pairwise`` for N=2, ``listwise`` for 3<=N<=6, and ``tournament`` for 7<=N<=32.
    """

    def __init__(
        self,
        rubric: str,
        backend: str | LogitBackend | None = None,
        model: str | None = None,
        *,
        mode: RankMode = "auto",
        context: str | Sequence[str] | None = None,
        query: str | None = None,
        on_unsupported_logprobs: UnsupportedLogprobsPolicy = "raise",
        sidecar_backend: LogitBackend | str | None = None,
        sidecar_model: str | None = None,
        symmetric_debiasing: bool | None = True,
        permutation_mode: PermutationMode = "derangement",
        query_first: bool = True,
        logit_temperature: float | Literal["auto"] | None = None,
        min_confidence: float | None = None,
        min_margin: float | None = None,
        max_positional_bias: float | None = None,
        save_on_fail: bool | None = None,
        warm_prefix: bool | None = None,
        profile: CalibrationProfile | str | Path | None = None,
        telemetry_sink: Any = None,
        cache: Any = None,
        name: str = "RankGate",
    ) -> None:
        from logitgate.calibration.profile import resolve_calibration_profile
        from logitgate.telemetry.sinks import resolve_telemetry_sink

        require_non_empty_str(rubric, "rubric")
        try:
            mode_ok = mode in _VALID_RANK_MODES
        except TypeError:
            mode_ok = False
        if not mode_ok:
            raise ConfigurationError(
                f"Invalid mode {mode!r}. Must be one of {sorted(_VALID_RANK_MODES)}"
            )
        try:
            perm_ok = permutation_mode in _VALID_PERM_MODES
        except TypeError:
            perm_ok = False
        if not perm_ok:
            raise ConfigurationError(
                f"Invalid permutation_mode {permutation_mode!r}. Must be one of {sorted(_VALID_PERM_MODES)}"
            )
        try:
            policy_ok = on_unsupported_logprobs in _VALID_UNSUPPORTED_POLICIES
        except TypeError:
            policy_ok = False
        if not policy_ok:
            raise ConfigurationError(
                f"Invalid on_unsupported_logprobs '{on_unsupported_logprobs}'. "
                f"Must be one of ['raise', 'escalate', 'sidecar']"
            )
        if on_unsupported_logprobs == "sidecar" and sidecar_backend is None:
            raise ConfigurationError("sidecar_backend is required when on_unsupported_logprobs='sidecar'")

        norm_ctx = _normalize_context(context)
        norm_query = _normalize_query(query)
        if symmetric_debiasing is not None:
            require_bool(symmetric_debiasing, "symmetric_debiasing")
        require_bool(query_first, "query_first")
        require_non_empty_str(name, "name")

        loaded_profile = resolve_calibration_profile(profile)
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
        effective_max_bias = (
            require_positive_float(max_positional_bias, "max_positional_bias")
            if max_positional_bias is not None
            else None
        )
        effective_save_on_fail = _validate_optional_bool("save_on_fail", save_on_fail)
        effective_warm_prefix = _validate_optional_bool("warm_prefix", warm_prefix)

        resolved_sink = resolve_telemetry_sink(telemetry_sink)
        owns_sink = isinstance(telemetry_sink, str) or hasattr(telemetry_sink, "__fspath__")
        owns_backend = not isinstance(backend, LogitBackend)
        resolved_backend: LogitBackend | None = None
        owns_sidecar = False
        resolved_sidecar: LogitBackend | None = None
        eff_sidecar_model: str | None = None
        sidecar_temp = 1.0
        owns_cache = isinstance(cache, (str, Path))
        resolved_cache: Any = None
        try:
            resolved_backend = _call_resolve_logit_backend(backend, model=model)
            if sidecar_backend is not None:
                owns_sidecar = not isinstance(sidecar_backend, LogitBackend)
                resolved_sidecar = _call_resolve_logit_backend(sidecar_backend, model=sidecar_model)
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
            from logitgate.cache import resolve_verdict_cache

            resolved_cache = resolve_verdict_cache(cache)
        except BaseException:
            if owns_cache and resolved_cache not in (None, False):
                resolved_cache.close()
            if owns_sidecar and resolved_sidecar is not None:
                resolved_sidecar.close()
            if owns_backend and resolved_backend is not None:
                resolved_backend.close()
            if owns_sink and resolved_sink is not None and resolved_sink is not False:
                resolved_sink.close()
            raise

        _warn_if_profile_model_mismatch(loaded_profile, effective_model, name)
        self.backend = resolved_backend
        self.model = effective_model
        self.profile = loaded_profile
        self.rubric = rubric.strip()
        self.mode: RankMode = mode
        self.context = norm_ctx
        self.query = norm_query
        self.on_unsupported_logprobs: UnsupportedLogprobsPolicy = on_unsupported_logprobs
        self.sidecar_backend = resolved_sidecar
        self.sidecar_model = eff_sidecar_model
        self.sidecar_temperature = sidecar_temp
        self.symmetric_debiasing = True if symmetric_debiasing is None else symmetric_debiasing
        self.permutation_mode: PermutationMode = permutation_mode
        self.query_first = query_first
        self.logit_temperature = effective_temp
        self._needs_lazy_calibration = needs_lazy
        self._calibration_lock = threading.Lock()
        self.min_confidence = effective_min_conf
        self.min_margin = effective_min_margin
        self.max_positional_bias = effective_max_bias
        self.save_on_fail = effective_save_on_fail
        self.warm_prefix = effective_warm_prefix
        self.telemetry_sink = resolved_sink
        self.cache = resolved_cache
        self.name = name
        self._owns_backend = owns_backend
        self._owns_sidecar_backend = owns_sidecar
        self._owns_cache = owns_cache
        self._owns_sink = owns_sink

    def evaluate(self, candidate: Any, **kwargs: Any) -> Verdict:
        """Evaluates and ranks candidate artifacts synchronously."""
        from logitgate.cache import lookup_cached_verdict

        entries = _normalize_candidates(candidate)
        eff_mode = self._resolve_effective_mode(len(entries))
        eff_ctx, eff_query = self._effective_context_and_query(kwargs)
        self._ensure_calibrated()
        hit = lookup_cached_verdict(
            self, candidate, gate_cache=self.cache, call_kwargs=kwargs
        )
        if hit is not None:
            return self._finalize_rank_verdict(candidate, hit, is_cache_hit=True, call_kwargs=kwargs)

        t0 = time.perf_counter()
        nonce = secrets.token_hex(8)
        try:
            if eff_mode == "tournament":
                verdict = self._run_tournament_sync(entries, eff_ctx, eff_query, nonce, t0, kwargs)
            else:
                prompts, allowed, top_k, batch_state = self._prepare_eval_batch(
                    eff_mode, entries, eff_ctx, eff_query, nonce
                )
                batch = self._query_prompts_sync(prompts, allowed_tokens=allowed, top_k=top_k)
                verdict = self._score_eval_batch(eff_mode, entries, batch_state, batch, t0, kwargs)
        except UnsupportedLogprobsError as exc:
            if self.on_unsupported_logprobs == "escalate":
                verdict = self._escalate_unsupported(entries, str(exc), t0)
                return self._finalize_rank_verdict(candidate, verdict, entries=entries, call_kwargs=kwargs)
            raise
        return self._finalize_rank_verdict(candidate, verdict, entries=entries, call_kwargs=kwargs)

    async def aevaluate(self, candidate: Any, **kwargs: Any) -> Verdict:
        """Evaluates and ranks candidate artifacts asynchronously."""
        from logitgate.cache import lookup_cached_verdict

        entries = _normalize_candidates(candidate)
        eff_mode = self._resolve_effective_mode(len(entries))
        eff_ctx, eff_query = self._effective_context_and_query(kwargs)
        await self._aensure_calibrated()
        hit = lookup_cached_verdict(
            self, candidate, gate_cache=self.cache, call_kwargs=kwargs
        )
        if hit is not None:
            return self._finalize_rank_verdict(candidate, hit, is_cache_hit=True, call_kwargs=kwargs)

        t0 = time.perf_counter()
        nonce = secrets.token_hex(8)
        warm = _resolve_warm_prefix(self.warm_prefix, self.backend)
        try:
            if eff_mode == "tournament":
                verdict = await self._run_tournament_async(
                    entries, eff_ctx, eff_query, nonce, warm, t0, kwargs
                )
            else:
                prompts, allowed, top_k, batch_state = self._prepare_eval_batch(
                    eff_mode, entries, eff_ctx, eff_query, nonce
                )
                batch = await self._aquery_prompts(
                    prompts, allowed_tokens=allowed, top_k=top_k, warm_first=warm
                )
                verdict = self._score_eval_batch(eff_mode, entries, batch_state, batch, t0, kwargs)
        except UnsupportedLogprobsError as exc:
            if self.on_unsupported_logprobs == "escalate":
                verdict = self._escalate_unsupported(entries, str(exc), t0)
                return self._finalize_rank_verdict(candidate, verdict, entries=entries, call_kwargs=kwargs)
            raise
        return self._finalize_rank_verdict(candidate, verdict, entries=entries, call_kwargs=kwargs)

    def rank(self, candidates: Any, **kwargs: Any) -> BestOfNResult:
        """Evaluates ``candidates`` and returns a structured `BestOfNResult`."""
        entries = _normalize_candidates(candidates)
        verdict = self.evaluate(candidates, **kwargs)
        return self._to_result(entries, verdict)

    async def arank(self, candidates: Any, **kwargs: Any) -> BestOfNResult:
        """Async variant of `rank`."""
        entries = _normalize_candidates(candidates)
        verdict = await self.aevaluate(candidates, **kwargs)
        return self._to_result(entries, verdict)

    def replay_config(self) -> dict[str, Any]:
        config: dict[str, Any] = {
            "gate_type": "RankGate",
            "rubric": self.rubric,
            "backend": infer_backend_spec(self.backend),
            "mode": self.mode,
            "symmetric_debiasing": self.symmetric_debiasing,
            "permutation_mode": self.permutation_mode,
            "query_first": self.query_first,
            "logit_temperature": self.logit_temperature,
            "name": self.name,
        }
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
        if self.max_positional_bias is not None:
            config["max_positional_bias"] = self.max_positional_bias
        if self.warm_prefix is not None:
            config["warm_prefix"] = self.warm_prefix
        model = (
            self.model
            or getattr(self.backend, "model", None)
            or getattr(self.backend, "model_name", None)
        )
        if model:
            config["model"] = model
        return config

    def __repr__(self) -> str:
        rubric_repr = repr(self.rubric[:40] + "..." if len(self.rubric) > 40 else self.rubric)
        return f"RankGate(rubric={rubric_repr}, mode={self.mode!r}, backend={self.backend!r})"

    # ------------------------------------------------------------------
    # Internal calibration, prompt compilation, and query dispatch
    # ------------------------------------------------------------------

    def _ensure_calibrated(self) -> None:
        if (
            not self._needs_lazy_calibration
            or not self.model
            or getattr(self.backend, "supports_logprobs", True) is False
        ):
            return
        with self._calibration_lock:
            if not self._needs_lazy_calibration:
                return
            self.logit_temperature = _call_lazy_calibrate_sync(self.model, self.backend, binary=False)
            self._needs_lazy_calibration = False

    async def _aensure_calibrated(self) -> None:
        if (
            not self._needs_lazy_calibration
            or not self.model
            or getattr(self.backend, "supports_logprobs", True) is False
        ):
            return
        temp = await _call_lazy_calibrate_async(self.model, self.backend, binary=False)
        with self._calibration_lock:
            self.logit_temperature = temp
            self._needs_lazy_calibration = False

    def _effective_context_and_query(
        self, call_kwargs: Mapping[str, Any]
    ) -> tuple[str | Sequence[str] | None, str | None]:
        eff_ctx = _normalize_context(call_kwargs["context"]) if "context" in call_kwargs else self.context
        eff_query = _normalize_query(call_kwargs["query"]) if "query" in call_kwargs else self.query
        return eff_ctx, eff_query

    def _resolve_effective_mode(
        self, n: int
    ) -> Literal["pairwise", "listwise", "round_robin", "tournament"]:
        if self.mode == "auto":
            if n == 2:
                return "pairwise"
            if 3 <= n <= 6:
                return "listwise"
            if n <= 32:
                return "tournament"
            raise ConfigurationError(f"RankGate supports at most 32 candidates in 'auto' mode, got {n}")
        if self.mode == "pairwise":
            if n != 2:
                raise ConfigurationError(f"mode='pairwise' requires exactly 2 candidates, got {n}")
            return "pairwise"
        if self.mode == "listwise":
            if not (2 <= n <= 10):
                raise ConfigurationError(f"mode='listwise' supports 2..10 candidates, got {n}")
            return "listwise"
        if self.mode == "round_robin":
            if not (2 <= n <= 16):
                raise ConfigurationError(f"mode='round_robin' supports 2..16 candidates, got {n}")
            return "round_robin"
        if not (2 <= n <= 32):
            raise ConfigurationError(f"mode='tournament' supports 2..32 candidates, got {n}")
        return "tournament"

    def _permuted_key_indices(self, n: int) -> list[list[int]]:
        return _permuted_key_indices(
            n,
            symmetric_debiasing=self.symmetric_debiasing,
            permutation_mode=self.permutation_mode,
        )

    def _build_pair_prompts(
        self,
        cand_i: Any,
        cand_j: Any,
        *,
        effective_context: str | Sequence[str] | None,
        effective_query: str | None = None,
        nonce: str,
    ) -> list[str]:
        p1 = compile_pairwise_prompt(
            self.rubric,
            cand_i,
            cand_j,
            context=effective_context,
            query=effective_query,
            token_a="A",
            token_b="B",
            query_first=self.query_first,
            boundary_nonce=nonce,
        )
        if not self.symmetric_debiasing:
            return [p1]
        p2 = compile_pairwise_prompt(
            self.rubric,
            cand_j,
            cand_i,
            context=effective_context,
            query=effective_query,
            token_a="A",
            token_b="B",
            query_first=self.query_first,
            boundary_nonce=nonce,
        )
        return [p1, p2]

    def _build_listwise_prompts(
        self,
        entries: Sequence[tuple[str, Any]],
        *,
        effective_context: str | Sequence[str] | None,
        effective_query: str | None = None,
        nonce: str,
    ) -> tuple[list[str], list[str], list[list[int]]]:
        n = len(entries)
        slot_keys = [chr(ord("A") + i) for i in range(n)]
        perms = self._permuted_key_indices(n)
        prompts: list[str] = []
        for perm in perms:
            slotted = {slot_keys[slot_idx]: entries[perm.index(slot_idx)][1] for slot_idx in range(n)}
            prompts.append(
                compile_listwise_rank_prompt(
                    self.rubric,
                    slotted,
                    context=effective_context,
                    query=effective_query,
                    query_first=self.query_first,
                    boundary_nonce=nonce,
                )
            )
        return slot_keys, prompts, perms

    def _prepare_eval_batch(
        self,
        eff_mode: Literal["pairwise", "listwise", "round_robin"],
        entries: list[tuple[str, Any]],
        eff_ctx: str | Sequence[str] | None,
        eff_query: str | None,
        nonce: str,
    ) -> tuple[list[str], list[str], int, dict[str, Any]]:
        if eff_mode == "pairwise":
            prompts = self._build_pair_prompts(
                entries[0][1],
                entries[1][1],
                effective_context=eff_ctx,
                effective_query=eff_query,
                nonce=nonce,
            )
            return prompts, ["A", "B"], 10, {}
        if eff_mode == "round_robin":
            n = len(entries)
            pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
            rr_prompts: list[str] = []
            for i, j in pairs:
                rr_prompts.extend(
                    self._build_pair_prompts(
                        entries[i][1],
                        entries[j][1],
                        effective_context=eff_ctx,
                        effective_query=eff_query,
                        nonce=nonce,
                    )
                )
            return rr_prompts, ["A", "B"], 10, {"pairs": pairs}
        slot_keys, prompts, perms = self._build_listwise_prompts(
            entries, effective_context=eff_ctx, effective_query=eff_query, nonce=nonce
        )
        return prompts, slot_keys, max(10, 2 * len(slot_keys)), {"slot_keys": slot_keys, "perms": perms}

    def _score_eval_batch(
        self,
        eff_mode: Literal["pairwise", "listwise", "round_robin"],
        entries: list[tuple[str, Any]],
        batch_state: Mapping[str, Any],
        batch: _BatchQueryResult,
        t0: float,
        call_kwargs: Mapping[str, Any],
    ) -> Verdict:
        if eff_mode == "pairwise":
            return self._compute_pairwise_verdict(entries, batch, t0, call_kwargs)
        if eff_mode == "round_robin":
            return self._compute_round_robin_verdict(
                entries, batch_state["pairs"], batch, t0, call_kwargs
            )
        return self._compute_listwise_verdict(
            entries, batch_state["slot_keys"], batch_state["perms"], batch, t0, call_kwargs
        )

    def _query_backend_sync(
        self,
        backend: LogitBackend,
        prompts: Sequence[str],
        *,
        allowed_tokens: list[str],
        top_k: int,
    ) -> list[TopLogprobs]:
        return [
            backend.query_top_logprobs(p, top_k=top_k, allowed_tokens=allowed_tokens)
            for p in prompts
        ]

    async def _aquery_backend(
        self,
        backend: LogitBackend,
        prompts: Sequence[str],
        *,
        allowed_tokens: list[str],
        top_k: int,
        warm_first: bool,
    ) -> list[TopLogprobs]:
        if not prompts:
            return []
        if len(prompts) == 1:
            return [
                await backend.aquery_top_logprobs(
                    prompts[0], top_k=top_k, allowed_tokens=allowed_tokens
                )
            ]
        if warm_first:
            first = await backend.aquery_top_logprobs(
                prompts[0], top_k=top_k, allowed_tokens=allowed_tokens
            )
            rest = list(
                await asyncio.gather(
                    *[
                        backend.aquery_top_logprobs(p, top_k=top_k, allowed_tokens=allowed_tokens)
                        for p in prompts[1:]
                    ]
                )
            )
            return [first, *rest]
        return list(
            await asyncio.gather(
                *[
                    backend.aquery_top_logprobs(p, top_k=top_k, allowed_tokens=allowed_tokens)
                    for p in prompts
                ]
            )
        )

    def _query_prompts_sync(
        self,
        prompts: Sequence[str],
        *,
        allowed_tokens: list[str],
        top_k: int,
    ) -> _BatchQueryResult:
        supports = getattr(self.backend, "supports_logprobs", True) is not False
        if not supports:
            return self._fallback_prompts_sync(
                prompts,
                allowed_tokens=allowed_tokens,
                top_k=top_k,
                reason=f"Backend '{getattr(self.backend, 'model', 'unknown')}' does not support logprobs.",
            )
        try:
            top_list = self._query_backend_sync(
                self.backend, prompts, allowed_tokens=allowed_tokens, top_k=top_k
            )
            return _BatchQueryResult(top_list=top_list)
        except UnsupportedLogprobsError as exc:
            if self.on_unsupported_logprobs in ("raise", "escalate"):
                raise
            return self._fallback_prompts_sync(
                prompts,
                allowed_tokens=allowed_tokens,
                top_k=top_k,
                reason=str(exc),
                cause=exc,
            )

    def _fallback_prompts_sync(
        self,
        prompts: Sequence[str],
        *,
        allowed_tokens: list[str],
        top_k: int,
        reason: str,
        cause: BaseException | None = None,
    ) -> _BatchQueryResult:
        if self.on_unsupported_logprobs in ("raise", "escalate"):
            raise UnsupportedLogprobsError(reason) from cause
        if self.sidecar_backend is None:
            raise ConfigurationError(
                "sidecar_backend is required when on_unsupported_logprobs='sidecar'"
            ) from cause
        top_list = self._query_backend_sync(
            self.sidecar_backend, prompts, allowed_tokens=allowed_tokens, top_k=top_k
        )
        return _BatchQueryResult(
            top_list=top_list,
            sidecar_used=True,
            sidecar_spec=infer_backend_spec(self.sidecar_backend),
            effective_temp=self.sidecar_temperature,
        )

    async def _aquery_prompts(
        self,
        prompts: Sequence[str],
        *,
        allowed_tokens: list[str],
        top_k: int,
        warm_first: bool,
    ) -> _BatchQueryResult:
        supports = getattr(self.backend, "supports_logprobs", True) is not False
        if not supports:
            return await self._afallback_prompts(
                prompts,
                allowed_tokens=allowed_tokens,
                top_k=top_k,
                reason=f"Backend '{getattr(self.backend, 'model', 'unknown')}' does not support logprobs.",
            )
        try:
            top_list = await self._aquery_backend(
                self.backend,
                prompts,
                allowed_tokens=allowed_tokens,
                top_k=top_k,
                warm_first=warm_first,
            )
            return _BatchQueryResult(top_list=top_list)
        except UnsupportedLogprobsError as exc:
            if self.on_unsupported_logprobs in ("raise", "escalate"):
                raise
            return await self._afallback_prompts(
                prompts,
                allowed_tokens=allowed_tokens,
                top_k=top_k,
                reason=str(exc),
                cause=exc,
            )

    async def _afallback_prompts(
        self,
        prompts: Sequence[str],
        *,
        allowed_tokens: list[str],
        top_k: int,
        reason: str,
        cause: BaseException | None = None,
    ) -> _BatchQueryResult:
        if self.on_unsupported_logprobs in ("raise", "escalate"):
            raise UnsupportedLogprobsError(reason) from cause
        if self.sidecar_backend is None:
            raise ConfigurationError(
                "sidecar_backend is required when on_unsupported_logprobs='sidecar'"
            ) from cause
        sidecar_warm = _resolve_warm_prefix(self.warm_prefix, self.sidecar_backend)
        top_list = await self._aquery_backend(
            self.sidecar_backend,
            prompts,
            allowed_tokens=allowed_tokens,
            top_k=top_k,
            warm_first=sidecar_warm,
        )
        return _BatchQueryResult(
            top_list=top_list,
            sidecar_used=True,
            sidecar_spec=infer_backend_spec(self.sidecar_backend),
            effective_temp=self.sidecar_temperature,
        )

    def _run_tournament_sync(
        self,
        entries: list[tuple[str, Any]],
        eff_ctx: str | Sequence[str] | None,
        eff_query: str | None,
        nonce: str,
        t0: float,
        call_kwargs: Mapping[str, Any],
    ) -> Verdict:
        active = list(range(len(entries)))
        tree_edges: list[tuple[int, int, float]] = []
        match_biases: list[float] = []
        all_have_targets = True
        num_rounds = 0
        llm_calls = 0
        step = 2 if self.symmetric_debiasing else 1
        sidecar_used = False
        sidecar_spec: str | None = None
        effective_temp: float | None = None

        while len(active) > 1:
            num_rounds += 1
            round_pairs = [(active[k], active[k + 1]) for k in range(0, len(active) - 1, 2)]
            round_prompts: list[str] = []
            for i, j in round_pairs:
                round_prompts.extend(
                    self._build_pair_prompts(
                        entries[i][1],
                        entries[j][1],
                        effective_context=eff_ctx,
                        effective_query=eff_query,
                        nonce=nonce,
                    )
                )
            batch = self._query_prompts_sync(round_prompts, allowed_tokens=["A", "B"], top_k=10)
            if batch.sidecar_used:
                sidecar_used = True
                sidecar_spec = batch.sidecar_spec
                effective_temp = batch.effective_temp
            llm_calls += len(batch.top_list)
            active, all_have_targets = _advance_tournament_round(
                active,
                round_pairs,
                batch.top_list,
                step=step,
                tree_edges=tree_edges,
                match_biases=match_biases,
                all_have_targets=all_have_targets,
            )

        return self._compute_tournament_verdict(
            entries,
            active[0],
            tree_edges,
            match_biases,
            all_have_targets,
            num_rounds,
            llm_calls,
            t0,
            call_kwargs,
            sidecar_used=sidecar_used,
            sidecar_spec=sidecar_spec,
            effective_temp=effective_temp,
        )

    async def _run_tournament_async(
        self,
        entries: list[tuple[str, Any]],
        eff_ctx: str | Sequence[str] | None,
        eff_query: str | None,
        nonce: str,
        warm: bool,
        t0: float,
        call_kwargs: Mapping[str, Any],
    ) -> Verdict:
        active = list(range(len(entries)))
        tree_edges: list[tuple[int, int, float]] = []
        match_biases: list[float] = []
        all_have_targets = True
        num_rounds = 0
        llm_calls = 0
        step = 2 if self.symmetric_debiasing else 1
        warm_pending = warm
        sidecar_used = False
        sidecar_spec: str | None = None
        effective_temp: float | None = None

        while len(active) > 1:
            num_rounds += 1
            round_pairs = [(active[k], active[k + 1]) for k in range(0, len(active) - 1, 2)]
            round_prompts: list[str] = []
            for i, j in round_pairs:
                round_prompts.extend(
                    self._build_pair_prompts(
                        entries[i][1],
                        entries[j][1],
                        effective_context=eff_ctx,
                        effective_query=eff_query,
                        nonce=nonce,
                    )
                )
            batch = await self._aquery_prompts(
                round_prompts, allowed_tokens=["A", "B"], top_k=10, warm_first=warm_pending
            )
            warm_pending = False
            if batch.sidecar_used:
                sidecar_used = True
                sidecar_spec = batch.sidecar_spec
                effective_temp = batch.effective_temp
            llm_calls += len(batch.top_list)
            active, all_have_targets = _advance_tournament_round(
                active,
                round_pairs,
                batch.top_list,
                step=step,
                tree_edges=tree_edges,
                match_biases=match_biases,
                all_have_targets=all_have_targets,
            )

        return self._compute_tournament_verdict(
            entries,
            active[0],
            tree_edges,
            match_biases,
            all_have_targets,
            num_rounds,
            llm_calls,
            t0,
            call_kwargs,
            sidecar_used=sidecar_used,
            sidecar_spec=sidecar_spec,
            effective_temp=effective_temp,
        )

    # ------------------------------------------------------------------
    # Pure scoring & verdict assembly helpers
    # ------------------------------------------------------------------

    def _escalate_unsupported(
        self,
        entries: list[tuple[str, Any]],
        exc_msg: str,
        t0: float,
    ) -> Verdict:
        latency = (time.perf_counter() - t0) * 1000.0
        reason = f"[{self.name}] Backend does not support logprobs; escalating ({exc_msg})"
        trace = LayerTrace(
            layer_name=self.name,
            status=DecisionStatus.AMBIGUOUS,
            latency_ms=latency,
            tokens_generated=0,
            metadata={
                "abstained_reason": "unsupported_logprobs",
                "fallback_policy": "escalate",
                "ranking": [k for k, _ in entries],
                "winner_index": None,
            },
        )
        return Verdict(
            passed=False,
            status=DecisionStatus.AMBIGUOUS,
            probability=None,
            choice=None,
            choice_probabilities=None,
            triggered_layer=self.name,
            total_latency_ms=latency,
            total_tokens_generated=0,
            reason=reason,
            traces=[trace],
        )

    def _finalize_ranking_verdict(
        self,
        entries: list[tuple[str, Any]],
        worths: dict[str, float],
        *,
        effective_mode: str,
        pos_bias: float,
        all_have_targets: bool,
        llm_calls: int,
        t0: float,
        extra_meta: dict[str, Any] | None = None,
        forward_prob: float | None = None,
        reverse_prob: float | None = None,
        forward_log_odds: float | None = None,
        reverse_log_odds: float | None = None,
        call_kwargs: Mapping[str, Any] | None = None,
        sidecar_used: bool = False,
        sidecar_spec: str | None = None,
        effective_temp: float | None = None,
    ) -> Verdict:
        keys = [k for k, _ in entries]
        temp = effective_temp if effective_temp is not None else self.logit_temperature
        probs = _softmax(worths, temp)
        ordered = sorted(
            enumerate(entries),
            key=lambda item: (-worths[item[1][0]], item[0]),
        )
        ranking = [item[1][0] for item in ordered]
        best_idx, (best_key, best_cand) = ordered[0]
        max_prob = probs[best_key]
        prob_rounded = round(max_prob, 4)
        rounded_probs = {k: round(probs[k], 4) for k in keys}
        sorted_probs = sorted(probs.values(), reverse=True)
        margin = round(sorted_probs[0] - sorted_probs[1], 4) if len(sorted_probs) >= 2 else 1.0
        bias_rounded = round(pos_bias, 4)
        entropy = round(compute_shannon_entropy(max_prob), 4)
        latency = (time.perf_counter() - t0) * 1000.0

        abstained_reason: str | None = None
        if not all_have_targets:
            status = DecisionStatus.AMBIGUOUS
            passed = False
            selected_choice: str | None = None
            abstained_reason = "unobserved_target_tokens"
            reason = f"{self.name} abstained (AMBIGUOUS): unobserved_target_tokens"
        elif self.max_positional_bias is not None and pos_bias > self.max_positional_bias:
            status = DecisionStatus.AMBIGUOUS
            passed = False
            selected_choice = best_key
            abstained_reason = f"positional_bias_exceeded ({pos_bias:.4f} > {self.max_positional_bias:.4f})"
            reason = f"{self.name} abstained on '{best_key}': {abstained_reason}"
        elif self.min_confidence is not None and prob_rounded < self.min_confidence:
            status = DecisionStatus.AMBIGUOUS
            passed = False
            selected_choice = best_key
            abstained_reason = f"below_min_confidence ({prob_rounded:.4f} < {self.min_confidence:.4f})"
            reason = f"{self.name} abstained on '{best_key}': {abstained_reason}"
        elif self.min_margin is not None and margin < self.min_margin:
            status = DecisionStatus.AMBIGUOUS
            passed = False
            selected_choice = best_key
            abstained_reason = f"below_min_margin ({margin:.4f} < {self.min_margin:.4f})"
            reason = f"{self.name} abstained on '{best_key}': {abstained_reason}"
        else:
            status = DecisionStatus.PASSED
            passed = True
            selected_choice = best_key
            reason = f"{self.name} ({effective_mode}) selected '{best_key}' with P={max_prob:.4f}"

        meta: dict[str, Any] = {
            "effective_mode": effective_mode,
            "ranking": ranking,
            "choice_probabilities": rounded_probs,
            "top2_margin": margin,
            "positional_bias_magnitude": bias_rounded,
            "llm_calls": llm_calls,
            "winner_index": None if abstained_reason == "unobserved_target_tokens" else best_idx,
        }
        if extra_meta:
            meta.update(extra_meta)
        if sidecar_used:
            meta["sidecar_used"] = True
            meta["sidecar_backend"] = sidecar_spec
            meta["fallback_policy"] = "sidecar"
        if abstained_reason is not None:
            meta["abstained_reason"] = abstained_reason

        if passed and call_kwargs is not None:
            norm_out = call_kwargs.get("_normalized_out")
            if isinstance(norm_out, list):
                norm_out.append(best_cand)

        trace = LayerTrace(
            layer_name=self.name,
            status=status,
            latency_ms=latency,
            calibrated_prob=prob_rounded,
            forward_prob=round(forward_prob, 4) if forward_prob is not None else None,
            reverse_prob=round(reverse_prob, 4) if reverse_prob is not None else None,
            forward_log_odds=round(forward_log_odds, 4) if forward_log_odds is not None else None,
            reverse_log_odds=round(reverse_log_odds, 4) if reverse_log_odds is not None else None,
            positional_bias_magnitude=bias_rounded,
            shannon_entropy=entropy,
            tokens_generated=0,
            metadata=meta,
        )
        return Verdict(
            passed=passed,
            status=status,
            probability=prob_rounded,
            choice=selected_choice,
            choice_probabilities=rounded_probs,
            triggered_layer=self.name,
            total_latency_ms=latency,
            total_tokens_generated=0,
            reason=reason,
            traces=[trace],
        )

    def _compute_pairwise_verdict(
        self,
        entries: list[tuple[str, Any]],
        batch: _BatchQueryResult,
        t0: float,
        call_kwargs: Mapping[str, Any],
    ) -> Verdict:
        top_fwd = list(batch.top_list[0])
        top_rev = list(batch.top_list[1]) if len(batch.top_list) > 1 else None
        pair = _score_pair_from_logprobs(top_fwd, top_rev)
        worths = {
            entries[0][0]: 0.5 * pair.debiased_log_odds,
            entries[1][0]: -0.5 * pair.debiased_log_odds,
        }
        return self._finalize_ranking_verdict(
            entries,
            worths,
            effective_mode="pairwise",
            pos_bias=pair.positional_bias,
            all_have_targets=pair.has_target_tokens,
            llm_calls=len(batch.top_list),
            t0=t0,
            forward_prob=pair.forward_prob,
            reverse_prob=pair.reverse_prob,
            forward_log_odds=pair.forward_log_odds,
            reverse_log_odds=pair.reverse_log_odds,
            call_kwargs=call_kwargs,
            sidecar_used=batch.sidecar_used,
            sidecar_spec=batch.sidecar_spec,
            effective_temp=batch.effective_temp,
        )

    def _compute_round_robin_verdict(
        self,
        entries: list[tuple[str, Any]],
        pairs: Sequence[tuple[int, int]],
        batch: _BatchQueryResult,
        t0: float,
        call_kwargs: Mapping[str, Any],
    ) -> Verdict:
        n = len(entries)
        step = 2 if self.symmetric_debiasing else 1
        z_mat: list[list[float]] = [[0.0] * n for _ in range(n)]
        pair_diffs: list[tuple[tuple[int, int], float]] = []
        pair_biases: list[float] = []
        all_have_targets = True

        for idx, (i, j) in enumerate(pairs):
            top_fwd = list(batch.top_list[idx * step])
            top_rev = list(batch.top_list[idx * step + 1]) if step == 2 else None
            pair = _score_pair_from_logprobs(top_fwd, top_rev)
            z_mat[i][j] = pair.debiased_log_odds
            z_mat[j][i] = -pair.debiased_log_odds
            pair_diffs.append(((i, j), pair.debiased_log_odds))
            pair_biases.append(pair.positional_bias)
            all_have_targets = all_have_targets and pair.has_target_tokens

        w = [sum(z_mat[i][j] for j in range(n) if j != i) / float(n) for i in range(n)]
        if n >= 3 and pair_diffs:
            sq_errs = [(z_ij - (w[i] - w[j])) ** 2 for (i, j), z_ij in pair_diffs]
            cycle_res = math.sqrt(sum(sq_errs) / float(len(sq_errs)))
        else:
            cycle_res = 0.0

        worths = {entries[i][0]: w[i] for i in range(n)}
        pos_bias = max(pair_biases) if pair_biases else 0.0
        return self._finalize_ranking_verdict(
            entries,
            worths,
            effective_mode="round_robin",
            pos_bias=pos_bias,
            all_have_targets=all_have_targets,
            llm_calls=len(batch.top_list),
            t0=t0,
            extra_meta={"cycle_residual": round(cycle_res, 4), "pairs_evaluated": len(pairs)},
            call_kwargs=call_kwargs,
            sidecar_used=batch.sidecar_used,
            sidecar_spec=batch.sidecar_spec,
            effective_temp=batch.effective_temp,
        )

    def _compute_listwise_verdict(
        self,
        entries: list[tuple[str, Any]],
        slot_keys: list[str],
        perms: Sequence[Sequence[int]],
        batch: _BatchQueryResult,
        t0: float,
        call_kwargs: Mapping[str, Any],
    ) -> Verdict:
        if not batch.top_list:
            raise BackendError("Backend returned no token log-probabilities (top_logprobs is empty).")
        keys = [k for k, _ in entries]
        n = len(entries)
        accum = {k: 0.0 for k in keys}
        per_pass_raw: list[dict[str, float]] = []
        per_pass_norm: list[dict[str, float]] = []
        all_have_targets = True

        for top, perm in zip(batch.top_list, perms, strict=True):
            top_l = list(top)
            _ensure_logprobs_present(top_l)
            all_have_targets = all_have_targets and has_any_target_token(top_l, slot_keys)
            pass_raw = {keys[i]: extract_token_logprob(top_l, slot_keys[perm[i]]) for i in range(n)}
            m_pass = max(pass_raw.values())
            lse_pass = m_pass + math.log(sum(math.exp(v - m_pass) for v in pass_raw.values()))
            pass_norm = {k: pass_raw[k] - lse_pass for k in keys}
            per_pass_raw.append(pass_raw)
            per_pass_norm.append(pass_norm)
            for k in keys:
                accum[k] += pass_norm[k] / float(len(perms))

        if len(perms) >= 2:
            if n == 2 and len(perms) == 2:
                diff_0 = per_pass_raw[0][keys[0]] - per_pass_raw[0][keys[1]]
                diff_1 = per_pass_raw[1][keys[0]] - per_pass_raw[1][keys[1]]
                pos_bias = min(100.0, 0.5 * abs(diff_0 - diff_1))
            else:
                pos_bias = min(
                    100.0,
                    0.5 * max((max(p[k] for p in per_pass_norm) - min(p[k] for p in per_pass_norm)) for k in keys),
                )
        else:
            pos_bias = 0.0

        return self._finalize_ranking_verdict(
            entries,
            accum,
            effective_mode="listwise",
            pos_bias=pos_bias,
            all_have_targets=all_have_targets,
            llm_calls=len(batch.top_list),
            t0=t0,
            extra_meta={"permutation_mode": self.permutation_mode},
            call_kwargs=call_kwargs,
            sidecar_used=batch.sidecar_used,
            sidecar_spec=batch.sidecar_spec,
            effective_temp=batch.effective_temp,
        )

    def _compute_tournament_verdict(
        self,
        entries: list[tuple[str, Any]],
        champion_idx: int,
        tree_edges: Sequence[tuple[int, int, float]],
        match_biases: Sequence[float],
        all_have_targets: bool,
        num_rounds: int,
        llm_calls: int,
        t0: float,
        call_kwargs: Mapping[str, Any],
        *,
        sidecar_used: bool = False,
        sidecar_spec: str | None = None,
        effective_temp: float | None = None,
    ) -> Verdict:
        n = len(entries)
        raw_w: dict[int, float] = {champion_idx: 0.0}
        for winner_idx, loser_idx, gap in reversed(tree_edges):
            parent_w = raw_w.get(winner_idx, 0.0)
            raw_w[winner_idx] = parent_w
            raw_w[loser_idx] = parent_w - gap
        mean_w = sum(raw_w.get(i, 0.0) for i in range(n)) / float(n)
        worths = {entries[i][0]: raw_w.get(i, 0.0) - mean_w for i in range(n)}
        pos_bias = max(match_biases) if match_biases else 0.0
        return self._finalize_ranking_verdict(
            entries,
            worths,
            effective_mode="tournament",
            pos_bias=pos_bias,
            all_have_targets=all_have_targets,
            llm_calls=llm_calls,
            t0=t0,
            extra_meta={"rounds": num_rounds, "matches_played": len(tree_edges)},
            call_kwargs=call_kwargs,
            sidecar_used=sidecar_used,
            sidecar_spec=sidecar_spec,
            effective_temp=effective_temp,
        )

    def _finalize_rank_verdict(
        self,
        candidate: Any,
        verdict: Verdict,
        *,
        entries: Sequence[tuple[str, Any]] | None = None,
        is_cache_hit: bool = False,
        call_kwargs: Mapping[str, Any] | None = None,
    ) -> Verdict:
        has_win = bool(verdict.passed and verdict.choice is not None and entries is not None)
        win_cand = (
            dict(entries)[verdict.choice]
            if (has_win and entries is not None and verdict.choice is not None)
            else None
        )
        return self._finalize_verdict(
            verdict,
            candidate,
            call_kwargs=call_kwargs,
            rubric_text=self.rubric,
            cache_hit=is_cache_hit,
            has_normalized=has_win,
            normalized_artifact=win_cand,
            save_snapshot=not verdict.passed,
            model_override=self.model,
            backend_override=self.backend,
        )

    @staticmethod
    def _to_result(entries: list[tuple[str, Any]], verdict: Verdict) -> BestOfNResult:
        ranking_meta: dict[str, Any] = verdict.traces[-1].metadata if verdict.traces else {}
        for tr in reversed(verdict.traces):
            if "ranking" in tr.metadata or "surviving_keys" in tr.metadata:
                ranking_meta = tr.metadata
                break
        ranking_raw = ranking_meta.get("ranking")
        ranking = (
            tuple(str(k) for k in ranking_raw)
            if isinstance(ranking_raw, Sequence) and not isinstance(ranking_raw, (str, bytes))
            else tuple(k for k, _ in entries)
        )
        probs = dict(verdict.choice_probabilities or {k: 0.0 for k, _ in entries})
        surv_raw = ranking_meta.get("surviving_keys")
        surviving = (
            tuple(str(k) for k in surv_raw)
            if isinstance(surv_raw, Sequence) and not isinstance(surv_raw, (str, bytes))
            else tuple(k for k, _ in entries)
        )
        if not verdict.passed or verdict.choice is None:
            return BestOfNResult(
                winner=None,
                winner_key=None,
                winner_index=None,
                ranking=ranking,
                choice_probabilities=probs,
                verdict=verdict,
                surviving_keys=surviving,
            )
        key_to_idx_cand = {k: (idx, cand) for idx, (k, cand) in enumerate(entries)}
        w_key = verdict.choice
        w_idx, w_cand = key_to_idx_cand[w_key]
        return BestOfNResult(
            winner=w_cand,
            winner_key=w_key,
            winner_index=w_idx,
            ranking=ranking,
            choice_probabilities=probs,
            verdict=verdict,
            surviving_keys=surviving,
        )


def _tag_traces_with_key(traces: Sequence[LayerTrace], key: str) -> list[LayerTrace]:
    return [
        t.model_copy(update={"metadata": {**t.metadata, "candidate_key": key}})
        for t in traces
    ]


def __getattr__(name: str) -> Any:
    if name == "BestOfNGate":
        from logitgate.gates.best_of_n import BestOfNGate

        globals()["BestOfNGate"] = BestOfNGate
        return BestOfNGate
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BestOfNGate",
    "BestOfNResult",
    "PairScore",
    "PermutationMode",
    "RankGate",
    "RankMode",
    "RankResult",
    "_lazy_calibrate_async",
    "_lazy_calibrate_sync",
    "resolve_logit_backend",
]
