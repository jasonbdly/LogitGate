"""Symmetric label permutation debiasing and surface-form token marginalization.

Temperature fitting, built-in calibration probes, and local calibration cache I/O live in
``logitgate.calibration.temperature`` and are re-exported here for clean compatibility.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from logitgate.debiasing.softmax import clamped_sigmoid


def combine_symmetric_log_odds(
    forward_log_odds: float,
    reverse_log_odds: float,
    logit_temperature: float = 1.0,
) -> float:
    """Combines forward and reverse log-odds to cancel token and positional bias.

    ``mean_log_odds = 0.5 * (forward_log_odds / t + reverse_log_odds / t)``
    Returns ``1.0 / (1.0 + exp(-mean_log_odds))``.
    """
    t = (
        max(float(logit_temperature), 1e-6)
        if (
            not isinstance(logit_temperature, bool)
            and math.isfinite(logit_temperature)
            and logit_temperature > 0.0
        )
        else 1.0
    )
    mean_log_odds = 0.5 * (float(forward_log_odds) / t) + 0.5 * (float(reverse_log_odds) / t)
    if math.isnan(mean_log_odds):
        return 0.5
    return clamped_sigmoid(mean_log_odds)


def compute_shannon_entropy(p_pass: float, eps: float = 1e-12) -> float:
    """Computes normalized binary Shannon entropy in ``[0.0, 1.0]`` (bits)."""
    if math.isnan(p_pass):
        return 1.0
    eps_c = min(max(float(eps), 1e-15), 0.499999)
    p_c = min(max(float(p_pass), eps_c), 1.0 - eps_c)
    return -(p_c * math.log2(p_c) + (1.0 - p_c) * math.log2(1.0 - p_c))


@dataclass(frozen=True, slots=True)
class SurfaceTokenMap:
    """Maps canonical binary poles to all single-token surface form IDs."""

    positive_token_ids: tuple[int, ...]
    negative_token_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        for seq_name, seq_vals in (
            ("positive_token_ids", self.positive_token_ids),
            ("negative_token_ids", self.negative_token_ids),
        ):
            for x in seq_vals:
                if isinstance(x, bool) or not isinstance(x, int) or x < 0:
                    raise ValueError(f"{seq_name} must contain non-negative integers, got {x!r}")
        pos_norm = tuple(sorted({int(x) for x in self.positive_token_ids}))
        neg_norm = tuple(sorted({int(x) for x in self.negative_token_ids}))
        object.__setattr__(self, "positive_token_ids", pos_norm)
        object.__setattr__(self, "negative_token_ids", neg_norm)
        if not pos_norm or not neg_norm:
            raise ValueError("positive_token_ids and negative_token_ids must not be empty.")
        overlap = set(pos_norm) & set(neg_norm)
        if overlap:
            raise ValueError(
                f"Positive and negative token IDs must be disjoint, got overlapping IDs: {sorted(overlap)}"
            )

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: Any,
        pos_label: str = "A",
        neg_label: str = "B",
    ) -> SurfaceTokenMap:
        def _collect_ids(label: str) -> tuple[int, ...]:
            variants = {
                label,
                label.lower(),
                label.upper(),
                label.capitalize(),
                f" {label}",
                f" {label.lower()}",
                f" {label.upper()}",
                f" {label.capitalize()}",
            }
            token_ids: set[int] = set()
            for v in variants:
                try:
                    encoded = tokenizer.encode(v, add_special_tokens=False)
                except TypeError:
                    encoded = tokenizer.encode(v)
                if len(encoded) == 1:
                    token_ids.add(int(encoded[0]))
            if not token_ids:
                raise ValueError(f"Label '{label}' does not map to any single-token ID.")
            return tuple(sorted(token_ids))

        return cls(
            positive_token_ids=_collect_ids(pos_label),
            negative_token_ids=_collect_ids(neg_label),
        )

    def to_logit_bias(self, bias: float = 100) -> dict[str, int | float]:
        """Builds an OpenAI/vLLM/llama.cpp ``logit_bias`` dictionary for all surface token IDs."""
        all_ids = sorted(set(self.positive_token_ids) | set(self.negative_token_ids))
        return {str(tid): bias for tid in all_ids}


def marginalize_pole_logprob(
    logits: Any,
    pos_ids: Sequence[int],
    neg_ids: Sequence[int],
    temperature: float = 1.0,
) -> tuple[float, float]:
    """Computes logsumexp over all surface-form tokens for each pole, normalized strictly over the poles."""
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("Temperature must be a finite strictly positive float.")
    if not pos_ids or not neg_ids:
        raise ValueError("pos_ids and neg_ids must not be empty.")
    for seq_name, seq_vals in (("pos_ids", pos_ids), ("neg_ids", neg_ids)):
        for idx_val in seq_vals:
            if isinstance(idx_val, bool) or not isinstance(idx_val, int) or idx_val < 0:
                raise ValueError(
                    f"{seq_name} must contain non-negative integer token IDs, got {idx_val!r}"
                )

    lse_pos_raw: float
    lse_neg_raw: float
    used_torch = False
    try:
        import torch

        if isinstance(logits, torch.Tensor):
            pos_tensor = logits[list(pos_ids)].float()
            neg_tensor = logits[list(neg_ids)].float()
            lse_pos_raw = float(torch.logsumexp(pos_tensor, dim=0).item())
            lse_neg_raw = float(torch.logsumexp(neg_tensor, dim=0).item())
            used_torch = True
    except ImportError:
        pass

    if not used_torch:
        pos_vals = [float(logits[i]) for i in pos_ids]
        neg_vals = [float(logits[i]) for i in neg_ids]

        def _lse(vals: Sequence[float]) -> float:
            if any(math.isnan(v) for v in vals):
                return float("nan")
            m = max(vals)
            if math.isinf(m):
                return m
            return m + math.log(sum(math.exp(v - m) for v in vals))

        lse_pos_raw = _lse(pos_vals)
        lse_neg_raw = _lse(neg_vals)

    lse_pos_f = lse_pos_raw / temperature
    lse_neg_f = lse_neg_raw / temperature

    if math.isnan(lse_pos_f) or math.isnan(lse_neg_f):
        return -math.log(2.0), -math.log(2.0)
    if math.isinf(lse_pos_f) and math.isinf(lse_neg_f):
        if (lse_pos_f > 0) == (lse_neg_f > 0):
            return -math.log(2.0), -math.log(2.0)
        return (0.0, -float("inf")) if lse_pos_f > 0 else (-float("inf"), 0.0)
    if math.isinf(lse_pos_f):
        return (0.0, -float("inf")) if lse_pos_f > 0 else (-float("inf"), 0.0)
    if math.isinf(lse_neg_f):
        return (-float("inf"), 0.0) if lse_neg_f > 0 else (0.0, -float("inf"))

    m_tot = max(lse_pos_f, lse_neg_f)
    lse_total_f = m_tot + math.log(math.exp(lse_pos_f - m_tot) + math.exp(lse_neg_f - m_tot))
    return lse_pos_f - lse_total_f, lse_neg_f - lse_total_f


@dataclass(frozen=True, slots=True)
class DebiasedLogitResult:
    """Output of one symmetric (forward + permuted) logit read."""

    calibrated_prob_pass: float
    shannon_entropy: float
    log_odds_pass: float
    positional_bias_magnitude: float
    pass_forward_prob: float
    pass_permuted_prob: float


def compute_symmetric_debiased_verdict(
    logits_pass_first: Any,
    logits_fail_first: Any,
    token_map: SurfaceTokenMap,
    temperature: float = 1.0,
) -> DebiasedLogitResult:
    """Executes Symmetric Label Permutation debiasing in log-odds space."""
    lp_A1, lp_B1 = marginalize_pole_logprob(
        logits_pass_first,
        token_map.positive_token_ids,
        token_map.negative_token_ids,
        temperature=temperature,
    )
    raw_delta_1 = lp_A1 - lp_B1
    delta_1 = max(-100.0, min(100.0, raw_delta_1)) if math.isinf(raw_delta_1) else raw_delta_1

    lp_A2, lp_B2 = marginalize_pole_logprob(
        logits_fail_first,
        token_map.positive_token_ids,
        token_map.negative_token_ids,
        temperature=temperature,
    )
    raw_delta_2 = lp_B2 - lp_A2
    delta_2 = max(-100.0, min(100.0, raw_delta_2)) if math.isinf(raw_delta_2) else raw_delta_2

    unbiased_log_odds = max(-100.0, min(100.0, 0.5 * (delta_1 + delta_2)))
    positional_bias = min(100.0, 0.5 * abs(delta_1 - delta_2))
    p_pass = clamped_sigmoid(unbiased_log_odds)
    entropy = compute_shannon_entropy(p_pass)

    return DebiasedLogitResult(
        calibrated_prob_pass=p_pass,
        shannon_entropy=entropy,
        log_odds_pass=unbiased_log_odds,
        positional_bias_magnitude=positional_bias,
        pass_forward_prob=math.exp(lp_A1),
        pass_permuted_prob=math.exp(lp_B2),
    )


# Re-export temperature calibration symbols cleanly for backward compatibility.
from logitgate.calibration.temperature import (  # noqa: E402, F401
    _CALIBRATION_CACHE_LOCK,
    _EPHEMERAL_CALIBRATION_CACHE,
    _FILE_STAT_CACHE,
    _MAX_CACHE_BYTES,
    KNOWN_BINARY_MODEL_TEMPERATURES,
    KNOWN_MODEL_TEMPERATURES,
    UNIVERSAL_CALIBRATION_DATASET,
    UNIVERSAL_MULTICLASS_CALIBRATION_DATASET,
    CalibrationResult,
    _cache_key_for_path,
    _compute_binary_auroc,
    _debiased_multiclass_accum,
    _extract_temp_from_entry,
    _fit_multiclass_temperature,
    _is_ignored_model_name,
    _is_valid_temp,
    _load_cached_mapping,
    _lookup_temperature_in_mapping,
    _median,
    _multiclass_probe_prompts,
    _persist_calibration_profile,
    aauto_calibrate_backend,
    auto_calibrate_backend,
    fit_calibration,
    get_calibration_cache_path,
    get_model_temperature,
    has_known_or_cached_temperature,
    reset_runtime_calibration_cache,
)
