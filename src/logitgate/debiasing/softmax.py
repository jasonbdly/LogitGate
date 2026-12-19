"""Numerically stable log-probability, softmax, and binary classification metrics."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

_DEFAULT_MISSING_LOGPROB = -10.0


def _iter_valid_logprobs(
    top_logprobs: Sequence[Any] | None,
) -> Iterator[tuple[str, str, float]]:
    """Yields ``(raw_token, normalized_token, finite_logprob)`` for every valid entry."""
    if not top_logprobs:
        return
    for item in top_logprobs:
        if not isinstance(item, dict):
            continue
        raw_tok_val = item.get("token")
        if raw_tok_val is None:
            continue
        lp = item.get("logprob")
        if lp is None or isinstance(lp, bool):
            continue
        try:
            lp_float = float(lp)
        except (ValueError, TypeError):
            continue
        if not math.isfinite(lp_float):
            continue
        raw_tok = str(raw_tok_val)
        yield raw_tok, raw_tok.strip().upper(), lp_float


def clamped_sigmoid(x: float) -> float:
    """Logistic function saturated at ``|x| > 50`` to avoid ``math.exp`` overflow."""
    if math.isnan(x):
        return 0.5
    if x > 50.0:
        return 1.0
    if x < -50.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def log_softmax(scores: Sequence[float]) -> list[float]:
    """Numerically stable log-softmax over a sequence of finite scores."""
    if not scores:
        return []
    vals = [float(s) for s in scores]
    max_val = max(vals)
    lse = max_val + math.log(sum(math.exp(v - max_val) for v in vals))
    return [v - lse for v in vals]


def softmax_probabilities(
    logprobs: Mapping[Any, float],
    temperature: float = 1.0,
) -> dict[Any, float]:
    """Temperature-scaled softmax renormalized over the given label set only."""
    if not logprobs:
        return {}
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be a finite positive float, got {temperature!r}")
    temp = max(float(temperature), 1e-6)
    raw_vals: dict[Any, float] = {}
    for k, lp in logprobs.items():
        if isinstance(lp, bool):
            raise TypeError(f"Logprob for key {k!r} must be numeric, got bool")
        raw_vals[k] = float(lp)

    if any(math.isnan(v) for v in raw_vals.values()):
        return {k: 1.0 / len(raw_vals) for k in raw_vals}

    pos_inf_keys = [k for k, v in raw_vals.items() if math.isinf(v) and v > 0]
    if pos_inf_keys:
        p = 1.0 / len(pos_inf_keys)
        return {k: (p if k in pos_inf_keys else 0.0) for k in raw_vals}

    finite_scaled = {k: v / temp for k, v in raw_vals.items() if math.isfinite(v)}
    if not finite_scaled:
        return {k: 1.0 / len(raw_vals) for k in raw_vals}

    max_lp = max(finite_scaled.values())
    exp_vals = {
        k: (math.exp(finite_scaled[k] - max_lp) if k in finite_scaled else 0.0)
        for k in raw_vals
    }
    total = sum(exp_vals.values())
    if not (total > 0.0) or not math.isfinite(total):
        return {k: 1.0 / len(raw_vals) for k in raw_vals}
    return {k: v / total for k, v in exp_vals.items()}


def has_finite_logprobs(top_logprobs: list[dict[str, Any]] | None) -> bool:
    """Returns ``True`` if ``top_logprobs`` contains at least one finite numeric logprob."""
    return any(True for _ in _iter_valid_logprobs(top_logprobs))


def has_any_target_token(
    top_logprobs: list[dict[str, Any]],
    target_tokens: list[str] | tuple[str, ...],
) -> bool:
    """Returns ``True`` if any surface variant of ``target_tokens`` has a finite logprob."""
    if not top_logprobs or not target_tokens:
        return False
    targets_norm = {t.strip().upper() for t in target_tokens if isinstance(t, str) and t.strip()}
    if not targets_norm:
        return False
    return any(norm_tok in targets_norm for _, norm_tok, _ in _iter_valid_logprobs(top_logprobs))


def logsumexp(logprobs: list[float]) -> float:
    """Numerically stable logsumexp."""
    if not logprobs:
        return _DEFAULT_MISSING_LOGPROB
    finite_lps = [float(x) for x in logprobs if not isinstance(x, bool) and math.isfinite(x)]
    if not finite_lps:
        if any(not isinstance(x, bool) and math.isinf(x) and x > 0 for x in logprobs):
            return float("inf")
        return _DEFAULT_MISSING_LOGPROB
    max_lp = max(finite_lps)
    return max_lp + math.log(sum(math.exp(lp - max_lp) for lp in finite_lps))


def _compute_missing_token_floor(observed_logprobs: list[float]) -> float:
    """Computes bounded missing-token floor from deduplicated observed logprobs."""
    if not observed_logprobs:
        return _DEFAULT_MISSING_LOGPROB
    min_observed_logprob = min(observed_logprobs)
    sum_observed_probs = sum(math.exp(lp) for lp in observed_logprobs)
    residual_prob = max(1.0 - sum_observed_probs, 1e-6)
    residual_logprob = math.log(residual_prob)
    return min(min_observed_logprob, residual_logprob)


def extract_token_logprob(top_logprobs: list[dict[str, Any]], target_token: str) -> float:
    """Extracts the log probability for ``target_token`` from ``top_logprobs``.

    - Normalizes token strings by stripping whitespace and uppercasing.
    - Combines multiple distinct surface variants (e.g. ``'A'`` and ``' A'``) via ``logsumexp``.
    - Bounded Missing-Token Floor: If ``target_token`` is absent, returns
      ``min(min_observed_logprob, ln(max(1.0 - sum_observed_probs, 1e-6)))``,
      preventing ``-99.0`` cliff artifacts in symmetric log-odds debiasing.
    """
    if not top_logprobs:
        return _DEFAULT_MISSING_LOGPROB

    target_norm = target_token.strip().upper()
    matching_by_raw_token: dict[str, float] = {}
    observed_by_raw_token: dict[str, float] = {}

    for raw_tok, tok, lp_float in _iter_valid_logprobs(top_logprobs):
        lp_clamped = min(lp_float, 0.0)
        if raw_tok not in observed_by_raw_token or lp_clamped > observed_by_raw_token[raw_tok]:
            observed_by_raw_token[raw_tok] = lp_clamped
        if tok == target_norm and (
            raw_tok not in matching_by_raw_token or lp_clamped > matching_by_raw_token[raw_tok]
        ):
            matching_by_raw_token[raw_tok] = lp_clamped

    if matching_by_raw_token:
        return min(logsumexp(list(matching_by_raw_token.values())), 0.0)

    return _compute_missing_token_floor(list(observed_by_raw_token.values()))


def compute_binary_log_odds(
    top_logprobs: list[dict[str, Any]],
    pass_token: str = "A",
    fail_token: str = "B",
) -> tuple[float, float]:
    """Computes binary log-odds ``lp_pass - lp_fail`` and pass probability."""
    lp_pass = extract_token_logprob(top_logprobs, pass_token)
    lp_fail = extract_token_logprob(top_logprobs, fail_token)
    log_odds = lp_pass - lp_fail
    return log_odds, clamped_sigmoid(log_odds)


def compute_normalized_probabilities(
    top_logprobs: list[dict[str, Any]],
    tokens: list[str],
    temperature: float = 1.0,
) -> dict[str, float]:
    """Extracts logprobs for candidate tokens and returns normalized softmax probabilities."""
    logprobs = {t: extract_token_logprob(top_logprobs, t) for t in tokens}
    return softmax_probabilities(logprobs, temperature=temperature)


def compute_auroc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Computes AUROC in ``O(N log N)`` via Mann-Whitney U with exact mid-rank tie handling.

    Returns ``None`` when fewer than one positive or one negative label is present.
    """
    n_pos = sum(1 for y in labels if y)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    paired = sorted(zip(scores, labels, strict=True), key=lambda pair: pair[0])
    rank_sum_pos = 0.0
    idx = 0
    total = len(paired)
    while idx < total:
        end = idx + 1
        while end < total and paired[end][0] == paired[idx][0]:
            end += 1
        avg_rank = 0.5 * (idx + 1 + end)
        pos_in_tie = sum(1 for k in range(idx, end) if paired[k][1])
        rank_sum_pos += pos_in_tie * avg_rank
        idx = end
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return u_stat / (n_pos * n_neg)


def compute_brier_score(probs: Sequence[float], labels: Sequence[bool]) -> float:
    """Computes mean squared error between predicted probabilities and binary labels."""
    if not probs:
        return 0.0
    total = sum(
        (float(p) - (1.0 if y else 0.0)) ** 2 for p, y in zip(probs, labels, strict=True)
    )
    return total / len(probs)
