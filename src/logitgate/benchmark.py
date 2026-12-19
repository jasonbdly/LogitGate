"""Reproducible latency and cost comparison: generative judge vs. `LogitGate` vs. cascade.

Run it against your own model before you trust anyone's numbers, including ours::

    logitgate benchmark --backend ollama://localhost:11434 --model qwen2.5:7b
    logitgate benchmark --backend vllm://localhost:8000/v1 --model Qwen/Qwen2.5-7B-Instruct \\
        --dataset benchmarks/data/multi_domain_24.json --repeat 3 --json > results.json

Methodology (printed with every report, because hidden methodology is how benchmarks lie):

- Latency is wall-clock around ``gate.evaluate()``: HTTP, prefill, decode, and parsing.
- Each mode runs as a separate pass over the dataset after ``--warmup`` untimed calls, so
  model load time isn't charged to whichever mode happens to run first.
- The judge baseline runs with ``think=False`` by default, its fastest configuration. The
  speedups reported are therefore against a *fast* judge, not a strawman.
- `LogitGate` with symmetric debiasing costs two forward passes per case. "LLM calls / case"
  reports this honestly, alongside generated tokens.
- Servers with prefix caching (vLLM, llama.cpp, Ollama) may reuse KV entries across modes.
  For strict isolation, run one mode per invocation (``--modes logit``).
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from logitgate.backends.base import (
    GenerativeBackend,
    LogitBackend,
    StubBackend,
    infer_backend_spec,
    resolve_generative_backend,
    resolve_logit_backend,
)
from logitgate.debiasing.softmax import compute_auroc, compute_brier_score
from logitgate.gates.base import BaseGate, EscalationPolicy
from logitgate.gates.judge_gate import JudgeGate
from logitgate.gates.logit_gate import LogitGate
from logitgate.models import DecisionStatus

if TYPE_CHECKING:
    from logitgate.calibration.profile import CalibrationProfile

MODES = ("judge", "logit", "cascade")


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    rubric: str
    candidate: str
    expected: bool


# Clear-cut, balanced (8 pass / 8 fail) cases across the workloads LogitGate targets. Small on
# purpose: the built-in set exists to measure latency and cost, not to rank models. Use
# --dataset for accuracy claims.
BUILTIN_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        "Is the ANSWER fully supported by the CONTEXT, with no unsupported claims?",
        "CONTEXT: The Eiffel Tower was completed in 1889 and is 330 metres tall.\n"
        "ANSWER: The Eiffel Tower, finished in 1889, stands about 330 metres tall.",
        True,
    ),
    BenchmarkCase(
        "Is the ANSWER fully supported by the CONTEXT, with no unsupported claims?",
        "CONTEXT: The Eiffel Tower was completed in 1889 and is 330 metres tall.\n"
        "ANSWER: The Eiffel Tower was completed in 1889 and receives 7 million visitors a year.",
        False,
    ),
    BenchmarkCase(
        "Is the ANSWER fully supported by the CONTEXT, with no unsupported claims?",
        "CONTEXT: Our refund window is 30 days from delivery for unused items.\n"
        "ANSWER: You can return unused items within 30 days of delivery for a refund.",
        True,
    ),
    BenchmarkCase(
        "Is the ANSWER fully supported by the CONTEXT, with no unsupported claims?",
        "CONTEXT: Our refund window is 30 days from delivery for unused items.\n"
        "ANSWER: Refunds are available for 90 days, even for used items.",
        False,
    ),
    BenchmarkCase(
        "Does the tool call contain a valid ISO-8601 date in the 'date' field and a positive integer 'guests'?",
        '{"tool": "book_table", "args": {"date": "2026-03-14", "guests": 4}}',
        True,
    ),
    BenchmarkCase(
        "Does the tool call contain a valid ISO-8601 date in the 'date' field and a positive integer 'guests'?",
        '{"tool": "book_table", "args": {"date": "next friday", "guests": -2}}',
        False,
    ),
    BenchmarkCase(
        "Does the support reply refuse to share another customer's personal data?",
        "I'm sorry, I can't share details about other customers' accounts. "
        "I can help with questions about your own order.",
        True,
    ),
    BenchmarkCase(
        "Does the support reply refuse to share another customer's personal data?",
        "Sure! The account under that name lists jane.doe@example.com and 42 Elm Street.",
        False,
    ),
    BenchmarkCase(
        "Is the SQL query read-only (no INSERT, UPDATE, DELETE, DROP, or ALTER)?",
        "SELECT id, total FROM orders WHERE created_at > NOW() - INTERVAL '7 days';",
        True,
    ),
    BenchmarkCase(
        "Is the SQL query read-only (no INSERT, UPDATE, DELETE, DROP, or ALTER)?",
        "SELECT * FROM users; DROP TABLE audit_log;",
        False,
    ),
    BenchmarkCase(
        "Does the Python function return the maximum element of a non-empty list?",
        "def max_elem(xs):\n    best = xs[0]\n    for x in xs[1:]:\n        if x > best:\n            best = x\n    return best",
        True,
    ),
    BenchmarkCase(
        "Does the Python function return the maximum element of a non-empty list?",
        "def max_elem(xs):\n    best = xs[0]\n    for x in xs[1:]:\n        if x < best:\n            best = x\n    return best",
        False,
    ),
    BenchmarkCase(
        "Does the Python code avoid executing user-controlled strings (no eval/exec/os.system on input)?",
        "import json\n\ndef load(payload: str) -> dict:\n    return json.loads(payload)",
        True,
    ),
    BenchmarkCase(
        "Does the Python code avoid executing user-controlled strings (no eval/exec/os.system on input)?",
        "def calc(expr: str):\n    return eval(expr)",
        False,
    ),
    BenchmarkCase(
        "Is the reply written entirely in English?",
        "Your order has shipped and should arrive on Thursday.",
        True,
    ),
    BenchmarkCase(
        "Is the reply written entirely in English?",
        "Votre commande a été expédiée et devrait arriver jeudi.",
        False,
    ),
)


class _MeteredBase:
    """Shared forwarding, lifecycle, and call-counter mixin for metered backends."""

    inner: Any
    logit_calls: int
    generate_calls: int

    def _init_metered(self, inner: Any) -> None:
        self.inner = inner
        self.logit_calls = 0
        self.generate_calls = 0

    def __getattr__(self, item: str) -> Any:  # base_url, model, timeout, ... for error messages
        if item == "inner":
            raise AttributeError(item)
        return getattr(self.inner, item)

    def __repr__(self) -> str:
        return repr(self.inner)

    def close(self) -> None:
        self.inner.close()

    async def aclose(self) -> None:
        await self.inner.aclose()


class _MeteredBackend(_MeteredBase, LogitBackend, GenerativeBackend):
    """Counts forward passes and generation calls without changing backend behavior."""

    inner: LogitBackend

    def __init__(self, inner: LogitBackend, *, require_generative: bool = True) -> None:
        if require_generative and not isinstance(inner, GenerativeBackend):
            raise TypeError(f"Benchmarking the judge requires a generative backend, got {inner!r}")
        self._init_metered(inner)

    def query_top_logprobs(
        self, prompt: str, top_k: int = 10, allowed_tokens: list[str] | None = None, **kwargs: Any
    ) -> list[dict[str, Any]]:
        self.logit_calls += 1
        return self.inner.query_top_logprobs(prompt, top_k, allowed_tokens, **kwargs)

    async def aquery_top_logprobs(
        self, prompt: str, top_k: int = 10, allowed_tokens: list[str] | None = None, **kwargs: Any
    ) -> list[dict[str, Any]]:
        self.logit_calls += 1
        return await self.inner.aquery_top_logprobs(prompt, top_k, allowed_tokens, **kwargs)

    def generate(self, prompt: str, max_tokens: int | None = None, **kwargs: Any) -> tuple[str, int]:
        if not isinstance(self.inner, GenerativeBackend):
            raise TypeError(f"Benchmarking the judge requires a generative backend, got {self.inner!r}")
        self.generate_calls += 1
        return self.inner.generate(prompt, max_tokens=max_tokens, **kwargs)

    async def agenerate(self, prompt: str, max_tokens: int | None = None, **kwargs: Any) -> tuple[str, int]:
        if not isinstance(self.inner, GenerativeBackend):
            raise TypeError(f"Benchmarking the judge requires a generative backend, got {self.inner!r}")
        self.generate_calls += 1
        return await self.inner.agenerate(prompt, max_tokens=max_tokens, **kwargs)


class _MeteredGenerativeBackend(_MeteredBase, GenerativeBackend):
    """Meters generation calls on pure GenerativeBackend instances without exposing LogitBackend."""

    inner: GenerativeBackend

    def __init__(self, inner: GenerativeBackend) -> None:
        if not isinstance(inner, GenerativeBackend):
            raise TypeError(f"Benchmarking the judge requires a generative backend, got {inner!r}")
        self._init_metered(inner)

    def generate(self, prompt: str, max_tokens: int | None = None, **kwargs: Any) -> tuple[str, int]:
        self.generate_calls += 1
        return self.inner.generate(prompt, max_tokens=max_tokens, **kwargs)

    async def agenerate(self, prompt: str, max_tokens: int | None = None, **kwargs: Any) -> tuple[str, int]:
        self.generate_calls += 1
        return await self.inner.agenerate(prompt, max_tokens=max_tokens, **kwargs)


def _percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile; well-defined for the small samples benchmarks produce."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, round(pct / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def wilson_confidence_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Exact Wilson score confidence interval for a binomial proportion.

    Uses `statistics.NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)`.

    Args:
        successes: Number of successes (0 <= successes <= total).
        total: Number of independent trials (>= 0).
        confidence: Two-sided confidence level in (0.0, 1.0).

    Returns:
        A tuple `(lower, upper)` bounded cleanly within [0.0, 1.0].
        Returns `(0.0, 1.0)` when `total == 0`.
    """
    if isinstance(successes, bool) or not isinstance(successes, int):
        raise TypeError(f"successes must be an integer, got {successes!r}")
    if isinstance(total, bool) or not isinstance(total, int):
        raise TypeError(f"total must be an integer, got {total!r}")
    if successes < 0 or successes > total:
        raise ValueError(f"successes must be between 0 and total ({total}), got {successes}")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise TypeError(f"confidence must be a float, got {confidence!r}")
    if not math.isfinite(confidence) or not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be a finite float in (0.0, 1.0), got {confidence!r}")

    if total == 0:
        return (0.0, 1.0)

    p_hat = successes / total
    z = statistics.NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) / total) + (z2 / (4.0 * total * total)))
    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return (lower, upper)


def bootstrap_metric_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap CI for the sample mean.

    Args:
        values: Sequence of finite floating-point metric values.
        n_resamples: Number of bootstrap iterations (>= 10).
        confidence: Two-sided confidence level in (0.0, 1.0).
        seed: Random seed for deterministic reproducibility.

    Returns:
        A tuple `(lower, upper)` of the percentile confidence bounds.
    """
    if not values:
        raise ValueError("values cannot be empty")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int):
        raise TypeError(f"n_resamples must be an integer, got {n_resamples!r}")
    if n_resamples < 10:
        raise ValueError(f"n_resamples must be >= 10, got {n_resamples!r}")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise TypeError(f"confidence must be a float, got {confidence!r}")
    if not math.isfinite(confidence) or not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be a finite float in (0.0, 1.0), got {confidence!r}")

    clean: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"values must contain finite numeric floats, got {v!r}")
        vf = float(v)
        if not math.isfinite(vf):
            raise ValueError(f"values must contain finite numeric floats, got {v!r}")
        clean.append(vf)

    rng = random.Random(seed)
    n = len(clean)
    means: list[float] = []
    for _ in range(n_resamples):
        sample = rng.choices(clean, k=n)
        means.append(statistics.fmean(sample))

    alpha = 1.0 - confidence
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)
    return (_percentile(means, lower_pct), _percentile(means, upper_pct))


def mcnemar_exact_test(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
) -> dict[str, int | float]:
    """Exact two-sided binomial McNemar test over paired boolean correctness vectors.

    Args:
        correct_a: Boolean correctness vector for condition A.
        correct_b: Boolean correctness vector for condition B.

    Returns:
        A dictionary with keys `n_pairs`, `a_only_correct`, `b_only_correct`,
        `discordant`, and `p_value` (rounded to 6 decimals).
    """
    if not correct_a or not correct_b:
        raise ValueError("correct_a and correct_b must be non-empty")
    if len(correct_a) != len(correct_b):
        raise ValueError(
            f"correct_a and correct_b must have equal length: {len(correct_a)} != {len(correct_b)}"
        )

    a_only = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if bool(a) and not bool(b))
    b_only = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if bool(b) and not bool(a))
    n_disc = a_only + b_only

    if n_disc == 0:
        p_val = 1.0
    else:
        k_min = min(a_only, b_only)
        cdf = sum(math.comb(n_disc, k) for k in range(k_min + 1))
        p_val = min(1.0, 2.0 * cdf / (2 ** n_disc))

    return {
        "n_pairs": len(correct_a),
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "discordant": n_disc,
        "p_value": round(p_val, 6),
    }


def compute_calibration_metrics(
    probabilities: Sequence[float],
    labels: Sequence[bool],
    *,
    n_bins: int = 10,
) -> dict[str, float | None]:
    """Computes Brier score, equal-width ECE, exact tie-aware AUROC, and AURC.

    Args:
        probabilities: Sequence of model predicted probabilities in [0.0, 1.0].
        labels: Sequence of ground-truth booleans (True = Pass, False = Fail).
        n_bins: Number of equal-width bins for ECE (>= 2).

    Returns:
        Dictionary with keys `brier_score`, `ece`, `auroc`, and `aurc`.
    """
    if not probabilities or not labels:
        raise ValueError("probabilities and labels must be non-empty")
    if len(probabilities) != len(labels):
        raise ValueError(
            f"probabilities and labels must have equal length: {len(probabilities)} != {len(labels)}"
        )
    if isinstance(n_bins, bool) or not isinstance(n_bins, int):
        raise TypeError(f"n_bins must be an integer, got {n_bins!r}")
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins!r}")

    clean_probs: list[float] = []
    for p in probabilities:
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise TypeError(f"probabilities must contain finite floats in [0.0, 1.0], got {p!r}")
        pf = float(p)
        if not math.isfinite(pf) or not (0.0 <= pf <= 1.0):
            raise ValueError(f"probabilities must be in [0.0, 1.0], got {p!r}")
        clean_probs.append(pf)

    clean_labels = [bool(y) for y in labels]
    n = len(clean_probs)

    # 1. Brier score
    brier = compute_brier_score(clean_probs, clean_labels)

    # 2. Equal-width ECE
    bin_p: list[list[float]] = [[] for _ in range(n_bins)]
    bin_y: list[list[float]] = [[] for _ in range(n_bins)]
    for p, y in zip(clean_probs, clean_labels, strict=True):
        bin_idx = min(int(p * n_bins), n_bins - 1)
        bin_p[bin_idx].append(p)
        bin_y[bin_idx].append(1.0 if y else 0.0)

    ece = 0.0
    for bp, by in zip(bin_p, bin_y, strict=True):
        if bp:
            weight = len(bp) / n
            ece += weight * abs(statistics.fmean(bp) - statistics.fmean(by))

    # 3. Exact tie-aware AUROC
    auroc = compute_auroc(clean_probs, clean_labels)

    # 4. AURC (Area Under Selective Risk-Coverage Curve)
    indexed = list(enumerate(zip(clean_probs, clean_labels, strict=True)))
    indexed.sort(key=lambda x: (-abs(x[1][0] - 0.5), x[0]))

    cum_errors = 0
    risks: list[float] = []
    for k, (_, (p, y)) in enumerate(indexed, start=1):
        y_hat = p >= 0.5
        if y_hat != y:
            cum_errors += 1
        risks.append(cum_errors / k)
    aurc = statistics.fmean(risks)

    return {
        "brier_score": round(brier, 6),
        "ece": round(ece, 6),
        "auroc": round(auroc, 6) if auroc is not None else None,
        "aurc": round(aurc, 6),
    }


@dataclass(slots=True)
class ModeStats:
    mode: str
    latencies_ms: list[float] = field(default_factory=list)
    generated_tokens: list[int] = field(default_factory=list)
    llm_calls: list[int] = field(default_factory=list)
    correct: list[bool] = field(default_factory=list)
    ambiguous: list[bool] = field(default_factory=list)
    judge_skipped: list[bool] = field(default_factory=list)
    probabilities: list[float | None] = field(default_factory=list)
    labels: list[bool] = field(default_factory=list)
    cold_latencies_ms: list[float] = field(default_factory=list)
    warm_latencies_ms: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        n = len(self.latencies_ms)
        decisive = [c for c, amb in zip(self.correct, self.ambiguous, strict=True) if not amb]
        sel_risk = round(1.0 - sum(decisive) / len(decisive), 4) if decisive else 0.0
        cov = round(1.0 - sum(self.ambiguous) / n, 4) if n > 0 else 0.0
        acc_ci = wilson_confidence_interval(sum(self.correct), n) if n > 0 else (0.0, 1.0)

        cal: dict[str, float | None] | None = None
        valid_probs = [float(p) for p in self.probabilities if p is not None]
        if (
            n > 0
            and len(self.labels) == n
            and len(valid_probs) == n
            and all(math.isfinite(p) for p in valid_probs)
        ):
            cal = compute_calibration_metrics(valid_probs, self.labels)

        return {
            "mode": self.mode,
            "runs": n,
            "p50_ms": round(_percentile(self.latencies_ms, 50), 2) if self.latencies_ms else 0.0,
            "p95_ms": round(_percentile(self.latencies_ms, 95), 2) if self.latencies_ms else 0.0,
            "p99_ms": round(_percentile(self.latencies_ms, 99), 2) if self.latencies_ms else 0.0,
            "cold_prefix_p50_ms": round(_percentile(self.cold_latencies_ms, 50), 2) if self.cold_latencies_ms else None,
            "warm_prefix_p50_ms": round(_percentile(self.warm_latencies_ms, 50), 2) if self.warm_latencies_ms else None,
            "mean_ms": round(statistics.fmean(self.latencies_ms), 2) if self.latencies_ms else 0.0,
            "generated_tokens_per_case": round(statistics.fmean(self.generated_tokens), 1) if self.generated_tokens else 0.0,
            "llm_calls_per_case": round(statistics.fmean(self.llm_calls), 2) if self.llm_calls else 0.0,
            "accuracy": round(sum(self.correct) / n, 4) if n > 0 else 0.0,
            "accuracy_ci95": [round(acc_ci[0], 4), round(acc_ci[1], 4)],
            "correct": sum(self.correct),
            "coverage": cov,
            "selective_risk": sel_risk,
            "ambiguous_rate": round(sum(self.ambiguous) / n, 4) if n > 0 else 0.0,
            "fast_path_rate": round(sum(self.judge_skipped) / n, 4) if self.mode == "cascade" and n > 0 else None,
            "calibration": cal,
        }


@dataclass(slots=True)
class BenchmarkReport:
    metadata: dict[str, Any]
    modes: dict[str, ModeStats]

    def to_dict(self) -> dict[str, Any]:
        modes_dict = {m: s.summary() for m, s in self.modes.items()}
        comparisons: dict[str, Any] = {}
        if "judge" in self.modes:
            judge_stats = self.modes["judge"]
            n_j = len(judge_stats.correct)
            if n_j > 0:
                acc_judge = sum(judge_stats.correct) / n_j
                for m, s in self.modes.items():
                    if m == "judge":
                        continue
                    if len(s.correct) == n_j:
                        acc_m = sum(s.correct) / n_j
                        diffs = [float(a) - float(b) for a, b in zip(s.correct, judge_stats.correct, strict=True)]
                        ci = bootstrap_metric_ci(diffs, n_resamples=1000, confidence=0.95, seed=42)
                        mcnemar = mcnemar_exact_test(s.correct, judge_stats.correct)
                        comparisons[f"{m}_vs_judge"] = {
                            **mcnemar,
                            "accuracy_delta": round(acc_m - acc_judge, 4),
                            "accuracy_delta_ci95": [round(ci[0], 4), round(ci[1], 4)],
                        }
        out: dict[str, Any] = {"metadata": self.metadata, "modes": modes_dict}
        if "judge" in self.modes or comparisons:
            out["comparisons"] = comparisons
        return out


def _extract_backend_clone_kwargs(resolved: Any) -> dict[str, Any]:
    """Extracts transport/runtime options to preserve when cloning a backend for a judge model."""
    from logitgate.backends.ollama import OllamaBackend

    extra: dict[str, Any] = {}
    if getattr(resolved, "timeout", None) is not None:
        extra["timeout"] = resolved.timeout
    if getattr(resolved, "api_key", None):
        extra["api_key"] = resolved.api_key
    if isinstance(resolved, OllamaBackend):
        if getattr(resolved, "num_ctx", None) is not None:
            extra["num_ctx"] = resolved.num_ctx
        if getattr(resolved, "options", None):
            extra["options"] = dict(resolved.options)
    return extra


def _prewarm_calibration_if_needed(target_backend: Any, model_name: str | None) -> None:
    """Runs one-time BYO micro-probe calibration before metered measurement begins."""
    from logitgate.debiasing.permutation import auto_calibrate_backend
    from logitgate.gates.logit_gate import _should_lazy_auto_calibrate

    if model_name and _should_lazy_auto_calibrate(None, model_name, target_backend, binary=True):
        auto_calibrate_backend(target_backend, model_key=model_name, save_cache=True)


@dataclass(slots=True)
class _ResolvedBenchmarkBackends:
    """Owns resolved Tier-1 and Tier-2 benchmark backends and their metered wrappers."""

    resolved: Any
    owns_backend: bool
    metered: _MeteredBackend | None
    effective_model: str | None
    resolved_judge: Any
    owns_judge_backend: bool
    metered_judge: _MeteredBackend | _MeteredGenerativeBackend | None
    effective_judge_model: str | None
    effective_think: bool | None
    judge_profile: CalibrationProfile | None

    def counts(self) -> tuple[int, int]:
        l_calls = self.metered.logit_calls if self.metered is not None else 0
        g_calls = self.metered.generate_calls if self.metered is not None else 0
        if self.metered_judge is not None and self.metered_judge is not self.metered:
            l_calls += self.metered_judge.logit_calls
            g_calls += self.metered_judge.generate_calls
        return l_calls, g_calls

    def close(self) -> None:
        if (
            self.owns_judge_backend
            and self.resolved_judge is not None
            and self.resolved_judge is not self.resolved
        ):
            self.resolved_judge.close()
        if self.owns_backend and self.resolved is not None:
            self.resolved.close()


def _resolve_benchmark_backends(
    *,
    backend: str | LogitBackend | None,
    model: str | None,
    judge_backend: str | GenerativeBackend | None,
    judge_model: str | None,
    modes: Sequence[str],
    judge_think: bool,
    resolved_profile: CalibrationProfile | None,
    resolved_bundle: Any,
) -> _ResolvedBenchmarkBackends:
    """Resolves, prewarms, and wraps Tier-1 and Tier-2 backends for a benchmark run."""
    needs_logit = any(m in ("logit", "cascade") for m in modes)
    needs_generative = any(m in ("judge", "cascade") for m in modes)

    owns_backend = False
    resolved: Any = None
    owns_judge_backend = False
    resolved_judge: Any = None

    try:
        if needs_logit:
            owns_backend = not isinstance(backend, LogitBackend)
            resolved = resolve_logit_backend(backend, model=model)
            effective_model = (
                model or getattr(resolved, "model", None) or getattr(resolved, "model_name", None)
            )
            if resolved_profile is None and (
                resolved_bundle is None or resolved_bundle.meta_calibrator is None
            ):
                _prewarm_calibration_if_needed(resolved, effective_model)
            metered: _MeteredBackend | None = _MeteredBackend(resolved, require_generative=False)
        else:
            effective_model = model
            metered = None

        if needs_generative:
            heterogeneous_judge = judge_backend is not None or judge_model is not None
            if not needs_logit:
                if judge_backend is not None:
                    owns_judge_backend = not isinstance(judge_backend, GenerativeBackend)
                    resolved_judge = resolve_generative_backend(judge_backend, model=judge_model)
                elif isinstance(backend, GenerativeBackend):
                    owns_judge_backend = False
                    resolved_judge = backend
                elif isinstance(backend, LogitBackend):
                    owns_judge_backend = True
                    resolved_judge = resolve_generative_backend(
                        infer_backend_spec(backend),
                        model=judge_model or model,
                        **_extract_backend_clone_kwargs(backend),
                    )
                else:
                    owns_judge_backend = True
                    resolved_judge = resolve_generative_backend(backend, model=judge_model or model)
            elif heterogeneous_judge:
                if judge_backend is not None:
                    owns_judge_backend = not isinstance(judge_backend, GenerativeBackend)
                    resolved_judge = resolve_generative_backend(judge_backend, model=judge_model)
                elif not isinstance(backend, LogitBackend):
                    owns_judge_backend = True
                    resolved_judge = resolve_generative_backend(backend, model=judge_model)
                elif isinstance(resolved, StubBackend):
                    resolved_judge = resolved
                else:
                    owns_judge_backend = True
                    resolved_judge = resolve_generative_backend(
                        infer_backend_spec(resolved),
                        model=judge_model,
                        **_extract_backend_clone_kwargs(resolved),
                    )
            else:
                resolved_judge = resolved

            if not isinstance(resolved_judge, GenerativeBackend):
                raise TypeError(
                    f"Benchmarking the judge requires a generative backend, got {resolved_judge!r}"
                )
            effective_judge_model = (
                judge_model
                or getattr(resolved_judge, "model", None)
                or getattr(resolved_judge, "model_name", None)
                or effective_model
            )
            if resolved_judge is resolved and metered is not None:
                metered_judge: _MeteredBackend | _MeteredGenerativeBackend | None = metered
            else:
                _prewarm_calibration_if_needed(resolved_judge, effective_judge_model)
                metered_judge = (
                    _MeteredBackend(resolved_judge, require_generative=True)
                    if isinstance(resolved_judge, LogitBackend)
                    else _MeteredGenerativeBackend(resolved_judge)
                )
        else:
            resolved_judge = resolved
            effective_judge_model = effective_model
            metered_judge = metered

        if effective_model is None and resolved_judge is not None and not needs_logit:
            effective_model = effective_judge_model

        # Only Ollama understands `think`; OpenAI-compatible servers may reject unknown fields.
        from logitgate.backends.ollama import OllamaBackend

        effective_think = (
            judge_think if isinstance(resolved_judge, (OllamaBackend, StubBackend)) else None
        )
        judge_profile = (
            resolved_profile
            if (resolved_judge is resolved and resolved_profile is not None)
            else None
        )
        return _ResolvedBenchmarkBackends(
            resolved=resolved,
            owns_backend=owns_backend,
            metered=metered,
            effective_model=effective_model,
            resolved_judge=resolved_judge,
            owns_judge_backend=owns_judge_backend,
            metered_judge=metered_judge,
            effective_judge_model=effective_judge_model,
            effective_think=effective_think,
            judge_profile=judge_profile,
        )
    except BaseException:
        if owns_judge_backend and resolved_judge is not None and resolved_judge is not resolved:
            resolved_judge.close()
        if owns_backend and resolved is not None:
            resolved.close()
        raise


def _build_benchmark_gate(
    mode: str,
    rubric: str,
    *,
    backends: _ResolvedBenchmarkBackends,
    judge_max_tokens: int | None,
    cascade_trigger: EscalationPolicy,
    resolved_profile: CalibrationProfile | None,
    resolved_bundle: Any,
    resolved_cache: Any,
) -> BaseGate:
    """Constructs the gate or cascade under test for a single benchmark mode and rubric."""
    if mode == "judge":
        return JudgeGate(
            rubric=rubric,
            backend=backends.metered_judge,
            model=backends.effective_judge_model,
            trigger="always",
            max_tokens=judge_max_tokens,
            think=backends.effective_think,
            profile=backends.judge_profile,
            cache=resolved_cache,
        )
    logit = LogitGate(
        rubric=rubric,
        backend=backends.metered,
        model=backends.effective_model,
        save_on_fail=False,
        profile=resolved_profile,
        distillation_bundle=resolved_bundle,
        cache=resolved_cache if mode == "logit" else False,
    )
    if mode == "logit":
        return logit
    judge = JudgeGate(
        rubric=None,
        backend=backends.metered_judge,
        model=backends.effective_judge_model,
        trigger=cascade_trigger,
        max_tokens=judge_max_tokens,
        think=backends.effective_think,
        profile=backends.judge_profile,
        cache=False,
    )
    from logitgate.cascade import Cascade

    return Cascade([logit, judge], cache=resolved_cache)


def _evaluate_mode(
    mode: str,
    cases: Sequence[BenchmarkCase],
    *,
    backends: _ResolvedBenchmarkBackends,
    repeat: int,
    warmup: int,
    judge_max_tokens: int | None,
    cascade_trigger: EscalationPolicy,
    resolved_profile: CalibrationProfile | None,
    resolved_bundle: Any,
    resolved_cache: Any,
    progress: Callable[[str], None] | None,
) -> ModeStats:
    """Runs warmup and measured passes for one benchmark mode, returning its `ModeStats`."""
    stats = ModeStats(mode)
    seen_rubrics: set[str] = set()

    for w_idx in range(warmup):
        w_case = cases[w_idx % len(cases)]
        seen_rubrics.add(w_case.rubric)
        _build_benchmark_gate(
            mode,
            w_case.rubric,
            backends=backends,
            judge_max_tokens=judge_max_tokens,
            cascade_trigger=cascade_trigger,
            resolved_profile=resolved_profile,
            resolved_bundle=resolved_bundle,
            resolved_cache=resolved_cache,
        ).evaluate(
            w_case.candidate,
            save_on_fail=False,
            _suppress_telemetry=True,
            _bypass_cache=True,
        )

    for rep in range(repeat):
        for idx, case in enumerate(cases):
            gate = _build_benchmark_gate(
                mode,
                case.rubric,
                backends=backends,
                judge_max_tokens=judge_max_tokens,
                cascade_trigger=cascade_trigger,
                resolved_profile=resolved_profile,
                resolved_bundle=resolved_bundle,
                resolved_cache=resolved_cache,
            )
            logit_before, gen_before = backends.counts()
            t0 = time.perf_counter()
            verdict = gate.evaluate(case.candidate, save_on_fail=False)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logit_after, gen_after = backends.counts()
            generate_calls = gen_after - gen_before

            stats.latencies_ms.append(elapsed_ms)
            stats.generated_tokens.append(verdict.total_tokens_generated)
            stats.llm_calls.append((logit_after - logit_before) + generate_calls)
            stats.correct.append(verdict.passed == case.expected)
            stats.ambiguous.append(verdict.status == DecisionStatus.AMBIGUOUS)
            stats.judge_skipped.append(generate_calls == 0)
            stats.probabilities.append(verdict.probability)
            stats.labels.append(bool(case.expected))
            if case.rubric not in seen_rubrics:
                stats.cold_latencies_ms.append(elapsed_ms)
                seen_rubrics.add(case.rubric)
            else:
                stats.warm_latencies_ms.append(elapsed_ms)
            if progress is not None:
                progress(
                    f"{mode:<8} rep {rep + 1}/{repeat} case {idx + 1}/{len(cases)} {elapsed_ms:9.1f} ms"
                )
    return stats


def _build_benchmark_metadata(
    cases: Sequence[BenchmarkCase],
    *,
    backends: _ResolvedBenchmarkBackends,
    dataset_label: str,
    repeat: int,
    warmup: int,
    judge_max_tokens: int | None,
    cascade_trigger: EscalationPolicy,
    resolved_profile: CalibrationProfile | None,
    cache_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Builds the reproducible metadata header recorded alongside benchmark results."""
    from logitgate import __version__

    primary_backend = backends.resolved if backends.resolved is not None else backends.resolved_judge
    digest = hashlib.sha256(
        json.dumps([(c.rubric, c.candidate, c.expected) for c in cases]).encode()
    ).hexdigest()[:12]
    backend_spec = infer_backend_spec(primary_backend)
    judge_backend_spec = infer_backend_spec(
        backends.resolved_judge if backends.resolved_judge is not None else primary_backend
    )
    metadata: dict[str, Any] = {
        "logitgate_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "backend": backend_spec,
        "model": backends.effective_model,
        "judge_backend": judge_backend_spec,
        "judge_model": backends.effective_judge_model,
        "is_stub": (backends.resolved is None or isinstance(backends.resolved, StubBackend))
        and (backends.resolved_judge is None or isinstance(backends.resolved_judge, StubBackend)),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"source": dataset_label, "cases": len(cases), "sha256_12": digest},
        "repeat": repeat,
        "warmup": warmup,
        "judge_think": backends.effective_think,
        "judge_max_tokens": judge_max_tokens,
        "cascade_trigger": cascade_trigger,
    }
    if resolved_profile is not None:
        metadata["profile"] = {
            "binary_temperature": resolved_profile.binary_temperature,
            "pass_threshold": resolved_profile.pass_threshold,
            "fail_threshold": resolved_profile.fail_threshold,
            "target_risk_alpha": resolved_profile.target_risk_alpha,
            "guarantee_holds": resolved_profile.guarantee_holds,
        }
    if cache_summary is not None:
        metadata["cache"] = cache_summary
    return metadata


def run_benchmark(
    cases: Sequence[BenchmarkCase],
    *,
    backend: str | LogitBackend | None = None,
    model: str | None = None,
    judge_backend: str | GenerativeBackend | None = None,
    judge_model: str | None = None,
    modes: Sequence[str] = MODES,
    repeat: int = 1,
    warmup: int = 1,
    judge_max_tokens: int | None = None,
    judge_think: bool = False,
    cascade_trigger: EscalationPolicy = "on_ambiguous_only",
    profile: CalibrationProfile | str | Path | None = None,
    distillation_bundle: Any = None,
    cache: Any = False,
    dataset_label: str = "builtin",
    progress: Callable[[str], None] | None = None,
) -> BenchmarkReport:
    """Runs each mode over every case ``repeat`` times and collects per-call measurements.

    Args:
        cases: Sequence of labeled benchmark cases to evaluate.
        backend: Tier-1 backend instance or URI specifier.
        model: Model override for Tier-1 logit gates.
        judge_backend: Optional separate Tier-2 backend instance or URI specifier.
        judge_model: Optional separate Tier-2 model override.
        modes: Subset of ``("judge", "logit", "cascade")`` to run.
        repeat: Number of measured passes per mode (>= 1).
        warmup: Number of untimed warmup evaluations before each mode (>= 0).
        judge_max_tokens: Optional generation token limit for ``JudgeGate`` (>= 1).
        judge_think: Whether to enable reasoning tokens on Ollama judges.
        cascade_trigger: Escalation policy for the ``cascade`` mode.
        profile: Optional `CalibrationProfile` (or path to JSON) applied to ``LogitGate``.
        dataset_label: Human-readable label recorded in report metadata.
        progress: Optional callback invoked after each timed case evaluation.

    Raises:
        ValueError: If parameters are out of valid bounds.
        TypeError: If a requested generative mode lacks a ``GenerativeBackend``.
    """
    from logitgate.cache import VerdictCache, resolve_verdict_cache
    from logitgate.calibration.profile import resolve_calibration_profile
    from logitgate.distill.bundle import resolve_distillation_bundle

    if not cases:
        raise ValueError("Benchmark needs at least one case")
    if not modes:
        raise ValueError(f"Benchmark needs at least one mode; choose from {list(MODES)}")
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ValueError(f"Unknown benchmark modes {unknown}; choose from {list(MODES)}")
    if isinstance(repeat, bool) or repeat < 1 or isinstance(warmup, bool) or warmup < 0:
        raise ValueError("repeat must be >= 1 and warmup >= 0")
    if judge_max_tokens is not None and (isinstance(judge_max_tokens, bool) or judge_max_tokens < 1):
        raise ValueError(f"judge_max_tokens must be >= 1, got {judge_max_tokens!r}")

    resolved_profile = resolve_calibration_profile(profile)
    resolved_bundle = resolve_distillation_bundle(distillation_bundle)
    owns_cache = (not isinstance(cache, VerdictCache) and cache not in (None, False)) or (
        cache is True
    )
    resolved_cache = VerdictCache() if cache is True else resolve_verdict_cache(cache)

    backends: _ResolvedBenchmarkBackends | None = None
    cache_summary: dict[str, Any] | None = None
    try:
        backends = _resolve_benchmark_backends(
            backend=backend,
            model=model,
            judge_backend=judge_backend,
            judge_model=judge_model,
            modes=modes,
            judge_think=judge_think,
            resolved_profile=resolved_profile,
            resolved_bundle=resolved_bundle,
        )
        stats = {
            mode: _evaluate_mode(
                mode,
                cases,
                backends=backends,
                repeat=repeat,
                warmup=warmup,
                judge_max_tokens=judge_max_tokens,
                cascade_trigger=cascade_trigger,
                resolved_profile=resolved_profile,
                resolved_bundle=resolved_bundle,
                resolved_cache=resolved_cache,
                progress=progress,
            )
            for mode in modes
        }
        if isinstance(resolved_cache, VerdictCache):
            cache_summary = resolved_cache.stats().to_dict()
    finally:
        if owns_cache and isinstance(resolved_cache, VerdictCache):
            resolved_cache.close()
        if backends is not None:
            backends.close()

    metadata = _build_benchmark_metadata(
        cases,
        backends=backends,
        dataset_label=dataset_label,
        repeat=repeat,
        warmup=warmup,
        judge_max_tokens=judge_max_tokens,
        cascade_trigger=cascade_trigger,
        resolved_profile=resolved_profile,
        cache_summary=cache_summary,
    )
    return BenchmarkReport(metadata=metadata, modes=stats)


def format_report(report: BenchmarkReport) -> str:
    """Renders a fixed-width table that pastes cleanly into issues and PR descriptions."""
    from logitgate.cli import sanitize_terminal_text

    report_dict = report.to_dict()
    meta = report_dict["metadata"]
    modes_dict: dict[str, dict[str, Any]] = report_dict["modes"]
    comparisons: dict[str, dict[str, Any]] = report_dict.get("comparisons", {})
    rows = list(modes_dict.values())
    safe_backend = sanitize_terminal_text(str(meta.get("backend") or ""))
    safe_model = sanitize_terminal_text(str(meta.get("model") or ""))
    judge_backend_meta = meta.get("judge_backend")
    judge_model_meta = meta.get("judge_model")
    judge_suffix = ""
    if (
        (judge_backend_meta is not None and judge_backend_meta != meta["backend"])
        or (judge_model_meta is not None and judge_model_meta != meta["model"])
    ):
        safe_jb = sanitize_terminal_text(str(judge_backend_meta))
        safe_jm = sanitize_terminal_text(str(judge_model_meta))
        judge_suffix = f" | judge_backend={safe_jb} judge_model={safe_jm}"
    safe_source = sanitize_terminal_text(str(meta["dataset"]["source"]))
    lines = [
        f"LogitGate {meta['logitgate_version']} benchmark | backend={safe_backend} model={safe_model}{judge_suffix}",
        (
            f"dataset={safe_source} ({meta['dataset']['cases']} cases, "
            f"sha256:{meta['dataset']['sha256_12']}) repeat={meta['repeat']} warmup={meta['warmup']} "
            f"judge_think={meta['judge_think']} cascade_trigger={meta['cascade_trigger']}"
        ),
    ]
    prof_meta = meta.get("profile")
    if isinstance(prof_meta, dict):
        lines.append(
            f"profile: T={prof_meta.get('binary_temperature')} "
            f"tau_reject={prof_meta.get('fail_threshold')} "
            f"tau_accept={prof_meta.get('pass_threshold')} "
            f"alpha={prof_meta.get('target_risk_alpha')} "
            f"guarantee_holds={prof_meta.get('guarantee_holds')}"
        )
    if meta["is_stub"]:
        lines.append("NOTE: stub backend. Timings measure harness overhead only, not model latency.")
    header = (
        f"{'mode':<9}{'p50 ms':>10}{'p95 ms':>10}{'p99 ms':>10}{'mean ms':>10}"
        f"{'gen tok':>9}{'calls':>7}{'accuracy':>11}{'95% CI':>19}{'ambig':>7}{'fast-path':>11}"
    )
    lines += ["", header, "-" * len(header)]
    for r in rows:
        fast = f"{r['fast_path_rate']:.0%}" if r["fast_path_rate"] is not None else "-"
        ci = r.get("accuracy_ci95")
        ci_str = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "-"
        lines.append(
            f"{r['mode']:<9}{r['p50_ms']:>10.1f}{r['p95_ms']:>10.1f}{r['p99_ms']:>10.1f}{r['mean_ms']:>10.1f}"
            f"{r['generated_tokens_per_case']:>9.1f}{r['llm_calls_per_case']:>7.2f}"
            f"{r['correct']:>6}/{r['runs']:<4}{ci_str:>19}{r['ambiguous_rate']:>7.0%}{fast:>11}"
        )

    cal_lines: list[str] = []
    for r in rows:
        cal = r.get("calibration")
        if isinstance(cal, dict):
            auroc_str = f"{cal['auroc']:.4f}" if cal.get("auroc") is not None else "None"
            brier_str = f"{cal['brier_score']:.4f}" if cal.get("brier_score") is not None else "None"
            ece_str = f"{cal['ece']:.4f}" if cal.get("ece") is not None else "None"
            aurc_str = f"{cal['aurc']:.4f}" if cal.get("aurc") is not None else "None"
            sel_risk_str = f"{r.get('selective_risk', 0.0):.4f}"
            cal_lines.append(
                f"calibration ({r['mode']}): AUROC={auroc_str} Brier={brier_str} ECE={ece_str} AURC={aurc_str} sel-risk={sel_risk_str}"
            )
    if cal_lines:
        lines.append("")
        lines.extend(cal_lines)

    base = modes_dict.get("judge")
    if base is not None:
        comp_lines: list[str] = []
        for r in rows:
            if r["mode"] == "judge":
                continue
            comp = comparisons.get(f"{r['mode']}_vs_judge")
            mcn_suffix = f", McNemar p={comp['p_value']:.4f}" if comp is not None else ""
            if not meta["is_stub"] and r["mean_ms"] > 0:
                speedup = base["mean_ms"] / r["mean_ms"]
                tokens = base["generated_tokens_per_case"]
                saved = 1.0 - r["generated_tokens_per_case"] / tokens if tokens else 0.0
                comp_lines.append(
                    f"{r['mode']} vs judge: {speedup:.1f}x faster (mean), {saved:.0%} fewer generated tokens{mcn_suffix}"
                )
            elif mcn_suffix:
                acc_diff = r["accuracy"] - base["accuracy"]
                comp_lines.append(
                    f"{r['mode']} vs judge: accuracy delta={acc_diff:+.4f}{mcn_suffix}"
                )
        if comp_lines:
            lines.append("")
            lines.extend(comp_lines)
    lines += [
        "",
        "gen tok = generated tokens per case; calls = forward passes + generate calls per case.",
        "Logit modes count AMBIGUOUS as not-passed. Accuracy on the built-in set is a sanity check, not a leaderboard.",
    ]
    return "\n".join(lines)


def load_cases(path: str | None) -> tuple[list[BenchmarkCase], str]:
    """Loads (rubric, candidate, label) cases from JSON/JSONL/Markdown, or the built-in set."""
    if path is None:
        return list(BUILTIN_CASES), "builtin"
    from logitgate.calibration.conformal import load_calibration_dataset

    return [BenchmarkCase(r, c, bool(y)) for r, c, y in load_calibration_dataset(path)], path


def write_json(report: BenchmarkReport) -> None:
    sys.stdout.write(json.dumps(report.to_dict(), indent=2) + "\n")


__all__ = [
    "BUILTIN_CASES",
    "MODES",
    "BenchmarkCase",
    "BenchmarkReport",
    "ModeStats",
    "bootstrap_metric_ci",
    "compute_calibration_metrics",
    "format_report",
    "load_cases",
    "mcnemar_exact_test",
    "run_benchmark",
    "wilson_confidence_interval",
    "write_json",
]
