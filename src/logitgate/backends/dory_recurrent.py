from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from logitgate.debiasing.permutation import (
    SurfaceTokenMap,
    compute_shannon_entropy,
    marginalize_pole_logprob,
)


@dataclass(frozen=True, slots=True)
class RecurrentLoopTrace:
    """Result of an adaptive recurrent run: loops used, per-loop verdict entropy, final logits."""

    loops_executed: int
    entropy_trajectory: tuple[float, ...]
    halted_early: bool
    final_logits: Any


def execute_adaptive_recurrent_loops(
    initial_hidden_state: Any,
    recurrent_step_fn: Callable[[Any, int], Any],
    lm_head: Callable[[Any], Any] | Any,
    final_norm: Callable[[Any], Any] | Any | None = None,
    token_map: SurfaceTokenMap | None = None,
    min_loops: int = 2,
    max_loops: int = 8,
    entropy_halt_threshold: float = 0.12,
    kl_stability_threshold: float = 0.005,
) -> RecurrentLoopTrace:
    """Executes latent recurrent loops (e.g., Dory-4B) with early-exit halting when:

      1. Binary verdict entropy drops below `entropy_halt_threshold`, AND
      2. Consecutive loop binary KL divergence drops below `kl_stability_threshold`.
    """
    if (
        isinstance(min_loops, bool)
        or not isinstance(min_loops, int)
        or isinstance(max_loops, bool)
        or not isinstance(max_loops, int)
        or min_loops < 1
        or max_loops < min_loops
    ):
        raise ValueError(
            f"Expected 1 <= min_loops <= max_loops, got min_loops={min_loops!r}, max_loops={max_loops!r}"
        )
    if (
        isinstance(kl_stability_threshold, bool)
        or not isinstance(kl_stability_threshold, (int, float))
        or not math.isfinite(kl_stability_threshold)
        or kl_stability_threshold < 0.0
    ):
        raise ValueError(
            f"kl_stability_threshold must be a finite float >= 0.0, got {kl_stability_threshold!r}"
        )

    h = initial_hidden_state
    entropies: list[float] = []
    prev_p_pos: float | None = None
    last_logits: Any = None

    effective_token_map = token_map or SurfaceTokenMap(
        # SentencePiece / ASCII token IDs: 319 (" A") / 65 ("A") and 350 (" B") / 66 ("B")
        positive_token_ids=(319, 65),
        negative_token_ids=(350, 66),
    )

    for loop_idx in range(1, max_loops + 1):
        h = recurrent_step_fn(h, loop_idx)

        # Probe only the last token position [-1] to avoid full-sequence vocab projection overhead
        try:
            probe_h = h[:, -1:, :] if hasattr(h, "ndim") and h.ndim >= 3 else h
        except (TypeError, IndexError):
            probe_h = h

        normed_last_token = final_norm(probe_h) if final_norm is not None else probe_h

        raw_logits = lm_head(normed_last_token)

        # Flatten to 1D [vocab_size]
        try:
            import torch

            if isinstance(raw_logits, torch.Tensor):
                logits_last = (
                    raw_logits.squeeze(0).squeeze(0)
                    if raw_logits.ndim == 3
                    else raw_logits.squeeze(0)
                    if raw_logits.ndim == 2
                    else raw_logits
                )
            else:
                logits_last = raw_logits
        except ImportError:
            logits_last = raw_logits

        last_logits = logits_last

        lp_pos, _ = marginalize_pole_logprob(
            logits_last,
            effective_token_map.positive_token_ids,
            effective_token_map.negative_token_ids,
        )
        p_pos = math.exp(lp_pos)
        entropy = compute_shannon_entropy(p_pos)
        entropies.append(entropy)

        if loop_idx >= min_loops and loop_idx < max_loops and prev_p_pos is not None:
            p = min(max(p_pos, 1e-12), 1.0 - 1e-12)
            q = min(max(prev_p_pos, 1e-12), 1.0 - 1e-12)
            kl_div = p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))
            if entropy <= entropy_halt_threshold and kl_div < kl_stability_threshold:
                return RecurrentLoopTrace(
                    loops_executed=loop_idx,
                    entropy_trajectory=tuple(entropies),
                    halted_early=True,
                    final_logits=logits_last,
                )

        prev_p_pos = p_pos

    if last_logits is None:
        raise RuntimeError("No recurrent loops were executed to produce logits.")
    return RecurrentLoopTrace(
        loops_executed=max_loops,
        entropy_trajectory=tuple(entropies),
        halted_early=False,
        final_logits=last_logits,
    )
