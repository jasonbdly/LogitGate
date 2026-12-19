"""
PyTorch & HuggingFace backend with elastic recurrent layer-looping support.

Designed for architectures like NVIDIA-Nemotron-Labs Dory-4B and Universal Transformers
that support dynamic layer looping (`num_loops`) to perform latent reasoning in hidden
state space before producing first-token logits.
"""

from __future__ import annotations

import inspect
import math
import threading
from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

from logitgate._validation import require_int_ge, require_non_negative_float
from logitgate.backends.base import (
    GenerativeBackend,
    LogitBackend,
    strip_reasoning_blocks,
)
from logitgate.exceptions import ConfigurationError
from logitgate.hardware.memory_guard import PCIeSpilloverGuard
from logitgate.hardware.memory_guard import (
    parse_cuda_device_index as _parse_cuda_device_index,
)

_GUARANTEED_VERDICT_TOKENS: tuple[str, ...] = (
    "A",
    "B",
    " A",
    " B",
    "1",
    "2",
    "3",
    "4",
    "5",
    " 1",
    " 2",
    " 3",
    " 4",
    " 5",
)


def _accepts_num_loops(fn: Any) -> bool:
    """Returns True if ``fn`` accepts a ``num_loops`` keyword argument or ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return True
    return "num_loops" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _model_accepts_num_loops(model: Any) -> bool:
    """Returns True if ``model.forward`` (or ``model``) accepts ``num_loops``."""
    try:
        fn = model.forward if hasattr(model, "forward") else model
    except (ValueError, TypeError):
        return True
    return _accepts_num_loops(fn)


def _inference_context() -> Any:
    """Returns ``torch.inference_mode()`` when PyTorch is available, else ``nullcontext()``."""
    try:
        import torch

        return torch.inference_mode()
    except ImportError:
        return nullcontext()


def _extract_top_k_logprobs(
    log_probs: Any,
    tokenizer: Any,
    top_k: int,
    allowed_tokens: list[str] | None,
) -> list[dict[str, Any]]:
    """Extracts top-k or allowed-token logprobs from a 1D log-probability vector."""
    results: list[dict[str, Any]] = []
    if allowed_tokens:
        from logitgate.debiasing.softmax import logsumexp

        for tok_str in allowed_tokens:
            clean_tok = tok_str.strip()
            cand_ids: list[int] = []
            for variant in (clean_tok, f" {clean_tok}"):
                token_ids = tokenizer.encode(variant, add_special_tokens=False)
                if token_ids:
                    tid = token_ids[-1]
                    if tid not in cand_ids:
                        cand_ids.append(tid)
            if cand_ids:
                lp = logsumexp([float(log_probs[tid]) for tid in cand_ids])
                results.append({"token": tok_str, "logprob": lp})
        if results:
            return results

    top_k_count = max(top_k, 50)
    try:
        import torch

        if isinstance(log_probs, torch.Tensor):
            top_vals, top_indices = torch.topk(log_probs, min(top_k_count, log_probs.size(-1)))
            seen_indices = set(top_indices.tolist())
            for lp, idx in zip(top_vals.tolist(), top_indices.tolist(), strict=True):
                token_str = tokenizer.decode([idx])
                results.append({"token": token_str, "logprob": float(lp)})

            # Always guarantee standard verdict tokens are present so extract_token_logprob never misses them
            for g_tok in _GUARANTEED_VERDICT_TOKENS:
                ids = tokenizer.encode(g_tok, add_special_tokens=False)
                if ids:
                    tid = ids[-1]
                    if tid not in seen_indices:
                        seen_indices.add(tid)
                        results.append({"token": g_tok, "logprob": float(log_probs[tid])})
            return results
    except (ImportError, AttributeError, TypeError, ValueError):
        pass

    # Fallback list sorting when log_probs is not a torch.Tensor
    indexed = sorted(enumerate(log_probs), key=lambda x: float(x[1]), reverse=True)
    for idx, lp in indexed[:top_k]:
        token_str = tokenizer.decode([idx]) if hasattr(tokenizer, "decode") else str(idx)
        results.append({"token": token_str, "logprob": float(lp)})
    return results


class RecurrentPyTorchBackend(LogitBackend, GenerativeBackend):
    """
    Inference backend for PyTorch/Transformers models with elastic recurrent layer looping.

    Supports architectures like NVIDIA's Dory (e.g. ``nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16``)
    where hidden states are recirculated through a recurrent layer block for ``num_loops`` iterations
    before computing first-token logits.

    Parameters
    ----------
    model_name : str
        HuggingFace model ID or local directory (default: ``"nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"``).
    num_loops : int
        Number of internal recurrent loops to execute per token (default: 2; recommended: 1 to 4).
        Higher values increase latent reasoning depth at the cost of ~30-60% prefill compute.
    device : str
        Target compute device (``"cuda"``, ``"cpu"``, or ``"auto"``).
    model : Any, optional
        Pre-instantiated model instance (useful for testing or shared memory pipelines).
    tokenizer : Any, optional
        Pre-instantiated tokenizer instance.
    torch_dtype : Any, optional
        PyTorch dtype (e.g. ``torch.bfloat16``).
    """

    def __init__(
        self,
        model_name: str = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
        num_loops: int = 2,
        device: str = "cuda",
        model: Any = None,
        tokenizer: Any = None,
        torch_dtype: Any = None,
        min_loops: int | None = None,
        max_loops: int | None = None,
        kl_threshold: float | None = None,
        trust_remote_code: bool = False,
        **kwargs: Any,
    ) -> None:
        if isinstance(num_loops, bool) or not isinstance(num_loops, int) or num_loops < 1:
            raise ConfigurationError(f"num_loops must be >= 1, got {num_loops!r}")
        if min_loops is not None:
            require_int_ge(min_loops, "min_loops", 1)
        if max_loops is not None:
            require_int_ge(max_loops, "max_loops", min_loops if min_loops is not None else 1)
        if kl_threshold is not None:
            kl_threshold = require_non_negative_float(kl_threshold, "kl_threshold")

        self.model_name = model_name
        self.num_loops = num_loops
        self.device = device
        self.min_loops = min_loops
        self.max_loops = max_loops
        self.kl_threshold = kl_threshold
        self.trust_remote_code = bool(trust_remote_code)
        self._model = model
        self._tokenizer = tokenizer
        self.torch_dtype = torch_dtype
        self.spillover_guard = PCIeSpilloverGuard(device_index=_parse_cuda_device_index(device))
        self._lock = threading.RLock()

    @property
    def model(self) -> str:
        return self.model_name

    def backend_spec(self) -> str:
        """Returns the canonical URI specifier string for this backend."""
        model = self.model_name or ""
        base_spec = f"recurrent://{model}" if model else "recurrent"
        q_parts: list[str] = []
        if self.num_loops != 2:
            q_parts.append(f"num_loops={self.num_loops}")
        if self.min_loops is not None:
            q_parts.append(f"min_loops={self.min_loops}")
        if self.max_loops is not None:
            q_parts.append(f"max_loops={self.max_loops}")
        if self.kl_threshold is not None:
            q_parts.append(f"kl_threshold={self.kl_threshold}")
        if self.device != "cuda":
            q_parts.append(f"device={self.device}")
        if q_parts and base_spec != "recurrent":
            return f"{base_spec}?{'&'.join(q_parts)}"
        return base_spec

    def __repr__(self) -> str:
        return f"RecurrentPyTorchBackend(model='{self.model_name}', num_loops={self.num_loops}, device='{self.device}')"

    def _ensure_loaded(self) -> tuple[Any, Any]:
        """Lazy-loads model and tokenizer if not already provided."""
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return self._model, self._tokenizer

            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as err:
                raise ImportError(
                    "PyTorch and Transformers are required for RecurrentPyTorchBackend. "
                    "Install them via `pip install logitgate[recurrent]` or `pip install torch transformers`."
                ) from err

            if self._tokenizer is None:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name, trust_remote_code=self.trust_remote_code
                )

            if self._model is None:
                target_dtype = self.torch_dtype or (torch.bfloat16 if torch.cuda.is_available() else torch.float32)
                if "dory" in self.model_name.lower():
                    from logitgate.backends.dory_pytorch import load_dory_model

                    self._model = load_dory_model(
                        model_name_or_path=self.model_name,
                        device=self.device if self.device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu"),
                        num_loops=self.num_loops,
                        torch_dtype=target_dtype,
                    )
                else:
                    self._model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        torch_dtype=target_dtype,
                        trust_remote_code=self.trust_remote_code,
                        device_map=self.device if self.device != "auto" else "auto",
                    )
                    if self.device not in ("auto", "cuda") and hasattr(self._model, "to"):
                        self._model = self._model.to(self.device)

            return self._model, self._tokenizer

    def query_top_logprobs(
        self,
        prompt: str,
        top_k: int = 10,
        allowed_tokens: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """
        Executes a forward pass with ``num_loops`` latent recurrence and extracts first-token logprobs.
        """
        model, tokenizer = self._ensure_loaded()

        call_kwargs: dict[str, Any] = {}
        if _model_accepts_num_loops(model):
            call_kwargs["num_loops"] = self.num_loops

        with self._lock:
            inputs = tokenizer(prompt, return_tensors="pt")
            target_dev = getattr(model, "device", None) or (self.device if self.device not in ("auto",) else None)
            if hasattr(inputs, "to") and target_dev is not None:
                inputs = inputs.to(target_dev)
            with _inference_context(), self.spillover_guard.guard_forward_pass():
                outputs = model(**inputs, **call_kwargs)

        if hasattr(outputs, "logits"):
            logits = (
                outputs.logits[0, -1, :]
                if hasattr(outputs.logits, "ndim")
                else outputs.logits[0][-1]
            )
        elif hasattr(outputs, "ndim"):
            logits = outputs[0, -1, :]
        else:
            logits = outputs[0][-1]

        log_probs: Any
        try:
            import torch

            log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        except (ImportError, AttributeError, TypeError, ValueError):
            # Fallback pure-Python log_softmax if torch is mocked or unavailable
            max_l = float(max(logits))
            exp_l = [math.exp(float(x) - max_l) for x in logits]
            sum_exp = sum(exp_l)
            log_probs = [float(x) - max_l - math.log(sum_exp) for x in logits]

        with self._lock:
            return _extract_top_k_logprobs(log_probs, tokenizer, top_k, allowed_tokens)

    def generate(self, prompt: str, max_tokens: int | None = None, **kwargs: Any) -> tuple[str, int]:
        """Autoregressive generation with num_loops recurrent reasoning."""
        model, tokenizer = self._ensure_loaded()

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens or 256,
            "do_sample": False,
        }
        if _accepts_num_loops(model.generate):
            gen_kwargs["num_loops"] = self.num_loops

        with self._lock:
            inputs = tokenizer(prompt, return_tensors="pt")
            target_dev = getattr(model, "device", None) or (self.device if self.device not in ("auto",) else None)
            if hasattr(inputs, "to") and target_dev is not None:
                inputs = inputs.to(target_dev)
            if (
                isinstance(inputs, Mapping)
                or (not isinstance(inputs, (str, bytes)) and hasattr(inputs, "keys") and hasattr(inputs, "__getitem__"))
            ) and "input_ids" in inputs:
                input_tensor = inputs["input_ids"]
            else:
                input_tensor = inputs
            with _inference_context(), self.spillover_guard.guard_forward_pass():
                outputs = model.generate(input_tensor, **gen_kwargs)
            input_len = input_tensor.shape[-1]
            generated_ids = outputs[0][input_len:]
            text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        return strip_reasoning_blocks(text), len(generated_ids)
