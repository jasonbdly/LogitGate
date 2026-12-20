from __future__ import annotations

import asyncio
import contextlib
import math
import threading
from collections.abc import Callable
from typing import Any

import httpx

from logitgate.backends.base import (
    EXCLUDED_INTERNAL_KWARGS,
    GenerativeBackend,
    LogitBackend,
    _HTTPClientMixin,
    build_single_token_system_prompt,
    extract_openai_chat_content,
    extract_openai_chat_logprobs,
    strip_reasoning_blocks,
    translate_transport_errors,
)
from logitgate.exceptions import BackendError, ConfigurationError


class _LlamaTokenizerAdapter:
    """Adapts a llama-cpp-python `tokenize` callable to the `encode(text, add_special_tokens=...)` protocol."""

    def __init__(self, tokenize: Callable[..., Any]) -> None:
        self._tokenize = tokenize

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        raw = text.encode("utf-8")
        try:
            return [int(t) for t in self._tokenize(raw, add_bos=add_special_tokens)]
        except TypeError:
            return [int(t) for t in self._tokenize(raw)]


class LlamaCppBackend(_HTTPClientMixin, LogitBackend, GenerativeBackend):
    """
    Backend for llama.cpp supporting:
      Mode A: In-process llama_cpp.Llama instance (via create_chat_completion)
      Mode B: llama-server HTTP endpoint (/v1/chat/completions with /completion fallback)

    Note: generative ``generate()`` / ``agenerate()`` for this backend remain
    intentionally greedy (``temperature=0.0``) and do not accept the configurable
    ``generation_temperature`` / ``generation_top_p`` / ``generation_presence_penalty``
    constructor params that ``OpenAICompatBackend`` supports. The deliberate gap keeps
    each backend's public contract self-contained. Per-call sampling kwargs such as
    ``temperature=0.6`` are forwarded unvalidated to the /v1/chat/completions endpoint
    (or to the in-process ``create_chat_completion`` call): they are not bounds-checked
    here and invalid values will be rejected by the server. For validated, constructor-level
    sampling defaults, use ``OpenAICompatBackend``.
    """

    service_name = "llama.cpp server"
    connect_hint = "Is llama-server running? (e.g. `llama-server -m model.gguf --port 8080`)"
    prefers_sequential_prefix_warmup = True

    def __init__(
        self,
        llm: Any = None,
        base_url: str = "http://localhost:8080",
        model: str | None = None,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        *,
        suppress_thinking: bool = True,
        auto_logit_bias: bool = False,
        lora_path: str | None = None,
        lora_scale: float = 1.0,
        max_retries: int = 2,
        retry_backoff_base: float = 0.5,
        retry_max_wait: float = 10.0,
    ) -> None:
        if not isinstance(suppress_thinking, bool):
            raise ConfigurationError(f"suppress_thinking must be a bool, got {suppress_thinking!r}")
        if not isinstance(auto_logit_bias, bool):
            raise ConfigurationError(f"auto_logit_bias must be a bool, got {auto_logit_bias!r}")
        if lora_path is not None and (not isinstance(lora_path, str) or not lora_path.strip()):
            raise ConfigurationError(f"lora_path must be a non-empty string or None, got {lora_path!r}")
        if (
            isinstance(lora_scale, bool)
            or not isinstance(lora_scale, (int, float))
            or not math.isfinite(float(lora_scale))
            or float(lora_scale) <= 0.0
        ):
            raise ConfigurationError(f"lora_scale must be a finite positive float, got {lora_scale!r}")
        owns_llm = False
        if isinstance(llm, str):
            llm = self._load_in_process_llm(
                llm,
                lora_path=lora_path,
                lora_scale=float(lora_scale),
                import_error_cls=ConfigurationError,
                import_error_message=(
                    "Loading a GGUF model path in LlamaCppBackend requires llama-cpp-python. "
                    "Install via: pip install 'logitgate[llamacpp]'"
                ),
            )
            owns_llm = True
        self.llm = llm
        self._owns_llm = owns_llm
        self.base_url = base_url.rstrip("/") if base_url is not None else "http://localhost:8080"
        self.model = model
        self.timeout = timeout
        self.suppress_thinking = suppress_thinking
        self.auto_logit_bias = auto_logit_bias
        self.lora_path = lora_path
        self.lora_scale = float(lora_scale)
        self._supports_chat_template_kwargs = True
        self._logit_bias_cache: dict[tuple[str, ...], dict[str, int | float]] = {}
        self._init_http_clients(
            client=client,
            async_client=async_client,
            max_retries=max_retries,
            retry_backoff_base=retry_backoff_base,
            retry_max_wait=retry_max_wait,
        )
        self._use_completion_fallback = False
        self._llm_lock = threading.Lock()

    def __repr__(self) -> str:
        return f"LlamaCppBackend(model={self.model!r}, base_url='{self.base_url}')"

    def backend_spec(self) -> str:
        if self.llm is None and self.base_url:
            host = self.base_url.replace("http://", "").replace("https://", "").rstrip("/")
            return f"llamacpp://{host}/{self.model}" if self.model else f"llamacpp://{host}"
        return f"llamacpp:///{self.model}" if self.model else "llamacpp"

    @staticmethod
    def _load_in_process_llm(
        model_path: str,
        *,
        lora_path: str | None = None,
        lora_scale: float = 1.0,
        verbose: bool | None = None,
        import_error_cls: type[Exception] = BackendError,
        import_error_message: str | None = None,
        wrap_load_error: bool = False,
    ) -> Any:
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            msg = import_error_message or (
                "In-process llama.cpp requires 'llama-cpp-python' (pip install 'logitgate[llamacpp]') "
                "or an HTTP server URL (e.g. 'llamacpp://localhost:8080')."
            )
            raise import_error_cls(msg) from exc
        llama_kwargs: dict[str, Any] = {"model_path": model_path, "logits_all": True}
        if verbose is not None:
            llama_kwargs["verbose"] = verbose
        if lora_path is not None:
            llama_kwargs["lora_path"] = lora_path
            llama_kwargs["lora_scale"] = float(lora_scale)
        if not wrap_load_error:
            return Llama(**llama_kwargs)
        try:
            return Llama(**llama_kwargs)
        except Exception as err:
            raise BackendError(f"Failed to load GGUF model '{model_path}': {err}") from err

    @staticmethod
    def _extract_chat_top_logprobs(data: dict[str, Any]) -> list[dict[str, Any]]:
        return extract_openai_chat_logprobs(
            data,
            source_label="llama.cpp server",
            require_token_key=True,
            allow_legacy_top_logprobs=True,
        )

    @staticmethod
    def _extract_completion_logprobs(data: dict[str, Any]) -> list[dict[str, Any]]:
        if not isinstance(data, dict):
            raise BackendError(f"llama.cpp server returned non-object JSON payload: {type(data).__name__}")
        comp_probs = data.get("completion_probabilities", [])
        if comp_probs and isinstance(comp_probs, list):
            first = comp_probs[0]
            probs = first.get("probs", []) if isinstance(first, dict) else []
            results = []
            for p in probs:
                if not isinstance(p, dict):
                    continue
                tok = p.get("tok_str", p.get("token", ""))
                if "logprob" in p and p["logprob"] is not None:
                    lp = float(p["logprob"])
                elif "prob" in p and p["prob"] is not None:
                    lp = math.log(max(float(p["prob"]), 1e-12))
                else:
                    continue
                results.append({"token": tok, "logprob": lp})
            return results
        return []

    @staticmethod
    def _extract_chat_completion(data: Any) -> tuple[str, int]:
        return extract_openai_chat_content(data, source_label="llama.cpp server")

    @staticmethod
    def _extract_raw_completion(data: Any) -> tuple[str, int]:
        if not isinstance(data, dict):
            raise BackendError(f"llama.cpp server returned non-object JSON payload: {type(data).__name__}")
        content = str(data.get("content") or "")
        tokens = int(data.get("tokens_predicted") or data.get("tokens_evaluated") or 0)
        return strip_reasoning_blocks(content), tokens

    def _ensure_in_process_llm(self) -> bool:
        if self.llm is not None:
            return True
        if self.base_url:
            return False
        with self._llm_lock:
            if self.llm is not None:
                return True
            if not self.model:
                raise BackendError(
                    "Local llama.cpp backend requires a GGUF model path (e.g. 'llamacpp:///path/to/model.gguf') "
                    "or an HTTP server URL (e.g. 'llamacpp://localhost:8080')."
                )
            self.llm = self._load_in_process_llm(
                self.model,
                lora_path=self.lora_path,
                lora_scale=float(self.lora_scale),
                verbose=False,
                wrap_load_error=True,
            )
            self._owns_llm = True
            return True

    def close(self) -> None:
        super().close()
        with self._llm_lock:
            if self._owns_llm and self.llm is not None:
                close_fn = getattr(self.llm, "close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        close_fn()
                self.llm = None
                self._owns_llm = False

    async def aclose(self) -> None:
        await super().aclose()
        if self._owns_llm and self.llm is not None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.close)

    def _resolve_in_process_logit_bias(self, allowed_tokens: list[str] | None) -> dict[str, int | float] | None:
        if not self.auto_logit_bias or not allowed_tokens or self.llm is None:
            return None
        tokenize_fn = getattr(self.llm, "tokenize", None)
        if not callable(tokenize_fn):
            return None
        clean = tuple(t.strip() for t in allowed_tokens if isinstance(t, str) and t.strip())
        if len(clean) < 2:
            return None
        with self._llm_lock:
            cached = self._logit_bias_cache.get(clean)
        if cached is not None:
            return cached

        from logitgate.debiasing.permutation import SurfaceTokenMap

        adapter = _LlamaTokenizerAdapter(tokenize_fn)
        merged_bias: dict[str, int | float] = {}
        try:
            merged_bias.update(SurfaceTokenMap.from_tokenizer(adapter, clean[0], clean[1]).to_logit_bias())
            for extra in clean[2:]:
                merged_bias.update(SurfaceTokenMap.from_tokenizer(adapter, clean[0], extra).to_logit_bias())
        except (ValueError, TypeError, RuntimeError):
            return None
        if not merged_bias:
            return None
        with self._llm_lock:
            self._logit_bias_cache[clean] = merged_bias
        return merged_bias

    def _in_process_query_top_logprobs(
        self,
        prompt: str,
        top_k: int = 10,
        allowed_tokens: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        system_prompt, effective_top_k, _ = build_single_token_system_prompt(allowed_tokens, top_k)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        call_kwargs: dict[str, Any] = {
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": effective_top_k,
            **{k: v for k, v in kwargs.items() if k not in EXCLUDED_INTERNAL_KWARGS},
        }
        if "logit_bias" not in call_kwargs:
            auto_bias = self._resolve_in_process_logit_bias(allowed_tokens)
            if auto_bias:
                call_kwargs["logit_bias"] = auto_bias
        with self._llm_lock:
            res = self.llm.create_chat_completion(
                messages=messages,
                **call_kwargs,
            )
        return self._extract_chat_top_logprobs(res)

    def _in_process_generate(self, prompt: str, max_tokens: int | None = None, **kwargs: Any) -> tuple[str, int]:
        messages = [{"role": "user", "content": prompt}]
        call_kwargs: dict[str, Any] = {
            "temperature": 0.0,
            **{k: v for k, v in kwargs.items() if k not in EXCLUDED_INTERNAL_KWARGS},
        }
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens
        with self._llm_lock:
            res = self.llm.create_chat_completion(
                messages=messages,
                **call_kwargs,
            )
        return self._extract_chat_completion(res)

    def build_chat_payload(
        self,
        prompt: str,
        top_k: int = 10,
        allowed_tokens: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        system_prompt, effective_top_k, _ = build_single_token_system_prompt(allowed_tokens, top_k)
        payload: dict[str, Any] = {
            "model": self.model or "default",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": effective_top_k,
        }
        if (
            self.suppress_thinking
            and self._supports_chat_template_kwargs
            and "chat_template_kwargs" not in kwargs
        ):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if "logit_bias" in kwargs:
            payload["logit_bias"] = kwargs["logit_bias"]
        for k, v in kwargs.items():
            if k not in payload and k != "logit_bias" and k not in EXCLUDED_INTERNAL_KWARGS:
                payload[k] = v
        return payload

    def build_completion_payload(
        self,
        prompt: str,
        top_k: int = 10,
        allowed_tokens: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": 1,
            "temperature": 0.0,
            "n_probs": top_k,
        }
        for k, v in kwargs.items():
            if k not in payload and k not in EXCLUDED_INTERNAL_KWARGS:
                payload[k] = v
        return payload

    def _build_generate_chat_payload(
        self,
        prompt: str,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        filtered_kwargs = {k: v for k, v in kwargs.items() if k not in EXCLUDED_INTERNAL_KWARGS}
        payload: dict[str, Any] = {
            "model": self.model or "default",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        payload.update(filtered_kwargs)
        return payload

    def _build_generate_completion_payload(
        self,
        prompt: str,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        filtered_kwargs = {k: v for k, v in kwargs.items() if k not in EXCLUDED_INTERNAL_KWARGS}
        payload: dict[str, Any] = {"prompt": prompt, "temperature": 0.0}
        if max_tokens is not None:
            payload["n_predict"] = max_tokens
        payload.update(filtered_kwargs)
        return payload

    @translate_transport_errors
    def query_top_logprobs(
        self,
        prompt: str,
        top_k: int = 10,
        allowed_tokens: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        if self._ensure_in_process_llm():
            return self._in_process_query_top_logprobs(
                prompt, top_k=top_k, allowed_tokens=allowed_tokens, **kwargs
            )

        if not self._use_completion_fallback:
            url = f"{self.base_url}/v1/chat/completions"
            payload = self.build_chat_payload(
                prompt, top_k=top_k, allowed_tokens=allowed_tokens, **kwargs
            )
            resp = self._post_with_retry(url, json=payload)
            if (
                resp.status_code in (400, 422)
                and "chat_template_kwargs" in payload
                and "chat_template_kwargs" not in kwargs
            ):
                self._supports_chat_template_kwargs = False
                payload.pop("chat_template_kwargs", None)
                resp = self._post_with_retry(url, json=payload)
            if resp.status_code == 404:
                self._use_completion_fallback = True
            else:
                resp.raise_for_status()
                return self._extract_chat_top_logprobs(resp.json())

        # Fallback to /completion
        url = f"{self.base_url}/completion"
        payload = self.build_completion_payload(
            prompt, top_k=top_k, allowed_tokens=allowed_tokens, **kwargs
        )
        resp = self._post_with_retry(url, json=payload)
        resp.raise_for_status()
        return self._extract_completion_logprobs(resp.json())

    def _sync_in_process_logprobs(
        self,
        prompt: str,
        top_k: int = 10,
        allowed_tokens: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        self._ensure_in_process_llm()
        return self._in_process_query_top_logprobs(
            prompt, top_k=top_k, allowed_tokens=allowed_tokens, **kwargs
        )

    def _sync_in_process_generate(
        self, prompt: str, max_tokens: int | None = None, **kwargs: Any
    ) -> tuple[str, int]:
        self._ensure_in_process_llm()
        return self._in_process_generate(prompt, max_tokens=max_tokens, **kwargs)

    @translate_transport_errors
    async def aquery_top_logprobs(
        self,
        prompt: str,
        top_k: int = 10,
        allowed_tokens: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        if self.llm is not None or not self.base_url:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None,
                lambda: self._sync_in_process_logprobs(
                    prompt, top_k=top_k, allowed_tokens=allowed_tokens, **kwargs
                ),
            )

        if not self._use_completion_fallback:
            url = f"{self.base_url}/v1/chat/completions"
            payload = self.build_chat_payload(
                prompt, top_k=top_k, allowed_tokens=allowed_tokens, **kwargs
            )
            resp = await self._apost_with_retry(url, json=payload)
            if (
                resp.status_code in (400, 422)
                and "chat_template_kwargs" in payload
                and "chat_template_kwargs" not in kwargs
            ):
                self._supports_chat_template_kwargs = False
                payload.pop("chat_template_kwargs", None)
                resp = await self._apost_with_retry(url, json=payload)
            if resp.status_code == 404:
                self._use_completion_fallback = True
            else:
                resp.raise_for_status()
                return self._extract_chat_top_logprobs(resp.json())

        # Fallback to /completion
        url = f"{self.base_url}/completion"
        payload = self.build_completion_payload(
            prompt, top_k=top_k, allowed_tokens=allowed_tokens, **kwargs
        )
        resp = await self._apost_with_retry(url, json=payload)
        resp.raise_for_status()
        return self._extract_completion_logprobs(resp.json())

    @translate_transport_errors
    def generate(self, prompt: str, max_tokens: int | None = None, **kwargs: Any) -> tuple[str, int]:
        if self._ensure_in_process_llm():
            return self._in_process_generate(prompt, max_tokens=max_tokens, **kwargs)

        if not self._use_completion_fallback:
            url = f"{self.base_url}/v1/chat/completions"
            payload = self._build_generate_chat_payload(prompt, max_tokens=max_tokens, **kwargs)
            resp = self._post_with_retry(url, json=payload)
            if resp.status_code == 404:
                self._use_completion_fallback = True
            else:
                resp.raise_for_status()
                return self._extract_chat_completion(resp.json())

        # Fallback to /completion
        url = f"{self.base_url}/completion"
        payload = self._build_generate_completion_payload(prompt, max_tokens=max_tokens, **kwargs)
        resp = self._post_with_retry(url, json=payload)
        resp.raise_for_status()
        return self._extract_raw_completion(resp.json())

    @translate_transport_errors
    async def agenerate(self, prompt: str, max_tokens: int | None = None, **kwargs: Any) -> tuple[str, int]:
        if self.llm is not None or not self.base_url:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None, lambda: self._sync_in_process_generate(prompt, max_tokens=max_tokens, **kwargs)
            )

        if not self._use_completion_fallback:
            url = f"{self.base_url}/v1/chat/completions"
            payload = self._build_generate_chat_payload(prompt, max_tokens=max_tokens, **kwargs)
            resp = await self._apost_with_retry(url, json=payload)
            if resp.status_code == 404:
                self._use_completion_fallback = True
            else:
                resp.raise_for_status()
                return self._extract_chat_completion(resp.json())

        # Fallback to /completion
        url = f"{self.base_url}/completion"
        payload = self._build_generate_completion_payload(prompt, max_tokens=max_tokens, **kwargs)
        resp = await self._apost_with_retry(url, json=payload)
        resp.raise_for_status()
        return self._extract_raw_completion(resp.json())
