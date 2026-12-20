from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from logitgate.backends.base import (
    EXCLUDED_INTERNAL_KWARGS,
    GenerativeBackend,
    LogitBackend,
    _HTTPClientMixin,
    _response_detail,
    build_single_token_system_prompt,
    extract_openai_chat_content,
    extract_openai_chat_logprobs,
    translate_transport_errors,
)
from logitgate.debiasing.softmax import has_any_target_token
from logitgate.exceptions import (
    ConfigurationError,
    UnsupportedLogprobsError,
)

_MAX_GENERATION_TEMPERATURE = 2.0
_MIN_PRESENCE_PENALTY = -2.0
_MAX_PRESENCE_PENALTY = 2.0

# Constructor-level sampling kwargs: never legal per-call wire fields. A caller passing them
# per-call would otherwise get a bogus ``generation_temperature`` field on the /chat/completions
# payload while the real ``temperature`` knob silently stays at the configured default.
_GENERATION_CONSTRUCTOR_KWARGS: frozenset[str] = frozenset(
    {"generation_temperature", "generation_top_p", "generation_presence_penalty"}
)

# Sampling knobs that must never leak into first-token logprob probes: the probe is synced to
# greedy/deterministic settings and its wire payload must stay byte-identical regardless of
# per-call kwargs.
_GENERATION_SAMPLING_KNOB_KWARGS: frozenset[str] = _GENERATION_CONSTRUCTOR_KWARGS | frozenset(
    {"temperature", "top_p", "presence_penalty"}
)


@dataclass(frozen=True, slots=True)
class _TokenizePlan:
    """Lookup plan returned by `_prepare_tokenize_lookup`."""

    should_query: bool
    cached_bias: dict[str, int] | None = None
    cache_key: tuple[str, ...] = ()
    variants: tuple[str, ...] = ()
    urls: tuple[str, ...] = ()


class OpenAICompatBackend(_HTTPClientMixin, LogitBackend, GenerativeBackend):
    """
    OpenAI-compatible backend (vLLM, Groq, OpenRouter, Together, OpenAI)
    supporting first-token logprob extraction, persistent connection pooling,
    and generative reviews with reasoning trace suppression.

    `generate()` / `agenerate()` default to greedy decoding (``temperature=0.0``)
    for deterministic verdicts. For reasoning/thinking models (e.g. Qwen3/Qwen3.5
    with thinking enabled), greedy decoding frequently triggers infinite
    ``<think>`` repetition loops that exhaust ``max_tokens`` without emitting a
    verdict. Pass explicit sampling defaults (e.g. ``generation_temperature=0.6``,
    ``generation_top_p=0.95``, ``generation_presence_penalty=1.5``) to avoid this.
    These generative sampling params never touch first-token logprob probes
    (``query_top_logprobs`` / ``aquery_top_logprobs``), which always stay
    deterministic: per-call ``temperature`` / ``top_p`` / ``presence_penalty`` /
    ``generation_temperature`` / ``generation_top_p`` / ``generation_presence_penalty``
    kwargs are silently dropped from probe payloads (the probe payload is built from
    scratch with ``temperature=0.0``), so untrusted per-call sampling kwargs can never
    change a probe's wire payload.

    Validation bounds (applied to constructor defaults and per-call ``temperature`` /
    ``top_p`` / ``presence_penalty`` kwargs alike): ``temperature`` is ``[0.0, 2.0]``,
    ``top_p`` is ``(0.0, 1.0]``, and ``presence_penalty`` is ``[-2.0, 2.0]`` — the
    OpenAI-compatible provider-supported range; values outside it are rejected with
    ``ConfigurationError`` rather than failing later with an HTTP 400.
    """

    supports_logprobs: bool = True
    service_name = "OpenAI-compatible server"
    connect_hint = "Check base_url, and that the server is running (vLLM: `vllm serve <model>`)."

    def transport_hint(self, status_code: int, detail: str) -> str | None:
        if status_code in (401, 403):
            return "Set OPENAI_API_KEY or pass api_key= (vLLM: match its --api-key)."
        if status_code == 404:
            return f"Check that model '{self.model}' is served and base_url ends with /v1."
        if status_code == 400 and "logprobs" in detail.lower():
            return "This endpoint does not expose logprobs; LogitGate needs top_logprobs support."
        return None

    @staticmethod
    def _validate_sampling_value(
        name: str,
        value: float | None,
        *,
        minimum: float,
        maximum: float,
        allow_minimum: bool = True,
    ) -> float | None:
        """Validates a generative sampling parameter; returns the normalized float or None."""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigurationError(f"{name} must be a float, got {value!r}")
        try:
            normalized = float(value)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(f"{name} must be a float, got {value!r}") from exc
        if not math.isfinite(normalized):
            raise ConfigurationError(f"{name} must be finite, got {value!r}")
        lower_ok = normalized >= minimum if allow_minimum else normalized > minimum
        if not (lower_ok and normalized <= maximum):
            bound = f">= {minimum}" if allow_minimum else f"> {minimum}"
            raise ConfigurationError(
                f"{name} must be {bound} and <= {maximum}, got {value!r}"
            )
        return normalized

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        timeout: float = 30.0,
        logit_bias: dict[str, int | float] | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        *,
        suppress_thinking: bool = True,
        auto_logit_bias: bool = False,
        supports_logprobs: bool = True,
        max_retries: int = 2,
        retry_backoff_base: float = 0.25,
        retry_max_wait: float = 5.0,
        generation_temperature: float | None = None,
        generation_top_p: float | None = None,
        generation_presence_penalty: float | None = None,
    ) -> None:
        if not isinstance(suppress_thinking, bool):
            raise ConfigurationError(f"suppress_thinking must be a bool, got {suppress_thinking!r}")
        if not isinstance(auto_logit_bias, bool):
            raise ConfigurationError(f"auto_logit_bias must be a bool, got {auto_logit_bias!r}")
        if not isinstance(supports_logprobs, bool):
            raise ConfigurationError(f"supports_logprobs must be a bool, got {supports_logprobs!r}")
        self.generation_temperature = self._validate_sampling_value(
            "generation_temperature",
            generation_temperature,
            minimum=0.0,
            maximum=_MAX_GENERATION_TEMPERATURE,
        )
        self.generation_top_p = self._validate_sampling_value(
            "generation_top_p",
            generation_top_p,
            minimum=0.0,
            maximum=1.0,
            allow_minimum=False,
        )
        self.generation_presence_penalty = self._validate_sampling_value(
            "generation_presence_penalty",
            generation_presence_penalty,
            minimum=_MIN_PRESENCE_PENALTY,
            maximum=_MAX_PRESENCE_PENALTY,
        )
        self.supports_logprobs = supports_logprobs
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "sk-dummy")
        self.timeout = timeout
        self.logit_bias = logit_bias
        self.suppress_thinking = suppress_thinking
        self.auto_logit_bias = auto_logit_bias
        self._supports_reasoning_effort = True
        self._supports_chat_template_no_think = True
        self._use_chat_template_no_think = False
        self._auto_logit_bias_supported = True
        self._logit_bias_cache: dict[tuple[str, ...], dict[str, int]] = {}
        self._init_http_clients(
            client=client,
            async_client=async_client,
            max_retries=max_retries,
            retry_backoff_base=retry_backoff_base,
            retry_max_wait=retry_max_wait,
        )

    def __repr__(self) -> str:
        return f"OpenAICompatBackend(model='{self.model}', base_url='{self.base_url}')"

    def backend_spec(self) -> str:
        host = self.base_url.replace("https://", "").replace("http://", "").rstrip("/")
        scheme = "openai" if self.base_url.startswith("https://") else "vllm"
        if scheme == "openai" and host == "api.openai.com/v1":
            base = f"openai://{self.model}" if self.model else "openai://api.openai.com/v1"
        else:
            base = f"{scheme}://{host}/{self.model}" if self.model else f"{scheme}://{host}"
        query_parts = []
        if self.generation_temperature is not None:
            query_parts.append(f"generation_temperature={self.generation_temperature!r}")
        if self.generation_top_p is not None:
            query_parts.append(f"generation_top_p={self.generation_top_p!r}")
        if self.generation_presence_penalty is not None:
            query_parts.append(f"generation_presence_penalty={self.generation_presence_penalty!r}")
        if query_parts:
            base = f"{base}?{'&'.join(query_parts)}"
        return base

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _assert_logprobs_supported(self) -> None:
        if not self.supports_logprobs:
            raise UnsupportedLogprobsError(
                f"{self.service_name} at {self.base_url} is configured with supports_logprobs=False"
            )

    def _raise_if_response_missing_logprobs(self, resp_data: Any) -> None:
        if (
            isinstance(resp_data, dict)
            and isinstance(resp_data.get("choices"), list)
            and resp_data["choices"]
            and isinstance(resp_data["choices"][0], dict)
            and resp_data["choices"][0].get("logprobs") in (None, {})
        ):
            raise UnsupportedLogprobsError(
                f"{self.service_name} at {self.base_url} returned response with "
                f"logprobs={resp_data['choices'][0].get('logprobs')!r}"
            )

    def build_query_payload(
        self,
        prompt: str,
        top_k: int = 10,
        allowed_tokens: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        system_prompt, effective_top_k, _ = build_single_token_system_prompt(
            allowed_tokens, top_k, max_top_k=20
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": effective_top_k,
        }
        if self.suppress_thinking:
            if self._supports_reasoning_effort and "reasoning_effort" not in kwargs:
                payload["reasoning_effort"] = "none"
            if self._use_chat_template_no_think and "chat_template_kwargs" not in kwargs:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
        logit_bias = kwargs.get("logit_bias", self.logit_bias)
        if logit_bias is not None:
            payload["logit_bias"] = logit_bias
        for k, v in kwargs.items():
            if (
                k not in payload
                and k != "logit_bias"
                and k not in EXCLUDED_INTERNAL_KWARGS
                and k not in _GENERATION_SAMPLING_KNOB_KWARGS
            ):
                payload[k] = v
        return payload

    def _build_generate_payload(
        self,
        prompt: str,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": (
                self.generation_temperature if self.generation_temperature is not None else 0.0
            ),
        }
        if self.generation_top_p is not None:
            payload["top_p"] = self.generation_top_p
        if self.generation_presence_penalty is not None:
            payload["presence_penalty"] = self.generation_presence_penalty
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        constructor_leak = _GENERATION_CONSTRUCTOR_KWARGS & kwargs.keys()
        if constructor_leak:
            names = ", ".join(sorted(constructor_leak))
            raise ConfigurationError(
                f"Per-call generate() kwargs may not use the constructor-level sampling param names "
                f"{names}; pass temperature / top_p / presence_penalty instead"
            )
        filtered_kwargs = {k: v for k, v in kwargs.items() if k not in EXCLUDED_INTERNAL_KWARGS}
        for key, minimum, maximum, allow_minimum in (
            ("temperature", 0.0, _MAX_GENERATION_TEMPERATURE, True),
            ("top_p", 0.0, 1.0, False),
            ("presence_penalty", _MIN_PRESENCE_PENALTY, _MAX_PRESENCE_PENALTY, True),
        ):
            if key in filtered_kwargs:
                normalized = self._validate_sampling_value(
                    key,
                    filtered_kwargs[key],
                    minimum=minimum,
                    maximum=maximum,
                    allow_minimum=allow_minimum,
                )
                if normalized is None:
                    # Explicit per-call None means "absent": the configured default (or the
                    # 0.0 greedy fallback) stays in the payload; never emit a JSON null.
                    del filtered_kwargs[key]
                else:
                    filtered_kwargs[key] = normalized
        payload.update(filtered_kwargs)
        return payload

    @staticmethod
    def _is_thinking_prefill_trap(lps: list[dict[str, Any]], allowed_tokens: list[str] | None) -> bool:
        if not lps:
            return True
        if allowed_tokens:
            clean_tokens = [t.strip() for t in allowed_tokens if isinstance(t, str) and t.strip()]
            if clean_tokens and not has_any_target_token(lps, clean_tokens):
                top_tok = str(lps[0].get("token") or "").strip().lower()
                if (
                    top_tok in ("", "<think>", "thought", "<|thought|>", "<seed:think>", "[think]", "<reasoning>")
                    or top_tok.startswith("<think")
                ):
                    return True
        return False

    def _tokenize_payloads(self, variant: str, mode: str | None = None) -> list[tuple[str, dict[str, Any]]]:
        candidates: list[tuple[str, dict[str, Any]]] = [
            ("vllm", {"model": self.model, "prompt": variant, "add_special_tokens": False}),
            ("llamacpp", {"content": variant, "add_special": False}),
        ]
        if mode is not None:
            return [(m, p) for m, p in candidates if m == mode]
        return candidates

    def _tokenize_urls(self) -> list[str]:
        urls = [f"{self.base_url}/tokenize"]
        if self.base_url.endswith("/v1"):
            root = self.base_url[:-3].rstrip("/")
            if root:
                urls.append(f"{root}/tokenize")
        return urls

    @staticmethod
    def _token_variants(allowed_tokens: list[str]) -> tuple[tuple[str, ...], list[str]]:
        clean = [t.strip() for t in allowed_tokens if isinstance(t, str) and t.strip()]
        seen: set[str] = set()
        variants: list[str] = []
        for tok in clean:
            for cand in (tok, tok.lower(), tok.upper(), f" {tok}", f" {tok.lower()}", f" {tok.upper()}"):
                if cand not in seen:
                    seen.add(cand)
                    variants.append(cand)
        return tuple(clean), variants

    def _prepare_tokenize_lookup(self, allowed_tokens: list[str] | None) -> _TokenizePlan:
        """Builds a lookup plan for resolving auto_logit_bias token IDs."""
        if not self.auto_logit_bias or not self._auto_logit_bias_supported or not allowed_tokens:
            return _TokenizePlan(should_query=False)
        cache_key, variants = self._token_variants(allowed_tokens)
        if not cache_key:
            return _TokenizePlan(should_query=False)
        with self._http_lock:
            cached = self._logit_bias_cache.get(cache_key)
        if cached is not None:
            return _TokenizePlan(should_query=False, cached_bias=cached, cache_key=cache_key)
        return _TokenizePlan(
            should_query=True,
            cache_key=cache_key,
            variants=tuple(variants),
            urls=tuple(self._tokenize_urls()),
        )

    @staticmethod
    def _parse_tokenize_response(resp: httpx.Response) -> tuple[bool, int | None]:
        """Returns (matched, single_token_id_or_none) for a /tokenize HTTP response."""
        if resp.status_code != 200:
            return False, None
        try:
            body = resp.json()
        except ValueError:
            return False, None
        if not isinstance(body, dict) or not isinstance(body.get("tokens"), list):
            return False, None
        toks = body["tokens"]
        if not toks:
            return False, None
        if len(toks) == 1 and isinstance(toks[0], int) and not isinstance(toks[0], bool):
            return True, toks[0]
        return True, None

    def _finalize_logit_bias(
        self, cache_key: tuple[str, ...], token_ids: set[int]
    ) -> dict[str, int] | None:
        if not token_ids:
            self._auto_logit_bias_supported = False
            return None
        bias_map = {str(tid): 100 for tid in sorted(token_ids)}
        with self._http_lock:
            self._logit_bias_cache[cache_key] = bias_map
        return bias_map

    def _resolve_auto_logit_bias_sync(self, allowed_tokens: list[str] | None) -> dict[str, int] | None:
        plan = self._prepare_tokenize_lookup(allowed_tokens)
        if not plan.should_query:
            return plan.cached_bias
        token_ids: set[int] = set()
        working_url: str | None = None
        working_mode: str | None = None
        for variant in plan.variants:
            req_urls: Sequence[str] = (working_url,) if working_url is not None else plan.urls
            req_payloads = self._tokenize_payloads(variant, mode=working_mode)
            matched = False
            for url in req_urls:
                for mode, req_payload in req_payloads:
                    try:
                        resp = self.client.post(url, json=req_payload, headers=self._headers())
                    except httpx.HTTPError:
                        continue
                    ok, tid = self._parse_tokenize_response(resp)
                    if ok:
                        working_url = url
                        working_mode = mode
                        matched = True
                        if tid is not None:
                            token_ids.add(tid)
                        break
                if matched:
                    break
            if not matched:
                self._auto_logit_bias_supported = False
                return None
        return self._finalize_logit_bias(plan.cache_key, token_ids)

    async def _resolve_auto_logit_bias_async(self, allowed_tokens: list[str] | None) -> dict[str, int] | None:
        plan = self._prepare_tokenize_lookup(allowed_tokens)
        if not plan.should_query:
            return plan.cached_bias
        token_ids: set[int] = set()
        working_url: str | None = None
        working_mode: str | None = None
        for variant in plan.variants:
            req_urls: Sequence[str] = (working_url,) if working_url is not None else plan.urls
            req_payloads = self._tokenize_payloads(variant, mode=working_mode)
            matched = False
            for url in req_urls:
                for mode, req_payload in req_payloads:
                    try:
                        resp = await self.async_client.post(url, json=req_payload, headers=self._headers())
                    except httpx.HTTPError:
                        continue
                    ok, tid = self._parse_tokenize_response(resp)
                    if ok:
                        working_url = url
                        working_mode = mode
                        matched = True
                        if tid is not None:
                            token_ids.add(tid)
                        break
                if matched:
                    break
            if not matched:
                self._auto_logit_bias_supported = False
                return None
        return self._finalize_logit_bias(plan.cache_key, token_ids)

    def _build_chat_template_fallback_payload(
        self, payload: dict[str, Any], lps: list[dict[str, Any]], allowed_tokens: list[str] | None, kwargs: dict[str, Any]
    ) -> dict[str, Any] | None:
        if not (
            self.suppress_thinking
            and self._supports_chat_template_no_think
            and not self._use_chat_template_no_think
            and "chat_template_kwargs" not in kwargs
            and self._is_thinking_prefill_trap(lps, allowed_tokens)
        ):
            return None
        fb_payload = dict(payload)
        fb_payload["chat_template_kwargs"] = {"enable_thinking": False}
        if "reasoning_effort" in fb_payload and "reasoning_effort" not in kwargs:
            fb_payload.pop("reasoning_effort", None)
        return fb_payload

    def _handle_chat_template_fallback_response(
        self, resp_fb: httpx.Response, allowed_tokens: list[str] | None
    ) -> list[dict[str, Any]] | None:
        if resp_fb.status_code == 200:
            lps_fb = self._extract_top_logprobs_from_response(resp_fb.json())
            if lps_fb and not self._is_thinking_prefill_trap(lps_fb, allowed_tokens):
                self._use_chat_template_no_think = True
                self._supports_reasoning_effort = False
                return lps_fb
        self._supports_chat_template_no_think = False
        return None

    def _extract_top_logprobs_from_response(self, data: dict[str, Any]) -> list[dict[str, Any]]:
        return extract_openai_chat_logprobs(
            data,
            source_label=f"{self.service_name} at {self.base_url}",
            require_token_key=False,
            allow_legacy_top_logprobs=False,
        )

    @staticmethod
    def _extract_chat_completion(data: Any) -> tuple[str, int]:
        return extract_openai_chat_content(data, source_label="OpenAI-compatible server")

    @translate_transport_errors
    def query_top_logprobs(
        self,
        prompt: str,
        top_k: int = 10,
        allowed_tokens: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        self._assert_logprobs_supported()
        url = f"{self.base_url}/chat/completions"
        payload = self.build_query_payload(
            prompt, top_k=top_k, allowed_tokens=allowed_tokens, **kwargs
        )
        if "logit_bias" not in payload:
            auto_bias = self._resolve_auto_logit_bias_sync(allowed_tokens)
            if auto_bias:
                payload["logit_bias"] = auto_bias
        resp = self._post_with_retry(url, json=payload, headers=self._headers())
        if resp.status_code in (400, 422):
            detail = _response_detail(resp)
            detail_lower = detail.lower()
            if "logprobs" in detail_lower or "top_logprobs" in detail_lower:
                raise UnsupportedLogprobsError(
                    f"{self.service_name} at {self.base_url} does not support logprobs: HTTP {resp.status_code} {detail}"
                )
            if "reasoning_effort" in payload and "reasoning_effort" not in kwargs:
                self._supports_reasoning_effort = False
                payload.pop("reasoning_effort", None)
                resp = self._post_with_retry(url, json=payload, headers=self._headers())
        resp.raise_for_status()
        resp_data = resp.json()
        self._raise_if_response_missing_logprobs(resp_data)
        lps = self._extract_top_logprobs_from_response(resp_data)
        fb_payload = self._build_chat_template_fallback_payload(payload, lps, allowed_tokens, kwargs)
        if fb_payload is not None:
            resp_fb = self._post_with_retry(url, json=fb_payload, headers=self._headers())
            lps_fb = self._handle_chat_template_fallback_response(resp_fb, allowed_tokens)
            if lps_fb is not None:
                return lps_fb
        return lps

    @translate_transport_errors
    async def aquery_top_logprobs(
        self,
        prompt: str,
        top_k: int = 10,
        allowed_tokens: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        self._assert_logprobs_supported()
        url = f"{self.base_url}/chat/completions"
        payload = self.build_query_payload(
            prompt, top_k=top_k, allowed_tokens=allowed_tokens, **kwargs
        )
        if "logit_bias" not in payload:
            auto_bias = await self._resolve_auto_logit_bias_async(allowed_tokens)
            if auto_bias:
                payload["logit_bias"] = auto_bias
        resp = await self._apost_with_retry(url, json=payload, headers=self._headers())
        if resp.status_code in (400, 422):
            detail = _response_detail(resp)
            detail_lower = detail.lower()
            if "logprobs" in detail_lower or "top_logprobs" in detail_lower:
                raise UnsupportedLogprobsError(
                    f"{self.service_name} at {self.base_url} does not support logprobs: HTTP {resp.status_code} {detail}"
                )
            if "reasoning_effort" in payload and "reasoning_effort" not in kwargs:
                self._supports_reasoning_effort = False
                payload.pop("reasoning_effort", None)
                resp = await self._apost_with_retry(url, json=payload, headers=self._headers())
        resp.raise_for_status()
        resp_data = resp.json()
        self._raise_if_response_missing_logprobs(resp_data)
        lps = self._extract_top_logprobs_from_response(resp_data)
        fb_payload = self._build_chat_template_fallback_payload(payload, lps, allowed_tokens, kwargs)
        if fb_payload is not None:
            resp_fb = await self._apost_with_retry(url, json=fb_payload, headers=self._headers())
            lps_fb = self._handle_chat_template_fallback_response(resp_fb, allowed_tokens)
            if lps_fb is not None:
                return lps_fb
        return lps

    @translate_transport_errors
    def generate(self, prompt: str, max_tokens: int | None = None, **kwargs: Any) -> tuple[str, int]:
        url = f"{self.base_url}/chat/completions"
        payload = self._build_generate_payload(prompt, max_tokens=max_tokens, **kwargs)
        resp = self._post_with_retry(url, json=payload, headers=self._headers())
        resp.raise_for_status()
        return self._extract_chat_completion(resp.json())

    @translate_transport_errors
    async def agenerate(self, prompt: str, max_tokens: int | None = None, **kwargs: Any) -> tuple[str, int]:
        url = f"{self.base_url}/chat/completions"
        payload = self._build_generate_payload(prompt, max_tokens=max_tokens, **kwargs)
        resp = await self._apost_with_retry(url, json=payload, headers=self._headers())
        resp.raise_for_status()
        return self._extract_chat_completion(resp.json())
