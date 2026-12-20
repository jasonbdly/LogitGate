from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from logitgate.backends.openai_compat import OpenAICompatBackend
from logitgate.exceptions import ConfigurationError


def _mock_client(capture: list[dict[str, Any]]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        capture.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "verdict"}}],
                "usage": {"completion_tokens": 12},
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def _mock_async_client(capture: list[dict[str, Any]]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        capture.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "verdict"}}],
                "usage": {"completion_tokens": 12},
            },
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_default_sampling_is_greedy_and_unset_params_absent() -> None:
    b = OpenAICompatBackend(model="gpt-4o-mini")
    payload = b._build_generate_payload("prompt", max_tokens=50)
    assert payload["temperature"] == 0.0
    assert "top_p" not in payload
    assert "presence_penalty" not in payload
    assert payload["max_tokens"] == 50


def test_thinking_model_sampling_params_applied_to_payload() -> None:
    b = OpenAICompatBackend(
        model="qwen3.5",
        generation_temperature=0.6,
        generation_top_p=0.95,
        generation_presence_penalty=1.5,
    )
    payload = b._build_generate_payload("prompt", max_tokens=100)
    assert payload["temperature"] == pytest.approx(0.6)
    assert payload["top_p"] == pytest.approx(0.95)
    assert payload["presence_penalty"] == pytest.approx(1.5)
    assert payload["max_tokens"] == 100


def test_generation_defaults_accept_int_values() -> None:
    b = OpenAICompatBackend(generation_temperature=1, generation_top_p=1, generation_presence_penalty=0)
    payload = b._build_generate_payload("prompt")
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 1.0
    assert payload["presence_penalty"] == 0.0


def test_per_call_kwargs_override_configured_sampling() -> None:
    b = OpenAICompatBackend(generation_temperature=0.6, generation_presence_penalty=1.5)
    payload = b._build_generate_payload("prompt", temperature=0.9, top_p=0.5)
    assert payload["temperature"] == pytest.approx(0.9)
    assert payload["presence_penalty"] == pytest.approx(1.5)
    assert payload["top_p"] == pytest.approx(0.5)


def test_internal_kwargs_excluded_and_per_call_generate_async_parity() -> None:
    capture: list[dict[str, Any]] = []
    b = OpenAICompatBackend(
        client=_mock_client(capture),
        async_client=_mock_async_client(capture),
        generation_temperature=0.6,
        generation_top_p=0.95,
        generation_presence_penalty=1.5,
    )
    text, tokens = b.generate("prompt", max_tokens=42, cache="ignored")
    assert text == "verdict"
    assert tokens == 12
    assert capture[0]["temperature"] == pytest.approx(0.6)
    assert capture[0]["top_p"] == pytest.approx(0.95)
    assert capture[0]["presence_penalty"] == pytest.approx(1.5)
    assert "cache" not in capture[0]

    capture.clear()
    text_async, tokens_async = asyncio.run(b.agenerate("prompt", max_tokens=42))
    assert text_async == "verdict"
    assert tokens_async == 12
    assert capture[0]["temperature"] == pytest.approx(0.6)
    assert capture[0]["top_p"] == pytest.approx(0.95)
    assert capture[0]["presence_penalty"] == pytest.approx(1.5)


def test_logprob_queries_remain_deterministic_with_sampling_configured() -> None:
    b = OpenAICompatBackend(
        generation_temperature=0.6,
        generation_top_p=0.95,
        generation_presence_penalty=1.5,
    )
    query_payload = b.build_query_payload("prompt", top_k=5)
    assert query_payload["temperature"] == 0.0
    assert "top_p" not in query_payload
    assert "presence_penalty" not in query_payload


@pytest.mark.parametrize(
    "kwargs",
    [
        {"generation_temperature": True},
        {"generation_temperature": "0.6"},
        {"generation_temperature": float("nan")},
        {"generation_temperature": float("inf")},
        {"generation_temperature": -0.1},
        {"generation_temperature": 2.1},
        {"generation_top_p": True},
        {"generation_top_p": 0.0},
        {"generation_top_p": 1.5},
        {"generation_top_p": float("nan")},
        {"generation_presence_penalty": float("inf")},
        {"generation_presence_penalty": float("nan")},
        {"generation_presence_penalty": -2.1},
        {"generation_presence_penalty": 2.1},
        {"generation_presence_penalty": "1.5"},
        {"generation_presence_penalty": True},
        {"generation_top_p": float("inf")},
        {"generation_top_p": "0.95"},
    ],
)
def test_invalid_sampling_config_raises_configuration_error(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ConfigurationError):
        OpenAICompatBackend(**kwargs)


def test_valid_boundary_sampling_values_accepted() -> None:
    b = OpenAICompatBackend(
        generation_temperature=0.0,
        generation_top_p=1.0,
        generation_presence_penalty=-2.0,
    )
    assert b.generation_temperature == 0.0
    assert b.generation_top_p == 1.0
    assert b.generation_presence_penalty == -2.0
    b_hi = OpenAICompatBackend(
        generation_temperature=2.0,
        generation_presence_penalty=2.0,
    )
    assert b_hi.generation_temperature == 2.0
    assert b_hi.generation_presence_penalty == 2.0


def test_sampling_params_serialized_in_backend_spec() -> None:
    from logitgate.backends.base import infer_backend_spec

    greedy = OpenAICompatBackend(model="qwen3.5")
    thinking = OpenAICompatBackend(
        model="qwen3.5",
        generation_temperature=0.6,
        generation_top_p=0.95,
        generation_presence_penalty=1.5,
    )
    greedy_spec = infer_backend_spec(greedy)
    thinking_spec = infer_backend_spec(thinking)
    assert greedy_spec == "openai://qwen3.5"
    assert thinking_spec != greedy_spec
    assert "generation_temperature=0.6" in thinking_spec
    assert "generation_top_p=0.95" in thinking_spec
    assert "generation_presence_penalty=1.5" in thinking_spec


def test_backend_spec_round_trip_reconstructs_sampling_params() -> None:
    from logitgate.backends.base import infer_backend_spec, resolve_generative_backend

    thinking = OpenAICompatBackend(
        model="qwen3.5",
        generation_temperature=0.6,
        generation_top_p=0.95,
        generation_presence_penalty=1.5,
    )
    spec = infer_backend_spec(thinking)
    rebuilt = resolve_generative_backend(spec)
    assert isinstance(rebuilt, OpenAICompatBackend)
    assert rebuilt.generation_temperature == pytest.approx(0.6)
    assert rebuilt.generation_top_p == pytest.approx(0.95)
    assert rebuilt.generation_presence_penalty == pytest.approx(1.5)

    greedy_spec = infer_backend_spec(OpenAICompatBackend(model="qwen3.5"))
    rebuilt_greedy = resolve_generative_backend(greedy_spec)
    assert isinstance(rebuilt_greedy, OpenAICompatBackend)
    assert rebuilt_greedy.generation_temperature is None
    assert rebuilt_greedy.generation_top_p is None
    assert rebuilt_greedy.generation_presence_penalty is None


def test_spec_round_trip_preserves_vllm_base_url() -> None:
    from logitgate.backends.base import infer_backend_spec, resolve_generative_backend

    backend = OpenAICompatBackend(
        base_url="http://localhost:8000/v1",
        model="Qwen/Qwen2.5-7B-Instruct",
        generation_temperature=0.6,
        generation_presence_penalty=1.5,
    )
    spec = infer_backend_spec(backend)
    rebuilt = resolve_generative_backend(spec)
    assert isinstance(rebuilt, OpenAICompatBackend)
    assert rebuilt.base_url == "http://localhost:8000/v1"
    assert rebuilt.model == "Qwen/Qwen2.5-7B-Instruct"
    assert rebuilt.generation_temperature == pytest.approx(0.6)
    assert rebuilt.generation_presence_penalty == pytest.approx(1.5)
    assert rebuilt.generation_top_p is None


def test_spec_with_malformed_sampling_param_raises_configuration_error() -> None:
    from logitgate.backends.base import resolve_generative_backend

    with pytest.raises(ConfigurationError):
        resolve_generative_backend("openai://qwen3.5?generation_temperature=not-a-float")


def test_gate_cache_fingerprint_differs_across_sampling_configs() -> None:
    from logitgate.cache import gate_cache_fingerprint
    from logitgate.gates.judge_gate import JudgeGate

    greedy_gate = JudgeGate(
        rubric="Does the artifact pass?",
        backend=OpenAICompatBackend(model="qwen3.5"),
        save_on_fail=False,
    )
    thinking_gate = JudgeGate(
        rubric="Does the artifact pass?",
        backend=OpenAICompatBackend(
            model="qwen3.5",
            generation_temperature=0.6,
            generation_top_p=0.95,
            generation_presence_penalty=1.5,
        ),
        save_on_fail=False,
    )
    try:
        fp_greedy = gate_cache_fingerprint(greedy_gate)
        fp_thinking = gate_cache_fingerprint(thinking_gate)
        assert fp_greedy != fp_thinking
        assert fp_greedy["backend"]["spec"] != fp_thinking["backend"]["spec"]
        assert fp_greedy["replay"] != fp_thinking["replay"]
    finally:
        greedy_gate.backend.close()
        thinking_gate.backend.close()


def test_per_call_sampling_kwargs_validated_fail_closed() -> None:
    b = OpenAICompatBackend(model="qwen3.5")
    with pytest.raises(ConfigurationError):
        b._build_generate_payload("prompt", temperature=99.0)
    with pytest.raises(ConfigurationError):
        b._build_generate_payload("prompt", top_p=0.0)
    with pytest.raises(ConfigurationError):
        b._build_generate_payload("prompt", presence_penalty=3.0)
    with pytest.raises(ConfigurationError):
        b._build_generate_payload("prompt", temperature=float("nan"))
    with pytest.raises(ConfigurationError):
        b._build_generate_payload("prompt", presence_penalty=True)
    with pytest.raises(ConfigurationError):
        b._build_generate_payload("prompt", presence_penalty="1.5")


def test_per_call_sampling_kwargs_normalized_on_valid_values() -> None:
    b = OpenAICompatBackend(model="qwen3.5")
    payload = b._build_generate_payload("prompt", temperature=1, top_p=1, presence_penalty=0)
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 1.0
    assert payload["presence_penalty"] == 0.0


def test_per_call_judge_gate_sampling_over_constructor_defaults_kept() -> None:
    from logitgate.gates.judge_gate import JudgeGate

    gate = JudgeGate(
        rubric="Rubric?",
        backend=OpenAICompatBackend(
            model="qwen3.5",
            generation_temperature=0.6,
            generation_presence_penalty=1.5,
        ),
        save_on_fail=False,
    )
    try:
        assert isinstance(gate.backend, OpenAICompatBackend)
        assert gate.backend.generation_temperature == pytest.approx(0.6)
        assert gate.backend.generation_presence_penalty == pytest.approx(1.5)
    finally:
        gate.backend.close()


def test_per_call_constructor_level_generation_names_raise_configuration_error() -> None:
    b = OpenAICompatBackend(model="qwen3.5")
    with pytest.raises(ConfigurationError, match="constructor-level"):
        b._build_generate_payload("prompt", generation_temperature=0.9)
    with pytest.raises(ConfigurationError, match="constructor-level"):
        b._build_generate_payload("prompt", generation_top_p=0.9)
    with pytest.raises(ConfigurationError, match="constructor-level"):
        b._build_generate_payload("prompt", generation_presence_penalty=1.5)

    # Public sync/async paths must raise before touching the wire.
    with pytest.raises(ConfigurationError, match="constructor-level"):
        b.generate("prompt", generation_temperature=0.9)
    with pytest.raises(ConfigurationError, match="constructor-level"):
        asyncio.run(b.agenerate("prompt", generation_presence_penalty=1.5))


def test_per_call_none_sampling_values_mean_absent_not_null() -> None:
    b = OpenAICompatBackend(
        generation_temperature=0.6,
        generation_top_p=0.95,
        generation_presence_penalty=1.5,
    )
    payload = b._build_generate_payload(
        "prompt", temperature=None, top_p=None, presence_penalty=None
    )
    assert payload["temperature"] == pytest.approx(0.6)
    assert payload["top_p"] == pytest.approx(0.95)
    assert payload["presence_penalty"] == pytest.approx(1.5)

    # Greedy default backend: explicit None must not emit a JSON null.
    greedy = OpenAICompatBackend(model="qwen3.5")
    payload_greedy = greedy._build_generate_payload(
        "prompt", temperature=None, top_p=None, presence_penalty=None
    )
    assert payload_greedy["temperature"] == 0.0
    assert "top_p" not in payload_greedy
    assert "presence_penalty" not in payload_greedy


def test_probe_payload_drops_per_call_sampling_knobs() -> None:
    b = OpenAICompatBackend(
        generation_temperature=0.6,
        generation_top_p=0.95,
        generation_presence_penalty=1.5,
    )
    payload = b.build_query_payload(
        "prompt",
        top_k=5,
        temperature=0.9,
        top_p=0.9,
        presence_penalty=1.5,
        generation_temperature=0.9,
        generation_top_p=0.9,
        generation_presence_penalty=1.5,
    )
    assert payload["temperature"] == 0.0
    assert "top_p" not in payload
    assert "presence_penalty" not in payload
    assert "generation_temperature" not in payload
    assert "generation_top_p" not in payload
    assert "generation_presence_penalty" not in payload


def test_snapshot_replay_end_to_end_preserves_sampling_params(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercises the full snapshot -> replay path: gate_config spec retention + _build_judge_replay."""
    from logitgate.gates.judge_gate import JudgeGate
    from logitgate.models import DecisionStatus, Verdict
    from logitgate.snapshot import VerdictSnapshot

    gate = JudgeGate(
        rubric="Does the artifact pass?",
        backend=OpenAICompatBackend(
            model="qwen3.5",
            generation_temperature=0.6,
            generation_top_p=0.95,
            generation_presence_penalty=1.5,
        ),
        symmetric_debiasing=False,
        save_on_fail=False,
    )
    captured: list[OpenAICompatBackend] = []

    def _fake_generate(
        self: OpenAICompatBackend,
        prompt: str,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> tuple[str, int]:
        captured.append(self)
        return "[VERDICT: PASS] Looks good.", 12

    monkeypatch.setattr(OpenAICompatBackend, "generate", _fake_generate)

    snapshot = VerdictSnapshot.from_verdict(
        verdict=Verdict(
            passed=False,
            status=DecisionStatus.FAILED,
            triggered_layer="JudgeGate",
            total_latency_ms=1.0,
        ),
        rubric="Does the artifact pass?",
        candidate="some artifact",
        gate_config=gate.replay_config(),
    )

    replayed = snapshot.replay()

    assert captured, "replay() must reach the reconstructed gate's generate()"
    replayed_backend = captured[0]
    assert isinstance(replayed_backend, OpenAICompatBackend)
    assert replayed_backend.generation_temperature == pytest.approx(0.6)
    assert replayed_backend.generation_top_p == pytest.approx(0.95)
    assert replayed_backend.generation_presence_penalty == pytest.approx(1.5)
    assert replayed.passed is True
