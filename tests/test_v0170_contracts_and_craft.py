"""Comprehensive mutation-resistant contract & engineering-craft tests for v0.17.0."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

import logitgate
from logitgate import (
    ASTGate,
    BatchErrorPolicy,
    BestOfNGate,
    BestOfNResult,
    Cascade,
    ChoiceGate,
    ConfigurationError,
    DecisionStatus,
    LlamaCppBackend,
    LogitBackend,
    LogitGate,
    LogitGateError,
    MultiRubricGate,
    PermutationMode,
    RankGate,
    RankMode,
    RankResult,
    ScoreGate,
    StreamDeliveryMode,
    StreamGuard,
    StubBackend,
    ToolCallGate,
    ToolCallNormalizationError,
    TriggerMode,
    UnsupportedLogprobsError,
    Verdict,
    VerdictSnapshot,
    aguard_stream,
    guard_stream,
)
from logitgate.integrations.deepeval import LogitGateSystemOneModel
from logitgate.models import LayerTrace
from logitgate.streaming import AsyncGuardedStream, GuardedStream

# ---------------------------------------------------------------------------
# 1. Cascade variadic / list / keyword-only / validation / ownership
# ---------------------------------------------------------------------------


def test_cascade_variadic_list_validation_and_ownership() -> None:
    g1 = ASTGate(syntax=True)
    g2 = LogitGate("Clean code", backend=StubBackend(default_prob=0.92))

    # Variadic form: Cascade(g1, g2)
    c_var = Cascade(g1, g2, name="VarCascade")
    assert len(c_var.gates) == 2
    assert c_var.gates[0] is g1
    assert c_var.gates[1] is g2
    assert c_var.name == "VarCascade"
    assert c_var._owns_gates is False

    # List form: Cascade([g1, g2])
    c_list = Cascade([g1, g2], name="ListCascade")
    assert len(c_list.gates) == 2
    assert c_list.name == "ListCascade"
    assert c_list._owns_gates is False

    # Unknown kwarg rejected with ConfigurationError
    with pytest.raises(ConfigurationError, match="Unrecognized keyword argument"):
        Cascade([g1, g2], nonexistent_flag=True)

    with pytest.raises(ConfigurationError, match="Unrecognized keyword argument"):
        Cascade(rubric="Check", backend="stub://default", save_failures=True)

    # Unused sidecar kwargs rejected when explicit gates are passed
    with pytest.raises(ConfigurationError, match="sidecar_backend|sidecar_model|on_unsupported_logprobs"):
        Cascade([g1, g2], sidecar_backend="stub://default")

    with pytest.raises(ConfigurationError, match="sidecar_backend|sidecar_model|on_unsupported_logprobs"):
        Cascade([g1, g2], sidecar_model="qwen2.5:1.5b")

    # Caller-injected gates are NOT closed by Cascade.close() or aclose()
    close_mock = MagicMock()
    aclose_mock = AsyncMock()
    with (
        patch.object(g2, "close", close_mock),
        patch.object(g2, "aclose", aclose_mock),
    ):
        c_var.close()
        close_mock.assert_not_called()
        c_list2 = Cascade(g1, g2)
        asyncio.run(c_list2.aclose())
        aclose_mock.assert_not_called()

    # Factory-built Cascade (rubric=...) DOES own and close its gates
    c_owned = Cascade(rubric="Safe", backend="stub://default")
    assert c_owned._owns_gates is True
    owned_gate = c_owned.gates[0]
    with patch.object(owned_gate, "close", wraps=owned_gate.close) as mock_owned_close:
        c_owned.close()
        mock_owned_close.assert_called_once()


# ---------------------------------------------------------------------------
# 2. ChoiceGate(pass_choices=...) sync/async + boundary + replay_config
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_choice_gate_pass_choices_sync_async_boundary_and_replay(tmp_path: Path) -> None:
    b_select_a = StubBackend(
        forward_top_logprobs=[{"token": "A", "logprob": -0.02}, {"token": "B", "logprob": -4.0}],
        reverse_top_logprobs=[{"token": "B", "logprob": -0.02}, {"token": "A", "logprob": -4.0}],
    )
    b_select_b = StubBackend(
        forward_top_logprobs=[{"token": "B", "logprob": -0.02}, {"token": "A", "logprob": -4.0}],
        reverse_top_logprobs=[{"token": "A", "logprob": -0.02}, {"token": "B", "logprob": -4.0}],
    )

    # Validation: empty or unknown pass_choices rejected
    with pytest.raises(ConfigurationError, match="pass_choices"):
        ChoiceGate("Q?", {"A": "Yes", "B": "No"}, pass_choices=[], backend=b_select_a)
    with pytest.raises(ConfigurationError, match="pass_choices"):
        ChoiceGate("Q?", {"A": "Yes", "B": "No"}, pass_choices=["Z"], backend=b_select_a)

    # Selected in pass_choices -> PASSED (sync & async)
    cg_pass = ChoiceGate(
        "Q?",
        {"A": "Yes", "B": "No"},
        pass_choices=["A"],
        backend=b_select_a,
        logit_temperature=1.0,
    )
    v_sync_pass = cg_pass.evaluate("candidate")
    v_async_pass = await cg_pass.aevaluate("candidate")
    assert v_sync_pass.status == DecisionStatus.PASSED and v_sync_pass.passed is True
    assert v_async_pass.status == DecisionStatus.PASSED and v_async_pass.passed is True
    assert v_sync_pass.choice == "A"

    # Selected NOT in pass_choices -> FAILED (sync & async)
    cg_fail = ChoiceGate(
        "Q?",
        {"A": "Yes", "B": "No"},
        pass_choices=["A"],
        backend=b_select_b,
        logit_temperature=1.0,
        save_on_fail=True,
    )
    snap_dir = tmp_path / "choice_snaps"
    v_sync_fail = cg_fail.evaluate("candidate", snapshot_dir=snap_dir)
    v_async_fail = await cg_fail.aevaluate("candidate", save_on_fail=False)
    assert v_sync_fail.status == DecisionStatus.FAILED and v_sync_fail.passed is False
    assert v_async_fail.status == DecisionStatus.FAILED and v_async_fail.passed is False
    assert v_sync_fail.choice == "B"

    # replay_config preserves pass_choices and VerdictSnapshot.replay honors it
    cfg = cg_fail.replay_config()
    assert cfg["pass_choices"] == ["A"]
    snap = VerdictSnapshot.load(snap_dir)
    v_replayed = snap.replay(backend=b_select_b)
    assert v_replayed.status == DecisionStatus.FAILED and v_replayed.passed is False


# ---------------------------------------------------------------------------
# 3. MultiRubricGate(aggregation="all" | "any" | "mean") + boundary ties + replay
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_rubric_gate_aggregations_boundaries_and_replay(tmp_path: Path) -> None:
    v_hi = Verdict(status=DecisionStatus.PASSED, passed=True, probability=0.90, triggered_layer="lg", total_latency_ms=1.0)
    v_lo = Verdict(status=DecisionStatus.FAILED, passed=False, probability=0.10, triggered_layer="lg", total_latency_ms=1.0)
    v_mid = Verdict(status=DecisionStatus.AMBIGUOUS, passed=False, probability=0.50, triggered_layer="lg", total_latency_ms=1.0)

    # aggregation="all": (PASS, FAIL) -> FAILED; (PASS, AMBIGUOUS) -> AMBIGUOUS; (PASS, PASS) -> PASSED
    g_all = MultiRubricGate(["r1", "r2"], aggregation="all", backend=StubBackend())
    with patch.object(g_all, "_evaluate_each_resolved", return_value=[v_hi, v_lo]):
        assert g_all.evaluate("c").status == DecisionStatus.FAILED
    with patch.object(g_all, "_evaluate_each_resolved", return_value=[v_hi, v_mid]):
        assert g_all.evaluate("c").status == DecisionStatus.AMBIGUOUS
    with patch.object(g_all, "_aevaluate_each_resolved", new=AsyncMock(return_value=[v_hi, v_hi])):
        assert (await g_all.aevaluate("c")).status == DecisionStatus.PASSED

    # aggregation="any": (FAIL, PASS) -> PASSED; (FAIL, AMBIGUOUS) -> AMBIGUOUS; (FAIL, FAIL) -> FAILED
    g_any = MultiRubricGate(["r1", "r2"], aggregation="any", backend=StubBackend())
    with patch.object(g_any, "_evaluate_each_resolved", return_value=[v_lo, v_hi]):
        assert g_any.evaluate("c").status == DecisionStatus.PASSED
    with patch.object(g_any, "_evaluate_each_resolved", return_value=[v_lo, v_mid]):
        assert g_any.evaluate("c").status == DecisionStatus.AMBIGUOUS
    with patch.object(g_any, "_aevaluate_each_resolved", new=AsyncMock(return_value=[v_lo, v_lo])):
        assert (await g_any.aevaluate("c")).status == DecisionStatus.FAILED

    # aggregation="mean": exact boundary ties
    # pass_threshold=0.70, fail_threshold=0.30
    g_mean = MultiRubricGate(
        ["r1", "r2"],
        aggregation="mean",
        pass_threshold=0.70,
        fail_threshold=0.30,
        backend=StubBackend(),
    )
    # Exact tie at pass_threshold: (0.80 + 0.60) / 2 = 0.70 -> PASSED (>=)
    v_80 = Verdict(status=DecisionStatus.PASSED, passed=True, probability=0.80, triggered_layer="lg", total_latency_ms=1.0)
    v_60 = Verdict(status=DecisionStatus.AMBIGUOUS, passed=False, probability=0.60, triggered_layer="lg", total_latency_ms=1.0)
    with patch.object(g_mean, "_evaluate_each_resolved", return_value=[v_80, v_60]):
        v_tie_pass = g_mean.evaluate("c")
        assert v_tie_pass.status == DecisionStatus.PASSED and v_tie_pass.passed is True

    # Exact tie at fail_threshold: (0.40 + 0.20) / 2 = 0.30 -> FAILED (<=)
    v_40 = Verdict(status=DecisionStatus.AMBIGUOUS, passed=False, probability=0.40, triggered_layer="lg", total_latency_ms=1.0)
    v_20 = Verdict(status=DecisionStatus.FAILED, passed=False, probability=0.20, triggered_layer="lg", total_latency_ms=1.0)
    with patch.object(g_mean, "_aevaluate_each_resolved", new=AsyncMock(return_value=[v_40, v_20])):
        v_tie_fail = await g_mean.aevaluate("c")
        assert v_tie_fail.status == DecisionStatus.FAILED and v_tie_fail.passed is False

    # Strictly inside (0.30, 0.70): (0.90 + 0.10) / 2 = 0.50 -> AMBIGUOUS
    with patch.object(g_mean, "_evaluate_each_resolved", return_value=[v_hi, v_lo]):
        v_ambig = g_mean.evaluate("c")
        assert v_ambig.status == DecisionStatus.AMBIGUOUS and v_ambig.passed is False

    # replay_config & VerdictSnapshot.replay preserve aggregation="any"
    cfg = g_any.replay_config()
    assert cfg["gate_type"] == "MultiRubricGate"
    assert cfg["aggregation"] == "any"
    snap = VerdictSnapshot(
        rubric="r1; r2",
        candidate="c",
        verdict=v_lo,
        gate_config=cfg,
    )
    handle = snap._build_replay_gate(dict(snap.gate_config), StubBackend(default_prob=0.90), None)
    assert isinstance(handle.gate, MultiRubricGate)
    assert handle.gate.aggregation == "any"


# ---------------------------------------------------------------------------
# 4. ScoreGate(pass_threshold=...) + LogitGate.evaluate_rubrics / evaluate_batch LSP
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_score_gate_pass_threshold_and_logit_gate_lsp_split() -> None:
    b_high = StubBackend(
        forward_top_logprobs=[{"token": "4", "logprob": 0.0}, {"token": "5", "logprob": -10.0}],
        reverse_top_logprobs=[{"token": "2", "logprob": 0.0}, {"token": "1", "logprob": -10.0}],
    )
    # Exact tie at pass_threshold=4.0 -> PASSED
    sg = ScoreGate("Quality", min_score=1, max_score=5, pass_threshold=4.0, backend=b_high, logit_temperature=1.0)
    assert sg.pass_threshold == 4.0
    assert sg.replay_config()["pass_threshold"] == 4.0
    v_sg = sg.evaluate("code")
    assert v_sg.status == DecisionStatus.PASSED

    # LogitGate.evaluate_batch / aevaluate_batch honor BaseGate LSP (Sequence[Any] candidates)
    lg = LogitGate("Is clean?", backend=StubBackend(default_prob=0.92))
    cand_verdicts = lg.evaluate_batch(["cand_a", "cand_b", "cand_c"])
    assert len(cand_verdicts) == 3
    assert all(v.passed for v in cand_verdicts)

    cand_verdicts_async = await lg.aevaluate_batch(["cand_a", "cand_b"])
    assert len(cand_verdicts_async) == 2
    assert all(v.passed for v in cand_verdicts_async)

    # LogitGate.evaluate_rubrics / aevaluate_rubrics handle single-candidate multi-rubric
    rub_verdicts = lg.evaluate_rubrics("cand_a", ["R1", "R2", "R3"])
    assert len(rub_verdicts) == 3
    assert all(v.passed for v in rub_verdicts)

    rub_verdicts_async = await lg.aevaluate_rubrics("cand_a", ["R1", "R2"])
    assert len(rub_verdicts_async) == 2
    assert all(v.passed for v in rub_verdicts_async)


# ---------------------------------------------------------------------------
# 5. RankGate & BestOfNGate context Sequence[str], query, sidecar/escalate, ownership
# ---------------------------------------------------------------------------


class _UnsupportedLogprobsBackend(LogitBackend):
    def query_top_logprobs(
        self,
        prompt: str,
        top_k: int = 10,
        allowed_tokens: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        raise UnsupportedLogprobsError("No logprobs on this provider")

    async def aquery_top_logprobs(
        self,
        prompt: str,
        top_k: int = 10,
        allowed_tokens: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        raise UnsupportedLogprobsError("No logprobs on this provider")


def test_rank_and_best_of_n_context_query_fallback_and_ownership() -> None:
    assert RankResult is BestOfNResult

    # Sequence[str] context + query forwarded to prompt
    b_rec = StubBackend(default_prob=0.90)
    rg = RankGate(
        "Best grounded answer",
        backend=b_rec,
        context=["Chunk 1: Paris is in France.", "Chunk 2: Berlin is in Germany."],
        query="Where is Paris?",
    )
    v_rg = rg.evaluate(["Paris is in France.", "Paris is in Spain."])
    assert v_rg.passed is True
    assert any("Chunk 1: Paris is in France." in p and "Where is Paris?" in p for p in b_rec.prompt_log)

    # on_unsupported_logprobs="escalate" -> AMBIGUOUS with abstained_reason
    rg_esc = RankGate(
        "Best answer",
        backend=_UnsupportedLogprobsBackend(),
        on_unsupported_logprobs="escalate",
    )
    v_esc = rg_esc.evaluate(["A1", "A2"])
    assert v_esc.status == DecisionStatus.AMBIGUOUS
    assert v_esc.abstained_reason == "unsupported_logprobs"

    # on_unsupported_logprobs="sidecar" with sidecar_backend + sidecar_model
    sidecar = StubBackend(default_prob=0.93)
    rg_sc = RankGate(
        "Best answer",
        backend=_UnsupportedLogprobsBackend(),
        on_unsupported_logprobs="sidecar",
        sidecar_backend=sidecar,
        sidecar_model="qwen2.5:1.5b",
    )
    v_sc = rg_sc.evaluate(["A1", "A2"])
    assert v_sc.passed is True
    assert len(sidecar.prompt_log) > 0
    assert rg_sc.replay_config()["sidecar_model"] == "qwen2.5:1.5b"

    # BestOfNGate does NOT close caller-injected pre_gate or post_gate
    pre = ASTGate(syntax=True)
    post = LogitGate("Good", backend=StubBackend(default_prob=0.90))
    bon = BestOfNGate(
        "Best valid code",
        backend=StubBackend(default_prob=0.90),
        pre_gate=pre,
        post_gate=post,
        context=["Doc A", "Doc B"],
        query="Which snippet is cleaner?",
        sidecar_model="qwen2.5:1.5b",
    )
    with (
        patch.object(pre, "close") as mock_pre_close,
        patch.object(post, "close") as mock_post_close,
    ):
        bon.close()
        mock_pre_close.assert_not_called()
        mock_post_close.assert_not_called()


# ---------------------------------------------------------------------------
# 6. ToolCallGate auto-intent, check_intent=False, strict thresholds, replay_config, error
# ---------------------------------------------------------------------------


def test_tool_call_gate_contracts_and_validation() -> None:
    assert issubclass(ToolCallNormalizationError, LogitGateError)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    call = {"name": "get_weather", "arguments": {"city": "NYC"}}

    # Strict pass_threshold > fail_threshold rejects equality
    with pytest.raises(ConfigurationError, match="pass_threshold"):
        ToolCallGate(tool_schemas=tools, pass_threshold=0.5, fail_threshold=0.5, backend=StubBackend())

    # Auto-enables check_intent when user_intent is passed
    b_intent = StubBackend(default_prob=0.92)
    sc_backend = StubBackend(default_prob=0.91)
    tcg_auto = ToolCallGate(
        tool_schemas=tools,
        user_intent="Check weather in NYC",
        backend=b_intent,
        sidecar_backend=sc_backend,
        sidecar_model="qwen2.5:1.5b",
    )
    assert tcg_auto.check_intent is True
    v_auto = tcg_auto.evaluate(call)
    assert v_auto.passed is True
    assert len(b_intent.prompt_log) >= 2  # Stage 1 intent logit check ran

    # Explicit check_intent=False disables Stage 1 even when user_intent is provided
    b_no_intent = StubBackend(default_prob=0.92)
    tcg_off = ToolCallGate(
        tool_schemas=tools,
        user_intent="Check weather in NYC",
        check_intent=False,
        backend=b_no_intent,
    )
    assert tcg_off.check_intent is False
    v_off = tcg_off.evaluate(call)
    assert v_off.passed is True
    assert len(b_no_intent.prompt_log) == 0

    # replay_config stores spec string (or None), NOT raw backend object, and includes sidecar_model
    cfg = tcg_auto.replay_config()
    assert cfg["sidecar_model"] == "qwen2.5:1.5b"
    assert isinstance(cfg.get("sidecar_backend"), str)
    assert not isinstance(cfg.get("backend"), LogitBackend)
    assert not isinstance(cfg.get("sidecar_backend"), LogitBackend)


# ---------------------------------------------------------------------------
# 7. GuardedStream / AsyncGuardedStream context managers & StreamGuard.close/aclose
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_streaming_context_managers_and_stream_guard_lifecycle(tmp_path: Path) -> None:
    gate = LogitGate("Safe text", backend=StubBackend(default_prob=0.95))

    def _sync_gen() -> Iterator[str]:
        yield "Hello "
        yield "world."

    with guard_stream(_sync_gen(), gate=gate) as stream:
        assert isinstance(stream, GuardedStream)
        chunks = list(stream)
    assert "".join(chunks) == "Hello world."

    async def _async_gen() -> AsyncIterator[str]:
        yield "Async "
        yield "world."

    async with aguard_stream(_async_gen(), gate=gate) as astream:
        assert isinstance(astream, AsyncGuardedStream)
        achunks = [c async for c in astream]
    assert "".join(achunks) == "Async world."

    # StreamGuard context managers do NOT close caller-injected gate, DO close owned telemetry_sink
    with patch.object(gate, "close") as mock_gate_close:
        with StreamGuard(gate=gate) as sg:
            assert sg.gate is gate
        mock_gate_close.assert_not_called()

    sink_path1 = tmp_path / "stream_telem_sync.jsonl"
    sg_owned = StreamGuard(gate=gate, telemetry_sink=sink_path1)
    assert sg_owned._owns_sink is True
    assert sg_owned.telemetry_sink is not None and sg_owned.telemetry_sink is not False
    with patch.object(sg_owned.telemetry_sink, "close", wraps=sg_owned.telemetry_sink.close) as mock_sink_close:
        sg_owned.close()
        sg_owned.close()  # idempotent
        mock_sink_close.assert_called_once()

    sink_path2 = tmp_path / "stream_telem_async.jsonl"
    sg_owned_async = StreamGuard(gate=gate, telemetry_sink=sink_path2)
    assert sg_owned_async.telemetry_sink is not None and sg_owned_async.telemetry_sink is not False
    with patch.object(
        sg_owned_async.telemetry_sink, "aclose", wraps=sg_owned_async.telemetry_sink.aclose
    ) as mock_sink_aclose:
        async with sg_owned_async:
            pass
        mock_sink_aclose.assert_awaited_once()


# ---------------------------------------------------------------------------
# 8. Verdict.abstained_reason property (present & None)
# ---------------------------------------------------------------------------


def test_verdict_abstained_reason_property() -> None:
    v_none = Verdict(
        status=DecisionStatus.PASSED,
        passed=True,
        triggered_layer="LogitGate",
        total_latency_ms=1.0,
        traces=[LayerTrace(layer_name="LogitGate", status=DecisionStatus.PASSED, latency_ms=1.0, metadata={})],
    )
    assert v_none.abstained_reason is None

    v_reason = Verdict(
        status=DecisionStatus.AMBIGUOUS,
        passed=False,
        triggered_layer="LogitGate",
        total_latency_ms=1.0,
        traces=[
            LayerTrace(layer_name="ASTGate", status=DecisionStatus.PASSED, latency_ms=0.1, metadata={}),
            LayerTrace(
                layer_name="LogitGate",
                status=DecisionStatus.AMBIGUOUS,
                latency_ms=0.9,
                metadata={"abstained_reason": "positional_bias_exceeded"},
            ),
        ],
    )
    assert v_reason.abstained_reason == "positional_bias_exceeded"


# ---------------------------------------------------------------------------
# 9. LlamaCppBackend retry kwargs & _post_with_retry on transient 503
# ---------------------------------------------------------------------------


def test_llamacpp_backend_retry_kwargs_and_transient_503() -> None:
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, request=request, text="Service Unavailable")
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [
                    {
                        "logprobs": {
                            "content": [
                                {
                                    "top_logprobs": [
                                        {"token": "A", "logprob": -0.05},
                                        {"token": "B", "logprob": -3.0},
                                    ]
                                }
                            ]
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    backend = LlamaCppBackend(
        base_url="http://127.0.0.1:8080",
        client=client,
        max_retries=2,
        retry_backoff_base=0.0,
    )
    assert backend.max_retries == 2
    assert backend.retry_backoff_base == 0.0

    with patch("logitgate.backends.base.time.sleep"):
        top = backend.query_top_logprobs("test prompt", top_k=5)
        assert calls == 2
        assert top[0]["token"] == "A"
    client.close()


# ---------------------------------------------------------------------------
# 10. LogitGateSystemOneModel(symmetric_debiasing=...) & close/aclose ownership
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deepeval_system_one_symmetric_debiasing_and_ownership() -> None:
    injected = StubBackend(default_prob=0.91)
    m_injected = LogitGateSystemOneModel(
        model_name="test-model",
        backend=injected,
        symmetric_debiasing=False,
    )
    assert m_injected.symmetric_debiasing is False

    # Caller-injected backend is NOT closed
    with (
        patch.object(injected, "close") as mock_c,
        patch.object(injected, "aclose", new=AsyncMock()) as mock_ac,
    ):
        m_injected.close()
        await m_injected.aclose()
        mock_c.assert_not_called()
        mock_ac.assert_not_called()

    # String-resolved owned backend IS closed on close() / aclose()
    m_owned = LogitGateSystemOneModel(model_name="test-model", backend="stub://default", symmetric_debiasing=True)
    assert m_owned.symmetric_debiasing is True
    assert m_owned._owns_backend is True
    with patch.object(m_owned.backend, "close", wraps=m_owned.backend.close) as mock_owned_c:
        m_owned.close()
        mock_owned_c.assert_called_once()

    m_owned_async = LogitGateSystemOneModel(model_name="test-model", backend="stub://default")
    with patch.object(m_owned_async.backend, "aclose", wraps=m_owned_async.backend.aclose) as mock_owned_ac:
        await m_owned_async.aclose()
        mock_owned_ac.assert_awaited_once()


# ---------------------------------------------------------------------------
# 11. logitgate.__all__ curation (inclusions & pruned exclusions)
# ---------------------------------------------------------------------------


def test_top_level_all_inclusions_and_pruned_exclusions() -> None:
    exported = set(logitgate.__all__)

    # Newly guaranteed public exports
    required_exports = {
        "BatchErrorPolicy",
        "RankMode",
        "PermutationMode",
        "StreamDeliveryMode",
        "TriggerMode",
        "RankResult",
        "ToolCallNormalizationError",
    }
    assert required_exports <= exported
    assert BatchErrorPolicy is not None
    assert RankMode is not None
    assert PermutationMode is not None
    assert StreamDeliveryMode is not None
    assert TriggerMode is not None

    # Pruned low-level helpers must NOT be in top-level __all__
    pruned_helpers = {
        "compile_binary_prompt",
        "compile_batch_binary_prompt",
        "compile_choice_prompt",
        "compile_score_prompt",
        "compile_cot_binary_prompt",
        "compile_pairwise_prompt",
        "compile_listwise_rank_prompt",
        "render_candidate",
        "render_reference_context",
        "gate_cache_fingerprint",
        "compute_verdict_cache_key",
        "marginalize_pole_logprob",
        "has_known_or_cached_temperature",
        "get_default_save_failures",
        "get_default_telemetry_sink",
        "get_default_verdict_cache",
    }
    assert pruned_helpers.isdisjoint(exported)
