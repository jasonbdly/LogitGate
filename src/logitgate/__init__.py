from typing import TYPE_CHECKING, Any

from logitgate.backends.base import (
    GenerativeBackend,
    LogitBackend,
    StubBackend,
    infer_backend_spec,
    resolve_generative_backend,
    resolve_logit_backend,
)
from logitgate.backends.dory_recurrent import (
    RecurrentLoopTrace,
    execute_adaptive_recurrent_loops,
)
from logitgate.backends.gemini import GeminiBackend
from logitgate.backends.llamacpp import LlamaCppBackend
from logitgate.backends.ollama import OllamaBackend
from logitgate.backends.openai_compat import OpenAICompatBackend
from logitgate.backends.pytorch_native import PrefixBroadcastLogitEvaluator
from logitgate.backends.recurrent import (
    RecurrentPyTorchBackend,
)
from logitgate.benchmark import (
    bootstrap_metric_ci,
    compute_calibration_metrics,
    mcnemar_exact_test,
    wilson_confidence_interval,
)
from logitgate.cache import (
    CacheStats,
    VerdictCache,
    resolve_verdict_cache,
)
from logitgate.calibration.adaptive import (
    AdaptiveConformalController,
    AdaptiveConformalSummary,
    AdaptiveFeedbackMode,
    AdaptiveStepRecord,
)
from logitgate.calibration.audit import (
    DatasetAuditReport,
    SplitLeakageReport,
    audit_benchmark_dataset,
    check_split_leakage,
)
from logitgate.calibration.conformal import (
    ConformalCascadeThresholds,
    calibrate_cascade_thresholds,
    load_calibration_dataset,
    min_samples_per_class,
)
from logitgate.calibration.profile import (
    CalibrationProfile,
    ChoiceConformalThresholds,
    ScoreConformalThresholds,
    afit_calibration_profile,
    calibrate_choice_thresholds,
    calibrate_score_thresholds,
    fit_calibration_profile,
    resolve_calibration_profile,
)
from logitgate.cascade import Cascade
from logitgate.config import (
    LogitGateDefaults,
    configure,
    reset_config,
)
from logitgate.debiasing.permutation import (
    KNOWN_BINARY_MODEL_TEMPERATURES,
    KNOWN_MODEL_TEMPERATURES,
    CalibrationResult,
    DebiasedLogitResult,
    SurfaceTokenMap,
    aauto_calibrate_backend,
    auto_calibrate_backend,
    combine_symmetric_log_odds,
    compute_shannon_entropy,
    compute_symmetric_debiased_verdict,
    fit_calibration,
    get_model_temperature,
)
from logitgate.debiasing.softmax import (
    compute_binary_log_odds,
    compute_normalized_probabilities,
    extract_token_logprob,
)
from logitgate.distill import (
    FEATURE_NAMES,
    AnchorExemplar,
    ContrastiveAnchorPair,
    DistillationBundle,
    DistilledAnchorBank,
    HuggingFaceLogitBackend,
    LogitFeatureVector,
    LogitMetaCalibrator,
    LoRADistillConfig,
    LoRADistillManifest,
    SymmetricLoRAExample,
    acompile_distillation_bundle,
    afit_meta_calibrator,
    compile_distillation_bundle,
    emit_deployment_manifests,
    extract_logit_features,
    fit_meta_calibrator,
    prepare_symmetric_lora_examples,
    resolve_anchor_bank,
    resolve_distillation_bundle,
    resolve_meta_calibrator,
    train_distillation_lora,
)
from logitgate.exceptions import (
    BackendError,
    BackendTimeoutError,
    BackendUnavailableError,
    CacheWarning,
    CalibrationError,
    CalibrationWarning,
    ConfigurationError,
    ContractViolationError,
    LogitGateError,
    StreamAbortedError,
    StubBackendWarning,
    TelemetryWarning,
    ToolCallNormalizationError,
    UnsupportedLogprobsError,
)
from logitgate.gates.ast_gate import (
    ASTFailureCode,
    ASTGate,
    ContractGate,
    normalize_candidate,
)
from logitgate.gates.base import BaseGate, BatchErrorPolicy, EscalationPolicy
from logitgate.gates.judge_gate import JudgeGate, TriggerMode
from logitgate.gates.logit_gate import (
    ChoiceGate,
    LogitGate,
    MultiRubricGate,
    ScoreGate,
    UnsupportedLogprobsPolicy,
)
from logitgate.gates.rank_gate import (
    BestOfNGate,
    BestOfNResult,
    PermutationMode,
    RankGate,
    RankMode,
    RankResult,
)
from logitgate.gates.tool_call_gate import (
    NormalizedToolCall,
    ToolCallFailureCode,
    ToolCallGate,
    normalize_tool_calls,
)
from logitgate.hardware.memory_guard import (
    PCIeSpilloverGuard,
    VRAMWatermarkStatus,
)
from logitgate.models import (
    DecisionStatus,
    LayerTrace,
    Verdict,
)
from logitgate.snapshot import VerdictSnapshot
from logitgate.streaming import (
    AsyncGuardedStream,
    GuardedStream,
    StreamCheckRecord,
    StreamDeliveryMode,
    StreamGuard,
    StreamGuardSummary,
    aguard_stream,
    guard_stream,
)
from logitgate.telemetry import (
    CallbackTelemetrySink,
    CompositeTelemetrySink,
    DiscrepancyType,
    DistillationMode,
    DistillationRecord,
    DistillationSink,
    DriftRecommendedAction,
    DriftReport,
    DriftSeverity,
    ErrorPolicy,
    ExportFormat,
    JsonlTelemetrySink,
    MemoryTelemetrySink,
    OtelAttributeValue,
    OtelSpanSink,
    PrivacyMode,
    RollingDriftMonitor,
    TelemetryRecord,
    TelemetrySink,
    TelemetrySummary,
    compute_ks_two_sample,
    compute_psi,
    detect_telemetry_drift,
    export_distillation_dataset,
    extract_distillation_record,
    load_distillation_records,
    load_telemetry_records,
    recalibrate_from_telemetry,
    redact_text,
    resolve_telemetry_sink,
    summarize_telemetry,
)

if TYPE_CHECKING:
    from logitgate.integrations.deepeval import LogitGateMetric, LogitGateSystemOneModel
    from logitgate.integrations.langgraph import (
        as_async_conditional_edge,
        as_conditional_edge,
    )
    from logitgate.integrations.pytest_plugin import check

# Integrations resolve on first access; see logitgate/integrations/__init__.py for why.
_LAZY_INTEGRATIONS = {
    "LogitGateMetric",
    "LogitGateSystemOneModel",
    "as_async_conditional_edge",
    "as_conditional_edge",
    "check",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_INTEGRATIONS:
        from logitgate import integrations

        value = getattr(integrations, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_INTEGRATIONS})


__version__ = "0.17.0"

__all__ = [
    "FEATURE_NAMES",
    "KNOWN_BINARY_MODEL_TEMPERATURES",
    "KNOWN_MODEL_TEMPERATURES",
    "ASTFailureCode",
    "ASTGate",
    "AdaptiveConformalController",
    "AdaptiveConformalSummary",
    "AdaptiveFeedbackMode",
    "AdaptiveStepRecord",
    "AnchorExemplar",
    "AsyncGuardedStream",
    "BackendError",
    "BackendTimeoutError",
    "BackendUnavailableError",
    "BaseGate",
    "BatchErrorPolicy",
    "BestOfNGate",
    "BestOfNResult",
    "CacheStats",
    "CacheWarning",
    "CalibrationError",
    "CalibrationProfile",
    "CalibrationResult",
    "CalibrationWarning",
    "CallbackTelemetrySink",
    "Cascade",
    "ChoiceConformalThresholds",
    "ChoiceGate",
    "CompositeTelemetrySink",
    "ConfigurationError",
    "ConformalCascadeThresholds",
    "ContractGate",
    "ContractViolationError",
    "ContrastiveAnchorPair",
    "DatasetAuditReport",
    "DebiasedLogitResult",
    "DecisionStatus",
    "DiscrepancyType",
    "DistillationBundle",
    "DistillationMode",
    "DistillationRecord",
    "DistillationSink",
    "DistilledAnchorBank",
    "DriftRecommendedAction",
    "DriftReport",
    "DriftSeverity",
    "ErrorPolicy",
    "EscalationPolicy",
    "ExportFormat",
    "GeminiBackend",
    "GenerativeBackend",
    "GuardedStream",
    "HuggingFaceLogitBackend",
    "JsonlTelemetrySink",
    "JudgeGate",
    "LayerTrace",
    "LlamaCppBackend",
    "LoRADistillConfig",
    "LoRADistillManifest",
    "LogitBackend",
    "LogitFeatureVector",
    "LogitGate",
    "LogitGateDefaults",
    "LogitGateError",
    "LogitGateMetric",
    "LogitGateSystemOneModel",
    "LogitMetaCalibrator",
    "MemoryTelemetrySink",
    "MultiRubricGate",
    "NormalizedToolCall",
    "OllamaBackend",
    "OpenAICompatBackend",
    "OtelAttributeValue",
    "OtelSpanSink",
    "PCIeSpilloverGuard",
    "PermutationMode",
    "PrefixBroadcastLogitEvaluator",
    "PrivacyMode",
    "RankGate",
    "RankMode",
    "RankResult",
    "RecurrentLoopTrace",
    "RecurrentPyTorchBackend",
    "RollingDriftMonitor",
    "ScoreConformalThresholds",
    "ScoreGate",
    "SplitLeakageReport",
    "StreamAbortedError",
    "StreamCheckRecord",
    "StreamDeliveryMode",
    "StreamGuard",
    "StreamGuardSummary",
    "StubBackend",
    "StubBackendWarning",
    "SurfaceTokenMap",
    "SymmetricLoRAExample",
    "TelemetryRecord",
    "TelemetrySink",
    "TelemetrySummary",
    "TelemetryWarning",
    "ToolCallFailureCode",
    "ToolCallGate",
    "ToolCallNormalizationError",
    "TriggerMode",
    "UnsupportedLogprobsError",
    "UnsupportedLogprobsPolicy",
    "VRAMWatermarkStatus",
    "Verdict",
    "VerdictCache",
    "VerdictSnapshot",
    "aauto_calibrate_backend",
    "acompile_distillation_bundle",
    "afit_calibration_profile",
    "afit_meta_calibrator",
    "aguard_stream",
    "as_async_conditional_edge",
    "as_conditional_edge",
    "audit_benchmark_dataset",
    "auto_calibrate_backend",
    "bootstrap_metric_ci",
    "calibrate_cascade_thresholds",
    "calibrate_choice_thresholds",
    "calibrate_score_thresholds",
    "check",
    "check_split_leakage",
    "combine_symmetric_log_odds",
    "compile_distillation_bundle",
    "compute_binary_log_odds",
    "compute_calibration_metrics",
    "compute_ks_two_sample",
    "compute_normalized_probabilities",
    "compute_psi",
    "compute_shannon_entropy",
    "compute_symmetric_debiased_verdict",
    "configure",
    "detect_telemetry_drift",
    "emit_deployment_manifests",
    "execute_adaptive_recurrent_loops",
    "export_distillation_dataset",
    "extract_distillation_record",
    "extract_logit_features",
    "extract_token_logprob",
    "fit_calibration",
    "fit_calibration_profile",
    "fit_meta_calibrator",
    "get_model_temperature",
    "guard_stream",
    "infer_backend_spec",
    "load_calibration_dataset",
    "load_distillation_records",
    "load_telemetry_records",
    "mcnemar_exact_test",
    "min_samples_per_class",
    "normalize_candidate",
    "normalize_tool_calls",
    "prepare_symmetric_lora_examples",
    "recalibrate_from_telemetry",
    "redact_text",
    "reset_config",
    "resolve_anchor_bank",
    "resolve_calibration_profile",
    "resolve_distillation_bundle",
    "resolve_generative_backend",
    "resolve_logit_backend",
    "resolve_meta_calibrator",
    "resolve_telemetry_sink",
    "resolve_verdict_cache",
    "summarize_telemetry",
    "train_distillation_lora",
    "wilson_confidence_interval",
]
