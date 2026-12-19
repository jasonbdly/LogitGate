from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, model_validator

from logitgate._io import atomic_write_json_nofollow
from logitgate.backends.base import (
    GenerativeBackend,
    LogitBackend,
    StubBackend,
    infer_backend_spec,
)
from logitgate.config import get_default_snapshot_dir
from logitgate.exceptions import ConfigurationError
from logitgate.models import DecisionStatus, LayerTrace, Verdict

if TYPE_CHECKING:
    from logitgate.gates.base import BaseGate

__all__ = [
    "VerdictSnapshot",
    "infer_backend_spec",
    "persist_failure_snapshot",
    "reset_snapshot_notices",
    "session_snapshot_paths",
]


def _compute_snapshot_id(timestamp: str, rubric: str, candidate: Any) -> str:
    raw = f"{timestamp}:{rubric}:{candidate!s}".encode()
    return hashlib.sha256(raw).hexdigest()[:8]


_MAX_SNAPSHOT_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class _ReplayHandle:
    """Typed replay gate container tracking all owned backend resources for clean teardown."""

    gate: BaseGate
    owned_backends: tuple[Any, ...] = ()

    def close(self) -> None:
        for backend in self.owned_backends:
            close_fn = getattr(backend, "close", None)
            if callable(close_fn):
                close_fn()

    async def aclose(self) -> None:
        for backend in self.owned_backends:
            aclose_fn = getattr(backend, "aclose", None)
            if callable(aclose_fn):
                await aclose_fn()
                continue
            close_fn = getattr(backend, "close", None)
            if callable(close_fn):
                close_fn()


def _collect_owned_backends(
    primary: Any | None,
    *child_handles: _ReplayHandle | None,
) -> tuple[Any, ...]:
    owned: list[Any] = []
    seen_ids: set[int] = set()
    if primary is not None:
        owned.append(primary)
        seen_ids.add(id(primary))
    for handle in child_handles:
        if handle is None:
            continue
        for backend in handle.owned_backends:
            if backend is not None and id(backend) not in seen_ids:
                owned.append(backend)
                seen_ids.add(id(backend))
    return tuple(owned)


_snapshot_lock = threading.RLock()
_SESSION_SNAPSHOTS: list[Path] = []
_NOTIFIED_SNAPSHOT_SAVED: bool = False
_NOTIFIED_SNAPSHOT_HINT: bool = False


def reset_snapshot_notices() -> None:
    """Resets one-time console notices and session snapshot list (used by config reset and tests)."""
    global _NOTIFIED_SNAPSHOT_SAVED, _NOTIFIED_SNAPSHOT_HINT
    with _snapshot_lock:
        _NOTIFIED_SNAPSHOT_SAVED = False
        _NOTIFIED_SNAPSHOT_HINT = False
        _SESSION_SNAPSHOTS.clear()
    plugin_mod = sys.modules.get("logitgate.integrations.pytest_plugin")
    if plugin_mod is not None:
        check_paths = getattr(plugin_mod, "_CHECK_SNAPSHOT_PATHS", None)
        if isinstance(check_paths, list):
            check_paths.clear()


def _should_log_console_notice() -> bool:
    if os.environ.get("LOGITGATE_QUIET", "0").lower() in ("1", "true", "yes"):
        return False
    return "PYTEST_CURRENT_TEST" not in os.environ


def session_snapshot_paths() -> list[Path]:
    """Snapshots written by gates in this process, oldest first (feeds the pytest summary)."""
    with _snapshot_lock:
        return list(_SESSION_SNAPSHOTS)


def persist_failure_snapshot(
    verdict: Verdict,
    *,
    candidate: Any,
    rubric: str | None = None,
    gate_type: str | None = None,
    gate_config: dict[str, Any] | None = None,
    save_on_fail: bool | None = None,
    test_name: str | None = None,
    snapshot_dir: str | Path | None = None,
) -> Verdict:
    """Writes a replayable snapshot for a failed verdict and records its path on the last trace.

    Shared by every gate that persists failures, so the save policy (explicit flag, then
    `configure()` / ``LOGITGATE_SAVE_FAILURES``) and the "save at most once" guard live in one
    place. The guard matters for cascades: inner gates run with ``save_on_fail=False`` and the
    cascade writes a single snapshot containing the full multi-layer trace.
    """
    global _NOTIFIED_SNAPSHOT_SAVED, _NOTIFIED_SNAPSHOT_HINT
    if verdict.passed:
        return verdict

    from logitgate.config import get_default_save_on_fail

    should_save = save_on_fail if save_on_fail is not None else get_default_save_on_fail()
    if not should_save:
        emit_hint = False
        with _snapshot_lock:
            if (
                save_on_fail is None
                and not _NOTIFIED_SNAPSHOT_HINT
                and verdict.triggered_layer != "JudgeGate"
                and _should_log_console_notice()
            ):
                _NOTIFIED_SNAPSHOT_HINT = True
                emit_hint = True
        if emit_hint:
            sys.stderr.write(
                f"[logitgate] Fast failure at {verdict.triggered_layer} without Layer-2 critique. "
                "Set LOGITGATE_SAVE_FAILURES=1 (or pass save_on_fail=True) to save a snapshot "
                "for 'logitgate explain'.\n"
            )
        return verdict
    if verdict.traces and "snapshot_path" in verdict.traces[-1].metadata:
        return verdict

    effective_cfg = dict(gate_config) if gate_config else {}
    if gate_type and "gate_type" not in effective_cfg:
        effective_cfg["gate_type"] = gate_type
    effective_rubric = rubric if rubric else f"{gate_type or verdict.triggered_layer or 'Gate'} evaluation"

    snapshot = VerdictSnapshot.from_verdict(
        verdict=verdict,
        rubric=effective_rubric,
        candidate=candidate,
        test_name=test_name,
        gate_config=effective_cfg,
    )
    saved_path = snapshot.save(directory=snapshot_dir)
    emit_saved = False
    with _snapshot_lock:
        if len(_SESSION_SNAPSHOTS) >= 1000:
            _SESSION_SNAPSHOTS.pop(0)
        _SESSION_SNAPSHOTS.append(saved_path)
        if verdict.traces:
            verdict.traces[-1].metadata["snapshot_path"] = str(saved_path)
        if not _NOTIFIED_SNAPSHOT_SAVED and _should_log_console_notice():
            _NOTIFIED_SNAPSHOT_SAVED = True
            emit_saved = True
    if emit_saved:
        sys.stderr.write(
            f"[logitgate] Saved failure snapshot to {saved_path}. "
            f"Replay with Layer-2 critique: logitgate explain {saved_path}\n"
        )
    return verdict


class VerdictSnapshot(BaseModel):
    """
    Deterministic failure snapshot capturing candidate artifact, rubric, verdict,
    and gate telemetry for offline replay and Layer-2 explanation without re-running the system under test.
    """
    model_config = {"arbitrary_types_allowed": True}

    snapshot_id: str = ""
    timestamp: str = ""
    test_name: str | None = None
    rubric: str
    candidate: Any
    verdict: Verdict
    gate_config: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _populate_defaults(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            ts = data.get("timestamp")
            if not ts:
                ts = datetime.now(timezone.utc).isoformat()
                data["timestamp"] = ts
            sid = data.get("snapshot_id")
            if not sid:
                rub = str(data.get("rubric", ""))
                cand = data.get("candidate", "")
                data["snapshot_id"] = _compute_snapshot_id(ts, rub, cand)
        return data

    @classmethod
    def from_verdict(
        cls,
        verdict: Verdict,
        rubric: str,
        candidate: Any,
        test_name: str | None = None,
        gate_config: dict[str, Any] | None = None,
    ) -> VerdictSnapshot:
        """Constructs a VerdictSnapshot directly from a Verdict and evaluation context."""
        return cls(
            test_name=test_name,
            rubric=rubric,
            candidate=candidate,
            verdict=verdict,
            gate_config=gate_config or {},
        )

    def _diagnostic_traces(self) -> list[LayerTrace]:
        """Orders traces so failing/ambiguous traces with lowest probability are inspected first."""
        non_passing = [t for t in self.verdict.traces if t.status != DecisionStatus.PASSED]
        non_passing.sort(
            key=lambda t: (
                0 if t.status == DecisionStatus.FAILED else 1,
                t.calibrated_prob if t.calibrated_prob is not None else 1.0,
            )
        )
        passing = [t for t in reversed(self.verdict.traces) if t.status == DecisionStatus.PASSED]
        return non_passing + passing

    @property
    def positional_bias_magnitude(self) -> float | None:
        for t in self._diagnostic_traces():
            if t.positional_bias_magnitude is not None:
                return t.positional_bias_magnitude
            if "positional_bias_magnitude" in t.metadata and t.metadata["positional_bias_magnitude"] is not None:
                return float(t.metadata["positional_bias_magnitude"])
        return None

    @property
    def log_odds_pass(self) -> float | None:
        for t in self._diagnostic_traces():
            if t.log_odds_pass is not None:
                return t.log_odds_pass
            if "log_odds_pass" in t.metadata and t.metadata["log_odds_pass"] is not None:
                return float(t.metadata["log_odds_pass"])
        return None

    @property
    def shannon_entropy(self) -> float | None:
        for t in self._diagnostic_traces():
            if t.shannon_entropy is not None:
                return t.shannon_entropy
            if "shannon_entropy" in t.metadata and t.metadata["shannon_entropy"] is not None:
                return float(t.metadata["shannon_entropy"])
        return None

    @property
    def loops_executed(self) -> int | None:
        for t in self._diagnostic_traces():
            if t.loops_executed is not None:
                return t.loops_executed
            if "loops_executed" in t.metadata and t.metadata["loops_executed"] is not None:
                return int(t.metadata["loops_executed"])
        return None

    @property
    def failure_code(self) -> str | None:
        for t in self._diagnostic_traces():
            if t.failure_code is not None:
                return t.failure_code
            if "failure_code" in t.metadata and t.metadata["failure_code"] is not None:
                return str(t.metadata["failure_code"])
        return None

    def save(self, directory: str | Path | None = None) -> Path:
        """
        Saves this snapshot as JSON to directory (defaulting to configure(snapshot_dir=...)
        or LOGITGATE_SNAPSHOT_DIR or .logitgate/failures), named
        fail_{timestamp_compact}_{test_slug}_{snapshot_id}.json, and updates latest.json in that directory.
        """
        target_dir = Path(directory) if directory is not None else Path(get_default_snapshot_dir())

        try:
            dt = datetime.fromisoformat(self.timestamp.replace("Z", "+00:00"))
            ts_compact = dt.strftime("%Y%m%d_%H%M%S")
        except (ValueError, TypeError):
            ts_compact = re.sub(r"[^0-9]", "", self.timestamp)[:15] or "snapshot"

        if self.test_name:
            slug = re.sub(r"[^a-zA-Z0-9_-]", "_", self.test_name).strip("_")[:80].strip("_")
            test_slug = slug if slug else "test"
        else:
            test_slug = "test"

        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(self.snapshot_id)).strip("_")[:32] or "snap"
        filename = f"fail_{ts_compact}_{test_slug}_{safe_id}.json"
        file_path = target_dir / filename
        payload = self.model_dump(mode="json", fallback=str)
        atomic_write_json_nofollow(file_path, payload, artifact_name="VerdictSnapshot")

        latest_path = target_dir / "latest.json"
        atomic_write_json_nofollow(latest_path, payload, artifact_name="VerdictSnapshot")

        return file_path

    @classmethod
    def load(cls, path: str | Path) -> VerdictSnapshot:
        """
        Loads a VerdictSnapshot from a file or directory.
        If path is a directory, loads latest.json (or the newest *.json file).
        If path is a file, loads and validates the snapshot JSON.
        """
        from logitgate.telemetry.sinks import read_regular_text_nofollow

        p = Path(path)
        if p.is_symlink():
            raise ConfigurationError(f"Refusing to load VerdictSnapshot from symlink: '{p}'")
        if p.is_dir():
            latest = p / "latest.json"
            if latest.is_symlink():
                raise ConfigurationError(
                    f"Refusing to load VerdictSnapshot from symlink: '{latest}'"
                )
            if latest.exists():
                target = latest
            else:
                candidates = [f for f in p.glob("fail_*.json") if not f.is_symlink()]
                if not candidates:
                    candidates = [f for f in p.glob("*.json") if not f.is_symlink()]
                if not candidates:
                    raise FileNotFoundError(f"No snapshot JSON files found in directory '{p}'")
                target = max(candidates, key=lambda f: f.stat().st_mtime)
        elif p.exists():
            target = p
        else:
            raise FileNotFoundError(f"Snapshot path '{path}' does not exist")

        content = read_regular_text_nofollow(
            target,
            max_bytes=_MAX_SNAPSHOT_BYTES,
            label="VerdictSnapshot",
        )
        try:
            data = json.loads(content)
        except RecursionError as e:
            raise ValueError(f"Malformed snapshot JSON (maximum nesting depth exceeded): {e}") from e
        return cls.model_validate(data)

    @staticmethod
    def _resolve_replay_backend_and_model(
        backend: str | LogitBackend | GenerativeBackend | None,
        model: str | None,
        gate_config: dict[str, Any],
        *,
        prefer_judge: bool = False,
    ) -> tuple[Any, str | None]:
        has_judge_cfg = prefer_judge and (
            gate_config.get("judge_backend") is not None or gate_config.get("judge_model") is not None
        )
        cfg_backend = (
            gate_config.get("judge_backend")
            if (prefer_judge and gate_config.get("judge_backend") is not None)
            else gate_config.get("backend")
        )
        cfg_model = gate_config.get("judge_model") if has_judge_cfg else gate_config.get("model")
        if backend is not None:
            effective_backend: Any = backend
        elif isinstance(cfg_backend, str) and (
            cfg_backend.startswith("custom://")
            or (model is not None and cfg_backend.startswith("stub://"))
        ):
            effective_backend = None
        else:
            effective_backend = cfg_backend
        effective_model = (
            model
            if model is not None
            else (cfg_model if backend is None else None)
        )
        return effective_backend, effective_model

    def _build_replay_gate(
        self,
        gate_kwargs: dict[str, Any],
        effective_backend: Any,
        effective_model: str | None,
    ) -> _ReplayHandle:
        """Constructs the typed replay handle shared by `replay` and `areplay`."""
        gate_type = gate_kwargs.get("gate_type")
        if gate_type == "Cascade" and not (
            isinstance(gate_kwargs.get("layers"), list) and gate_kwargs["layers"]
        ):
            gate_type = None
        builder = _REPLAY_GATE_BUILDERS.get(gate_type) if isinstance(gate_type, str) else None
        if builder is None:
            rubrics = gate_kwargs.get("rubrics")
            builder = (
                _build_multi_rubric_replay
                if isinstance(rubrics, list) and rubrics
                else _build_logit_replay
            )
        return builder(self, gate_kwargs, effective_backend, effective_model)

    def replay(
        self,
        backend: str | LogitBackend | GenerativeBackend | None = None,
        model: str | None = None,
    ) -> Verdict:
        """
        Re-runs Layer 1 LogitGate, MultiRubricGate, ScoreGate, ChoiceGate, or Layer 2 JudgeGate
        using self.rubric, self.candidate, and self.gate_config against the specified backend.
        """
        gate_kwargs = dict(self.gate_config)
        effective_backend, effective_model = self._resolve_replay_backend_and_model(
            backend, model, gate_kwargs
        )
        handle = self._build_replay_gate(gate_kwargs, effective_backend, effective_model)
        try:
            return handle.gate.evaluate(
                self.candidate,
                save_on_fail=False,
                _suppress_telemetry=True,
                _bypass_cache=True,
            )
        finally:
            handle.close()

    async def areplay(
        self,
        backend: str | LogitBackend | GenerativeBackend | None = None,
        model: str | None = None,
    ) -> Verdict:
        """Async version of `replay`."""
        gate_kwargs = dict(self.gate_config)
        effective_backend, effective_model = self._resolve_replay_backend_and_model(
            backend, model, gate_kwargs
        )
        handle = self._build_replay_gate(gate_kwargs, effective_backend, effective_model)
        try:
            return await handle.gate.aevaluate(
                self.candidate,
                save_on_fail=False,
                _suppress_telemetry=True,
                _bypass_cache=True,
            )
        finally:
            await handle.aclose()

    def _merge_explained_verdict(self, judge: Any, judge_verdict: Verdict) -> Verdict:
        combined_traces = list(self.verdict.traces) + list(judge_verdict.traces)
        total_latency = self.verdict.total_latency_ms + judge_verdict.total_latency_ms
        total_tokens = self.verdict.total_tokens_generated + judge_verdict.total_tokens_generated

        final_passed = judge_verdict.passed
        final_status = judge_verdict.status
        final_reason = judge_verdict.reason
        final_score = self.verdict.score if self.verdict.score is not None else judge_verdict.score

        if (
            self.verdict.status == DecisionStatus.FAILED
            and isinstance(judge.backend, StubBackend)
            and judge.backend.diagnostic_text == "[VERDICT: PASS] All criteria met."
        ):
            final_passed = False
            final_status = DecisionStatus.FAILED
            final_score = self.verdict.score if self.verdict.score is not None else 0.0
            final_reason = (
                f"[VERDICT: FAIL] Candidate failed rubric '{self.rubric}' "
                f"(Layer 1 P={self.verdict.probability:.4f})."
                if self.verdict.probability is not None
                else (self.verdict.reason or f"[VERDICT: FAIL] Candidate failed rubric '{self.rubric}'.")
            )

        return Verdict(
            passed=final_passed,
            status=final_status,
            probability=self.verdict.probability if self.verdict.probability is not None else judge_verdict.probability,
            score=final_score,
            choice=self.verdict.choice,
            choice_probabilities=self.verdict.choice_probabilities,
            triggered_layer=judge_verdict.triggered_layer,
            total_latency_ms=total_latency,
            total_tokens_generated=total_tokens,
            reason=final_reason,
            traces=combined_traces,
        )

    def explain(
        self,
        backend: str | GenerativeBackend | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        think: bool | None = True,
    ) -> Verdict:
        """
        Runs JudgeGate on the exact frozen self.candidate from the snapshot with trigger='always',
        attaches the original snapshot traces + the new JudgeGate trace, and returns the enriched
        Verdict with the full diagnostic reason.
        """
        from logitgate.gates.judge_gate import JudgeGate

        effective_backend, effective_model = self._resolve_replay_backend_and_model(
            backend, model, self.gate_config, prefer_judge=True
        )
        owns_backend = not isinstance(effective_backend, GenerativeBackend)
        judge_temp = (
            self.gate_config.get("logit_temperature")
            if self.gate_config.get("gate_type") == "JudgeGate"
            else None
        )

        judge = JudgeGate(
            rubric=self.rubric,
            backend=effective_backend,
            model=effective_model,
            trigger="always",
            max_tokens=max_tokens,
            think=think,
            symmetric_debiasing=self.gate_config.get("symmetric_debiasing", True),
            logit_temperature=judge_temp,
            context=self.gate_config.get("context"),
            query=self.gate_config.get("query"),
        )
        try:
            judge_verdict = judge.evaluate(
                self.candidate,
                save_on_fail=False,
                _suppress_telemetry=True,
                _bypass_cache=True,
            )
        finally:
            if owns_backend:
                judge.backend.close()
        return self._merge_explained_verdict(judge, judge_verdict)

    async def aexplain(
        self,
        backend: str | GenerativeBackend | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        think: bool | None = True,
    ) -> Verdict:
        """Async version of `explain`."""
        from logitgate.gates.judge_gate import JudgeGate

        effective_backend, effective_model = self._resolve_replay_backend_and_model(
            backend, model, self.gate_config, prefer_judge=True
        )
        owns_backend = not isinstance(effective_backend, GenerativeBackend)
        judge_temp = (
            self.gate_config.get("logit_temperature")
            if self.gate_config.get("gate_type") == "JudgeGate"
            else None
        )

        judge = JudgeGate(
            rubric=self.rubric,
            backend=effective_backend,
            model=effective_model,
            trigger="always",
            max_tokens=max_tokens,
            think=think,
            symmetric_debiasing=self.gate_config.get("symmetric_debiasing", True),
            logit_temperature=judge_temp,
            context=self.gate_config.get("context"),
            query=self.gate_config.get("query"),
        )
        try:
            judge_verdict = await judge.aevaluate(
                self.candidate,
                save_on_fail=False,
                _suppress_telemetry=True,
                _bypass_cache=True,
            )
        finally:
            if owns_backend:
                await judge.backend.aclose()
        return self._merge_explained_verdict(judge, judge_verdict)


_AST_REPLAY_KEYS: frozenset[str] = frozenset({
    "syntax",
    "json_schema",
    "required_sections",
    "forbidden_patterns",
    "required_patterns",
    "forbidden_imports",
    "acyclic_dag",
    "max_length",
    "min_length",
    "normalize",
    "name",
})

_TOOL_CALL_REPLAY_KEYS: frozenset[str] = frozenset({
    "allowed_tools",
    "blocked_tools",
    "tool_schemas",
    "allowed_roots",
    "allowed_hosts",
    "block_path_traversal",
    "block_ssrf",
    "block_destructive_commands",
    "block_destructive_sql",
    "max_calls",
    "check_intent",
    "intent_rubric",
    "user_intent",
    "pass_threshold",
    "fail_threshold",
    "symmetric_debiasing",
    "on_unsupported_logprobs",
    "sidecar_backend",
    "name",
})

_JUDGE_REPLAY_KEYS: frozenset[str] = frozenset({
    "context",
    "query",
    "max_tokens",
    "think",
    "symmetric_debiasing",
    "logit_temperature",
    "name",
})

_SCORE_REPLAY_KEYS: frozenset[str] = frozenset({
    "context",
    "query",
    "on_unsupported_logprobs",
    "sidecar_backend",
    "sidecar_model",
    "min_score",
    "max_score",
    "fail_threshold",
    "max_score_std",
    "symmetric_debiasing",
    "query_first",
    "logit_temperature",
    "warm_prefix",
    "name",
})

_CHOICE_REPLAY_KEYS: frozenset[str] = frozenset({
    "context",
    "query",
    "on_unsupported_logprobs",
    "sidecar_backend",
    "sidecar_model",
    "symmetric_debiasing",
    "permutation_mode",
    "query_first",
    "logit_temperature",
    "min_confidence",
    "min_margin",
    "pass_choices",
    "warm_prefix",
    "name",
})

_RANK_REPLAY_KEYS: frozenset[str] = frozenset({
    "mode",
    "context",
    "symmetric_debiasing",
    "permutation_mode",
    "query_first",
    "logit_temperature",
    "min_confidence",
    "min_margin",
    "max_positional_bias",
    "warm_prefix",
    "name",
})

_LOGIT_REPLAY_KEYS: frozenset[str] = frozenset({
    "context",
    "query",
    "on_unsupported_logprobs",
    "sidecar_backend",
    "sidecar_model",
    "pass_threshold",
    "fail_threshold",
    "symmetric_debiasing",
    "query_first",
    "logit_temperature",
    "max_positional_bias",
    "warm_prefix",
    "preset",
    "name",
})


def _reconstruct_profile(gate_kwargs: dict[str, Any]) -> Any:
    profile_spec = gate_kwargs.get("calibration_profile")
    if profile_spec is None:
        profile_spec = gate_kwargs.get("profile")
    if profile_spec is None:
        return None
    from logitgate.calibration.profile import CalibrationProfile

    if isinstance(profile_spec, CalibrationProfile):
        return profile_spec
    if isinstance(profile_spec, dict):
        return CalibrationProfile.model_validate(profile_spec)
    if isinstance(profile_spec, (str, Path)):
        return CalibrationProfile.load(profile_spec)
    return None


def _reconstruct_bundle(gate_kwargs: dict[str, Any]) -> Any:
    bundle_spec = gate_kwargs.get("distillation_bundle")
    if bundle_spec is None:
        return None
    from logitgate.distill.bundle import DistillationBundle

    if isinstance(bundle_spec, DistillationBundle):
        return bundle_spec
    if isinstance(bundle_spec, dict):
        return DistillationBundle.model_validate(bundle_spec)
    if isinstance(bundle_spec, (str, Path)):
        return DistillationBundle.load(bundle_spec)
    return None


def _rebuild_child_gate(
    snapshot: VerdictSnapshot,
    cfg: Any,
    effective_backend: Any,
    effective_model: str | None,
) -> _ReplayHandle | None:
    if not isinstance(cfg, dict):
        return None
    c_is_judge = cfg.get("gate_type") == "JudgeGate"
    if isinstance(effective_backend, (LogitBackend, GenerativeBackend)) and (
        isinstance(effective_backend, GenerativeBackend)
        if c_is_judge
        else isinstance(effective_backend, LogitBackend)
    ):
        c_backend: Any = effective_backend
        c_model: str | None = effective_model
    else:
        hint = effective_backend if isinstance(effective_backend, str) else None
        c_backend, c_model = snapshot._resolve_replay_backend_and_model(
            hint, effective_model, cfg, prefer_judge=c_is_judge
        )
    return snapshot._build_replay_gate(cfg, c_backend, c_model)


def _build_ast_replay(
    snapshot: VerdictSnapshot,
    gate_kwargs: dict[str, Any],
    effective_backend: Any,
    effective_model: str | None,
) -> _ReplayHandle:
    del snapshot, effective_backend, effective_model
    from logitgate.gates.ast_gate import ASTGate

    ast_init = {k: v for k, v in gate_kwargs.items() if k in _AST_REPLAY_KEYS}
    return _ReplayHandle(gate=ASTGate(**ast_init))


def _build_tool_call_replay(
    snapshot: VerdictSnapshot,
    gate_kwargs: dict[str, Any],
    effective_backend: Any,
    effective_model: str | None,
) -> _ReplayHandle:
    from logitgate.gates.tool_call_gate import ToolCallGate

    tool_init = {k: v for k, v in gate_kwargs.items() if k in _TOOL_CALL_REPLAY_KEYS}
    if tool_init.get("check_intent"):
        if "intent_rubric" not in tool_init and snapshot.rubric:
            tool_init["intent_rubric"] = snapshot.rubric
        owns_backend = not isinstance(effective_backend, LogitBackend)
        gate = ToolCallGate(
            backend=effective_backend,
            model=effective_model,
            **tool_init,
        )
        backend = getattr(gate, "backend", None)
        return _ReplayHandle(
            gate=gate,
            owned_backends=(backend,) if owns_backend and backend is not None else (),
        )
    return _ReplayHandle(gate=ToolCallGate(**tool_init))


def _build_judge_replay(
    snapshot: VerdictSnapshot,
    gate_kwargs: dict[str, Any],
    effective_backend: Any,
    effective_model: str | None,
) -> _ReplayHandle:
    from logitgate.gates.judge_gate import JudgeGate

    judge_init = {k: v for k, v in gate_kwargs.items() if k in _JUDGE_REPLAY_KEYS}
    owns_backend = not isinstance(effective_backend, GenerativeBackend)
    gate = JudgeGate(
        rubric=snapshot.rubric,
        backend=effective_backend,
        model=effective_model,
        trigger="always",
        **judge_init,
    )
    return _ReplayHandle(
        gate=gate,
        owned_backends=(gate.backend,) if owns_backend and gate.backend is not None else (),
    )


def _build_score_replay(
    snapshot: VerdictSnapshot,
    gate_kwargs: dict[str, Any],
    effective_backend: Any,
    effective_model: str | None,
) -> _ReplayHandle:
    from logitgate.gates.logit_gate import ScoreGate

    owns_backend = not isinstance(effective_backend, LogitBackend)
    score_init: dict[str, Any] = {k: v for k, v in gate_kwargs.items() if k in _SCORE_REPLAY_KEYS}
    score_threshold = gate_kwargs.get("pass_threshold")
    if score_threshold is None:
        score_threshold = gate_kwargs.get("threshold")
    if score_threshold is not None:
        params = inspect.signature(ScoreGate.__init__).parameters
        if "pass_threshold" in params:
            score_init["pass_threshold"] = score_threshold
        else:
            score_init["threshold"] = score_threshold
    reconstructed_profile = _reconstruct_profile(gate_kwargs)
    if reconstructed_profile is not None:
        score_init["profile"] = reconstructed_profile
    gate = ScoreGate(
        rubric=snapshot.rubric,
        backend=effective_backend,
        model=effective_model,
        **score_init,
    )
    return _ReplayHandle(
        gate=gate,
        owned_backends=(gate.backend,) if owns_backend and gate.backend is not None else (),
    )


def _build_choice_replay(
    snapshot: VerdictSnapshot,
    gate_kwargs: dict[str, Any],
    effective_backend: Any,
    effective_model: str | None,
) -> _ReplayHandle:
    from logitgate.gates.logit_gate import ChoiceGate

    options = gate_kwargs.get("options")
    if not isinstance(options, dict) or len(options) < 2:
        raise ValueError("ChoiceGate snapshot is missing valid 'options' metadata for replay")
    owns_backend = not isinstance(effective_backend, LogitBackend)
    choice_init: dict[str, Any] = {
        k: v for k, v in gate_kwargs.items() if k in _CHOICE_REPLAY_KEYS
    }
    reconstructed_profile = _reconstruct_profile(gate_kwargs)
    if reconstructed_profile is not None:
        choice_init["profile"] = reconstructed_profile
    gate = ChoiceGate(
        question=gate_kwargs.get("question") or snapshot.rubric,
        options=options,
        backend=effective_backend,
        model=effective_model,
        **choice_init,
    )
    return _ReplayHandle(
        gate=gate,
        owned_backends=(gate.backend,) if owns_backend and gate.backend is not None else (),
    )


def _build_rank_replay(
    snapshot: VerdictSnapshot,
    gate_kwargs: dict[str, Any],
    effective_backend: Any,
    effective_model: str | None,
) -> _ReplayHandle:
    from logitgate.gates.rank_gate import RankGate

    owns_backend = not isinstance(effective_backend, LogitBackend)
    rank_init = {k: v for k, v in gate_kwargs.items() if k in _RANK_REPLAY_KEYS}
    gate = RankGate(
        rubric=snapshot.rubric,
        backend=effective_backend,
        model=effective_model,
        **rank_init,
    )
    return _ReplayHandle(
        gate=gate,
        owned_backends=(gate.backend,) if owns_backend and gate.backend is not None else (),
    )


def _build_best_of_n_replay(
    snapshot: VerdictSnapshot,
    gate_kwargs: dict[str, Any],
    effective_backend: Any,
    effective_model: str | None,
) -> _ReplayHandle:
    from logitgate.gates.rank_gate import BestOfNGate

    owns_backend = not isinstance(effective_backend, LogitBackend)
    rank_init = {k: v for k, v in gate_kwargs.items() if k in _RANK_REPLAY_KEYS}
    pre_handle: _ReplayHandle | None = None
    post_handle: _ReplayHandle | None = None
    try:
        pre_handle = _rebuild_child_gate(
            snapshot, gate_kwargs.get("pre_gate_config"), effective_backend, effective_model
        )
        post_handle = _rebuild_child_gate(
            snapshot, gate_kwargs.get("post_gate_config"), effective_backend, effective_model
        )
        best_gate = BestOfNGate(
            rubric=snapshot.rubric,
            backend=effective_backend,
            model=effective_model,
            pre_gate=pre_handle.gate if pre_handle is not None else None,
            post_gate=post_handle.gate if post_handle is not None else None,
            **rank_init,
        )
    except BaseException:
        if post_handle is not None:
            post_handle.close()
        if pre_handle is not None:
            pre_handle.close()
        raise

    primary_backend = best_gate.backend if owns_backend else None
    return _ReplayHandle(
        gate=best_gate,
        owned_backends=_collect_owned_backends(primary_backend, pre_handle, post_handle),
    )


def _build_cascade_replay(
    snapshot: VerdictSnapshot,
    gate_kwargs: dict[str, Any],
    effective_backend: Any,
    effective_model: str | None,
) -> _ReplayHandle:
    from logitgate.cascade import Cascade

    layers_cfg = gate_kwargs["layers"]
    child_handles: list[_ReplayHandle] = []
    try:
        for layer_cfg in layers_cfg:
            child_handle = _rebuild_child_gate(
                snapshot, layer_cfg, effective_backend, effective_model
            )
            if child_handle is not None:
                child_handles.append(child_handle)
        if not child_handles:
            raise ValueError("Cascade snapshot 'layers' contains no valid gate configs")
        cascade_gate = Cascade(
            gates=[h.gate for h in child_handles],
            rubric=snapshot.rubric,
            save_on_fail=False,
            context=gate_kwargs.get("context"),
            query=gate_kwargs.get("query"),
            on_unsupported_logprobs=gate_kwargs.get("on_unsupported_logprobs", "raise"),
            sidecar_backend=gate_kwargs.get("sidecar_backend"),
            sidecar_model=gate_kwargs.get("sidecar_model"),
        )
    except BaseException:
        for handle in reversed(child_handles):
            handle.close()
        raise

    return _ReplayHandle(
        gate=cascade_gate,
        owned_backends=_collect_owned_backends(None, *child_handles),
    )


def _build_multi_rubric_replay(
    snapshot: VerdictSnapshot,
    gate_kwargs: dict[str, Any],
    effective_backend: Any,
    effective_model: str | None,
) -> _ReplayHandle:
    rubrics = gate_kwargs.get("rubrics")
    if not isinstance(rubrics, list) or not rubrics:
        return _build_logit_replay(snapshot, gate_kwargs, effective_backend, effective_model)
    from logitgate.gates.logit_gate import MultiRubricGate

    owns_backend = not isinstance(effective_backend, LogitBackend)
    init_kwargs: dict[str, Any] = {
        k: v for k, v in gate_kwargs.items() if k in _LOGIT_REPLAY_KEYS
    }
    reconstructed_profile = _reconstruct_profile(gate_kwargs)
    if reconstructed_profile is not None:
        init_kwargs["profile"] = reconstructed_profile
    reconstructed_bundle = _reconstruct_bundle(gate_kwargs)
    if reconstructed_bundle is not None:
        init_kwargs["distillation_bundle"] = reconstructed_bundle
    gate = MultiRubricGate(
        rubrics=rubrics,
        backend=effective_backend,
        model=effective_model,
        aggregation=gate_kwargs.get("aggregation", "all"),
        fail_fast=bool(gate_kwargs.get("fail_fast", False)),
        **init_kwargs,
    )
    return _ReplayHandle(
        gate=gate,
        owned_backends=(gate.backend,) if owns_backend and gate.backend is not None else (),
    )


def _build_logit_replay(
    snapshot: VerdictSnapshot,
    gate_kwargs: dict[str, Any],
    effective_backend: Any,
    effective_model: str | None,
) -> _ReplayHandle:
    from logitgate.gates.logit_gate import LogitGate

    owns_backend = not isinstance(effective_backend, LogitBackend)
    init_kwargs: dict[str, Any] = {
        k: v for k, v in gate_kwargs.items() if k in _LOGIT_REPLAY_KEYS
    }
    reconstructed_profile = _reconstruct_profile(gate_kwargs)
    if reconstructed_profile is not None:
        init_kwargs["profile"] = reconstructed_profile
    reconstructed_bundle = _reconstruct_bundle(gate_kwargs)
    if reconstructed_bundle is not None:
        init_kwargs["distillation_bundle"] = reconstructed_bundle
    gate = LogitGate(
        rubric=snapshot.rubric,
        backend=effective_backend,
        model=effective_model,
        **init_kwargs,
    )
    return _ReplayHandle(
        gate=gate,
        owned_backends=(gate.backend,) if owns_backend and gate.backend is not None else (),
    )


_ReplayBuilder = Callable[
    [VerdictSnapshot, dict[str, Any], Any, str | None],
    _ReplayHandle,
]

_REPLAY_GATE_BUILDERS: dict[str, _ReplayBuilder] = {
    "ASTGate": _build_ast_replay,
    "ToolCallGate": _build_tool_call_replay,
    "JudgeGate": _build_judge_replay,
    "ScoreGate": _build_score_replay,
    "ChoiceGate": _build_choice_replay,
    "RankGate": _build_rank_replay,
    "BestOfNGate": _build_best_of_n_replay,
    "Cascade": _build_cascade_replay,
    "MultiRubricGate": _build_multi_rubric_replay,
    "LogitGate": _build_logit_replay,
}
