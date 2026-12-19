from __future__ import annotations

import math
import os
import threading
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypeVar, overload

from logitgate.exceptions import ConfigurationError, StubBackendWarning

if TYPE_CHECKING:
    from logitgate.cache import VerdictCache
    from logitgate.telemetry.sinks import TelemetrySink

_DEFAULT_PASS_THRESHOLD: float = 0.85
_DEFAULT_FAIL_THRESHOLD: float = 0.20
_DEFAULT_LOGIT_TEMPERATURE: float = 1.0


class _Closeable(Protocol):
    def close(self) -> None: ...


_ResourceT = TypeVar("_ResourceT", bound=_Closeable)
_NumT = TypeVar("_NumT", int, float)


class _ManagedResourceSlot(Generic[_ResourceT]):
    """Encapsulates the 3-source resource lifecycle: explicit value, owned-from-path, or env-var."""

    def __init__(self, env_var: str) -> None:
        self.env_var = env_var
        self.value: _ResourceT | Literal[False] | None = None
        self.owned: _ResourceT | None = None
        self.env_path: str | None = None
        self.env_instance: _ResourceT | None = None

    def close_owned(self) -> None:
        if self.owned is not None:
            self.owned.close()
            self.owned = None
        if self.env_instance is not None:
            self.env_instance.close()
            self.env_instance = None
        self.env_path = None

    def reset(self) -> None:
        self.close_owned()
        self.value = None

    def assign(
        self,
        resolved: _ResourceT | Literal[False] | None,
        *,
        owns_new: bool = False,
    ) -> None:
        if resolved is None:
            if self.owned is not None:
                self.owned.close()
                self.owned = None
            self.value = None
            return
        if self.owned is not None and self.owned is not resolved:
            self.owned.close()
            self.owned = None
        self.value = resolved
        if owns_new and resolved is not False:
            self.owned = resolved

    def get_or_create_env(self, factory: Callable[[str], _ResourceT]) -> _ResourceT | None:
        if self.value is False:
            return None
        if self.value is not None:
            return self.value
        env_raw = os.environ.get(self.env_var)
        if env_raw is None or not env_raw.strip():
            return None
        env_path = env_raw.strip()
        if self.env_instance is not None and self.env_path == env_path:
            return self.env_instance
        if self.env_instance is not None:
            self.env_instance.close()
            self.env_instance = None
            self.env_path = None
        instance = factory(env_path)
        self.env_path = env_path
        self.env_instance = instance
        return instance


class _ConfigState:
    def __init__(self) -> None:
        self.backend: str | None = None
        self.model: str | None = None
        self.pass_threshold: float | None = None
        self.fail_threshold: float | None = None
        self.logit_temperature: float | None = None
        self.auto_calibrate: bool | None = None
        self.num_ctx: int | None = None
        self.save_on_fail: bool | None = None
        self.snapshot_dir: str | None = None
        self.telemetry_slot: _ManagedResourceSlot[TelemetrySink] = _ManagedResourceSlot(
            "LOGITGATE_TELEMETRY_PATH"
        )
        self.cache_slot: _ManagedResourceSlot[VerdictCache] = _ManagedResourceSlot(
            "LOGITGATE_CACHE_PATH"
        )

    @property
    def telemetry_sink(self) -> TelemetrySink | Literal[False] | None:
        return self.telemetry_slot.value

    @telemetry_sink.setter
    def telemetry_sink(self, val: TelemetrySink | Literal[False] | None) -> None:
        self.telemetry_slot.value = val

    @property
    def owned_telemetry_sink(self) -> TelemetrySink | None:
        return self.telemetry_slot.owned

    @owned_telemetry_sink.setter
    def owned_telemetry_sink(self, val: TelemetrySink | None) -> None:
        self.telemetry_slot.owned = val

    @property
    def cache(self) -> VerdictCache | Literal[False] | None:
        return self.cache_slot.value

    @cache.setter
    def cache(self, val: VerdictCache | Literal[False] | None) -> None:
        self.cache_slot.value = val

    @property
    def owned_cache(self) -> VerdictCache | None:
        return self.cache_slot.owned

    @owned_cache.setter
    def owned_cache(self, val: VerdictCache | None) -> None:
        self.cache_slot.owned = val

    def close_owned_telemetry(self) -> None:
        self.telemetry_slot.close_owned()

    def close_owned_cache(self) -> None:
        self.cache_slot.close_owned()

    def reset(self) -> None:
        self.telemetry_slot.reset()
        self.cache_slot.reset()
        self.backend = None
        self.model = None
        self.pass_threshold = None
        self.fail_threshold = None
        self.logit_temperature = None
        self.auto_calibrate = None
        self.num_ctx = None
        self.save_on_fail = None
        self.snapshot_dir = None


_config_lock = threading.RLock()
_state = _ConfigState()


def _validate_threshold(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConfigurationError(f"Invalid {name}={val!r}: must be a float in [0.0, 1.0]")
    vf = float(val)
    if not math.isfinite(vf) or not (0.0 <= vf <= 1.0):
        raise ConfigurationError(f"Invalid {name}={val!r}: must be between 0.0 and 1.0")
    return vf


def _validate_temperature(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConfigurationError(f"Invalid {name}={val!r}: must be a positive finite float")
    vf = float(val)
    if not math.isfinite(vf) or vf <= 0.0:
        raise ConfigurationError(f"Invalid {name}={val!r}: must be a positive finite float")
    return vf


def _validate_num_ctx(name: str, val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ConfigurationError(f"Invalid {name}={val!r}: must be an integer >= 1")
    return val


def _validate_bool(name: str, val: Any) -> bool:
    if not isinstance(val, bool):
        raise ConfigurationError(f"Invalid {name}={val!r}: must be a boolean")
    return val


@overload
def _read_env_numeric(
    state_getter: Callable[[], _NumT | None],
    env_var: str,
    default: _NumT,
    parser: Callable[[str], _NumT],
    validator: Callable[[str, Any], _NumT],
    type_label: str,
) -> _NumT: ...


@overload
def _read_env_numeric(
    state_getter: Callable[[], _NumT | None],
    env_var: str,
    default: None,
    parser: Callable[[str], _NumT],
    validator: Callable[[str, Any], _NumT],
    type_label: str,
) -> _NumT | None: ...


def _read_env_numeric(
    state_getter: Callable[[], _NumT | None],
    env_var: str,
    default: _NumT | None,
    parser: Callable[[str], _NumT],
    validator: Callable[[str, Any], _NumT],
    type_label: str,
) -> _NumT | None:
    with _config_lock:
        configured = state_getter()
        if configured is not None:
            return configured
        raw = os.environ.get(env_var)
    if raw is None:
        return default
    try:
        parsed = parser(raw)
    except ValueError as err:
        raise ConfigurationError(f"Invalid {env_var}={raw!r}: must be {type_label}") from err
    return validator(env_var, parsed)


class _DefaultsMeta(type):
    @property
    def backend(cls) -> str:
        with _config_lock:
            if _state.backend is not None:
                return _state.backend
            return os.environ.get("LOGITGATE_BACKEND", "stub://default")

    @backend.setter
    def backend(cls, val: str | None) -> None:
        with _config_lock:
            _state.backend = val

    @property
    def model(cls) -> str | None:
        with _config_lock:
            if _state.model is not None:
                return _state.model
            return os.environ.get("LOGITGATE_MODEL", None)

    @model.setter
    def model(cls, val: str | None) -> None:
        with _config_lock:
            _state.model = val

    @property
    def pass_threshold(cls) -> float:
        return _read_env_numeric(
            lambda: _state.pass_threshold,
            "LOGITGATE_PASS_THRESHOLD",
            _DEFAULT_PASS_THRESHOLD,
            float,
            _validate_threshold,
            "a float",
        )

    @pass_threshold.setter
    def pass_threshold(cls, val: float | None) -> None:
        validated = None if val is None else _validate_threshold("pass_threshold", val)
        with _config_lock:
            _state.pass_threshold = validated

    @property
    def fail_threshold(cls) -> float:
        return _read_env_numeric(
            lambda: _state.fail_threshold,
            "LOGITGATE_FAIL_THRESHOLD",
            _DEFAULT_FAIL_THRESHOLD,
            float,
            _validate_threshold,
            "a float",
        )

    @fail_threshold.setter
    def fail_threshold(cls, val: float | None) -> None:
        validated = None if val is None else _validate_threshold("fail_threshold", val)
        with _config_lock:
            _state.fail_threshold = validated

    @property
    def logit_temperature(cls) -> float:
        return _read_env_numeric(
            lambda: _state.logit_temperature,
            "LOGITGATE_TEMPERATURE",
            _DEFAULT_LOGIT_TEMPERATURE,
            float,
            _validate_temperature,
            "a float",
        )

    @logit_temperature.setter
    def logit_temperature(cls, val: float | None) -> None:
        validated = None if val is None else _validate_temperature("logit_temperature", val)
        with _config_lock:
            _state.logit_temperature = validated

    @property
    def auto_calibrate(cls) -> bool:
        with _config_lock:
            if _state.auto_calibrate is not None:
                return _state.auto_calibrate
            raw = os.environ.get("LOGITGATE_AUTO_CALIBRATE", "1")
        return raw.strip().lower() not in ("0", "false", "no", "off")

    @auto_calibrate.setter
    def auto_calibrate(cls, val: bool | None) -> None:
        validated = None if val is None else _validate_bool("auto_calibrate", val)
        with _config_lock:
            _state.auto_calibrate = validated

    @property
    def num_ctx(cls) -> int | None:
        return _read_env_numeric(
            lambda: _state.num_ctx,
            "LOGITGATE_NUM_CTX",
            None,
            int,
            _validate_num_ctx,
            "an integer",
        )

    @num_ctx.setter
    def num_ctx(cls, val: int | None) -> None:
        validated = None if val is None else _validate_num_ctx("num_ctx", val)
        with _config_lock:
            _state.num_ctx = validated

    @property
    def save_on_fail(cls) -> bool:
        with _config_lock:
            if _state.save_on_fail is not None:
                return _state.save_on_fail
            return os.environ.get("LOGITGATE_SAVE_FAILURES", "0").lower() in ("1", "true", "yes")

    @save_on_fail.setter
    def save_on_fail(cls, val: bool | None) -> None:
        validated = None if val is None else _validate_bool("save_on_fail", val)
        with _config_lock:
            _state.save_on_fail = validated

    @property
    def snapshot_dir(cls) -> str:
        with _config_lock:
            if _state.snapshot_dir is not None:
                return _state.snapshot_dir
            return os.environ.get("LOGITGATE_SNAPSHOT_DIR", ".logitgate/failures")

    @snapshot_dir.setter
    def snapshot_dir(cls, val: str | None) -> None:
        with _config_lock:
            _state.snapshot_dir = val

    @property
    def telemetry_sink(cls) -> TelemetrySink | None:
        return get_default_telemetry_sink()

    @telemetry_sink.setter
    def telemetry_sink(cls, val: TelemetrySink | str | Path | bool | None) -> None:
        _set_telemetry_sink(val)

    @property
    def cache(cls) -> VerdictCache | None:
        return get_default_verdict_cache()

    @cache.setter
    def cache(cls, val: VerdictCache | str | Path | Literal[False] | None) -> None:
        _set_verdict_cache(val)


def _set_verdict_cache(val: VerdictCache | str | Path | Literal[False] | None) -> None:
    if val is None:
        with _config_lock:
            _state.cache_slot.assign(None)
        return
    from logitgate.cache import VerdictCache, resolve_verdict_cache

    owns_new = isinstance(val, (str, Path))
    resolved = resolve_verdict_cache(val)
    with _config_lock:
        _state.cache_slot.assign(resolved, owns_new=owns_new and isinstance(resolved, VerdictCache))


def _set_telemetry_sink(val: TelemetrySink | str | Path | bool | None) -> None:
    if val is None:
        with _config_lock:
            _state.telemetry_slot.assign(None)
        return
    from logitgate.telemetry.sinks import TelemetrySink, resolve_telemetry_sink

    owns_new = isinstance(val, (str, Path))
    resolved = resolve_telemetry_sink(val)
    with _config_lock:
        _state.telemetry_slot.assign(
            resolved, owns_new=owns_new and isinstance(resolved, TelemetrySink)
        )


class LogitGateDefaults(metaclass=_DefaultsMeta):
    """Global configuration defaults for LogitGate."""


def configure(
    backend: str | None = None,
    model: str | None = None,
    pass_threshold: float | None = None,
    fail_threshold: float | None = None,
    logit_temperature: float | None = None,
    auto_calibrate: bool | None = None,
    num_ctx: int | None = None,
    save_on_fail: bool | None = None,
    snapshot_dir: str | None = None,
    telemetry_sink: TelemetrySink | str | Path | bool | None = None,
    cache: VerdictCache | str | Path | Literal[False] | None = None,
) -> None:
    """Configures process-wide defaults for LogitGate gates and backends.

    Args:
        backend: Default backend URI specifier (e.g. ``"ollama://localhost:11434"``).
        model: Default model identifier passed to gates when omitted per gate.
        pass_threshold: Default pass probability threshold in ``[0.0, 1.0]``.
        fail_threshold: Default fail probability threshold in ``[0.0, 1.0]``.
        logit_temperature: Explicit global temperature override (``> 0``). Setting this
            overrides built-in model temperatures and suppresses lazy BYO auto-calibration.
        auto_calibrate: Enables lazy BYO model micro-calibration on unknown models.
        num_ctx: Optional context-window size (``>= 1``) forwarded to local backends.
        save_on_fail: Automatically persist replayable snapshots on failed verdicts.
        snapshot_dir: Directory path where failure snapshots are written.
        telemetry_sink: Optional process-wide `TelemetrySink` instance, JSONL file path,
            or ``False`` to suppress environment-configured telemetry.
        cache: Optional process-wide `VerdictCache` instance, SQLite file path, or ``False``
            to suppress environment-configured caching.

    Raises:
        ConfigurationError: If any supplied threshold, temperature, boolean flag, or
            context-window value is invalid or inconsistent (``pass_threshold <= fail_threshold``).
    """
    val_pass = None if pass_threshold is None else _validate_threshold("pass_threshold", pass_threshold)
    val_fail = None if fail_threshold is None else _validate_threshold("fail_threshold", fail_threshold)
    val_temp = None if logit_temperature is None else _validate_temperature("logit_temperature", logit_temperature)
    val_auto = None if auto_calibrate is None else _validate_bool("auto_calibrate", auto_calibrate)
    val_ctx = None if num_ctx is None else _validate_num_ctx("num_ctx", num_ctx)
    val_save = None if save_on_fail is None else _validate_bool("save_on_fail", save_on_fail)

    owns_new_sink = False
    resolved_sink: TelemetrySink | Literal[False] | None = None
    if telemetry_sink is not None:
        from logitgate.telemetry.sinks import resolve_telemetry_sink

        owns_new_sink = isinstance(telemetry_sink, (str, Path))
        resolved_sink = resolve_telemetry_sink(telemetry_sink)

    owns_new_cache = False
    resolved_cache: VerdictCache | Literal[False] | None = None
    if cache is not None:
        try:
            from logitgate.cache import resolve_verdict_cache

            owns_new_cache = isinstance(cache, (str, Path))
            resolved_cache = resolve_verdict_cache(cache)
        except BaseException:
            if owns_new_sink and resolved_sink is not False and resolved_sink is not None:
                resolved_sink.close()
            raise

    try:
        with _config_lock:
            eff_pass = (
                val_pass
                if val_pass is not None
                else (_state.pass_threshold if _state.pass_threshold is not None else _DEFAULT_PASS_THRESHOLD)
            )
            eff_fail = (
                val_fail
                if val_fail is not None
                else (_state.fail_threshold if _state.fail_threshold is not None else _DEFAULT_FAIL_THRESHOLD)
            )
            if (val_pass is not None or val_fail is not None) and eff_pass <= eff_fail:
                raise ConfigurationError(
                    f"pass_threshold ({eff_pass}) must be strictly greater than fail_threshold ({eff_fail})"
                )
            if backend is not None:
                _state.backend = backend
            if model is not None:
                _state.model = model
            if val_pass is not None:
                _state.pass_threshold = val_pass
            if val_fail is not None:
                _state.fail_threshold = val_fail
            if val_temp is not None:
                _state.logit_temperature = val_temp
            if val_auto is not None:
                _state.auto_calibrate = val_auto
            if val_ctx is not None:
                _state.num_ctx = val_ctx
            if val_save is not None:
                _state.save_on_fail = val_save
            if snapshot_dir is not None:
                _state.snapshot_dir = snapshot_dir
            if telemetry_sink is not None:
                _state.telemetry_slot.assign(resolved_sink, owns_new=owns_new_sink)
            if cache is not None:
                _state.cache_slot.assign(resolved_cache, owns_new=owns_new_cache)
    except BaseException:
        if owns_new_sink and resolved_sink is not False and resolved_sink is not None:
            resolved_sink.close()
        if owns_new_cache and resolved_cache is not False and resolved_cache is not None:
            resolved_cache.close()
        raise


def reset_config() -> None:
    """Resets global configuration to environment variables and defaults."""
    global _warned_implicit_stub
    with _config_lock:
        _state.reset()
        _warned_implicit_stub = False
    from logitgate.debiasing.permutation import reset_runtime_calibration_cache
    from logitgate.snapshot import reset_snapshot_notices

    reset_runtime_calibration_cache()
    reset_snapshot_notices()


_IMPLICIT_STUB = "stub://default"
_warned_implicit_stub = False


def is_temperature_configured() -> bool:
    """Returns True if ``logit_temperature`` was explicitly set via `configure()` or ``LOGITGATE_TEMPERATURE``."""
    with _config_lock:
        if _state.logit_temperature is not None:
            return True
        return "LOGITGATE_TEMPERATURE" in os.environ


def is_backend_implicit() -> bool:
    """True when neither `configure(backend=...)` nor ``LOGITGATE_BACKEND`` chose a backend."""
    with _config_lock:
        return _state.backend is None and "LOGITGATE_BACKEND" not in os.environ


def warn_if_implicit_stub(spec: str) -> None:
    """Warns once if ``spec`` is the stub and nobody explicitly asked for it.

    Without this, ``LogitGate("Is this factual?")("anything")`` returns P=0.95 and looks like
    it works. That is the worst first impression a first-time user can get.
    """
    global _warned_implicit_stub
    with _config_lock:
        if _warned_implicit_stub or spec != _IMPLICIT_STUB or not is_backend_implicit():
            return
        _warned_implicit_stub = True

    warnings.warn(
        "No LogitGate backend configured; using the offline stub, which returns a fixed "
        "P(pass)=0.95 for every input. For real evaluations set LOGITGATE_BACKEND "
        "(e.g. 'ollama://localhost:11434/qwen2.5:7b', 'vllm://localhost:8000/v1') or call "
        "logitgate.configure(backend=...). Set LOGITGATE_BACKEND=stub:// to use the stub "
        "intentionally and silence this warning.",
        StubBackendWarning,
        stacklevel=4,
    )


def get_default_backend() -> str:
    """Resolves default backend string via configure() or LOGITGATE_BACKEND."""
    backend = LogitGateDefaults.backend
    warn_if_implicit_stub(backend)
    return backend


def get_default_model() -> str | None:
    """Resolves default model string via configure() or LOGITGATE_MODEL."""
    return LogitGateDefaults.model


def get_default_save_on_fail() -> bool:
    """Resolves default failure saving flag via configure() or LOGITGATE_SAVE_FAILURES."""
    return LogitGateDefaults.save_on_fail


def get_default_snapshot_dir() -> str:
    """Resolves default snapshot directory via configure() or LOGITGATE_SNAPSHOT_DIR."""
    return LogitGateDefaults.snapshot_dir


def get_default_auto_calibrate() -> bool:
    """Resolves default lazy auto-calibration flag via configure() or LOGITGATE_AUTO_CALIBRATE."""
    return LogitGateDefaults.auto_calibrate


def _make_env_telemetry_sink(path: str) -> TelemetrySink:
    from logitgate.telemetry.sinks import JsonlTelemetrySink

    return JsonlTelemetrySink(path)


def _make_env_verdict_cache(path: str) -> VerdictCache:
    from logitgate.cache import VerdictCache

    return VerdictCache(path=path)


def get_default_telemetry_sink() -> TelemetrySink | None:
    """Resolves default `TelemetrySink` via `configure()` or ``LOGITGATE_TELEMETRY_PATH``."""
    with _config_lock:
        return _state.telemetry_slot.get_or_create_env(_make_env_telemetry_sink)


def get_default_verdict_cache() -> VerdictCache | None:
    """Resolves default `VerdictCache` via `configure()` or ``LOGITGATE_CACHE_PATH``."""
    with _config_lock:
        return _state.cache_slot.get_or_create_env(_make_env_verdict_cache)
