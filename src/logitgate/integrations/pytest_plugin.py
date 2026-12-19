"""Pytest integration: the ``@check`` decorator plus CLI options and a failure summary.

Registered through the ``pytest11`` entry point, so installing logitgate is enough:

    pytest --logitgate-backend ollama://localhost:11434/qwen2.5:7b --logitgate-save-failures

Without options, tests use whatever `logitgate.configure()` / ``LOGITGATE_BACKEND`` say, so CI
can run the same suite against the offline stub (``LOGITGATE_BACKEND=stub://``) with no GPU.
"""

from __future__ import annotations

import functools
import inspect
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from logitgate.backends.base import LogitBackend
from logitgate.gates.base import BaseGate
from logitgate.gates.logit_gate import UnsupportedLogprobsPolicy
from logitgate.models import Verdict

_CHECK_SNAPSHOT_PATHS: list[str] = []


def _build_check_gate(
    *,
    rubric: str,
    threshold: float | None,
    backend: str | LogitBackend | None,
    model: str | None,
    context: str | Sequence[str] | None,
    query: str | None,
    on_unsupported_logprobs: UnsupportedLogprobsPolicy,
    sidecar_backend: Any,
    sidecar_model: str | None,
    profile: Any,
    distillation_bundle: Any,
    choices: Mapping[str, str] | None,
    pass_choices: Sequence[str] | None,
    min_confidence: float | None,
    min_margin: float | None,
    score_range: tuple[int, int] | None,
    score_threshold: float | None,
    rubrics: Sequence[str] | None,
    aggregation: Literal["all", "any", "mean"],
    cache: Any,
) -> BaseGate:
    from logitgate.gates.choice_gate import ChoiceGate
    from logitgate.gates.logit_gate import LogitGate
    from logitgate.gates.multi_rubric_gate import MultiRubricGate
    from logitgate.gates.score_gate import ScoreGate

    if choices is not None:
        return ChoiceGate(
            question=rubric or query or "Evaluation choice",
            options=choices,
            pass_choices=pass_choices,
            backend=backend,
            model=model,
            min_confidence=min_confidence,
            min_margin=min_margin,
            profile=profile,
            cache=cache,
            context=context,
            query=query,
            on_unsupported_logprobs=on_unsupported_logprobs,
            sidecar_backend=sidecar_backend,
            sidecar_model=sidecar_model,
        )
    if score_range is not None:
        eff_thresh = score_threshold if score_threshold is not None else threshold
        return ScoreGate(
            rubric=rubric or query or "Evaluation score rubric",
            min_score=score_range[0],
            max_score=score_range[1],
            pass_threshold=eff_thresh,
            backend=backend,
            model=model,
            profile=profile,
            cache=cache,
            context=context,
            query=query,
            on_unsupported_logprobs=on_unsupported_logprobs,
            sidecar_backend=sidecar_backend,
            sidecar_model=sidecar_model,
        )
    if rubrics is not None:
        return MultiRubricGate(
            rubrics=rubrics,
            aggregation=aggregation,
            backend=backend,
            model=model,
            pass_threshold=threshold,
            profile=profile,
            distillation_bundle=distillation_bundle,
            cache=cache,
            context=context,
            query=query,
            on_unsupported_logprobs=on_unsupported_logprobs,
            sidecar_backend=sidecar_backend,
            sidecar_model=sidecar_model,
        )
    return LogitGate(
        rubric=rubric,
        pass_threshold=threshold,
        backend=backend,
        model=model,
        profile=profile,
        distillation_bundle=distillation_bundle,
        cache=cache,
        context=context,
        query=query,
        on_unsupported_logprobs=on_unsupported_logprobs,
        sidecar_backend=sidecar_backend,
        sidecar_model=sidecar_model,
    )


def _wrap_with_ast_and_normalize(
    gate: BaseGate,
    ast_check: bool | Any,
    normalize: bool | Callable[[Any], Any],
) -> BaseGate:
    from logitgate.gates.ast_gate import ASTGate

    if ast_check is True:
        return ASTGate(syntax=True, normalize=normalize) >> gate
    if isinstance(ast_check, ASTGate):
        if normalize and ast_check.normalize != normalize:
            return ast_check.with_normalize(normalize) >> gate
        return ast_check >> gate
    if isinstance(ast_check, BaseGate):
        if normalize and not getattr(ast_check, "normalize", False):
            return ASTGate(normalize=normalize) >> ast_check >> gate
        return ast_check >> gate
    if ast_check:
        return ASTGate(ast_check, normalize=normalize) >> gate
    if normalize:
        return ASTGate(normalize=normalize) >> gate
    return gate


def _format_failure_message(verdict: Verdict, effective_rubric: str) -> str:
    prob = f"{verdict.probability:.4f}" if verdict.probability is not None else "n/a"
    message = f"LogitGate check failed [{verdict.status.value}, P={prob}]: {effective_rubric}\n  {verdict.reason}"
    snapshot_path = verdict.traces[-1].metadata.get("snapshot_path") if verdict.traces else None
    if snapshot_path:
        path_str = str(snapshot_path)
        if path_str not in _CHECK_SNAPSHOT_PATHS:
            _CHECK_SNAPSHOT_PATHS.append(path_str)
        message += (
            f"\nSnapshot saved to: {snapshot_path}\n"
            "Reproduce & generate full Layer-2 explanation locally without re-running your app:\n"
            f"  $ logitgate explain {snapshot_path}"
        )
    else:
        message += (
            "\nTip: re-run pytest with --logitgate-save-failures (or set LOGITGATE_SAVE_FAILURES=1) "
            "to save a snapshot for 'logitgate explain'."
        )
    return message


def check(
    rubric: str = "",
    threshold: float | None = None,
    backend: str | LogitBackend | None = None,
    ast_check: bool | Any = False,
    save_on_fail: bool | None = None,
    model: str | None = None,
    normalize: bool | Callable[[Any], Any] = False,
    *,
    context: str | Sequence[str] | None = None,
    query: str | None = None,
    on_unsupported_logprobs: UnsupportedLogprobsPolicy = "raise",
    sidecar_backend: Any = None,
    sidecar_model: str | None = None,
    profile: Any = None,
    distillation_bundle: Any = None,
    choices: Mapping[str, str] | None = None,
    pass_choices: Sequence[str] | None = None,
    min_confidence: float | None = None,
    min_margin: float | None = None,
    score_range: tuple[int, int] | None = None,
    score_threshold: float | None = None,
    rubrics: Sequence[str] | None = None,
    aggregation: Literal["all", "any", "mean"] = "all",
    cache: Any = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Asserts that a test function's *return value* satisfies ``rubric``.

    The gate is built on the first call, not at import time. That way `logitgate.configure()`
    in ``conftest.py``, fixtures, and ``--logitgate-*`` options all apply, and collecting a
    test module never touches a backend.

    Failures raise a plain `AssertionError` (not an ``assert`` statement), so the check still
    runs under ``python -O``. With snapshots enabled, the message includes the
    ``logitgate explain`` command that reproduces the failure without re-running your app.

    Example:
        >>> @check("The reply apologizes and offers a refund")
        ... def test_refund_reply():
        ...     return support_bot("I was double charged")
    """

    def _gate() -> BaseGate:
        base_gate = _build_check_gate(
            rubric=rubric,
            threshold=threshold,
            backend=backend,
            model=model,
            context=context,
            query=query,
            on_unsupported_logprobs=on_unsupported_logprobs,
            sidecar_backend=sidecar_backend,
            sidecar_model=sidecar_model,
            profile=profile,
            distillation_bundle=distillation_bundle,
            choices=choices,
            pass_choices=pass_choices,
            min_confidence=min_confidence,
            min_margin=min_margin,
            score_range=score_range,
            score_threshold=score_threshold,
            rubrics=rubrics,
            aggregation=aggregation,
            cache=cache,
        )
        return _wrap_with_ast_and_normalize(base_gate, ast_check, normalize)

    def _save() -> bool:
        from logitgate.config import get_default_save_on_fail

        return save_on_fail if save_on_fail is not None else get_default_save_on_fail()

    def _raise_if_failed(verdict: Verdict) -> None:
        if verdict.passed:
            return
        effective_rubric = rubric or (", ".join(rubrics) if rubrics else "Evaluation")
        raise AssertionError(_format_failure_message(verdict, effective_rubric))

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        state: dict[Any, BaseGate] = {}

        def gate() -> BaseGate:
            from logitgate.config import LogitGateDefaults, is_temperature_configured

            cfg_key = (
                LogitGateDefaults.backend if backend is None else None,
                LogitGateDefaults.model if model is None else None,
                LogitGateDefaults.pass_threshold if threshold is None else None,
                LogitGateDefaults.fail_threshold,
                LogitGateDefaults.logit_temperature,
                LogitGateDefaults.auto_calibrate,
                is_temperature_configured(),
                os.environ.get("LOGITGATE_CACHE_DIR"),
                LogitGateDefaults.num_ctx,
            )
            if cfg_key not in state:
                for old_gate in state.values():
                    old_gate.close()
                state.clear()
                state[cfg_key] = _gate()
            return state[cfg_key]

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                res = await fn(*args, **kwargs)
                _raise_if_failed(await gate().aevaluate(res, save_on_fail=_save(), test_name=fn.__name__))
                return res

            async_wrapper._logitgate_gate = gate  # type: ignore[attr-defined]
            return async_wrapper

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            res = fn(*args, **kwargs)
            _raise_if_failed(gate().evaluate(res, save_on_fail=_save(), test_name=fn.__name__))
            return res

        sync_wrapper._logitgate_gate = gate  # type: ignore[attr-defined]
        return sync_wrapper

    return decorator


# ---------------------------------------------------------------------------------------------
# pytest hooks (no-ops unless the options are used or snapshots are written)
# ---------------------------------------------------------------------------------------------


def pytest_addoption(parser: Any) -> None:
    group = parser.getgroup("logitgate", "LogitGate LLM checks")
    group.addoption("--logitgate-backend", default=None, help="Backend for LogitGate checks (overrides LOGITGATE_BACKEND)")
    group.addoption("--logitgate-model", default=None, help="Model for LogitGate checks (overrides LOGITGATE_MODEL)")
    group.addoption(
        "--logitgate-save-failures",
        action="store_true",
        default=False,
        help="Write a replayable snapshot for every failed LogitGate check",
    )
    group.addoption("--logitgate-snapshot-dir", default=None, help="Where failure snapshots go (default: .logitgate/failures)")


def pytest_sessionstart(session: Any) -> None:
    _CHECK_SNAPSHOT_PATHS.clear()


def pytest_configure(config: Any) -> None:
    from logitgate.config import configure

    configure(
        backend=config.getoption("logitgate_backend", None),
        model=config.getoption("logitgate_model", None),
        save_on_fail=True if config.getoption("logitgate_save_failures", False) else None,
        snapshot_dir=config.getoption("logitgate_snapshot_dir", None),
    )


def pytest_terminal_summary(terminalreporter: Any) -> None:
    from logitgate.config import get_default_save_on_fail
    from logitgate.snapshot import session_snapshot_paths

    paths = session_snapshot_paths() if get_default_save_on_fail() else list(_CHECK_SNAPSHOT_PATHS)
    if not paths:
        return
    terminalreporter.section("LogitGate failure snapshots")
    for path in paths:
        terminalreporter.write_line(f"  {path}")
    terminalreporter.write_line(
        f"Inspect offline: logitgate explain --offline {paths[-1]}   |   with a Layer-2 critique: drop --offline"
    )
