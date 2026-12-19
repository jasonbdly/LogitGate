from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, overload

from logitgate.backends.base import LogitBackend
from logitgate.gates.choice_gate import ChoiceGate
from logitgate.gates.logit_gate import LogitGate
from logitgate.gates.score_gate import ScoreGate
from logitgate.integrations._deepeval_stubs import (
    _DEEPEVAL_AVAILABLE,
    BaseMetric,
    ChoiceAnswer,
    ChoiceQuestion,
    DeepEvalBaseSystemOneModel,
    LLMTestCase,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    SystemOneAnswers,
    SystemOneQuestion,
)
from logitgate.models import Verdict

_ESTIMATED_LOGIT_COST_USD: float = 0.0001


class LogitGateSystemOneModel(DeepEvalBaseSystemOneModel):
    """
    DeepEval System-1 model powered by LogitGate debiased first-token logits.
    Drop-in System-1 judge model for DeepEval JevEval metrics.
    """

    def __init__(
        self,
        model_name: str | None = None,
        api_base: str | None = None,
        backend: str | LogitBackend | None = None,
        symmetric_debiasing: bool = True,
        logit_temperature: float | Literal["auto"] | None = None,
    ) -> None:
        self.api_base = api_base or "http://localhost:11434"
        self.symmetric_debiasing = symmetric_debiasing
        self.logit_temperature = logit_temperature
        self._closed: bool = False

        if backend is not None:
            from logitgate.backends.base import resolve_logit_backend
            from logitgate.config import get_default_model

            self._owns_backend: bool = not isinstance(backend, LogitBackend)
            self.backend = resolve_logit_backend(backend, model=model_name)
            self.model_name = (
                model_name
                or getattr(self.backend, "model", None)
                or getattr(self.backend, "model_name", None)
                or get_default_model()
                or "default"
            )
        elif api_base is not None:
            from logitgate.backends.ollama import OllamaBackend
            from logitgate.config import get_default_model

            self._owns_backend = True
            self.model_name = model_name or get_default_model() or "qwen2.5:7b"
            self.backend = OllamaBackend(base_url=api_base, model=self.model_name)
        else:
            from logitgate.backends.base import resolve_logit_backend
            from logitgate.backends.ollama import OllamaBackend
            from logitgate.config import (
                get_default_backend,
                get_default_model,
                is_backend_implicit,
            )

            self._owns_backend = True
            global_backend = get_default_backend()
            has_global_backend = bool(global_backend) and not is_backend_implicit()
            if has_global_backend:
                self.backend = resolve_logit_backend(None, model=model_name)
                self.model_name = (
                    model_name
                    or getattr(self.backend, "model", None)
                    or getattr(self.backend, "model_name", None)
                    or get_default_model()
                    or "default"
                )
            else:
                self.model_name = model_name or get_default_model() or "qwen2.5:7b"
                self.backend = OllamaBackend(base_url=self.api_base, model=self.model_name)
        super().__init__(model=self.model_name)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_backend:
            self.backend.close()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_backend:
            await self.backend.aclose()

    def __enter__(self) -> LogitGateSystemOneModel:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    async def __aenter__(self) -> LogitGateSystemOneModel:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    def load_model(self) -> None:
        return None

    def get_model_name(self) -> str:
        return f"logitgate:{self.model_name}"

    @staticmethod
    def _extract_statement(q: Any) -> str:
        raw: Any = None
        if isinstance(q, Mapping):
            raw = q.get("statement") or q.get("instructions") or q.get("question") or q.get("rubric")
        else:
            raw = (
                getattr(q, "statement", None)
                or getattr(q, "instructions", None)
                or getattr(q, "question", None)
                or getattr(q, "rubric", None)
            )
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        fallback = str(q).strip()
        return fallback if fallback else "Evaluate candidate against rubric."

    @staticmethod
    def _extract_options(q: Any) -> Mapping[str, str] | None:
        opts = q.get("options") if isinstance(q, Mapping) else getattr(q, "options", None)
        if isinstance(opts, Mapping) and len(opts) >= 2:
            return opts
        return None

    @staticmethod
    def _extract_score_bounds(q: Any) -> tuple[int, int] | None:
        if isinstance(q, ScoreQuestion):
            return int(getattr(q, "min_score", 1)), int(getattr(q, "max_score", 5))
        if isinstance(q, Mapping) and ("min_score" in q or "max_score" in q):
            return int(q.get("min_score", 1)), int(q.get("max_score", 5))
        if hasattr(q, "min_score") and hasattr(q, "max_score"):
            return int(q.min_score), int(q.max_score)
        return None

    @overload
    def _make_gate(
        self,
        kind: Literal["choice"],
        statement: str,
        *,
        options: Mapping[str, str],
        score_bounds: None = None,
    ) -> ChoiceGate: ...

    @overload
    def _make_gate(
        self,
        kind: Literal["score"],
        statement: str,
        *,
        options: None = None,
        score_bounds: tuple[int, int],
    ) -> ScoreGate: ...

    @overload
    def _make_gate(
        self,
        kind: Literal["binary"],
        statement: str,
        *,
        options: None = None,
        score_bounds: None = None,
    ) -> LogitGate: ...

    def _make_gate(
        self,
        kind: Literal["choice", "score", "binary"],
        statement: str,
        *,
        options: Mapping[str, str] | None = None,
        score_bounds: tuple[int, int] | None = None,
    ) -> ChoiceGate | ScoreGate | LogitGate:
        if kind == "choice":
            if options is None:
                raise ValueError("options must be provided for choice gates")
            return ChoiceGate(
                question=statement,
                options=options,
                backend=self.backend,
                model=self.model_name,
                symmetric_debiasing=self.symmetric_debiasing,
                logit_temperature=self.logit_temperature,
            )
        if kind == "score":
            if score_bounds is None:
                raise ValueError("score_bounds must be provided for score gates")
            min_s, max_s = score_bounds
            return ScoreGate(
                rubric=statement,
                min_score=min_s,
                max_score=max_s,
                pass_threshold=float(min_s),
                backend=self.backend,
                model=self.model_name,
                symmetric_debiasing=self.symmetric_debiasing,
                logit_temperature=self.logit_temperature,
                save_on_fail=False,
            )
        return LogitGate(
            rubric=statement,
            backend=self.backend,
            model=self.model_name,
            symmetric_debiasing=self.symmetric_debiasing,
            logit_temperature=self.logit_temperature,
            save_on_fail=False,
        )

    @staticmethod
    def _to_choice_answer(verdict: Verdict, options: Mapping[str, str]) -> ChoiceAnswer:
        return ChoiceAnswer(
            choice=verdict.choice or next(iter(options)),
            probabilities=verdict.choice_probabilities or {},
            confidence=verdict.probability if verdict.probability is not None else 1.0,
        )

    @staticmethod
    def _to_score_answer(verdict: Verdict, min_score: int) -> ScoreAnswer:
        raw_tok_probs = verdict.traces[-1].metadata.get("token_probabilities", {}) if verdict.traces else {}
        int_probs = {int(k): float(val) for k, val in raw_tok_probs.items() if str(k).isdigit()}
        max_tok_prob = max(int_probs.values()) if int_probs else 1.0
        return ScoreAnswer(
            score=verdict.score if verdict.score is not None else float(min_score),
            probabilities=int_probs,
            confidence=round(max_tok_prob, 4),
        )

    @staticmethod
    def _to_noul_answer(verdict: Verdict) -> NoulAnswer:
        p = verdict.probability if verdict.probability is not None else (1.0 if verdict.passed else 0.0)
        return NoulAnswer(probability=round(p, 4))

    @staticmethod
    def _pack_answers(
        nouls: dict[str, Any],
        choices: dict[str, Any],
        scores: dict[str, Any],
    ) -> tuple[Any, float | None]:
        ans_kwargs: dict[str, Any] = {"nouls": nouls}
        if choices:
            ans_kwargs["choices"] = choices
        if scores:
            ans_kwargs["scores"] = scores
        try:
            return SystemOneAnswers(**ans_kwargs), _ESTIMATED_LOGIT_COST_USD
        except TypeError:
            return SystemOneAnswers(nouls=nouls), _ESTIMATED_LOGIT_COST_USD

    def decide(
        self,
        state: Any,
        questions: dict[str, Any],
    ) -> tuple[Any, float | None]:
        nouls: dict[str, Any] = {}
        choices: dict[str, Any] = {}
        scores: dict[str, Any] = {}

        binary_qids: list[str] = []
        for q_id, q in questions.items():
            opts = self._extract_options(q)
            score_bounds = self._extract_score_bounds(q)
            if opts is not None:
                c_gate = self._make_gate("choice", self._extract_statement(q), options=opts)
                choices[q_id] = self._to_choice_answer(c_gate.evaluate(state), opts)
            elif score_bounds is not None:
                s_gate = self._make_gate("score", self._extract_statement(q), score_bounds=score_bounds)
                scores[q_id] = self._to_score_answer(
                    s_gate.evaluate(state, save_on_fail=False), score_bounds[0]
                )
            else:
                binary_qids.append(q_id)

        if len(binary_qids) > 1:
            statements = [self._extract_statement(questions[qid]) for qid in binary_qids]
            gate = self._make_gate("binary", statements[0])
            verdicts = gate.evaluate_rubrics(state, statements)
            for q_id, verdict in zip(binary_qids, verdicts, strict=True):
                nouls[q_id] = self._to_noul_answer(verdict)
        elif len(binary_qids) == 1:
            q_id = binary_qids[0]
            gate = self._make_gate("binary", self._extract_statement(questions[q_id]))
            nouls[q_id] = self._to_noul_answer(gate.evaluate(state, save_on_fail=False))

        return self._pack_answers(nouls, choices, scores)

    async def a_decide(
        self,
        state: Any,
        questions: dict[str, Any],
    ) -> tuple[Any, float | None]:
        from logitgate.backends.base import StubBackend
        from logitgate.debiasing.permutation import has_known_or_cached_temperature
        from logitgate.gates.logit_gate import (
            _lazy_calibrate_async,
            _should_lazy_auto_calibrate,
        )

        needs_precal = False
        if self.logit_temperature == "auto":
            inner = getattr(self.backend, "inner", self.backend)
            needs_precal = (
                isinstance(self.backend, LogitBackend)
                and not isinstance(inner, StubBackend)
                and bool(self.model_name and self.model_name.strip().lower() not in ("", "default", "stub"))
                and not has_known_or_cached_temperature(self.model_name, binary=True)
            )
        elif self.logit_temperature is None:
            needs_precal = _should_lazy_auto_calibrate(None, self.model_name, self.backend, binary=True)
        if needs_precal:
            await _lazy_calibrate_async(self.model_name, self.backend, binary=True)

        nouls: dict[str, Any] = {}
        choices: dict[str, Any] = {}
        scores: dict[str, Any] = {}

        binary_qids: list[str] = []
        for q_id, q in questions.items():
            opts = self._extract_options(q)
            score_bounds = self._extract_score_bounds(q)
            if opts is not None:
                c_gate = self._make_gate("choice", self._extract_statement(q), options=opts)
                choices[q_id] = self._to_choice_answer(await c_gate.aevaluate(state), opts)
            elif score_bounds is not None:
                s_gate = self._make_gate("score", self._extract_statement(q), score_bounds=score_bounds)
                scores[q_id] = self._to_score_answer(
                    await s_gate.aevaluate(state, save_on_fail=False), score_bounds[0]
                )
            else:
                binary_qids.append(q_id)

        if len(binary_qids) > 1:
            statements = [self._extract_statement(questions[qid]) for qid in binary_qids]
            gate = self._make_gate("binary", statements[0])
            verdicts = await gate.aevaluate_rubrics(state, statements)
            for q_id, verdict in zip(binary_qids, verdicts, strict=True):
                nouls[q_id] = self._to_noul_answer(verdict)
        elif len(binary_qids) == 1:
            q_id = binary_qids[0]
            gate = self._make_gate("binary", self._extract_statement(questions[q_id]))
            nouls[q_id] = self._to_noul_answer(await gate.aevaluate(state, save_on_fail=False))

        return self._pack_answers(nouls, choices, scores)


def _extract_test_case_candidate(test_case: Any) -> Any:
    actual = getattr(test_case, "actual_output", None)
    if actual is not None:
        return actual
    inp = getattr(test_case, "input", None)
    if inp is not None:
        return inp
    return str(test_case)


class LogitGateMetric(BaseMetric):
    """
    DeepEval metric evaluating LLMTestCase using a 50ms LogitGate.
    """

    def __init__(
        self,
        rubric: str,
        threshold: float | None = None,
        backend: str | LogitBackend | None = None,
        model: str | None = None,
        fail_threshold: float | None = None,
        symmetric_debiasing: bool | None = None,
        logit_temperature: float | Literal["auto"] | None = None,
        preset: Literal["strict", "balanced", "fast_triage"] | None = None,
        name: str = "LogitGate Metric",
        async_mode: bool = False,
    ) -> None:
        super().__init__()
        self.name = name
        self.rubric = rubric
        self.gate = LogitGate(
            rubric=rubric,
            pass_threshold=threshold,
            fail_threshold=fail_threshold,
            backend=backend,
            model=model,
            symmetric_debiasing=symmetric_debiasing,
            logit_temperature=logit_temperature,
            preset=preset,
            save_on_fail=False,
        )
        self._owns_backend: bool = self.gate._owns_backend
        self._closed: bool = False
        self.threshold: float | None = self.gate.pass_threshold
        self.async_mode = async_mode
        self.score: float | None = None
        self.reason: str | None = None
        self.success: bool | None = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.gate.close()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self.gate.aclose()

    def __enter__(self) -> LogitGateMetric:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    async def __aenter__(self) -> LogitGateMetric:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    @property
    def __name__(self) -> str:
        return self.name

    def measure(self, test_case: Any, *args: Any, **kwargs: Any) -> float:
        candidate = _extract_test_case_candidate(test_case)
        verdict = self.gate.evaluate(candidate, save_on_fail=False)
        self.score = verdict.probability if verdict.probability is not None else (1.0 if verdict.passed else 0.0)
        self.success = verdict.passed
        self.reason = verdict.reason
        return self.score

    async def a_measure(self, test_case: Any, *args: Any, **kwargs: Any) -> float:
        candidate = _extract_test_case_candidate(test_case)
        verdict = await self.gate.aevaluate(candidate, save_on_fail=False)
        self.score = verdict.probability if verdict.probability is not None else (1.0 if verdict.passed else 0.0)
        self.success = verdict.passed
        self.reason = verdict.reason
        return self.score

    def is_successful(self) -> bool:
        if self.success is not None:
            return bool(self.success)
        if self.threshold is None or self.score is None:
            return False
        return self.score >= self.threshold


__all__ = [
    "_DEEPEVAL_AVAILABLE",
    "_ESTIMATED_LOGIT_COST_USD",
    "BaseMetric",
    "ChoiceAnswer",
    "ChoiceQuestion",
    "DeepEvalBaseSystemOneModel",
    "LLMTestCase",
    "LogitGateMetric",
    "LogitGateSystemOneModel",
    "NoulAnswer",
    "NoulQuestion",
    "ScoreAnswer",
    "ScoreQuestion",
    "SystemOneAnswers",
    "SystemOneQuestion",
]
