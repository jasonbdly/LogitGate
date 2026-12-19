"""Optional DeepEval imports with lightweight fallback stubs when DeepEval is not installed."""

from __future__ import annotations

from typing import Any

try:
    from deepeval.metrics import BaseMetric
    from deepeval.models import DeepEvalBaseSystemOneModel
    from deepeval.models.system_one.schema import (
        ChoiceAnswer,
        ChoiceQuestion,
        NoulAnswer,
        NoulQuestion,
        ScoreAnswer,
        ScoreQuestion,
        SystemOneAnswers,
        SystemOneQuestion,
    )
    from deepeval.test_case import LLMTestCase

    _DEEPEVAL_AVAILABLE = True
except ImportError:
    _DEEPEVAL_AVAILABLE = False

    class BaseMetric:  # type: ignore[no-redef]
        def __init__(self) -> None:
            pass

    class DeepEvalBaseSystemOneModel:  # type: ignore[no-redef]
        def __init__(self, model: str = "default") -> None:
            self.model = model

    class NoulAnswer:  # type: ignore[no-redef]
        def __init__(self, probability: float = 0.5) -> None:
            self.probability = probability

    class ChoiceAnswer:  # type: ignore[no-redef]
        def __init__(
            self,
            choice: str = "A",
            probabilities: dict[str, float] | None = None,
            confidence: float = 1.0,
        ) -> None:
            self.choice = choice
            self.probabilities = probabilities or {}
            self.confidence = confidence

    class ScoreAnswer:  # type: ignore[no-redef]
        def __init__(
            self,
            score: float = 3.0,
            probabilities: dict[Any, float] | None = None,
            confidence: float = 1.0,
        ) -> None:
            self.score = score
            self.probabilities = probabilities or {}
            self.confidence = confidence

    class NoulQuestion:  # type: ignore[no-redef]
        def __init__(self, instructions: str = "", statement: str = "") -> None:
            self.instructions = instructions or statement
            self.statement = statement or instructions

    class ChoiceQuestion:  # type: ignore[no-redef]
        def __init__(
            self,
            question: str = "",
            options: dict[str, str] | None = None,
            instructions: str = "",
            statement: str = "",
        ) -> None:
            self.question = question or instructions or statement
            self.instructions = instructions or question or statement
            self.statement = statement or question or instructions
            self.options = options or {}

    class ScoreQuestion:  # type: ignore[no-redef]
        def __init__(
            self,
            rubric: str = "",
            min_score: int = 1,
            max_score: int = 5,
            instructions: str = "",
            statement: str = "",
        ) -> None:
            self.rubric = rubric or instructions or statement
            self.instructions = instructions or rubric or statement
            self.statement = statement or rubric or instructions
            self.min_score = min_score
            self.max_score = max_score

    class SystemOneAnswers:  # type: ignore[no-redef]
        def __init__(
            self,
            nouls: dict[str, Any] | None = None,
            choices: dict[str, Any] | None = None,
            scores: dict[str, Any] | None = None,
        ) -> None:
            self.nouls = nouls or {}
            if choices is not None:
                self.choices = choices
            if scores is not None:
                self.scores = scores

    class SystemOneQuestion(NoulQuestion):  # type: ignore[no-redef]
        pass

    class LLMTestCase:  # type: ignore[no-redef]
        def __init__(self, input: str = "", actual_output: str = "") -> None:  # noqa: A002
            self.input = input
            self.actual_output = actual_output


__all__ = [
    "_DEEPEVAL_AVAILABLE",
    "BaseMetric",
    "ChoiceAnswer",
    "ChoiceQuestion",
    "DeepEvalBaseSystemOneModel",
    "LLMTestCase",
    "NoulAnswer",
    "NoulQuestion",
    "ScoreAnswer",
    "ScoreQuestion",
    "SystemOneAnswers",
    "SystemOneQuestion",
]
