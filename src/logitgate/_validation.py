"""Shared internal parameter-validation and priority-resolution helpers.

Centralizes strict Python numeric/boolean/string validation (rejecting ``bool`` in numeric
checks and non-finite floats) so gate, backend, calibration, and telemetry constructors
stay concise and uniform.
"""

from __future__ import annotations

import math
from typing import Any, TypeVar

from logitgate.exceptions import ConfigurationError

_T = TypeVar("_T")


def first_not_none(*values: _T | None) -> _T | None:
    """Returns the first value in ``values`` that is not ``None``, or ``None``."""
    for value in values:
        if value is not None:
            return value
    return None


def require_bool(
    value: Any,
    name: str,
    *,
    exc_cls: type[Exception] = ConfigurationError,
) -> bool:
    """Validates that ``value`` is strictly a ``bool``."""
    if not isinstance(value, bool):
        raise exc_cls(f"{name} must be a bool, got {type(value).__name__}")
    return value


def require_int_ge(
    value: Any,
    name: str,
    minimum: int,
    *,
    exc_cls: type[Exception] = ConfigurationError,
) -> int:
    """Validates that ``value`` is an ``int`` (excluding ``bool``) >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise exc_cls(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def require_finite_float(
    value: Any,
    name: str,
    *,
    exc_cls: type[Exception] = ConfigurationError,
) -> float:
    """Validates that ``value`` is a finite real number (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc_cls(f"{name} must be a finite float, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise exc_cls(f"{name} must be a finite float, got {value!r}")
    return result


def require_unit_float(
    value: Any,
    name: str,
    *,
    inclusive_low: bool = True,
    inclusive_high: bool = True,
    exc_cls: type[Exception] = ConfigurationError,
) -> float:
    """Validates that ``value`` is a finite float in the unit interval ``[0.0, 1.0]``."""
    result = require_finite_float(value, name, exc_cls=exc_cls)
    low_ok = result >= 0.0 if inclusive_low else result > 0.0
    high_ok = result <= 1.0 if inclusive_high else result < 1.0
    if not (low_ok and high_ok):
        low_b = "[" if inclusive_low else "("
        high_b = "]" if inclusive_high else ")"
        raise exc_cls(f"{name} must be in {low_b}0.0, 1.0{high_b}, got {value!r}")
    return result


def require_positive_float(
    value: Any,
    name: str,
    *,
    exc_cls: type[Exception] = ConfigurationError,
) -> float:
    """Validates that ``value`` is a finite float strictly greater than 0.0."""
    result = require_finite_float(value, name, exc_cls=exc_cls)
    if result <= 0.0:
        raise exc_cls(f"{name} must be a finite float > 0.0, got {value!r}")
    return result


def require_non_negative_float(
    value: Any,
    name: str,
    *,
    exc_cls: type[Exception] = ConfigurationError,
) -> float:
    """Validates that ``value`` is a finite float >= 0.0."""
    result = require_finite_float(value, name, exc_cls=exc_cls)
    if result < 0.0:
        raise exc_cls(f"{name} must be a finite float >= 0.0, got {value!r}")
    return result


def require_non_empty_str(
    value: Any,
    name: str,
    *,
    exc_cls: type[Exception] = ConfigurationError,
) -> str:
    """Validates that ``value`` is a non-empty, non-whitespace ``str``."""
    if not isinstance(value, str) or not value.strip():
        raise exc_cls(f"{name} must be a non-empty string, got {value!r}")
    return value
