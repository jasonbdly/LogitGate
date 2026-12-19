"""Compatibility re-exports for ``logitgate._io``."""

from __future__ import annotations

from logitgate._io import (
    DEFAULT_MAX_ARTIFACT_BYTES as _DEFAULT_MAX_ARTIFACT_BYTES,
)
from logitgate._io import (
    atomic_write_json_nofollow,
    atomic_write_text_nofollow,
    read_json_nofollow,
    read_json_object_nofollow,
    read_regular_text_nofollow,
)

__all__ = [
    "_DEFAULT_MAX_ARTIFACT_BYTES",
    "atomic_write_json_nofollow",
    "atomic_write_text_nofollow",
    "read_json_nofollow",
    "read_json_object_nofollow",
    "read_regular_text_nofollow",
]
