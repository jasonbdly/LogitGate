"""Symlink-safe, bounded, atomic file I/O helpers shared across LogitGate.

All artifact readers use ``O_NOFOLLOW`` + ``os.fstat`` + explicit byte caps to prevent
TOCTOU symlink traversal and unbounded memory reads. All artifact writers reject symlinked
ancestors/targets and atomically replace via ``tempfile.mkstemp`` + ``os.replace``.
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

from logitgate.exceptions import ConfigurationError

DEFAULT_MAX_ARTIFACT_BYTES = 16 * 1024 * 1024  # 16 MiB
DEFAULT_MAX_READ_BYTES = 50 * 1024 * 1024  # 50 MiB


def assert_no_symlink_ancestors(
    target: Path,
    *,
    artifact_name: str = "file",
    exc_cls: type[Exception] = ConfigurationError,
) -> None:
    """Raises ``exc_cls`` if ``target`` or any existing parent directory is a symlink."""
    for ancestor in (target.parent, *target.parent.parents):
        if ancestor.exists() and ancestor.is_symlink():
            raise exc_cls(
                f"Refusing to write {artifact_name} under symlinked directory: {ancestor}"
            )
    if target.is_symlink():
        raise exc_cls(f"Refusing to write {artifact_name} through symlink: {target}")


def atomic_write_text_nofollow(
    path: str | Path,
    text: str,
    *,
    artifact_name: str = "file",
    mode: int = 0o600,
    fsync: bool = False,
    exc_cls: type[Exception] = ConfigurationError,
) -> Path:
    """Atomically writes UTF-8 ``text`` to ``path``, rejecting symlinks on target and parents."""
    if isinstance(path, str) and not path.strip():
        raise exc_cls(f"{artifact_name} save path cannot be empty.")
    target = Path(path)
    try:
        assert_no_symlink_ancestors(target, artifact_name=artifact_name, exc_cls=exc_cls)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        fd_owned = True
        try:
            with contextlib.suppress(AttributeError, OSError):
                os.fchmod(fd, mode)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                fd_owned = False
                handle.write(text)
                handle.flush()
                if fsync:
                    with contextlib.suppress(OSError):
                        os.fsync(handle.fileno())
            if target.is_symlink():
                raise exc_cls(f"Refusing to overwrite symlinked {artifact_name}: {target}")
            os.replace(tmp_path, target)
        except BaseException:
            if fd_owned:
                with contextlib.suppress(OSError):
                    os.close(fd)
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise
    except exc_cls:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise exc_cls(f"Failed to save {artifact_name} to '{target}': {exc}") from exc
    return target


def atomic_write_json_nofollow(
    path: str | Path,
    payload_obj: Any,
    *,
    artifact_name: str,
    indent: int = 2,
    mode: int = 0o600,
    fsync: bool = False,
    exc_cls: type[Exception] = ConfigurationError,
) -> Path:
    """Atomically writes ``payload_obj`` as JSON, rejecting symlinks on target and parents."""
    try:
        payload = json.dumps(payload_obj, indent=indent, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise exc_cls(f"Failed to serialize {artifact_name} to JSON: {exc}") from exc
    return atomic_write_text_nofollow(
        path,
        payload,
        artifact_name=artifact_name,
        mode=mode,
        fsync=fsync,
        exc_cls=exc_cls,
    )


def read_regular_text_nofollow(
    path: str | Path,
    *,
    artifact_name: str = "file",
    max_bytes: int = DEFAULT_MAX_READ_BYTES,
    exc_cls: type[Exception] = ConfigurationError,
) -> str:
    """Reads UTF-8 text from a regular file using ``O_NOFOLLOW`` and explicit size bounds."""
    if isinstance(path, str) and not path.strip():
        raise exc_cls(f"{artifact_name} load path cannot be empty.")
    target = Path(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        if target.is_symlink():
            raise exc_cls(f"Refusing to load {artifact_name} from symlink: {target}")
        fd = os.open(target, flags)
    except exc_cls:
        raise
    except OSError as exc:
        raise exc_cls(f"Failed to open {artifact_name} at '{target}': {exc}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise exc_cls(f"{artifact_name} path is not a regular file: {target}")
        if st.st_size > max_bytes:
            raise exc_cls(
                f"{artifact_name} file '{target}' exceeds maximum size ({st.st_size} > {max_bytes} bytes)"
            )
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = -1
            raw = handle.read(max_bytes + 1)
    except exc_cls:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise exc_cls(f"Failed to read {artifact_name} from '{target}': {exc}") from exc
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)

    if len(raw.encode("utf-8")) > max_bytes:
        raise exc_cls(
            f"{artifact_name} file '{target}' exceeds maximum size ({max_bytes} bytes)"
        )
    return raw


def read_json_nofollow(
    path: str | Path,
    *,
    artifact_name: str = "JSON file",
    max_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    exc_cls: type[Exception] = ConfigurationError,
) -> Any:
    """Loads any JSON value from a regular file using ``O_NOFOLLOW`` and size bounds."""
    raw = read_regular_text_nofollow(
        path,
        artifact_name=artifact_name,
        max_bytes=max_bytes,
        exc_cls=exc_cls,
    )
    try:
        return json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise exc_cls(f"Invalid JSON in {artifact_name} '{path}': {exc}") from exc


def read_json_object_nofollow(
    path: str | Path,
    *,
    artifact_name: str,
    max_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    exc_cls: type[Exception] = ConfigurationError,
) -> dict[str, Any]:
    """Loads a JSON object (``dict``) from a regular file using ``O_NOFOLLOW``."""
    parsed = read_json_nofollow(
        path,
        artifact_name=artifact_name,
        max_bytes=max_bytes,
        exc_cls=exc_cls,
    )
    if not isinstance(parsed, dict):
        raise exc_cls(
            f"{artifact_name} '{path}' must contain a top-level JSON object, got {type(parsed).__name__}"
        )
    return parsed
