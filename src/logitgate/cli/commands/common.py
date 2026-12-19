from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

from logitgate.cli.style import sanitize_terminal_text

if TYPE_CHECKING:
    from logitgate.cache import VerdictCache

EXIT_OK = 0
EXIT_FAILED = 1  # verdict failed, or bad input
EXIT_BACKEND_ERROR = 2  # could not reach / use the backend


def cli_error(message: str, *, exit_code: int = EXIT_FAILED) -> int:
    """Writes a terminal-sanitized error message to stderr and returns ``exit_code``."""
    sys.stderr.write(f"{sanitize_terminal_text(message)}\n")
    return exit_code


def read_candidate_input(
    args: argparse.Namespace,
    *,
    missing_message: str = "Error: Either --candidate or --file must be specified.",
) -> str | None:
    """Reads candidate text from ``--file``, ``--candidate``, or piped stdin.

    Returns ``None`` after emitting a sanitized error to stderr when input is missing or unreadable.
    """
    if args.file is not None:
        try:
            with open(args.file, encoding="utf-8") as f:
                return f.read()
        except (OSError, UnicodeDecodeError) as exc:
            cli_error(f"Error reading file '{args.file}': {exc}")
            return None
    if args.candidate is not None:
        return str(args.candidate)
    if not sys.stdin.isatty():
        try:
            return sys.stdin.read()
        except (OSError, UnicodeDecodeError) as exc:
            cli_error(f"Error reading stdin: {exc}")
            return None
    cli_error(missing_message)
    return None


def resolve_cli_cache(cache_arg: str | None) -> VerdictCache | None:
    """Instantiates an in-memory or SQLite ``VerdictCache`` from a CLI ``--cache`` value."""
    if cache_arg is None:
        return None
    from logitgate.cache import VerdictCache

    return VerdictCache() if cache_arg == "memory" else VerdictCache(path=cache_arg)
