from __future__ import annotations

import ast
import json
import re
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from logitgate.backends.base import strip_reasoning_blocks
from logitgate.exceptions import ConfigurationError
from logitgate.gates.base import TIER_DETERMINISTIC, BaseGate
from logitgate.models import DecisionStatus, LayerTrace, Verdict

# Fallback import scanner for code that doesn't parse (e.g. a snippet with a syntax error
# when only `forbidden_imports` is enabled). Captures `os.path` from `import os.path` and
# `from os.path import join`. Uses horizontal whitespace `[ \t]` and non-empty module names
# to avoid quadratic backtracking on long runs of newlines or identifiers.
_IMPORT_STMT_RE = re.compile(
    r"(?:^|;)[ \t]*(?:from[ \t]+([a-zA-Z0-9_\.]+)[ \t]+import[ \t]+([a-zA-Z0-9_\., \t\*]+)|import[ \t]+([a-zA-Z0-9_\., \t]+))",
    re.MULTILINE,
)
_DYNAMIC_IMPORT_RE = re.compile(
    r"(?:\b__import__|\bimport_module)[ \t]*\([ \t]*['\"]([a-zA-Z0-9_\.]+)['\"]"
)
_FENCED_BLOCK_RE = re.compile(r"```[^\r\n`]*\r?\n(.*?)```", re.DOTALL)
_INLINE_FENCE_RE = re.compile(r"```(.*?)```", re.DOTALL)
_MAX_JSON_DECODE_ATTEMPTS = 128


def normalize_candidate(candidate: Any) -> Any:
    """Strips `<think>...</think>` reasoning traces and unwraps markdown code fences if present.

    Non-string candidates (such as pre-parsed `dict` or `list` objects) are returned unchanged.
    """
    if not isinstance(candidate, str):
        return candidate
    cleaned = strip_reasoning_blocks(candidate)
    match = _FENCED_BLOCK_RE.search(cleaned)
    if match:
        return match.group(1).strip()
    inline_match = _INLINE_FENCE_RE.search(cleaned)
    if inline_match:
        return inline_match.group(1).strip()
    return cleaned.strip()


def _extract_json_with_span(text: str, *, prefer_object: bool = False) -> tuple[Any, str]:
    """Attempts `json.loads` first, then falls back to `raw_decode` on embedded JSON.

    Returns `(parsed_object, json_substring)`.
    """
    normalized = normalize_candidate(text)
    try:
        return json.loads(normalized), normalized
    except (json.JSONDecodeError, RecursionError) as err:
        if isinstance(err, RecursionError):
            first_err = json.JSONDecodeError("Maximum JSON nesting depth exceeded", normalized, 0)
        else:
            first_err = err

    decoder = json.JSONDecoder()
    n = len(normalized)
    fallback_obj: Any = None
    fallback_span: str = normalized
    has_fallback = False
    attempts = 0
    idx = 0

    while idx < n:
        ch = normalized[idx]
        if ch in ("{", "["):
            try:
                obj, end = decoder.raw_decode(normalized, idx)
            except (json.JSONDecodeError, RecursionError):
                attempts += 1
                if attempts >= _MAX_JSON_DECODE_ATTEMPTS:
                    break
                idx += 1
                continue
            span = normalized[idx:end]
            if prefer_object:
                if isinstance(obj, dict):
                    return obj, span
                if not has_fallback:
                    fallback_obj = obj
                    fallback_span = span
                    has_fallback = True
            else:
                if isinstance(obj, dict) or (isinstance(obj, list) and (not obj or isinstance(obj[0], dict))):
                    return obj, span
                if not has_fallback:
                    fallback_obj = obj
                    fallback_span = span
                    has_fallback = True
            # Advance past the decoded value so we never re-scan inner brackets of a top-level array/object.
            idx = max(idx + 1, end)
        else:
            idx += 1

    if has_fallback:
        return fallback_obj, fallback_span

    raise first_err


def _extract_json_from_text(text: str, *, prefer_object: bool = False) -> Any:
    """Attempts `json.loads` first, then falls back to `raw_decode` on embedded JSON."""
    obj, _ = _extract_json_with_span(text, prefer_object=prefer_object)
    return obj


def _compile_user_pattern(pattern: str) -> re.Pattern[str] | None:
    """Compiles a user-supplied pattern once. ``None`` means "treat as a literal substring".

    Users routinely pass strings like ``"eval("`` or ``"$HOME"`` that are invalid or
    unintended regexes, so invalid patterns degrade to literal matching instead of raising.
    """
    try:
        return re.compile(pattern)
    except re.error:
        return None


def _detect_dag_cycle(tasks: list[dict[str, Any]]) -> str | None:
    """Validates that every dependency exists and the dependency graph is acyclic.

    Uses Kahn's algorithm with a deque, so it runs in O(V + E). (``list.pop(0)`` is O(V) per
    pop, which makes the whole sort O(V^2) on large plans.) Node order follows the input so
    error messages are stable across runs and don't depend on hash seeds.

    Returns:
        A human-readable error message, or ``None`` if the graph is a valid DAG.
    """
    if not isinstance(tasks, list):
        return f"Expected list of tasks for DAG check, got {type(tasks).__name__}"

    task_ids: dict[str, None] = {}  # insertion-ordered set
    for t in tasks:
        if not isinstance(t, dict):
            return f"Expected task node to be dict, got {type(t).__name__}"
        tid = t.get("id") if t.get("id") is not None else t.get("task_id")
        if tid is None or str(tid).strip() == "":
            return f"Task node missing required 'id' or 'task_id': {t}"
        tid_str = str(tid)
        if tid_str in task_ids:
            return f"Duplicate task ID '{tid_str}' in DAG"
        task_ids[tid_str] = None

    adj: dict[str, list[str]] = {tid: [] for tid in task_ids}
    in_degree: dict[str, int] = dict.fromkeys(task_ids, 0)

    for t in tasks:
        raw_tid = t.get("id") if t.get("id") is not None else t.get("task_id")
        tid = str(raw_tid)
        deps = t.get("dependencies") if t.get("dependencies") is not None else t.get("deps")
        if deps is None:
            deps = []
        if not isinstance(deps, (list, tuple)):
            return f"Task '{tid}' dependencies must be a list, got {type(deps).__name__}"
        for dep in deps:
            dep_str = str(dep)
            if dep_str not in task_ids:
                return f"Missing dependency: task '{tid}' depends on non-existent task '{dep_str}'"
            adj[dep_str].append(tid)
            in_degree[tid] += 1

    ready = deque(tid for tid, deg in in_degree.items() if deg == 0)
    visited_count = 0
    while ready:
        curr = ready.popleft()
        visited_count += 1
        for neighbor in adj[curr]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                ready.append(neighbor)

    if visited_count != len(task_ids):
        unresolved = [tid for tid, deg in in_degree.items() if deg > 0]
        return f"Cycle detected in task dependencies among: {unresolved}"
    return None


_JSON_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}


def _matches_json_type(val: Any, expected_spec: Any) -> bool:
    if isinstance(expected_spec, str):
        if expected_spec not in _JSON_TYPE_MAP:
            return True
        if isinstance(val, bool) and expected_spec in ("integer", "number"):
            return False
        return isinstance(val, _JSON_TYPE_MAP[expected_spec])
    if isinstance(expected_spec, (list, tuple)):
        return any(_matches_json_type(val, item) for item in expected_spec)
    return True


def _is_standard_json_schema(schema: Mapping[str, Any]) -> bool:
    return any(
        k in schema
        for k in ("$schema", "properties", "required", "items", "additionalProperties")
    ) or (
        set(schema.keys()) <= {"type", "title", "description", "enum"}
        and isinstance(schema.get("type"), (str, list, tuple))
    )


def _validate_standard_json_schema(
    obj: Any,
    schema: Mapping[str, Any],
    *,
    path: str,
    is_root: bool,
) -> tuple[str, str, dict[str, Any] | None] | None:
    if "type" in schema:
        top_type = schema["type"]
        if not _matches_json_type(obj, top_type):
            if is_root and path == "root":
                return (
                    ASTFailureCode.JSON_TYPE_ERROR,
                    f"Expected JSON {top_type} for schema validation, got {type(obj).__name__}",
                    None,
                )
            return (
                ASTFailureCode.JSON_SCHEMA_VALIDATION_ERROR,
                f"At {path}: expected {top_type}, got {type(obj).__name__}",
                {"path": path, "expected_type": top_type},
            )
    elif not isinstance(obj, dict) and (
        is_root
        or "properties" in schema
        or "required" in schema
        or "additionalProperties" in schema
    ):
        if is_root and path == "root":
            return (
                ASTFailureCode.JSON_TYPE_ERROR,
                f"Expected JSON object (dict) for schema validation, got {type(obj).__name__}",
                None,
            )
        return (
            ASTFailureCode.JSON_SCHEMA_VALIDATION_ERROR,
            f"At {path}: expected object/dict, got {type(obj).__name__}",
            {"path": path, "expected_type": "object"},
        )

    if "enum" in schema and isinstance(schema["enum"], (list, tuple)) and obj not in schema["enum"]:
        return (
            ASTFailureCode.JSON_SCHEMA_VALIDATION_ERROR,
            f"At {path}: value {obj!r} not in enum {schema['enum']!r}",
            {"path": path},
        )

    if isinstance(obj, list):
        items_spec = schema.get("items")
        if isinstance(items_spec, Mapping):
            for idx_item, elem in enumerate(obj):
                item_err = _validate_standard_json_schema(
                    elem, items_spec, path=f"{path}[{idx_item}]", is_root=False
                )
                if item_err is not None:
                    return item_err
    elif isinstance(obj, dict):
        required_keys = schema.get("required")
        if isinstance(required_keys, (list, tuple, set)):
            for req_key in required_keys:
                if req_key not in obj:
                    msg = (
                        f"Missing required JSON key: '{req_key}'"
                        if is_root and path == "root"
                        else f"At {path}: missing required property '{req_key}'"
                    )
                    return (
                        ASTFailureCode.JSON_SCHEMA_VALIDATION_ERROR,
                        msg,
                        {"missing_key": req_key},
                    )

        if schema.get("additionalProperties") is False:
            props_map = schema.get("properties")
            allowed = set(props_map.keys()) if isinstance(props_map, Mapping) else set()
            for key in obj:
                if key not in allowed:
                    return (
                        ASTFailureCode.JSON_SCHEMA_VALIDATION_ERROR,
                        f"At {path}: additional property '{key}' is not allowed",
                        {"additional_property": key},
                    )

        props = schema.get("properties")
        if isinstance(props, Mapping):
            for prop_name, prop_def in props.items():
                if prop_name in obj and isinstance(prop_def, Mapping):
                    child_path = f"{path}.{prop_name}" if path != "root" else prop_name
                    prop_err = _validate_standard_json_schema(
                        obj[prop_name], prop_def, path=child_path, is_root=False
                    )
                    if prop_err is not None:
                        return prop_err

    return None


def _validate_dict_json_schema_detailed(
    obj: Any,
    schema: Mapping[str, Any],
    *,
    path: str = "root",
) -> tuple[str, str, dict[str, Any] | None] | None:
    if _is_standard_json_schema(schema):
        return _validate_standard_json_schema(obj, schema, path=path, is_root=True)

    if not isinstance(obj, dict):
        if path == "root":
            return (
                ASTFailureCode.JSON_TYPE_ERROR,
                f"Expected JSON object (dict) for schema validation, got {type(obj).__name__}",
                None,
            )
        return (
            ASTFailureCode.JSON_SCHEMA_VALIDATION_ERROR,
            f"At {path}: expected object/dict, got {type(obj).__name__}",
            {"path": path, "expected_type": "object"},
        )

    for key, expected in schema.items():
        if key not in obj:
            return (
                ASTFailureCode.JSON_SCHEMA_VALIDATION_ERROR,
                f"Missing required JSON key: '{key}'",
                {"missing_key": key},
            )
        val = obj[key]
        if isinstance(expected, str) and expected in _JSON_TYPE_MAP:
            if not _matches_json_type(val, expected):
                return (
                    ASTFailureCode.JSON_SCHEMA_VALIDATION_ERROR,
                    f"Key '{key}' expected type {expected}, got {type(val).__name__}",
                    {"property": key, "expected_type": expected},
                )
        elif isinstance(expected, type) and (
            not isinstance(val, expected)
            or (isinstance(val, bool) and expected in (int, float))
        ):
            return (
                ASTFailureCode.JSON_SCHEMA_VALIDATION_ERROR,
                f"Key '{key}' expected type {expected.__name__}, got {type(val).__name__}",
                {"property": key, "expected_type": expected.__name__},
            )
    return None


def validate_dict_json_schema(
    obj: Any,
    schema: Mapping[str, Any],
    *,
    path: str = "root",
) -> str | None:
    """Validates ``obj`` against a JSON Schema mapping (or shorthand ``{key: type}`` dict).

    Returns a human-readable error message on failure, or ``None`` if valid.
    """
    err_info = _validate_dict_json_schema_detailed(obj, schema, path=path)
    return err_info[1] if err_info is not None else None


class ASTFailureCode:
    """Standardized failure codes for Layer 0 deterministic AST and contract verification."""

    MIN_LENGTH_VIOLATION = "MIN_LENGTH_VIOLATION"
    MAX_LENGTH_VIOLATION = "MAX_LENGTH_VIOLATION"
    JSON_SYNTAX_ERROR = "JSON_SYNTAX_ERROR"
    JSON_TYPE_ERROR = "JSON_TYPE_ERROR"
    JSON_SCHEMA_VALIDATION_ERROR = "JSON_SCHEMA_VALIDATION_ERROR"
    SYNTAX_ERROR = "SYNTAX_ERROR"
    FORBIDDEN_IMPORT = "FORBIDDEN_IMPORT"
    FORBIDDEN_PATTERN = "FORBIDDEN_PATTERN"
    MISSING_SECTION = "MISSING_SECTION"
    DAG_CYCLE_DETECTED = "DAG_CYCLE_DETECTED"
    CUSTOM_VALIDATOR_FAILED = "CUSTOM_VALIDATOR_FAILED"


class ASTGate(BaseGate):
    """Deterministic CPU verification and BYO validator integration gate (Layer 0).

    Executes in under 0.1ms using native CPU parsing or third-party validators without
    invoking any LLM. Designed as a minimal integration surface between LogitGate cascades
    and any bring-your-own (BYO) syntactic parser or schema validator (Pydantic, `jsonschema`,
    Tree-sitter, SQLGlot, `ast.parse`, etc.).

    Validator contract:
        - Returns `True`, `None`, or any non-`False` parsed object without raising -> PASSED
        - Returns `False` or `(False, "reason")` -> FAILED
        - Raises any `Exception` (`ValidationError`, `SyntaxError`, `ValueError`, etc.) -> FAILED

    Args:
        *pos_validators: Positional validator callables, Pydantic `BaseModel` classes, or `TypeAdapter`s.
        syntax: When True, parses the candidate as Python code via `ast.parse`.
        forbidden_imports: Sequence of module names prohibited from being imported.
        forbidden_patterns: Sequence of regular expressions prohibited in the artifact.
        required_sections: Sequence of string headers or regex patterns required to be present.
        acyclic_dag: When True, interprets candidate as a list/dict of task nodes and ensures
            all dependencies exist and form an acyclic directed graph (DAG).
        json_schema: Pydantic `BaseModel` class or JSON schema dictionary to validate against.
        min_length: Minimum allowed character length of the artifact.
        max_length: Maximum allowed character length of the artifact.
        validators: Sequence of custom callables or validators `fn(candidate) -> Any`.
        normalize: When True, strips `<think>...</think>` blocks and unwraps markdown code fences
            (or extracts embedded JSON) before running checks. May also be a custom preprocessor
            callable `fn(candidate) -> Any`.
        name: Identifier for this gate instance.
    """

    layer_tier = TIER_DETERMINISTIC
    # A passing structural check carries no semantic signal: a downstream judge must still run.
    can_fast_path = False

    def __init__(
        self,
        *pos_validators: Any,
        syntax: bool = False,
        forbidden_imports: Sequence[str] | None = None,
        forbidden_patterns: Sequence[str] | None = None,
        required_sections: Sequence[str] | None = None,
        acyclic_dag: bool = False,
        json_schema: dict[str, Any] | type[BaseModel] | None = None,
        min_length: int | None = None,
        max_length: int | None = None,
        validators: Sequence[Callable[[Any], Any]] | None = None,
        normalize: bool | Callable[[Any], Any] = False,
        save_on_fail: bool | None = None,
        telemetry_sink: Any = None,
        cache: Any = None,
        name: str = "ASTGate",
    ) -> None:
        from logitgate.cache import resolve_verdict_cache
        from logitgate.telemetry.sinks import resolve_telemetry_sink

        resolved_sink = resolve_telemetry_sink(telemetry_sink)
        owns_sink = isinstance(telemetry_sink, str) or hasattr(telemetry_sink, "__fspath__")
        try:
            resolved_cache = resolve_verdict_cache(cache)
        except BaseException:
            if owns_sink and resolved_sink is not None and resolved_sink is not False:
                resolved_sink.close()
            raise
        if min_length is not None and (isinstance(min_length, bool) or not isinstance(min_length, int) or min_length < 0):
            raise ConfigurationError(f"min_length must be a non-negative integer, got {min_length!r}")
        if max_length is not None and (isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 0):
            raise ConfigurationError(f"max_length must be a non-negative integer, got {max_length!r}")
        if min_length is not None and max_length is not None and min_length > max_length:
            raise ConfigurationError(
                f"min_length ({min_length}) cannot exceed max_length ({max_length})"
            )

        combined_validators: list[Any] = []
        for item in pos_validators:
            if isinstance(item, bool):
                syntax = item
            elif isinstance(item, dict) and json_schema is None:
                json_schema = item
            elif isinstance(item, (list, tuple, set)):
                combined_validators.extend(item)
            elif item is not None:
                combined_validators.append(item)
        if validators:
            combined_validators.extend(validators)

        self.syntax = syntax
        self.forbidden_imports = list(forbidden_imports) if forbidden_imports else None
        self.forbidden_patterns = list(forbidden_patterns) if forbidden_patterns else None
        self.required_sections = list(required_sections) if required_sections else None
        self.acyclic_dag = acyclic_dag
        self.json_schema = json_schema
        self.min_length = min_length
        self.max_length = max_length
        self.validators = combined_validators if combined_validators else None
        self.normalize = normalize
        self.save_on_fail = save_on_fail
        self.telemetry_sink = resolved_sink
        self.cache = resolved_cache
        self.name = name
        self._owns_backend = False
        self._owns_cache = isinstance(cache, (str, Path))
        self._owns_sink = owns_sink
        self._forbidden_res = [(p, _compile_user_pattern(p)) for p in self.forbidden_patterns or []]
        self._required_res = [(s, _compile_user_pattern(s)) for s in self.required_sections or []]

    def replay_config(self) -> dict[str, Any]:
        """Returns the gate constructor config needed to replay this gate from a snapshot."""
        config: dict[str, Any] = {
            "gate_type": "ASTGate",
            "name": self.name,
            "syntax": self.syntax,
        }
        effective_schema = None
        if isinstance(self.json_schema, type) and issubclass(self.json_schema, BaseModel):
            effective_schema = self.json_schema.model_json_schema()
        elif isinstance(self.json_schema, dict):
            effective_schema = self.json_schema
        elif (pyd_model := getattr(self, "pydantic_model", None)) is not None:
            effective_schema = pyd_model.model_json_schema()

        if effective_schema is not None:
            config["json_schema"] = effective_schema
        if self.required_sections:
            config["required_sections"] = list(self.required_sections)
        req_pats = getattr(self, "required_patterns", None)
        if req_pats:
            config["required_patterns"] = list(req_pats)
        if self.forbidden_patterns:
            config["forbidden_patterns"] = list(self.forbidden_patterns)
        if self.forbidden_imports:
            config["forbidden_imports"] = list(self.forbidden_imports)
        if self.max_length is not None:
            config["max_length"] = self.max_length
        if self.min_length is not None:
            config["min_length"] = self.min_length
        if isinstance(self.normalize, bool) and self.normalize:
            config["normalize"] = self.normalize
        if self.acyclic_dag:
            config["acyclic_dag"] = self.acyclic_dag
        return config

    def with_normalize(self, normalize: bool | Callable[[Any], Any]) -> ASTGate:
        """Returns a new ``ASTGate`` preserving this gate's config with an updated ``normalize`` setting."""
        return ASTGate(
            syntax=self.syntax,
            forbidden_imports=self.forbidden_imports,
            forbidden_patterns=self.forbidden_patterns,
            required_sections=self.required_sections,
            acyclic_dag=self.acyclic_dag,
            json_schema=self.json_schema,
            min_length=self.min_length,
            max_length=self.max_length,
            validators=self.validators,
            normalize=normalize,
            save_on_fail=self.save_on_fail,
            telemetry_sink=self.telemetry_sink,
            cache=self.cache,
            name=self.name,
        )

    def __repr__(self) -> str:
        features = []
        if self.syntax:
            features.append("syntax=True")
        if self.forbidden_imports:
            features.append(f"forbidden_imports={self.forbidden_imports!r}")
        if self.forbidden_patterns:
            features.append(f"forbidden_patterns={self.forbidden_patterns!r}")
        if self.required_sections:
            features.append(f"required_sections={self.required_sections!r}")
        if self.acyclic_dag:
            features.append("acyclic_dag=True")
        if self.json_schema:
            schema_name = getattr(self.json_schema, "__name__", str(self.json_schema))
            features.append(f"json_schema={schema_name}")
        if self.min_length is not None:
            features.append(f"min_length={self.min_length}")
        if self.max_length is not None:
            features.append(f"max_length={self.max_length}")
        if self.validators:
            features.append(f"validators=[{len(self.validators)} callables]")
        if self.normalize:
            features.append(f"normalize={self.normalize!r}")
        feat_str = f", {', '.join(features)}" if features else ""
        return f"ASTGate(name='{self.name}'{feat_str})"

    def _fail(
        self,
        err: str,
        code: str,
        t0: float,
        metadata: dict[str, Any] | None = None,
        candidate: Any = None,
        call_kwargs: dict[str, Any] | None = None,
    ) -> Verdict:
        latency = (time.perf_counter() - t0) * 1000.0
        meta: dict[str, Any] = {"failure_code": code}
        if metadata:
            meta.update(metadata)
        trace = LayerTrace(
            layer_name=self.name,
            status=DecisionStatus.FAILED,
            latency_ms=latency,
            diagnostic_report=err,
            failure_code=code,
            metadata=meta,
        )
        verdict = Verdict(
            passed=False,
            status=DecisionStatus.FAILED,
            triggered_layer=self.name,
            total_latency_ms=latency,
            total_tokens_generated=0,
            reason=err,
            traces=[trace],
        )
        return self._finalize_verdict(verdict, candidate, call_kwargs=call_kwargs)

    @staticmethod
    def _extract_imports_from_source(source: str, parsed_ast: ast.AST | None = None) -> set[str]:
        found_imports: set[str] = set()
        if parsed_ast is None:
            try:
                parsed_ast = ast.parse(source)
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                parsed_ast = None
        if parsed_ast is not None:
            for node in ast.walk(parsed_ast):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        found_imports.add(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        found_imports.add(node.module)
                        for alias in node.names:
                            if alias.name and alias.name != "*":
                                found_imports.add(f"{node.module}.{alias.name}")
                    else:
                        for alias in node.names:
                            if alias.name and alias.name != "*":
                                found_imports.add(alias.name)
                elif isinstance(node, ast.Call):
                    is_dunder_import = (
                        isinstance(node.func, ast.Name) and node.func.id == "__import__"
                    ) or (
                        isinstance(node.func, ast.Attribute) and node.func.attr == "__import__"
                    )
                    is_import_module = (
                        isinstance(node.func, ast.Name) and node.func.id == "import_module"
                    ) or (
                        isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"
                    )
                    if is_dunder_import or is_import_module:
                        dyn_arg: ast.expr | None = node.args[0] if node.args else None
                        if dyn_arg is None:
                            for kw in node.keywords:
                                if kw.arg == "name":
                                    dyn_arg = kw.value
                                    break
                        if (
                            isinstance(dyn_arg, ast.Constant)
                            and isinstance(dyn_arg.value, str)
                            and dyn_arg.value.strip()
                        ):
                            found_imports.add(dyn_arg.value.strip().lstrip("."))
        else:
            for match in _IMPORT_STMT_RE.finditer(source):
                from_mod, from_names, imp_names = match.group(1), match.group(2), match.group(3)
                if imp_names is not None:
                    for part in imp_names.split(","):
                        mod_token = part.strip().split()[0] if part.strip() else ""
                        if mod_token:
                            found_imports.add(mod_token)
                else:
                    base_mod = (from_mod or "").strip(".")
                    if base_mod:
                        found_imports.add(base_mod)
                    for part in (from_names or "").split(","):
                        name_tok = part.strip().split()[0] if part.strip() else ""
                        if name_tok and name_tok != "*":
                            found_imports.add(f"{base_mod}.{name_tok}" if base_mod else name_tok)
            for dyn_match in _DYNAMIC_IMPORT_RE.finditer(source):
                dyn_mod = dyn_match.group(1).strip().lstrip(".")
                if dyn_mod:
                    found_imports.add(dyn_mod)
        return found_imports

    @staticmethod
    def _run_validator(
        val_fn: Any, candidate: Any, *, normalized: bool = False
    ) -> tuple[bool, str, str | None]:
        val_name = getattr(val_fn, "__name__", getattr(type(val_fn), "__name__", str(val_fn)))
        extracted_span: str | None = None
        try:
            if isinstance(val_fn, type) and issubclass(val_fn, BaseModel):
                if isinstance(candidate, str):
                    if normalized:
                        payload, extracted_span = _extract_json_with_span(candidate, prefer_object=True)
                    else:
                        payload = json.loads(candidate)
                elif isinstance(candidate, BaseModel) and not isinstance(candidate, val_fn):
                    payload = candidate.model_dump()
                else:
                    payload = candidate
                val_fn.model_validate(payload)
                return True, "", extracted_span
            if hasattr(val_fn, "validate_json") and hasattr(val_fn, "validate_python"):
                if isinstance(candidate, str):
                    if normalized:
                        payload, extracted_span = _extract_json_with_span(candidate)
                        val_fn.validate_python(payload)
                    else:
                        val_fn.validate_json(candidate)
                else:
                    val_fn.validate_python(candidate)
                return True, "", extracted_span
            if not callable(val_fn) and hasattr(val_fn, "validate"):
                if isinstance(candidate, str):
                    if normalized:
                        payload, extracted_span = _extract_json_with_span(candidate)
                    else:
                        payload = json.loads(candidate)
                else:
                    payload = candidate
                val_fn.validate(payload)
                return True, "", extracted_span

            res = val_fn(candidate)
            if isinstance(res, Verdict):
                return res.passed, res.reason or f"Validator '{val_name}' rejected artifact", None
            if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], bool):
                msg = str(res[1]) if res[1] else f"Validator '{val_name}' rejected artifact"
                return res[0], ("" if res[0] else msg), None
            if res is False:
                return False, f"Validator '{val_name}' rejected artifact", None
            return True, "", None
        except Exception as ex:
            return False, f"Validator raised exception: {type(ex).__name__}: {ex}", None

    def normalize_input(self, candidate: Any) -> Any:
        """Applies configured candidate normalization (`normalize_candidate` or custom callable)."""
        if callable(self.normalize):
            return self.normalize(candidate)
        if self.normalize is True and isinstance(candidate, str):
            if (
                self.required_sections
                and not self.syntax
                and self.json_schema is None
                and not self.acyclic_dag
                and not self.validators
            ):
                return strip_reasoning_blocks(candidate).strip()
            unwrapped = normalize_candidate(candidate)
            needs_json_span = (
                self.json_schema is not None
                or self.acyclic_dag
                or any(
                    (isinstance(v, type) and issubclass(v, BaseModel))
                    or (hasattr(v, "validate_json") and hasattr(v, "validate_python"))
                    or (not callable(v) and hasattr(v, "validate"))
                    for v in (self.validators or ())
                )
            )
            if needs_json_span and isinstance(unwrapped, str):
                prefer_obj = (
                    (isinstance(self.json_schema, type) and issubclass(self.json_schema, BaseModel))
                    or (
                        isinstance(self.json_schema, dict)
                        and self.json_schema.get("type") not in ("array", "string", "integer", "number", "boolean", "null")
                    )
                    or any(isinstance(v, type) and issubclass(v, BaseModel) for v in (self.validators or ()))
                )
                try:
                    _, span = _extract_json_with_span(unwrapped, prefer_object=prefer_obj)
                    return span
                except json.JSONDecodeError:
                    return unwrapped
            return unwrapped
        return candidate

    def _check_length(self, candidate_str: str) -> tuple[str, str, dict[str, Any] | None] | None:
        if self.min_length is not None and len(candidate_str) < self.min_length:
            return (
                f"Artifact length {len(candidate_str)} is less than minimum required length {self.min_length}",
                ASTFailureCode.MIN_LENGTH_VIOLATION,
                {"actual_length": len(candidate_str), "min_length": self.min_length},
            )
        if self.max_length is not None and len(candidate_str) > self.max_length:
            return (
                f"Artifact length {len(candidate_str)} exceeds maximum allowed length {self.max_length}",
                ASTFailureCode.MAX_LENGTH_VIOLATION,
                {"actual_length": len(candidate_str), "max_length": self.max_length},
            )
        return None

    def _check_json_schema(
        self, candidate: Any
    ) -> tuple[tuple[str, str, dict[str, Any] | None] | None, str | None]:
        if self.json_schema is None:
            return None, None

        extracted_span: str | None = None
        parsed_json: Any = None
        prefer_obj = not (
            isinstance(self.json_schema, dict)
            and self.json_schema.get("type") in ("array", "string", "integer", "number", "boolean", "null")
        )
        if isinstance(candidate, (dict, list)):
            parsed_json = candidate
        elif isinstance(candidate, BaseModel):
            parsed_json = (
                candidate
                if (
                    isinstance(self.json_schema, type)
                    and issubclass(self.json_schema, BaseModel)
                    and isinstance(candidate, self.json_schema)
                )
                else candidate.model_dump()
            )
        elif isinstance(candidate, str):
            try:
                if self.normalize:
                    parsed_json, extracted_span = _extract_json_with_span(
                        candidate, prefer_object=prefer_obj
                    )
                else:
                    parsed_json = json.loads(candidate)
            except (json.JSONDecodeError, RecursionError) as e:
                if isinstance(e, RecursionError):
                    return (
                        ("Invalid JSON syntax: Maximum JSON nesting depth exceeded", ASTFailureCode.JSON_SYNTAX_ERROR, None),
                        None,
                    )
                return (
                    (f"Invalid JSON syntax: {e}", ASTFailureCode.JSON_SYNTAX_ERROR, {"lineno": e.lineno, "colno": e.colno}),
                    None,
                )
        else:
            return (
                (f"Expected JSON string, dict, or list; got {type(candidate).__name__}", ASTFailureCode.JSON_TYPE_ERROR, None),
                None,
            )

        if isinstance(self.json_schema, type) and issubclass(self.json_schema, BaseModel):
            try:
                self.json_schema.model_validate(parsed_json)
            except (ValidationError, ValueError, TypeError) as e:
                return (
                    (
                        f"JSON validation failed for schema {self.json_schema.__name__}: {e}",
                        ASTFailureCode.JSON_SCHEMA_VALIDATION_ERROR,
                        {"schema": self.json_schema.__name__},
                    ),
                    extracted_span,
                )
        elif isinstance(self.json_schema, dict):
            err_info = _validate_dict_json_schema_detailed(parsed_json, self.json_schema)
            if err_info is not None:
                code, err, meta = err_info
                return (err, code, meta), extracted_span

        return None, extracted_span

    def _check_syntax_and_imports(
        self,
        candidate: Any,
        candidate_str: str,
        raw_text_without_think: str | None,
    ) -> tuple[str, str, dict[str, Any] | None] | None:
        if not (self.syntax or self.forbidden_imports):
            return None

        is_str_sequence = (
            isinstance(candidate, (list, tuple))
            and len(candidate) > 0
            and all(isinstance(elem, str) for elem in candidate)
        )
        if is_str_sequence:
            for idx, elem in enumerate(candidate):
                elem_ast: ast.AST | None = None
                try:
                    elem_ast = ast.parse(elem)
                except SyntaxError as e:
                    if self.syntax:
                        return (
                            f"Syntax error at line {e.lineno}, offset {e.offset}: {e.msg}",
                            ASTFailureCode.SYNTAX_ERROR,
                            {"lineno": e.lineno, "offset": e.offset, "msg": e.msg, "index": idx},
                        )
                except (ValueError, RecursionError, MemoryError) as e:
                    if self.syntax:
                        return (
                            f"Syntax error: {type(e).__name__}: {e}",
                            ASTFailureCode.SYNTAX_ERROR,
                            {"msg": str(e), "index": idx},
                        )
                if self.forbidden_imports:
                    elem_imports = self._extract_imports_from_source(elem, parsed_ast=elem_ast)
                    for imp in sorted(elem_imports):
                        for forbidden in self.forbidden_imports:
                            if imp == forbidden or imp.startswith(f"{forbidden}."):
                                return (
                                    f"Forbidden import detected: '{imp}'",
                                    ASTFailureCode.FORBIDDEN_IMPORT,
                                    {"forbidden_import": imp, "index": idx},
                                )
            return None

        parsed_ast: ast.AST | None = None
        try:
            parsed_ast = ast.parse(candidate_str)
        except SyntaxError as e:
            if self.syntax:
                return (
                    f"Syntax error at line {e.lineno}, offset {e.offset}: {e.msg}",
                    ASTFailureCode.SYNTAX_ERROR,
                    {"lineno": e.lineno, "offset": e.offset, "msg": e.msg},
                )
        except (ValueError, RecursionError, MemoryError) as e:
            if self.syntax:
                return (
                    f"Syntax error: {type(e).__name__}: {e}",
                    ASTFailureCode.SYNTAX_ERROR,
                    {"msg": str(e)},
                )

        if self.forbidden_imports:
            found_imports = self._extract_imports_from_source(candidate_str, parsed_ast=parsed_ast)
            if self.normalize is True and raw_text_without_think and raw_text_without_think != candidate_str:
                for match in _FENCED_BLOCK_RE.finditer(raw_text_without_think):
                    found_imports |= self._extract_imports_from_source(match.group(1).strip())
                for match in _INLINE_FENCE_RE.finditer(raw_text_without_think):
                    found_imports |= self._extract_imports_from_source(match.group(1).strip())
            for imp in sorted(found_imports):
                for forbidden in self.forbidden_imports:
                    if imp == forbidden or imp.startswith(f"{forbidden}."):
                        return (
                            f"Forbidden import detected: '{imp}'",
                            ASTFailureCode.FORBIDDEN_IMPORT,
                            {"forbidden_import": imp},
                        )
        return None

    def _check_patterns_and_sections(
        self,
        candidate_str: str,
        raw_text_without_think: str | None,
    ) -> tuple[str, str, dict[str, Any] | None] | None:
        pattern_haystack = (
            f"{candidate_str}\n{raw_text_without_think}"
            if (self.normalize is True and raw_text_without_think and raw_text_without_think != candidate_str)
            else candidate_str
        )
        for pattern, compiled in self._forbidden_res:
            matched = bool(compiled.search(pattern_haystack)) if compiled else pattern in pattern_haystack
            if matched:
                return (
                    f"Forbidden pattern matched: '{pattern}'",
                    ASTFailureCode.FORBIDDEN_PATTERN,
                    {"pattern": pattern},
                )

        # Literal match first: headers like "## Security (v2)" are not meant as regexes.
        section_haystack = (
            f"{candidate_str}\n{raw_text_without_think}"
            if (self.normalize and raw_text_without_think)
            else candidate_str
        )
        for section, compiled in self._required_res:
            has_section = section in section_haystack or bool(compiled and compiled.search(section_haystack))
            if not has_section:
                return (
                    f"Missing required section: '{section}'",
                    ASTFailureCode.MISSING_SECTION,
                    {"missing_section": section},
                )
        return None

    def _check_dag(
        self, candidate: Any
    ) -> tuple[tuple[str, str, dict[str, Any] | None] | None, str | None]:
        if not self.acyclic_dag:
            return None, None

        extracted_span: str | None = None
        tasks_data: list[dict[str, Any]] | None = None
        if isinstance(candidate, list):
            tasks_data = candidate
        elif isinstance(candidate, dict):
            tasks_data = candidate["tasks"] if "tasks" in candidate else candidate.get("nodes")
        elif isinstance(candidate, str):
            try:
                if self.normalize:
                    loaded, extracted_span = _extract_json_with_span(candidate)
                else:
                    loaded = json.loads(candidate)
                if isinstance(loaded, list):
                    tasks_data = loaded
                elif isinstance(loaded, dict):
                    tasks_data = loaded["tasks"] if "tasks" in loaded else loaded.get("nodes")
            except (json.JSONDecodeError, RecursionError):
                pass

        if tasks_data is None:
            return (
                (
                    "Candidate does not contain a valid task list ('tasks' or 'nodes') for DAG verification",
                    ASTFailureCode.DAG_CYCLE_DETECTED,
                    None,
                ),
                extracted_span,
            )
        dag_err = _detect_dag_cycle(tasks_data)
        if dag_err:
            return (dag_err, ASTFailureCode.DAG_CYCLE_DETECTED, None), extracted_span
        return None, extracted_span

    def _check_custom_validators(
        self, candidate: Any
    ) -> tuple[tuple[str, str, dict[str, Any] | None] | None, str | None]:
        if not self.validators:
            return None, None

        extracted_span: str | None = None
        for val_fn in self.validators:
            val_ok, val_msg, val_span = self._run_validator(
                val_fn, candidate, normalized=bool(self.normalize)
            )
            if val_span is not None and extracted_span is None:
                extracted_span = val_span
            if not val_ok:
                return (val_msg, ASTFailureCode.CUSTOM_VALIDATOR_FAILED, None), extracted_span
        return None, extracted_span

    def _pass(
        self,
        t0: float,
        *,
        orig_candidate: Any,
        candidate: Any,
        raw_text_without_think: str | None,
        extracted_json_span: str | None,
        call_kwargs: dict[str, Any],
    ) -> Verdict:
        if (
            self.normalize is True
            and raw_text_without_think is not None
            and self.required_sections
            and not self.syntax
            and self.json_schema is None
            and not self.acyclic_dag
            and not self.validators
        ):
            normalized_val: Any = raw_text_without_think.strip()
        elif extracted_json_span is not None and isinstance(candidate, str):
            normalized_val = extracted_json_span
        else:
            normalized_val = candidate

        has_norm = bool(self.normalize) or normalized_val is not orig_candidate
        if isinstance(norm_out := call_kwargs.get("_normalized_out"), list):
            norm_out.append(normalized_val)

        latency = (time.perf_counter() - t0) * 1000.0
        trace = LayerTrace(
            layer_name=self.name,
            status=DecisionStatus.PASSED,
            latency_ms=latency,
        )
        verdict = Verdict(
            passed=True,
            status=DecisionStatus.PASSED,
            triggered_layer=self.name,
            total_latency_ms=latency,
            total_tokens_generated=0,
            reason="All deterministic AST and contract checks passed.",
            traces=[trace],
        )
        return self._finalize_verdict(
            verdict,
            orig_candidate,
            call_kwargs=call_kwargs,
            has_normalized=has_norm,
            normalized_artifact=normalized_val if has_norm else None,
            save_snapshot=False,
        )

    def evaluate(self, candidate: Any, **kwargs: Any) -> Verdict:
        from logitgate.cache import lookup_cached_verdict

        hit = lookup_cached_verdict(
            self, candidate, gate_cache=self.cache, call_kwargs=kwargs
        )
        if hit is not None:
            return self._finalize_verdict(hit, candidate, call_kwargs=kwargs, cache_hit=True)

        t0 = time.perf_counter()
        orig_candidate = candidate
        raw_text_without_think = (
            strip_reasoning_blocks(candidate) if isinstance(candidate, str) else None
        )

        if callable(self.normalize):
            try:
                candidate = self.normalize(candidate)
            except Exception as ex:
                return self._fail(
                    f"Normalizer raised exception: {ex}",
                    ASTFailureCode.CUSTOM_VALIDATOR_FAILED,
                    t0,
                    candidate=orig_candidate,
                    call_kwargs=kwargs,
                )
        elif self.normalize:
            candidate = normalize_candidate(candidate)

        candidate_str = str(candidate)

        if (fail := self._check_length(candidate_str)) is not None:
            return self._fail(fail[0], fail[1], t0, fail[2], candidate=orig_candidate, call_kwargs=kwargs)

        fail, extracted_json_span = self._check_json_schema(candidate)
        if fail is not None:
            return self._fail(fail[0], fail[1], t0, fail[2], candidate=orig_candidate, call_kwargs=kwargs)

        if (fail := self._check_syntax_and_imports(candidate, candidate_str, raw_text_without_think)) is not None:
            return self._fail(fail[0], fail[1], t0, fail[2], candidate=orig_candidate, call_kwargs=kwargs)

        if (fail := self._check_patterns_and_sections(candidate_str, raw_text_without_think)) is not None:
            return self._fail(fail[0], fail[1], t0, fail[2], candidate=orig_candidate, call_kwargs=kwargs)

        fail, dag_span = self._check_dag(candidate)
        if fail is not None:
            return self._fail(fail[0], fail[1], t0, fail[2], candidate=orig_candidate, call_kwargs=kwargs)
        if extracted_json_span is None:
            extracted_json_span = dag_span

        fail, val_span = self._check_custom_validators(candidate)
        if fail is not None:
            return self._fail(fail[0], fail[1], t0, fail[2], candidate=orig_candidate, call_kwargs=kwargs)
        if extracted_json_span is None:
            extracted_json_span = val_span

        return self._pass(
            t0,
            orig_candidate=orig_candidate,
            candidate=candidate,
            raw_text_without_think=raw_text_without_think,
            extracted_json_span=extracted_json_span,
            call_kwargs=kwargs,
        )

    async def aevaluate(self, candidate: Any, **kwargs: Any) -> Verdict:
        """Asynchronously evaluates candidate artifact (direct sync call for CPU AST validation)."""
        return self.evaluate(candidate, **kwargs)


# Alias
ContractGate = ASTGate
