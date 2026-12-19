"""Deterministic structural fingerprinting and cache-key canonicalization for `VerdictCache`."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from logitgate.backends.base import (
    GenerativeBackend,
    LogitBackend,
    StubBackend,
    infer_backend_spec,
)

if TYPE_CHECKING:
    from logitgate.gates.base import BaseGate

_CACHE_KEY_PREFIX = "lgcache:v1:"
_NO_OVERRIDE = object()


def _unwrap_backend(backend: Any) -> Any:
    curr = backend
    for _ in range(4):
        inner = getattr(curr, "inner", None)
        if isinstance(inner, (LogitBackend, GenerativeBackend)):
            curr = inner
        else:
            break
    return curr


def _callable_fingerprint(fn: Callable[..., Any]) -> dict[str, Any]:
    qualname = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None) or type(fn).__qualname__
    module = getattr(fn, "__module__", "")
    code_obj = getattr(fn, "__code__", None)
    if code_obj is not None:
        raw_bytes = code_obj.co_code + repr(code_obj.co_consts).encode("utf-8", errors="replace")
        code_hash = hashlib.sha256(raw_bytes).hexdigest()[:24]
        return {"fn": f"{module}.{qualname}", "code": code_hash}
    return {"fn": f"{module}.{qualname}", "repr": repr(fn)[:200]}


def _canonicalize_value(val: Any, *, _depth: int = 0) -> dict[str, Any]:
    if _depth > 16:
        return {"t": "depth_capped", "v": repr(val)[:256]}
    if val is None or isinstance(val, bool):
        return {"t": type(val).__name__, "v": val}
    if isinstance(val, int):
        return {"t": "int", "v": val}
    if isinstance(val, float):
        if math.isnan(val):
            return {"t": "float", "v": "NaN"}
        if math.isinf(val):
            return {"t": "float", "v": "Inf" if val > 0 else "-Inf"}
        return {"t": "float", "v": round(val, 8)}
    if isinstance(val, str):
        return {"t": "str", "v": val}
    if isinstance(val, (bytes, bytearray)):
        return {"t": "bytes", "v": bytes(val).hex()}
    if isinstance(val, BaseModel):
        return {
            "t": f"pydantic:{type(val).__module__}.{type(val).__qualname__}",
            "v": _canonicalize_value(val.model_dump(mode="json"), _depth=_depth + 1),
        }
    if isinstance(val, Mapping):
        items = sorted(
            ((str(k), _canonicalize_value(v, _depth=_depth + 1)) for k, v in val.items()),
            key=lambda kv: kv[0],
        )
        return {"t": "map", "v": items}
    if isinstance(val, tuple):
        return {"t": "tuple", "v": [_canonicalize_value(x, _depth=_depth + 1) for x in val]}
    if isinstance(val, list):
        return {"t": "list", "v": [_canonicalize_value(x, _depth=_depth + 1) for x in val]}
    if isinstance(val, (set, frozenset)):
        canon_elems = [_canonicalize_value(x, _depth=_depth + 1) for x in val]
        canon_elems.sort(key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
        return {"t": "set", "v": canon_elems}
    if isinstance(val, type) and issubclass(val, BaseModel):
        return {
            "t": "pydantic_schema",
            "cls": f"{val.__module__}.{val.__qualname__}",
            "schema": val.model_json_schema(),
        }
    if callable(val):
        return {"t": "callable", "v": _callable_fingerprint(val)}
    return {"t": f"obj:{type(val).__module__}.{type(val).__qualname__}", "v": repr(val)}


def _backend_fingerprint(backend: Any, gate_model: str | None = None) -> dict[str, Any]:
    if backend is None:
        return {"spec": None, "model": gate_model}
    spec = infer_backend_spec(backend)
    raw = _unwrap_backend(backend)
    fp: dict[str, Any] = {"spec": spec, "model": gate_model}
    if isinstance(raw, StubBackend):
        fp["stub"] = {
            "default_prob": raw.default_prob,
            "forward": _canonicalize_value(raw.forward_top_logprobs),
            "reverse": _canonicalize_value(raw.reverse_top_logprobs),
            "diag": raw.diagnostic_text,
        }
    elif spec.startswith("custom://"):
        fp["class"] = f"{type(raw).__module__}.{type(raw).__qualname__}"
        if hasattr(raw, "cache_id"):
            fp["cache_id"] = _canonicalize_value(raw.cache_id)
    options = getattr(raw, "options", None)
    if options:
        fp["options"] = _canonicalize_value(options)
    lora_path = getattr(raw, "lora_path", None)
    if lora_path:
        fp["lora_path"] = str(lora_path)
        fp["lora_scale"] = round(float(getattr(raw, "lora_scale", 1.0)), 6)
    return fp


def _profile_fingerprint(profile: Any) -> dict[str, Any] | None:
    if profile is None:
        return None
    if hasattr(profile, "model_dump"):
        dumped = profile.model_dump(mode="json")
        dumped.pop("created_at", None)
        return _canonicalize_value(dumped)
    return _canonicalize_value(str(profile))


def gate_cache_fingerprint(gate: BaseGate) -> dict[str, Any]:
    """Builds a secret-free, deterministic structural dictionary describing ``gate``."""
    fp_hook = getattr(gate, "cache_fingerprint", None)
    if callable(fp_hook):
        custom_fp = fp_hook()
        if isinstance(custom_fp, dict):
            return custom_fp

    cls_name = f"{type(gate).__module__}.{type(gate).__qualname__}"
    fp: dict[str, Any] = {
        "class": cls_name,
        "name": getattr(gate, "name", type(gate).__name__),
        "layer_tier": getattr(gate, "layer_tier", 1),
        "can_fast_path": getattr(gate, "can_fast_path", True),
        "can_override_fail": getattr(gate, "can_override_fail", False),
        "escalation_policy": getattr(gate, "escalation_policy", "on_ambiguous_or_fail"),
    }

    short_cls = type(gate).__name__
    if short_cls == "Cascade":
        child_gates: Sequence[BaseGate] = getattr(gate, "gates", ())
        fp["gates"] = [gate_cache_fingerprint(g) for g in child_gates]
        fp["fuse_logits"] = getattr(gate, "fuse_logits", True)
        fp["prior_weight"] = round(float(getattr(gate, "prior_weight", 0.30)), 6)
        fp["normalize_artifacts"] = getattr(gate, "normalize_artifacts", False)
        return fp

    if short_cls == "BestOfNGate":
        pre = getattr(gate, "pre_gate", None)
        post = getattr(gate, "post_gate", None)
        rg = getattr(gate, "rank_gate", None)
        fp["pre_gate"] = gate_cache_fingerprint(pre) if pre is not None else None
        fp["rank_gate"] = gate_cache_fingerprint(rg) if rg is not None else None
        fp["post_gate"] = gate_cache_fingerprint(post) if post is not None else None
        return fp

    if short_cls == "MultiRubricGate":
        inner = getattr(gate, "_gate", None)
        fp["rubrics"] = list(getattr(gate, "rubrics", ()))
        fp["fail_fast"] = bool(getattr(gate, "fail_fast", False))
        fp["inner"] = gate_cache_fingerprint(inner) if inner is not None else None
        return fp

    if short_cls == "ASTGate":
        fp["syntax"] = getattr(gate, "syntax", False)
        fp["forbidden_imports"] = _canonicalize_value(getattr(gate, "forbidden_imports", None))
        fp["forbidden_patterns"] = _canonicalize_value(getattr(gate, "forbidden_patterns", None))
        fp["required_sections"] = _canonicalize_value(getattr(gate, "required_sections", None))
        fp["acyclic_dag"] = getattr(gate, "acyclic_dag", False)
        fp["json_schema"] = _canonicalize_value(getattr(gate, "json_schema", None))
        fp["min_length"] = getattr(gate, "min_length", None)
        fp["max_length"] = getattr(gate, "max_length", None)
        fp["normalize"] = _canonicalize_value(getattr(gate, "normalize", False))
        validators = getattr(gate, "validators", None) or ()
        fp["validators"] = [_callable_fingerprint(v) for v in validators]
        return fp

    backend = getattr(gate, "backend", None)
    if backend is not None:
        fp["backend"] = _backend_fingerprint(backend, getattr(gate, "model", None))

    profile = getattr(gate, "profile", None)
    if profile is not None:
        fp["profile"] = _profile_fingerprint(profile)

    aci = getattr(gate, "adaptive_controller", None)
    if aci is not None and hasattr(aci, "cache_fingerprint"):
        fp["adaptive_controller"] = _canonicalize_value(aci.cache_fingerprint())

    anchor_bank = getattr(gate, "anchor_bank", None)
    if anchor_bank is not None and hasattr(anchor_bank, "cache_fingerprint"):
        fp["anchor_bank"] = _canonicalize_value(anchor_bank.cache_fingerprint())

    meta_cal = getattr(gate, "meta_calibrator", None)
    if meta_cal is not None and hasattr(meta_cal, "cache_fingerprint"):
        fp["meta_calibrator"] = _canonicalize_value(meta_cal.cache_fingerprint())

    unanch_meta = getattr(gate, "unanchored_meta_calibrator", None)
    if unanch_meta is not None and hasattr(unanch_meta, "cache_fingerprint"):
        fp["unanchored_meta_calibrator"] = _canonicalize_value(unanch_meta.cache_fingerprint())

    replay = gate.replay_config()
    if replay is not None:
        fp["replay"] = _canonicalize_value(replay)

    for attr in (
        "rubric",
        "question",
        "options",
        "pass_threshold",
        "fail_threshold",
        "threshold",
        "min_score",
        "max_score",
        "max_score_std",
        "min_confidence",
        "min_margin",
        "max_positional_bias",
        "logit_temperature",
        "symmetric_debiasing",
        "permutation_mode",
        "mode",
        "query_first",
        "max_tokens",
        "think",
        "allow_fail_override",
    ):
        if hasattr(gate, attr):
            fp[attr] = _canonicalize_value(getattr(gate, attr))

    effective_ctx = getattr(gate, "context", None)
    if effective_ctx is not None:
        from logitgate.debiasing.inversion import render_reference_context

        clean_ctx = render_reference_context(effective_ctx)
        if clean_ctx:
            fp["context"] = clean_ctx

    effective_q = getattr(gate, "query", None)
    if effective_q is not None and isinstance(effective_q, str) and effective_q.strip():
        fp["query"] = effective_q.strip()

    on_unsupp = getattr(gate, "on_unsupported_logprobs", "raise")
    if on_unsupp != "raise":
        fp["on_unsupported_logprobs"] = on_unsupp

    sidecar = getattr(gate, "sidecar_backend", None)
    if sidecar is not None:
        fp["sidecar_backend"] = _backend_fingerprint(sidecar, getattr(gate, "sidecar_model", None))

    if replay is None and backend is None:
        # Custom BaseGate subclass: capture deterministic public attributes
        custom_attrs: dict[str, Any] = {}
        for k, v in sorted(vars(gate).items()):
            if k.startswith("_") or k in ("telemetry_sink", "cache", "save_on_fail"):
                continue
            custom_attrs[k] = _canonicalize_value(v)
        fp["custom_attrs"] = custom_attrs

    return fp


def compute_verdict_cache_key(
    gate: BaseGate,
    candidate: Any,
    *,
    rubric_override: str | None = None,
    context_override: Any = _NO_OVERRIDE,
    query_override: Any = _NO_OVERRIDE,
    namespace: str = "",
) -> str:
    """Computes a collision-resistant SHA-256 content-addressed cache key."""
    from logitgate.debiasing.inversion import render_reference_context

    payload: dict[str, Any] = {
        "v": 1,
        "ns": namespace,
        "gate": gate_cache_fingerprint(gate),
        "rubric_override": rubric_override,
        "candidate": _canonicalize_value(candidate),
    }
    if context_override is not _NO_OVERRIDE and context_override is not None:
        clean_ctx = render_reference_context(context_override)
        if clean_ctx:
            payload["context_override"] = _canonicalize_value(clean_ctx)
    if query_override is not _NO_OVERRIDE and query_override is not None:
        if isinstance(query_override, str) and query_override.strip():
            payload["query_override"] = _canonicalize_value(query_override.strip())
        elif not isinstance(query_override, str):
            payload["query_override"] = _canonicalize_value(query_override)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return _CACHE_KEY_PREFIX + hashlib.sha256(encoded).hexdigest()
