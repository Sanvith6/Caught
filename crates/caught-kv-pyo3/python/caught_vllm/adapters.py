"""Modular vLLM V1 hook capability probing & version adapter (v0.19 - v0.35+)."""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import os
import re
from dataclasses import dataclass, field
from typing import Any

ADAPTER_LEGACY = "v1_blockpool_legacy"
ADAPTER_MODERN = "v1_blockpool_modern"
ADAPTER_UNSUPPORTED = "unsupported_fail_closed"

_VER_RE = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?")


@dataclass(frozen=True)
class AdapterProbeResult:
    """Immutable capability probe summary for the active vLLM runtime."""

    adapter: str
    hooks_compatible: bool
    vllm_version: str | None
    missing_hooks: tuple[str, ...] = ()
    unsupported_reason: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)


def parse_version_tuple(ver: str | None) -> tuple[int, int, int] | None:
    if not ver:
        return None
    m = _VER_RE.match(ver.strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def _is_truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _detect_unsupported_backend(bp_mod: Any, kcm_mod: Any) -> str | None:
    """Detect opt-in Rust KV Cache Manager or snapshot-only APC modes that bypass Python BlockPool."""
    if _is_truthy_env("VLLM_USE_RUST_KV_CACHE") or _is_truthy_env("VLLM_ENABLE_SNAPSHOT_CACHE"):
        return "env_opt_in_unsupported_kv_backend"
    for mod in (bp_mod, kcm_mod):
        if mod is None:
            continue
        if getattr(mod, "_rust_kv_cache", None) is not None:
            return "rust_kv_cache_active"
        if bool(getattr(mod, "USING_RUST_KV_CACHE", False)):
            return "rust_kv_cache_active"
        if bool(getattr(mod, "SNAPSHOT_CACHE_ONLY", False)):
            return "snapshot_cache_only_active"
    bp_cls = getattr(bp_mod, "BlockPool", None) if bp_mod is not None else None
    if bp_cls is not None:
        if getattr(bp_cls, "_rust_kv_cache", None) is not None or bool(
            getattr(bp_cls, "use_rust_kv_cache", False)
        ):
            return "rust_kv_cache_active"
        if bool(getattr(bp_cls, "enable_snapshot_cache", False)):
            return "snapshot_cache_only_active"
    kcm_cls = getattr(kcm_mod, "KVCacheManager", None) if kcm_mod is not None else None
    if kcm_cls is not None:
        if getattr(kcm_cls, "_rust_kv_cache", None) is not None or bool(
            getattr(kcm_cls, "use_rust_kv_cache", False)
        ):
            return "rust_kv_cache_active"
        if bool(getattr(kcm_cls, "enable_snapshot_cache", False)):
            return "snapshot_cache_only_active"
    return None


def _has_single_type_kv_manager() -> bool:
    try:
        mod = importlib.import_module("vllm.v1.core.single_type_kv_cache_manager")
        return hasattr(mod, "SingleTypeKVCacheManager")
    except Exception:
        return False


def _accepts_var_args(fn: Any) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    params = list(sig.parameters.values())
    return len(params) >= 2


def probe_vllm_adapter(
    bp_mod: Any | None = None,
    kcm_mod: Any | None = None,
    kcu_mod: Any | None = None,
    vllm_version: str | None = None,
) -> AdapterProbeResult:
    """Probe vLLM modules (feature-detection first, version-range second)."""
    if vllm_version is None:
        try:
            vllm_version = importlib.metadata.version("vllm")
        except importlib.metadata.PackageNotFoundError:
            vllm_version = None

    if bp_mod is None or kcm_mod is None:
        try:
            if bp_mod is None:
                bp_mod = importlib.import_module("vllm.v1.core.block_pool")
            if kcm_mod is None:
                kcm_mod = importlib.import_module("vllm.v1.core.kv_cache_manager")
            if kcu_mod is None:
                try:
                    kcu_mod = importlib.import_module("vllm.v1.core.kv_cache_utils")
                except ImportError:
                    kcu_mod = None
        except Exception as exc:
            return AdapterProbeResult(
                adapter=ADAPTER_UNSUPPORTED,
                hooks_compatible=False,
                vllm_version=vllm_version,
                missing_hooks=(f"vllm_v1_import_error:{type(exc).__name__}",),
                unsupported_reason="vllm_v1_import_error",
            )

    unsupported = _detect_unsupported_backend(bp_mod, kcm_mod)
    if unsupported is not None:
        return AdapterProbeResult(
            adapter=ADAPTER_UNSUPPORTED,
            hooks_compatible=False,
            vllm_version=vllm_version,
            unsupported_reason=unsupported,
        )

    missing: list[str] = []
    notes: list[str] = []

    if not hasattr(bp_mod, "FreeKVCacheBlockQueue"):
        missing.append("FreeKVCacheBlockQueue")
    bp_cls = getattr(bp_mod, "BlockPool", None)
    if bp_cls is None or not hasattr(bp_cls, "_maybe_evict_cached_block"):
        missing.append("BlockPool._maybe_evict_cached_block")
    kcm_cls = getattr(kcm_mod, "KVCacheManager", None)
    if kcm_cls is None:
        missing.append("KVCacheManager")
    else:
        for attr in ("get_computed_blocks", "allocate_slots"):
            fn = getattr(kcm_cls, attr, None)
            if fn is None:
                missing.append(f"KVCacheManager.{attr}")
            elif not _accepts_var_args(fn):
                missing.append(f"KVCacheManager.{attr}:signature")

    if missing:
        return AdapterProbeResult(
            adapter=ADAPTER_UNSUPPORTED,
            hooks_compatible=False,
            vllm_version=vllm_version,
            missing_hooks=tuple(missing),
            unsupported_reason="missing_or_drifted_hooks",
        )

    ver_t = parse_version_tuple(vllm_version)
    has_modern_mgr = _has_single_type_kv_manager() or (
        bp_cls is not None and hasattr(bp_cls, "evict_blocks")
    )
    if (ver_t is not None and ver_t >= (0, 35, 0)) or (
        has_modern_mgr and ver_t is not None and ver_t >= (0, 35, 0)
    ):
        notes.append("v0.35+_modern_capability_probe")
        return AdapterProbeResult(
            adapter=ADAPTER_MODERN,
            hooks_compatible=True,
            vllm_version=vllm_version,
            notes=tuple(notes),
        )

    if bp_cls is not None and hasattr(bp_cls, "enable_snapshot_cache"):
        notes.append("snapshot_cache_attr_present_disabled")
    if kcu_mod is not None and hasattr(kcu_mod, "FreeKVCacheBlockQueue"):
        notes.append("kv_cache_utils_queue_present")

    return AdapterProbeResult(
        adapter=ADAPTER_LEGACY,
        hooks_compatible=True,
        vllm_version=vllm_version,
        notes=tuple(notes),
    )


def apply_queue_patch(
    bp_mod: Any,
    kcu_mod: Any | None,
    queue_factory: Any,
    probe: AdapterProbeResult,
) -> bool:
    """Install queue factory on vLLM modules when adapter is compatible."""
    if not probe.hooks_compatible or probe.adapter == ADAPTER_UNSUPPORTED:
        return False
    bp_mod.FreeKVCacheBlockQueue = queue_factory
    if kcu_mod is not None and hasattr(kcu_mod, "FreeKVCacheBlockQueue"):
        kcu_mod.FreeKVCacheBlockQueue = queue_factory
    return True
