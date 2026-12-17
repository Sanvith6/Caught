"""Operator health & shadowing check CLI (`caught-check`)."""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from caught_vllm import __version__ as caught_vllm_version
from caught_vllm.config import CaughtConfigError, load_config


def _find_shadowing_sos(active_so: Path | None) -> list[str]:
    shadows: list[str] = []
    roots_to_check = [Path.cwd()]
    for sp in sys.path:
        if sp and "site-packages" not in sp and "dist-packages" not in sp:
            p = Path(sp)
            if p.is_dir():
                roots_to_check.append(p)
    seen: set[str] = set()
    active_resolved = str(active_so.resolve()) if active_so else ""
    for root in roots_to_check:
        try:
            for candidate in root.rglob("caught_kv_pyo3*.so"):
                if "target/wheels" in str(candidate) or "target/release" in str(candidate) or "target/debug" in str(candidate):
                    continue
                res = str(candidate.resolve())
                if res != active_resolved and res not in seen:
                    seen.add(res)
                    shadows.append(str(candidate))
        except OSError:
            continue
    return shadows


def run_check() -> tuple[dict[str, Any], int]:
    """Run health, shadowing, vLLM hook, and config checks."""
    report: dict[str, Any] = {
        "ok": True,
        "caught_vllm_version": caught_vllm_version,
        "caught_kv_pyo3_version": None,
        "so_path": None,
        "so_mtime": None,
        "shadowing_sos": [],
        "vllm": {"installed": False, "version": None, "hooks_compatible": False, "missing_hooks": []},
        "config": None,
        "config_sources": None,
        "errors": [],
    }

    try:
        report["caught_kv_pyo3_version"] = importlib.metadata.version("caught_kv_pyo3")
    except importlib.metadata.PackageNotFoundError:
        report["caught_kv_pyo3_version"] = "unknown"

    active_so: Path | None = None
    try:
        from caught_kv_pyo3 import caught_kv_pyo3 as ext  # type: ignore[attr-defined]

        active_so = Path(ext.__file__)
        report["so_path"] = str(active_so)
        report["so_mtime"] = time.ctime(active_so.stat().st_mtime)
    except Exception as exc:
        report["ok"] = False
        report["errors"].append(f"caught_kv_pyo3_import_failed: {exc}")

    shadows = _find_shadowing_sos(active_so)
    report["shadowing_sos"] = shadows
    if shadows:
        report["ok"] = False
        report["errors"].append(f"shadowing_so_detected: {shadows}")

    try:
        vllm_ver = importlib.metadata.version("vllm")
        report["vllm"]["installed"] = True
        report["vllm"]["version"] = vllm_ver
        missing: list[str] = []
        try:
            import vllm.v1.core.block_pool as bp_mod
            import vllm.v1.core.kv_cache_manager as kcm_mod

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
                    if not hasattr(kcm_cls, attr):
                        missing.append(f"KVCacheManager.{attr}")
        except Exception as exc:
            missing.append(f"vllm_v1_import_error:{exc}")
        report["vllm"]["missing_hooks"] = missing
        report["vllm"]["hooks_compatible"] = len(missing) == 0
        if missing:
            report["ok"] = False
            report["errors"].append(f"vllm_hook_incompatible: {missing}")
    except importlib.metadata.PackageNotFoundError:
        report["vllm"]["installed"] = False
        report["vllm"]["hooks_compatible"] = False

    try:
        cfg = load_config()
        report["config"] = {
            "mode": cfg.mode,
            "dp": {
                "epsilon": cfg.dp.epsilon,
                "delta": cfg.dp.delta,
                "epoch_ms": cfg.dp.epoch_ms,
                "min_lease_blocks": cfg.dp.min_lease_blocks,
            },
            "sentinel": {
                "min_track1_reprobes": cfg.sentinel.min_track1_reprobes,
                "mirror_pair_threshold": cfg.sentinel.mirror_pair_threshold,
            },
            "safety": {
                "fail_closed_fallback": cfg.safety.fail_closed_fallback,
                "zero_pii_telemetry": cfg.safety.zero_pii_telemetry,
            },
        }
        report["config_sources"] = cfg.sources
    except CaughtConfigError as exc:
        report["ok"] = False
        report["errors"].append(f"config_invalid: {exc}")

    return report, 0 if report["ok"] else 1


def main() -> None:
    report, code = run_check()
    print(json.dumps(report, indent=2))
    sys.exit(code)


if __name__ == "__main__":
    main()
