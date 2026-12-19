"""Operator health & shadowing check CLI (`caught-check`)."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import sys
import time
import urllib.request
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


_PROM_LINE_RE = re.compile(
    r"^(caught_oblivious_[a-z0-9_]+)(?:\{([^}]*)\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$"
)


def parse_prometheus_text(text: str) -> dict[str, Any]:
    """Parse caught_oblivious_* Prometheus exposition text into a normalized snapshot dict."""
    snap: dict[str, Any] = {
        "mode": "oblivious",
        "total_blocks": 0,
        "dp_epochs_total": 0,
        "active_tenants": 0,
        "locked_tenants": 0,
        "sum_leases_blocks": 0,
        "fail_closed_fallbacks": 0,
        "sync_fallbacks": 0,
        "emergency_fallbacks": 0,
        "lock_reasons": {},
    }
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name, labels_str, val_str = m.group(1), m.group(2) or "", m.group(3)
        val = int(float(val_str))
        if name == "caught_oblivious_dp_epochs_total":
            snap["dp_epochs_total"] = val
        elif name == "caught_oblivious_locked_tenants":
            snap["locked_tenants"] = val
        elif name == "caught_oblivious_active_tenants":
            snap["active_tenants"] = val
        elif name == "caught_oblivious_sum_leases_blocks":
            snap["sum_leases_blocks"] = val
        elif name == "caught_oblivious_fail_closed_fallbacks_total":
            snap["fail_closed_fallbacks"] = val
        elif name == "caught_oblivious_sync_fallbacks_total":
            snap["sync_fallbacks"] = val
        elif name == "caught_oblivious_emergency_fallbacks_total":
            snap["emergency_fallbacks"] = val
        elif name == "caught_oblivious_sentinel_locks_total" and val > 0:
            rm = re.search(r'reason="([^"]+)"', labels_str)
            if rm:
                snap["lock_reasons"][rm.group(1)] = val
    return snap


def load_top_snapshot(source: str) -> dict[str, Any]:
    """Load snapshot from a JSON file path or Prometheus HTTP endpoint."""
    if source.startswith("http://") or source.startswith("https://"):
        with urllib.request.urlopen(source, timeout=5.0) as resp:
            body = resp.read().decode("utf-8")
        return parse_prometheus_text(body)
    p = Path(source)
    data = json.loads(p.read_text(encoding="utf-8"))
    return {
        "mode": data.get("mode", "oblivious"),
        "total_blocks": int(data.get("total_blocks", 0) or 0),
        "dp_epochs_total": int(data.get("dp_epochs_total", data.get("epochs_completed", 0)) or 0),
        "active_tenants": int(data.get("active_tenants", len(data.get("tenants") or {})) or 0),
        "locked_tenants": int(data.get("locked_tenants", data.get("sentinel_locked_tenants", 0)) or 0),
        "sum_leases_blocks": int(data.get("sum_leases_blocks", data.get("sum_leases", 0)) or 0),
        "fail_closed_fallbacks": int(data.get("fail_closed_fallbacks", 0) or 0),
        "sync_fallbacks": int(data.get("sync_fallbacks", data.get("sync_cross_tenant_evictions", 0)) or 0),
        "emergency_fallbacks": int(data.get("emergency_fallbacks", data.get("emergency_cross_evictions", 0)) or 0),
        "lock_reasons": data.get("lock_reasons") or {},
    }


def format_top_table(snap: dict[str, Any]) -> str:
    """Format a compact zero-PII terminal audit summary table."""
    total_b = snap.get("total_blocks", 0)
    cap_str = f"{snap.get('sum_leases_blocks', 0)} / {total_b}" if total_b else str(snap.get("sum_leases_blocks", 0))
    lines = [
        "+----------------------------------+----------------------+",
        "| Caught-Oblivious Live Audit      | Value                |",
        "+----------------------------------+----------------------+",
        f"| Mode                             | {str(snap.get('mode', 'unknown')):<20} |",
        f"| DP Epochs                        | {int(snap.get('dp_epochs_total', 0)):<20} |",
        f"| Active / Locked Tenants          | {int(snap.get('active_tenants', 0))} / {int(snap.get('locked_tenants', 0)):<16} |",
        f"| Lease Blocks (sum / total)       | {cap_str:<20} |",
        f"| Fallbacks (fail_closed/sync/emg) | {snap.get('fail_closed_fallbacks', 0)} / {snap.get('sync_fallbacks', 0)} / {snap.get('emergency_fallbacks', 0):<12} |",
        "+----------------------------------+----------------------+",
    ]
    reasons = snap.get("lock_reasons") or {}
    if reasons:
        lines.append("Sentinel Locks (zero-PII hash -> reason/count):")
        for k, v in sorted(reasons.items()):
            lines.append(f"  - {k}: {v}")
    return "\n".join(lines)


def top_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="caught-top", description="Caught-Oblivious live audit viewer")
    parser.add_argument("--source", default=None, help="JSON snapshot path or http://host:port/metrics URL")
    parser.add_argument("--once", action="store_true", help="Print a single snapshot and exit 0")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of ASCII table")
    parser.add_argument("--interval", type=float, default=1.0, help="Refresh interval in seconds")
    args = parser.parse_args(argv)

    source = args.source
    if not source:
        try:
            source = load_config().telemetry.snapshot_path
        except CaughtConfigError:
            source = None
    if not source:
        print("Error: --source or CAUGHT_TELEMETRY_PATH is required", file=sys.stderr)
        sys.exit(1)

    try:
        while True:
            snap = load_top_snapshot(source)
            if args.json:
                print(json.dumps(snap, indent=2))
            else:
                if not args.once:
                    print("\033[2J\033[H", end="")
                print(format_top_table(snap), flush=True)
            if args.once:
                break
            time.sleep(max(0.1, args.interval))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"caught-top error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
