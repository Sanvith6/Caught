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
from caught_vllm.adapters import probe_vllm_adapter
from caught_vllm.config import CaughtConfigError, load_config
from caught_vllm.surface_audit import parse_headers, run_surface_audit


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
        "abi3_wheel": False,
        "detected_vllm_adapter": None,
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
        report["abi3_wheel"] = "abi3" in active_so.name.lower()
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
        probe = probe_vllm_adapter(vllm_version=vllm_ver)
        report["detected_vllm_adapter"] = probe.adapter
        report["vllm"]["missing_hooks"] = list(probe.missing_hooks)
        report["vllm"]["hooks_compatible"] = probe.hooks_compatible
        if not probe.hooks_compatible:
            report["ok"] = False
            report["errors"].append(
                f"vllm_hook_incompatible: {probe.unsupported_reason or list(probe.missing_hooks)}"
            )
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


def validate_sizing(
    cfg_dict: dict[str, Any] | None,
    *,
    total_blocks: int,
    peak_active_blocks: int | None = None,
    median_turn_ms: int | None = None,
    scratch_reserve: int | None = None,
    elastic_cap: int | None = None,
    dormant_after_epochs: int | None = None,
) -> dict[str, Any]:
    """Validate KV capacity headroom and epoch_ms cadence against model workload."""
    if total_blocks <= 0:
        return {
            "status": "FAIL",
            "total_blocks": total_blocks,
            "elastic_cap": elastic_cap,
            "scratch_reserve": scratch_reserve,
            "peak_active_blocks": peak_active_blocks,
            "epoch_ms": None,
            "dormant_after_epochs": None,
            "median_turn_ms": median_turn_ms,
            "checks": [],
            "warnings": [],
            "errors": [f"total_blocks must be > 0, got {total_blocks}"],
        }

    env_scratch = os.environ.get("CAUGHT_SCRATCH_RESERVE")
    if scratch_reserve is None:
        if env_scratch and env_scratch.strip():
            scratch_reserve = int(env_scratch.strip())
        else:
            scratch_reserve = 384 if total_blocks >= 1024 else 48

    env_elastic = os.environ.get("CAUGHT_ELASTIC_CAP")
    if elastic_cap is None:
        if env_elastic and env_elastic.strip():
            elastic_cap = int(env_elastic.strip())
        else:
            elastic_cap = max(0, total_blocks - scratch_reserve)

    env_dormant = os.environ.get("CAUGHT_DORMANT_AFTER_EPOCHS")
    if dormant_after_epochs is None:
        dormant_after_epochs = int(env_dormant.strip()) if (env_dormant and env_dormant.strip()) else 2

    epoch_ms = float(((cfg_dict or {}).get("dp") or {}).get("epoch_ms", 550.0))

    errors: list[str] = []
    warnings: list[str] = []
    checks: list[dict[str, Any]] = []

    # Rule 1: Pool conservation
    sum_cap = elastic_cap + scratch_reserve
    if sum_cap > total_blocks:
        msg = (
            f"Overcommitted pool: elastic_cap ({elastic_cap}) + scratch_reserve ({scratch_reserve}) "
            f"= {sum_cap} > total_blocks ({total_blocks})"
        )
        errors.append(msg)
        checks.append({"name": "pool_conservation", "status": "FAIL", "detail": msg})
    else:
        checks.append({
            "name": "pool_conservation",
            "status": "PASS",
            "detail": f"{elastic_cap} + {scratch_reserve} = {sum_cap} <= {total_blocks}",
        })

    # Rule 2: Scratch reserve vs peak in-flight active blocks
    if peak_active_blocks is not None:
        if scratch_reserve < peak_active_blocks:
            msg = (
                f"scratch_reserve ({scratch_reserve}) < peak_active_blocks ({peak_active_blocks}); "
                f"predicts Test 4A emergency borrows. Set CAUGHT_SCRATCH_RESERVE >= {peak_active_blocks}."
            )
            warnings.append(msg)
            checks.append({"name": "scratch_headroom", "status": "WARN", "detail": msg})
        else:
            checks.append({
                "name": "scratch_headroom",
                "status": "PASS",
                "detail": f"scratch_reserve ({scratch_reserve}) >= peak_active_blocks ({peak_active_blocks})",
            })

    # Rule 3: epoch_ms cadence vs median turn latency
    if median_turn_ms is not None and median_turn_ms > 0:
        min_grace_ms = median_turn_ms * 1.5
        actual_grace_ms = epoch_ms * dormant_after_epochs
        if actual_grace_ms < min_grace_ms:
            rec_epoch_ms = int(round((min_grace_ms / max(1, dormant_after_epochs)) + 0.4999))
            msg = (
                f"epoch_ms ({epoch_ms:g}) * dormant_after_epochs ({dormant_after_epochs}) = "
                f"{actual_grace_ms:g} ms < {min_grace_ms:g} ms (1.5x median_turn_ms={median_turn_ms}). "
                f"Active tenants may be reclaimed as dormant; recommend dp.epoch_ms >= {rec_epoch_ms}."
            )
            warnings.append(msg)
            checks.append({"name": "epoch_cadence", "status": "WARN", "detail": msg})
        else:
            checks.append({
                "name": "epoch_cadence",
                "status": "PASS",
                "detail": f"{actual_grace_ms:g} ms >= {min_grace_ms:g} ms (1.5x median_turn_ms)",
            })

    status = "FAIL" if errors else ("WARN" if warnings else "PASS")
    return {
        "status": status,
        "total_blocks": total_blocks,
        "elastic_cap": elastic_cap,
        "scratch_reserve": scratch_reserve,
        "peak_active_blocks": peak_active_blocks,
        "epoch_ms": epoch_ms,
        "dormant_after_epochs": dormant_after_epochs,
        "median_turn_ms": median_turn_ms,
        "checks": checks,
        "warnings": warnings,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="caught-check", description="Caught-Oblivious health & surface auditor")
    parser.add_argument("--audit-surface", default=None, help="Base URL for non-destructive multi-tenant surface audit")
    parser.add_argument("--audit-timeout", type=float, default=5.0, help="HTTP timeout in seconds for --audit-surface")
    parser.add_argument(
        "--audit-header",
        action="append",
        default=[],
        help="Repeatable 'Key: Value' header for staging gateway auth (values are never printed)",
    )
    parser.add_argument("--validate-sizing", action="store_true", help="Validate KV capacity headroom & epoch_ms cadence")
    parser.add_argument("--total-blocks", type=int, default=None, help="GPU KV block pool size (e.g. 2048)")
    parser.add_argument("--peak-active-blocks", type=int, default=None, help="Peak concurrent in-flight blocks (e.g. 205)")
    parser.add_argument("--median-turn-ms", type=int, default=None, help="Median prefill/turn latency in ms (e.g. 20000)")
    parser.add_argument("--scratch-reserve", type=int, default=None, help="Override CAUGHT_SCRATCH_RESERVE for sizing check")
    parser.add_argument("--elastic-cap", type=int, default=None, help="Override elastic capacity for sizing check")
    args = parser.parse_args(argv)
    report, code = run_check()
    if args.validate_sizing:
        t_blocks = args.total_blocks if args.total_blocks is not None else 256
        sizing = validate_sizing(
            report.get("config"),
            total_blocks=t_blocks,
            peak_active_blocks=args.peak_active_blocks,
            median_turn_ms=args.median_turn_ms,
            scratch_reserve=args.scratch_reserve,
            elastic_cap=args.elastic_cap,
        )
        report["sizing_audit"] = sizing
        if sizing["status"] == "FAIL":
            report["ok"] = False
            report["errors"].extend(sizing["errors"])
            code = 1
    if args.audit_surface:
        try:
            hdrs = parse_headers(args.audit_header)
            audit = run_surface_audit(args.audit_surface, timeout=args.audit_timeout, headers=hdrs)
            report["surface_audit"] = audit
            report["surface_ok"] = audit["surface_ok"]
            if not audit["surface_ok"]:
                report["ok"] = False
                code = 1
        except Exception as exc:
            report["surface_audit"] = {"surface_ok": False, "error": type(exc).__name__}
            report["surface_ok"] = False
            report["ok"] = False
            code = 1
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
    """Load snapshot from a JSON file path (v1.1.0 or v1.1.1) or Prometheus HTTP endpoint."""
    if source.startswith("http://") or source.startswith("https://"):
        with urllib.request.urlopen(source, timeout=5.0) as resp:
            body = resp.read().decode("utf-8")
        return parse_prometheus_text(body)
    p = Path(source)
    data = json.loads(p.read_text(encoding="utf-8"))
    active_t = int(data.get("active_tenants_total", data.get("active_tenants", len(data.get("tenants") or {}))) or 0)
    locked_t = int(data.get("locked_tenants_total", data.get("locked_tenants", data.get("sentinel_locked_tenants", 0))) or 0)
    snap: dict[str, Any] = {
        "schema_version": str(data.get("schema_version", "1.1.0")),
        "mode": data.get("mode", "oblivious"),
        "total_blocks": int(data.get("total_blocks", 0) or 0),
        "dp_epochs_total": int(data.get("dp_epochs_total", data.get("epochs_completed", 0)) or 0),
        "dp_budget_spent": float(data.get("dp_budget_spent", data.get("cumulative_epsilon", 0.0)) or 0.0),
        "dp_budget_remaining": data.get("dp_budget_remaining"),
        "active_tenants": active_t,
        "active_tenants_total": active_t,
        "locked_tenants": locked_t,
        "locked_tenants_total": locked_t,
        "sum_leases_blocks": int(data.get("sum_leases_blocks", data.get("sum_leases", 0)) or 0),
        "fail_closed_fallbacks": int(data.get("fail_closed_fallbacks", 0) or 0),
        "sync_fallbacks": int(data.get("sync_fallbacks", data.get("sync_cross_tenant_evictions", 0)) or 0),
        "emergency_fallbacks": int(data.get("emergency_fallbacks", data.get("emergency_cross_evictions", 0)) or 0),
        "sentinel_locks_by_track": data.get("sentinel_locks_by_track") or {},
        "lock_reasons": data.get("lock_reasons") or {},
    }
    return snap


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
