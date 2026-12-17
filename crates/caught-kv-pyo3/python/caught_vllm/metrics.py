"""Zero-PII Prometheus metrics exporter & atomic JSON snapshot writer for Caught-Oblivious."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

_VALID_LOCK_REASONS = ("track1_mirror_sweep", "track2_slow_drip", "other")


def _normalize_reason(reason: str) -> str:
    r = str(reason).strip().lower()
    if r == "track1_mirror_sweep":
        return "track1_mirror_sweep"
    if "track2" in r or "track3" in r or "churn" in r or "slow_drip" in r:
        return "track2_slow_drip"
    return "other"


def _resolve_registry(registry: Any = None) -> Any:
    if registry is not None:
        return registry
    try:
        from vllm.v1.metrics.prometheus import get_prometheus_registry  # type: ignore[import-not-found]

        return get_prometheus_registry()
    except Exception:
        try:
            from prometheus_client import REGISTRY  # type: ignore[import-not-found]

            return REGISTRY
        except Exception:
            return None


class CaughtMetrics:
    """Lazy, fail-closed Prometheus & atomic JSON snapshot exporter."""

    def __init__(self, mode: str = "oblivious", total_blocks: int = 0, snapshot_path: str | None = None) -> None:
        self.mode = mode
        self.total_blocks = total_blocks
        self.snapshot_path = Path(snapshot_path) if snapshot_path else None
        self._initialized = False
        self._warned_prom = False
        self._warned_snap = False

        self._dp_epochs_total = None
        self._locked_tenants = None
        self._active_tenants = None
        self._sum_leases_blocks = None
        self._sentinel_locks_total = None
        self._fail_closed_fallbacks_total = None
        self._sync_fallbacks_total = None
        self._emergency_fallbacks_total = None

        self._prev_epochs = 0
        self._prev_sync = 0
        self._prev_emerg = 0
        self._prev_fail_closed = 0
        self._seen_locked_tids: set[int] = set()
        self._last_snapshot: dict[str, Any] = {}

    def init(self, registry: Any = None) -> bool:
        """Lazily register Prometheus collectors. Safe no-op if prometheus_client is absent."""
        if self._initialized:
            return True
        try:
            from prometheus_client import Counter, Gauge  # type: ignore[import-not-found]
        except ImportError:
            self._initialized = True
            return False

        reg = _resolve_registry(registry)
        if reg is None:
            self._initialized = True
            return False

        try:
            self._dp_epochs_total = Counter(
                "caught_oblivious_dp_epochs_total",
                "Total DP lease epochs completed",
                registry=reg,
            )
            self._locked_tenants = Gauge(
                "caught_oblivious_locked_tenants",
                "Current number of Sentinel-locked tenants",
                registry=reg,
            )
            self._active_tenants = Gauge(
                "caught_oblivious_active_tenants",
                "Current number of active tenants tracked in lease plane",
                registry=reg,
            )
            self._sum_leases_blocks = Gauge(
                "caught_oblivious_sum_leases_blocks",
                "Total KV blocks currently leased across tenants",
                registry=reg,
            )
            self._sentinel_locks_total = Counter(
                "caught_oblivious_sentinel_locks_total",
                "Total Sentinel tenant locks by normalized reason",
                labelnames=("reason",),
                registry=reg,
            )
            for lbl in _VALID_LOCK_REASONS:
                self._sentinel_locks_total.labels(reason=lbl)
            self._fail_closed_fallbacks_total = Counter(
                "caught_oblivious_fail_closed_fallbacks_total",
                "Total fail-closed fallbacks to Stock vLLM LRU",
                registry=reg,
            )
            self._sync_fallbacks_total = Counter(
                "caught_oblivious_sync_fallbacks_total",
                "Total synchronous cross-tenant evictions",
                registry=reg,
            )
            self._emergency_fallbacks_total = Counter(
                "caught_oblivious_emergency_fallbacks_total",
                "Total emergency cross-tenant evictions",
                registry=reg,
            )
            self._initialized = True
            return True
        except Exception as exc:
            if not self._warned_prom:
                self._warned_prom = True
                print(f"[caught_vllm] WARN metrics_init_failed={type(exc).__name__}", flush=True)
            return False

    def observe(self, lease_tel: dict[str, Any], fail_closed_fallbacks: int = 0) -> dict[str, Any]:
        """Update Prometheus collectors and optional atomic JSON snapshot (fail-closed, zero-PII)."""
        epochs = int(lease_tel.get("epochs_completed", 0) or 0)
        locked = int(lease_tel.get("sentinel_locked_tenants", 0) or 0)
        tenants_map = lease_tel.get("tenants") or {}
        active = len(tenants_map)
        sum_leases = int(lease_tel.get("sum_leases", 0) or 0)
        sync_cnt = int(lease_tel.get("sync_cross_tenant_evictions", 0) or 0)
        emerg_cnt = int(lease_tel.get("emergency_cross_evictions", 0) or 0)
        sentinel_tenants = lease_tel.get("sentinel_tenants") or {}

        lock_reasons: dict[str, str] = {}
        new_locks: list[str] = []
        for tid_raw, info in sentinel_tenants.items():
            try:
                tid_int = int(tid_raw)
                is_locked = bool(info[0])
                reason = _normalize_reason(str(info[1]))
                if is_locked:
                    lock_reasons[f"0x{(tid_int & 0xFFFFFFFFFFFF):012x}"] = reason
                    if tid_int not in self._seen_locked_tids:
                        self._seen_locked_tids.add(tid_int)
                        new_locks.append(reason)
            except Exception:
                continue

        snapshot = {
            "timestamp": time.time(),
            "mode": self.mode,
            "total_blocks": self.total_blocks,
            "dp_epochs_total": epochs,
            "active_tenants": active,
            "locked_tenants": locked,
            "sum_leases_blocks": sum_leases,
            "fail_closed_fallbacks": int(fail_closed_fallbacks),
            "sync_fallbacks": sync_cnt,
            "emergency_fallbacks": emerg_cnt,
            "lock_reasons": lock_reasons,
        }
        self._last_snapshot = snapshot

        # Update Prometheus collectors (fail-closed)
        try:
            if not self._initialized:
                self.init()
            if self._dp_epochs_total is not None:
                if epochs > self._prev_epochs:
                    self._dp_epochs_total.inc(epochs - self._prev_epochs)
                    self._prev_epochs = epochs
                if sync_cnt > self._prev_sync:
                    self._sync_fallbacks_total.inc(sync_cnt - self._prev_sync)
                    self._prev_sync = sync_cnt
                if emerg_cnt > self._prev_emerg:
                    self._emergency_fallbacks_total.inc(emerg_cnt - self._prev_emerg)
                    self._prev_emerg = emerg_cnt
                if fail_closed_fallbacks > self._prev_fail_closed:
                    self._fail_closed_fallbacks_total.inc(fail_closed_fallbacks - self._prev_fail_closed)
                    self._prev_fail_closed = fail_closed_fallbacks
                for reason in new_locks:
                    self._sentinel_locks_total.labels(reason=reason).inc(1)
                self._locked_tenants.set(locked)
                self._active_tenants.set(active)
                self._sum_leases_blocks.set(sum_leases)
        except Exception as exc:
            if not self._warned_prom:
                self._warned_prom = True
                print(f"[caught_vllm] WARN metrics_emit_failed={type(exc).__name__}", flush=True)

        # Write atomic JSON snapshot if configured (fail-closed)
        if self.snapshot_path is not None:
            try:
                self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.snapshot_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
                os.replace(tmp, self.snapshot_path)
            except Exception as exc:
                if not self._warned_snap:
                    self._warned_snap = True
                    print(f"[caught_vllm] WARN snapshot_write_failed={type(exc).__name__}", flush=True)

        return snapshot
