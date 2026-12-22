"""Zero-PII Prometheus metrics exporter & atomic JSON snapshot writer for Caught-Oblivious."""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from typing import Any, Callable

_VALID_LOCK_REASONS = ("track1_mirror_sweep", "track2_slow_drip", "other")
SCHEMA_VERSION = "1.1.1"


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

    def __init__(
        self,
        mode: str = "oblivious",
        total_blocks: int = 0,
        snapshot_path: str | None = None,
        max_total_epsilon: float = 50.0,
    ) -> None:
        self.mode = mode
        self.total_blocks = total_blocks
        self.max_total_epsilon = float(max_total_epsilon)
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

    def observe(
        self,
        lease_tel: dict[str, Any],
        fail_closed_fallbacks: int = 0,
        max_total_epsilon: float | None = None,
    ) -> dict[str, Any]:
        """Update Prometheus collectors and optional atomic JSON snapshot (fail-closed, zero-PII)."""
        epochs = int(lease_tel.get("epochs_completed", 0) or 0)
        locked = int(lease_tel.get("sentinel_locked_tenants", 0) or 0)
        tenants_map = lease_tel.get("tenants") or {}
        active = len(tenants_map)
        sum_leases = int(lease_tel.get("sum_leases", 0) or 0)
        sync_cnt = int(lease_tel.get("sync_cross_tenant_evictions", 0) or 0)
        emerg_cnt = int(lease_tel.get("emergency_cross_evictions", 0) or 0)
        sentinel_tenants = lease_tel.get("sentinel_tenants") or {}
        dp_budget_spent = float(lease_tel.get("cumulative_epsilon", 0.0) or 0.0)
        budget_cap = float(max_total_epsilon if max_total_epsilon is not None else self.max_total_epsilon)
        dp_budget_remaining = max(0.0, round(budget_cap - dp_budget_spent, 6))

        lock_reasons: dict[str, str] = {}
        sentinel_locks_by_track: dict[str, int] = {
            "track1_mirror_sweep": 0,
            "track2_slow_drip": 0,
        }
        new_locks: list[str] = []
        for tid_raw, info in sentinel_tenants.items():
            try:
                tid_int = int(tid_raw)
                is_locked = bool(info[0])
                reason = _normalize_reason(str(info[1]))
                if is_locked:
                    lock_reasons[f"0x{(tid_int & 0xFFFFFFFFFFFF):012x}"] = reason
                    sentinel_locks_by_track[reason] = sentinel_locks_by_track.get(reason, 0) + 1
                    if tid_int not in self._seen_locked_tids:
                        self._seen_locked_tids.add(tid_int)
                        new_locks.append(reason)
            except Exception:
                continue

        snapshot = {
            "schema_version": SCHEMA_VERSION,
            "timestamp": time.time(),
            "mode": self.mode,
            "total_blocks": self.total_blocks,
            "dp_epochs_total": epochs,
            "dp_budget_spent": round(dp_budget_spent, 6),
            "dp_budget_remaining": dp_budget_remaining,
            "active_tenants": active,
            "active_tenants_total": active,
            "locked_tenants": locked,
            "locked_tenants_total": locked,
            "sum_leases_blocks": sum_leases,
            "fail_closed_fallbacks": int(fail_closed_fallbacks),
            "sync_fallbacks": sync_cnt,
            "emergency_fallbacks": emerg_cnt,
            "sentinel_locks_by_track": sentinel_locks_by_track,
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


_SIGNAL_FLUSH_CALLBACKS: list[Callable[[], None]] = []
_SIGNAL_HOOKS_INSTALLED = False
_SIGNAL_PREV_HANDLERS: dict[int, Any] = {}
_SIGNAL_FLUSH_IN_PROGRESS = False


def reset_signal_flush_hooks() -> None:
    """Clear registered signal callbacks (for unit tests)."""
    _SIGNAL_FLUSH_CALLBACKS.clear()


def install_signal_flush_handlers(flush_fn: Callable[[], None]) -> bool:
    """Register a best-effort flush callback chained onto SIGTERM and SIGINT.

    Never breaks vLLM's own signal handling: invokes the previous callable handler
    (or restores SIG_DFL and re-raises) after a single atomic best-effort flush.
    Safe no-op outside the main thread.
    """
    global _SIGNAL_HOOKS_INSTALLED
    _SIGNAL_FLUSH_CALLBACKS.append(flush_fn)
    if _SIGNAL_HOOKS_INSTALLED:
        return True

    def _chained_handler(signum: int, frame: Any) -> None:
        global _SIGNAL_FLUSH_IN_PROGRESS
        if not _SIGNAL_FLUSH_IN_PROGRESS:
            _SIGNAL_FLUSH_IN_PROGRESS = True
            try:
                for cb in list(_SIGNAL_FLUSH_CALLBACKS):
                    try:
                        cb()
                    except Exception:
                        continue
            finally:
                _SIGNAL_FLUSH_IN_PROGRESS = False

        prev = _SIGNAL_PREV_HANDLERS.get(signum, signal.SIG_DFL)
        if callable(prev):
            prev(signum, frame)
        elif prev == signal.SIG_DFL:
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

    try:
        for sig_name in ("SIGTERM", "SIGINT"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            _SIGNAL_PREV_HANDLERS[int(sig)] = signal.getsignal(sig)
            signal.signal(sig, _chained_handler)
        _SIGNAL_HOOKS_INSTALLED = True
        return True
    except (ValueError, OSError):
        # Not on main thread or unsupported platform signal
        return False
