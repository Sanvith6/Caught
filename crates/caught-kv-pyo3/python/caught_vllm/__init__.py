"""Zero-flag vLLM V1 general_plugins entry point for Caught-KV."""

from __future__ import annotations

import atexit
from importlib.metadata import PackageNotFoundError, version as _pkg_version
import json
import os
from pathlib import Path
from typing import Any

from caught_vllm.adapters import ADAPTER_UNSUPPORTED, apply_queue_patch, probe_vllm_adapter
from caught_vllm.config import CaughtConfig, CaughtConfigError, load_config
from caught_vllm.metrics import CaughtMetrics

try:
    __version__ = _pkg_version("caught-kv-pyo3")
except PackageNotFoundError:
    __version__ = "1.1.1"

_FAIL_CLOSED_STATS: dict[str, Any] = {
    "fail_closed_fallbacks": 0,
    "disabled": False,
    "last_reason": None,
}


def get_fail_closed_stats() -> dict[str, Any]:
    """Return a copy of fail-closed fallback counters."""
    return dict(_FAIL_CLOSED_STATS)


def reset_fail_closed_stats() -> None:
    """Reset fail-closed counters (for unit tests)."""
    _FAIL_CLOSED_STATS["fail_closed_fallbacks"] = 0
    _FAIL_CLOSED_STATS["disabled"] = False
    _FAIL_CLOSED_STATS["last_reason"] = None


def _trip_fail_closed(reason: str) -> None:
    _FAIL_CLOSED_STATS["fail_closed_fallbacks"] += 1
    if not _FAIL_CLOSED_STATS["disabled"]:
        _FAIL_CLOSED_STATS["disabled"] = True
        _FAIL_CLOSED_STATS["last_reason"] = reason
        print(
            f"[caught_vllm] WARN fail_closed_fallback=1 reason={reason} "
            "action=delegating_to_stock_lru",
            flush=True,
        )


def _find_policy_lib() -> Path | None:
    env_path = os.environ.get("CAUGHT_KV_POLICY_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    cwd = Path.cwd()
    for rel in (
        "target/libpolicy.so",
        "target/finalist_kv.so",
        "target/finalist_kv.dll",
        "target/libpolicy.dll",
    ):
        p = cwd / rel
        if p.exists():
            return p
    return None


def _hash_str_u64(val: object) -> int:
    if val is None:
        return 0
    if isinstance(val, int):
        return val & 0xFFFFFFFFFFFFFFFF
    return hash(str(val)) & 0xFFFFFFFFFFFFFFFF


def register() -> None:
    """Register CaughtKVFreeBlockQueue (or ARC bench arm) into vLLM V1."""
    use_arc = os.environ.get("CAUGHT_ARC_BENCH") == "1"
    try:
        cfg: CaughtConfig = load_config()
    except CaughtConfigError as exc:
        _trip_fail_closed(f"config_error:{type(exc).__name__}")
        return

    mode = cfg.mode
    if mode in ("disabled", "off", "stock_vllm") and not use_arc:
        print(f"[caught_vllm] Plugin disabled (mode={mode or 'off'})", flush=True)
        return

    try:
        import vllm.v1.core.block_pool as bp_mod
        import vllm.v1.core.kv_cache_manager as kcm_mod
        import vllm.v1.core.kv_cache_utils as kcu
    except ImportError as exc:
        _trip_fail_closed(f"vllm_import_error:{type(exc).__name__}")
        return

    probe = probe_vllm_adapter(bp_mod=bp_mod, kcm_mod=kcm_mod, kcu_mod=kcu)
    if not use_arc and (not probe.hooks_compatible or probe.adapter == ADAPTER_UNSUPPORTED):
        reason = probe.unsupported_reason or "unsupported_vllm_adapter"
        _trip_fail_closed(f"adapter_unsupported:{reason}")
        return

    if use_arc:
        from benchmarks.arc_baseline_queue import PurePythonARCFreeBlockQueue

        def _make_arc(blocks):
            print(f"[caught_vllm] Loaded PurePythonARCFreeBlockQueue via vllm.general_plugins (pid={os.getpid()})", flush=True)
            return PurePythonARCFreeBlockQueue(blocks, total_blocks=len(blocks))

        bp_mod.FreeKVCacheBlockQueue = _make_arc
        kcu.FreeKVCacheBlockQueue = _make_arc
        return

    policy_lib = _find_policy_lib()
    if policy_lib is None:
        _trip_fail_closed("policy_lib_not_found")
        return
    try:
        from integrations.vllm_v1_caught_queue import CaughtKVFreeBlockQueue, _hash_u64
    except ImportError as exc:
        _trip_fail_closed(f"adapter_import_error:{type(exc).__name__}")
        return

    orig_queue = bp_mod.FreeKVCacheBlockQueue
    active_q_holder: list[CaughtKVFreeBlockQueue] = []
    metrics_holder: list[CaughtMetrics] = []

    def _make_q(blocks):
        if _FAIL_CLOSED_STATS["disabled"]:
            return orig_queue(blocks)
        try:
            q = CaughtKVFreeBlockQueue(blocks, policy_lib, total_blocks=len(blocks), use_pyo3=True, mode=mode)
            assert q._native is not None, "Expected NativeCaughtQueue backend"
            if mode in ("strict_lease", "elastic_no_dp", "dp_lease", "oblivious"):
                scratch = int(os.environ.get("CAUGHT_SCRATCH_RESERVE", "48"))
                kv_min = cfg.dp.min_lease_blocks
                kv_max = int(os.environ.get("CAUGHT_KV_MAX", "159"))
                dp_seed_str = os.environ.get("CAUGHT_DP_SEED")
                dp_seed = int(dp_seed_str) if dp_seed_str else 42
                max_eps = float(os.environ.get("CAUGHT_DP_MAX_EPSILON", "40.0"))
                if mode == "strict_lease":
                    lease_50 = max(1, (len(blocks) - scratch) // 2)
                    q._default_policy = (lease_50, lease_50, 0, lease_50)  # type: ignore[attr-defined]
                else:
                    q._default_policy = (kv_min, kv_max, 0, max(kv_min, (len(blocks) - scratch) // 2))  # type: ignore[attr-defined]
                q._configured_tenants = set()  # type: ignore[attr-defined]
                q.configure_dp_lease(
                    epoch_min_ops=1,
                    epoch_max_ops=1,
                    epsilon_per_epoch=cfg.dp.epsilon if mode in ("dp_lease", "oblivious") else 1e9,
                    max_total_epsilon=max_eps if mode in ("dp_lease", "oblivious") else 1e12,
                    delta_max=1.0,
                    lease_quantum=8,
                    max_step_delta=128,
                    decoy_drop_prob=0.15 if mode in ("dp_lease", "oblivious") else 0.0,
                    scratch_reserve=scratch,
                    noise_floor=2.0 if mode in ("dp_lease", "oblivious") else 0.0,
                    epoch_vote_cap=6.0 if mode in ("dp_lease", "oblivious") else 1e9,
                    rng_seed=dp_seed,
                    exogenous_clock_only=True,
                    dormant_after_epochs=2,
                    disable_dp_noise=(mode == "elastic_no_dp"),
                )
            active_q_holder.append(q)
            max_eps_for_metrics = float(os.environ.get("CAUGHT_DP_MAX_EPSILON", "40.0"))
            m_exp = CaughtMetrics(
                mode=mode,
                total_blocks=len(blocks),
                snapshot_path=cfg.telemetry.snapshot_path,
                max_total_epsilon=max_eps_for_metrics,
            )
            m_exp.init()
            metrics_holder.append(m_exp)
            print(
                f"[caught_vllm] Auto-loaded NativeCaughtQueue (mode={mode}) via vllm.general_plugins "
                f"(pid={os.getpid()}, lib={policy_lib})",
                flush=True,
            )

            def _flush_report() -> None:
                report_path = os.environ.get("CAUGHT_REPORT_PATH")
                if not report_path:
                    return
                payload = {
                    "telemetry": {
                        "total_admits": q.total_admits,
                        "bypass_count": q.bypass_count,
                        "ghost_hits": q.ghost_hits,
                        "small_promotions": q.small_promotions,
                    },
                    "xray_report": q.get_xray_report(),
                }
                rp = Path(report_path)
                tmp = rp.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                os.replace(tmp, rp)

            def _dump_telemetry() -> None:
                print(
                    f"Telemetry: total_admits={q.total_admits}, bypass_count={q.bypass_count}, "
                    f"ghost_hits={q.ghost_hits}, small_promotions={q.small_promotions}, "
                    f"active_policy={q.active_policy_name}",
                    flush=True,
                )
                _flush_report()
                try:
                    lease_tel = q.get_lease_telemetry()
                except Exception:
                    lease_tel = {}
                if metrics_holder:
                    metrics_holder[-1].observe(lease_tel, fail_closed_fallbacks=_FAIL_CLOSED_STATS["fail_closed_fallbacks"])
                tel_out = os.environ.get("CAUGHT_TELEMETRY_OUT")
                if tel_out:
                    out_payload = {
                        "mode": mode,
                        "total_admits": q.total_admits,
                        "bypass_count": q.bypass_count,
                        "ghost_hits": q.ghost_hits,
                        "small_promotions": q.small_promotions,
                        "active_policy": q.active_policy_name,
                        "fail_closed_fallbacks": _FAIL_CLOSED_STATS["fail_closed_fallbacks"],
                        **lease_tel,
                    }
                    tp = Path(tel_out)
                    tmp = tp.with_suffix(".tmp")
                    tmp.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
                    os.replace(tmp, tp)

            q._flush_report = _flush_report  # type: ignore[attr-defined]
            atexit.register(_dump_telemetry)
            from caught_vllm.metrics import install_signal_flush_handlers

            install_signal_flush_handlers(_dump_telemetry)
            return q
        except Exception as exc:
            if cfg.safety.fail_closed_fallback:
                _trip_fail_closed(f"queue_init_error:{type(exc).__name__}")
                return orig_queue(blocks)
            raise

    apply_queue_patch(bp_mod, kcu, _make_q, probe)

    # Fail-closed request/miss boundary hook on KVCacheManager.get_computed_blocks + allocate_slots
    try:
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        import time as _time

        computed_blocks_by_req: dict[object, int] = {}
        epoch_ms = cfg.dp.epoch_ms
        last_epoch_ts = [_time.monotonic()]
        first_req = [True]
        orig_get_computed = KVCacheManager.get_computed_blocks
        orig_alloc = KVCacheManager.allocate_slots

        def _drain_vllm_hash_evictions(kv_mgr, q_obj) -> None:
            native = getattr(q_obj, "_native", None)
            bp = getattr(kv_mgr, "block_pool", None)
            if native is None or bp is None:
                return
            evict_bids = native.drain_pending_hash_evictions()
            if not evict_bids:
                return
            blocks_arr = getattr(bp, "blocks", None)
            evict_fn = getattr(bp, "_maybe_evict_cached_block", None)
            if blocks_arr is None or evict_fn is None:
                raise AttributeError("BlockPool missing blocks or _maybe_evict_cached_block")
            for bid in evict_bids:
                if 0 <= bid < len(blocks_arr):
                    blk = blocks_arr[bid]
                    if getattr(blk, "ref_cnt", 1) == 0:
                        evict_fn(blk)

        def _wrapped_get_computed(self, request, *args, **kwargs):
            res = orig_get_computed(self, request, *args, **kwargs)
            if _FAIL_CLOSED_STATS["disabled"]:
                return res
            try:
                if res and hasattr(res[0], "blocks"):
                    computed_blocks_by_req[request.request_id] = len(res[0].blocks[0])
                elif isinstance(res, tuple) and hasattr(res[0], "__len__"):
                    computed_blocks_by_req[request.request_id] = len(res[0])
            except Exception as exc:
                if cfg.safety.fail_closed_fallback:
                    _trip_fail_closed(f"get_computed_hook_error:{type(exc).__name__}")
                else:
                    raise
            return res

        def _wrapped_allocate_slots(self, request, num_new_tokens, *args, **kwargs):
            if not _FAIL_CLOSED_STATS["disabled"] and active_q_holder:
                tid = _hash_str_u64(getattr(request, "cache_salt", None))
                try:
                    q_cur = active_q_holder[-1]
                    if hasattr(q_cur, "_configured_tenants") and tid not in q_cur._configured_tenants:
                        q_cur._configured_tenants.add(tid)
                        q_cur.set_tenant_policy(tid, *q_cur._default_policy)
                    q_cur.set_tenant(tid)
                    if q_cur._native is not None:
                        q_cur._native.tick_dp_request(tid)
                    now_ts = _time.monotonic()
                    if first_req[0]:
                        last_epoch_ts[0] = now_ts
                        first_req[0] = False
                    elapsed_ms = (now_ts - last_epoch_ts[0]) * 1000.0
                    if elapsed_ms >= epoch_ms:
                        q_cur.advance_epoch_clock(1)
                        last_epoch_ts[0] = now_ts
                        _drain_vllm_hash_evictions(self, q_cur)
                        if metrics_holder:
                            metrics_holder[-1].observe(
                                q_cur.get_lease_telemetry(),
                                fail_closed_fallbacks=_FAIL_CLOSED_STATS["fail_closed_fallbacks"],
                            )
                except Exception as exc:
                    if cfg.safety.fail_closed_fallback:
                        _trip_fail_closed(f"pre_alloc_hook_error:{type(exc).__name__}")
                    else:
                        raise

            res = orig_alloc(self, request, num_new_tokens, *args, **kwargs)

            if not _FAIL_CLOSED_STATS["disabled"] and active_q_holder:
                tid = _hash_str_u64(getattr(request, "cache_salt", None))
                try:
                    q = active_q_holder[-1]
                    _drain_vllm_hash_evictions(self, q)
                    if not hasattr(self, "coordinator"):
                        raise AttributeError("KVCacheManager missing coordinator")
                    req_blocks = self.coordinator.get_blocks(request.request_id)[0]
                    prompt_blocks = len(req_blocks)
                    if prompt_blocks > 0:
                        bhashes = [_hash_u64(getattr(b, "block_hash", None)) or 0 for b in req_blocks]
                        req_bhashes = getattr(request, "block_hashes", None)
                        if req_bhashes and len(req_bhashes) >= 1:
                            root_h = _hash_u64(req_bhashes[0]) or bhashes[0]
                            term_h = _hash_u64(req_bhashes[-1]) or bhashes[-1]
                        else:
                            root_h = bhashes[0]
                            term_h = bhashes[-1]
                        first_miss_idx = computed_blocks_by_req.pop(request.request_id, 0)
                        if first_miss_idx == 0 and kwargs.get("num_new_computed_tokens"):
                            block_size = getattr(self, "block_size", 16)
                            first_miss_idx = int(kwargs["num_new_computed_tokens"]) // max(1, block_size)
                        first_miss_idx = min(prompt_blocks, max(0, first_miss_idx))
                        first_miss_h = bhashes[first_miss_idx] if first_miss_idx < prompt_blocks else None
                        q.record_request_attribution(tid, bhashes, first_miss_h, first_miss_idx, prompt_blocks)
                        if mode == "oblivious" and q._native is not None:
                            had_miss = first_miss_idx < prompt_blocks
                            q._native.sentinel_observe_request(
                                tid, root_h, prompt_blocks, had_miss, first_miss_idx, False, term_h
                            )
                except Exception as exc:
                    if cfg.safety.fail_closed_fallback:
                        _trip_fail_closed(f"post_alloc_hook_error:{type(exc).__name__}")
                    else:
                        raise
            return res

        KVCacheManager.get_computed_blocks = _wrapped_get_computed
        KVCacheManager.allocate_slots = _wrapped_allocate_slots
    except Exception as exc:
        _trip_fail_closed(f"kv_manager_hook_error:{type(exc).__name__}")
