"""Sprint 6 Config, Fail-Closed Boundary & Fault-Injection Tests."""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

PYTHON_SRC = Path(__file__).resolve().parents[1] / "crates" / "caught-kv-pyo3" / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

import caught_vllm  # noqa: E402
from caught_vllm.config import CaughtConfigError, load_config  # noqa: E402


class _StockFreeQueue:
    def __init__(self, blocks):
        self.blocks = list(blocks)
        self.is_stock = True


class _MockBlock:
    def __init__(self, block_id: int, block_hash: int = 123, ref_cnt: int = 0):
        self.block_id = block_id
        self.block_hash = block_hash
        self.ref_cnt = ref_cnt


class _MockBlockPool:
    def __init__(self, blocks):
        self.blocks = list(blocks)
        self.evict_calls = 0

    def _maybe_evict_cached_block(self, blk):
        self.evict_calls += 1


class _MockBrokenBlockPool:
    """Simulates vLLM BlockPool signature drift (missing _maybe_evict_cached_block)."""

    def __init__(self, blocks):
        self.blocks = list(blocks)


def _install_mock_vllm(broken_pool: bool = False):
    vllm_mod = types.ModuleType("vllm")
    v1_mod = types.ModuleType("vllm.v1")
    core_mod = types.ModuleType("vllm.v1.core")
    bp_mod = types.ModuleType("vllm.v1.core.block_pool")
    kcu_mod = types.ModuleType("vllm.v1.core.kv_cache_utils")
    kcm_mod = types.ModuleType("vllm.v1.core.kv_cache_manager")

    bp_mod.FreeKVCacheBlockQueue = _StockFreeQueue
    bp_mod.BlockPool = _MockBrokenBlockPool if broken_pool else _MockBlockPool
    kcu_mod.FreeKVCacheBlockQueue = _StockFreeQueue

    class _MockKVCacheManager:
        def __init__(self, blocks):
            self.block_pool = bp_mod.BlockPool(blocks)
            self.block_size = 16
            self.alloc_calls = 0
            self.coordinator = types.SimpleNamespace(
                get_blocks=lambda req_id: [[_MockBlock(0, 999, 0)]]
            )

        def get_computed_blocks(self, request, *args, **kwargs):
            return ([], 0)

        def allocate_slots(self, request, num_new_tokens, *args, **kwargs):
            self.alloc_calls += 1
            return f"alloc-ok-{request.request_id}"

    kcm_mod.KVCacheManager = _MockKVCacheManager

    modules = {
        "vllm": vllm_mod,
        "vllm.v1": v1_mod,
        "vllm.v1.core": core_mod,
        "vllm.v1.core.block_pool": bp_mod,
        "vllm.v1.core.kv_cache_utils": kcu_mod,
        "vllm.v1.core.kv_cache_manager": kcm_mod,
    }
    return modules, bp_mod, kcm_mod


class TestSprint6ConfigAndFailClosed(unittest.TestCase):
    def setUp(self) -> None:
        caught_vllm.reset_fail_closed_stats()

    def test_1_config_precedence_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "caught.yaml"
            cfg_file.write_text(
                "mode: oblivious\ndp:\n  epsilon: 0.40\n  epoch_ms: 600\nsentinel:\n  min_track1_reprobes: 7\n",
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"CAUGHT_CONFIG": str(cfg_file), "CAUGHT_DP_EPSILON": "0.50"},
                clear=False,
            ):
                cfg = load_config()
                self.assertEqual(cfg.mode, "oblivious")
                self.assertAlmostEqual(cfg.dp.epsilon, 0.50)
                self.assertAlmostEqual(cfg.dp.epoch_ms, 600.0)
                self.assertEqual(cfg.sentinel.min_track1_reprobes, 7)
                self.assertEqual(cfg.sources["dp.epsilon"], "env")
                self.assertEqual(cfg.sources["dp.epoch_ms"], "yaml")
                self.assertEqual(cfg.sources["dp.min_lease_blocks"], "default")

            bad_eps = Path(td) / "bad_eps.yaml"
            bad_eps.write_text("mode: oblivious\ndp:\n  epsilon: 0\n", encoding="utf-8")
            with self.assertRaises(CaughtConfigError):
                load_config(bad_eps)

            bad_t1 = Path(td) / "bad_t1.yaml"
            bad_t1.write_text("mode: oblivious\nsentinel:\n  min_track1_reprobes: 4\n", encoding="utf-8")
            with self.assertRaises(CaughtConfigError):
                load_config(bad_t1)

            bad_key = Path(td) / "bad_key.yaml"
            bad_key.write_text("mode: oblivious\nunknown_key: 123\n", encoding="utf-8")
            with self.assertRaises(CaughtConfigError):
                load_config(bad_key)

    def test_2a_corrupted_caught_yaml_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corrupt = Path(td) / "corrupt.yaml"
            corrupt.write_text("not_a_valid_yaml_line_without_colon\n", encoding="utf-8")
            modules, bp_mod, _ = _install_mock_vllm()
            buf = io.StringIO()
            with mock.patch.dict(sys.modules, modules):
                with mock.patch.dict(os.environ, {"CAUGHT_CONFIG": str(corrupt)}, clear=False):
                    with contextlib.redirect_stdout(buf):
                        caught_vllm.register()
            stats = caught_vllm.get_fail_closed_stats()
            self.assertTrue(stats["disabled"])
            self.assertGreaterEqual(stats["fail_closed_fallbacks"], 1)
            self.assertIs(bp_mod.FreeKVCacheBlockQueue, _StockFreeQueue)

    def test_2b_vllm_blockpool_signature_drift_fails_closed(self) -> None:
        modules, bp_mod, kcm_mod = _install_mock_vllm(broken_pool=True)

        class _FakeNative:
            def tick_dp_request(self, tid):
                pass

            def drain_pending_hash_evictions(self):
                return [0]

        class _FakeCaughtQueue:
            def __init__(self, blocks, *args, **kwargs):
                self._native = _FakeNative()
                self.total_admits = 0
                self.bypass_count = 0
                self.ghost_hits = 0
                self.small_promotions = 0
                self.active_policy_name = "oblivious"

            def configure_dp_lease(self, **kwargs):
                pass

            def set_tenant_policy(self, *args):
                pass

            def set_tenant(self, tid):
                pass

            def advance_epoch_clock(self, n):
                pass

            def record_request_attribution(self, *args):
                pass

            def get_xray_report(self):
                return {}

            def get_lease_telemetry(self):
                return {}

        fake_adapter_mod = types.ModuleType("integrations.vllm_v1_caught_queue")
        fake_adapter_mod.CaughtKVFreeBlockQueue = _FakeCaughtQueue
        fake_adapter_mod._hash_u64 = lambda x: 123

        with tempfile.TemporaryDirectory() as td:
            dummy_lib = Path(td) / "libpolicy.so"
            dummy_lib.write_text("", encoding="utf-8")
            with mock.patch.dict(
                sys.modules, {**modules, "integrations.vllm_v1_caught_queue": fake_adapter_mod}
            ):
                with mock.patch.dict(
                    os.environ,
                    {"CAUGHT_MODE": "oblivious", "CAUGHT_KV_POLICY_PATH": str(dummy_lib)},
                    clear=False,
                ):
                    with contextlib.redirect_stdout(io.StringIO()):
                        caught_vllm.register()
                    blocks = [_MockBlock(i) for i in range(8)]
                    q = bp_mod.FreeKVCacheBlockQueue(blocks)
                    # Sprint 9 capability probe catches missing _maybe_evict_cached_block upfront
                    self.assertIsInstance(q, _StockFreeQueue)
                    mgr = kcm_mod.KVCacheManager(blocks)
                    req = types.SimpleNamespace(request_id="req-1", cache_salt="tenant-a")
                    res1 = mgr.allocate_slots(req, 16)
                    res2 = mgr.allocate_slots(req, 16)
                    self.assertEqual(res1, "alloc-ok-req-1")
                    self.assertEqual(res2, "alloc-ok-req-1")
                    self.assertEqual(mgr.alloc_calls, 2)
                    stats = caught_vllm.get_fail_closed_stats()
                    self.assertTrue(stats["disabled"])
                    self.assertGreaterEqual(stats["fail_closed_fallbacks"], 1)

    def test_2c_rust_callback_exception_fails_closed_no_pii(self) -> None:
        modules, bp_mod, kcm_mod = _install_mock_vllm(broken_pool=False)

        class _ExplodingNative:
            def tick_dp_request(self, tid):
                raise RuntimeError("simulated rust panic for SECRET_PROMPT_TEXT")

            def drain_pending_hash_evictions(self):
                return []

        class _FakeCaughtQueue:
            def __init__(self, blocks, *args, **kwargs):
                self._native = _ExplodingNative()
                self.total_admits = 0
                self.bypass_count = 0
                self.ghost_hits = 0
                self.small_promotions = 0
                self.active_policy_name = "oblivious"

            def configure_dp_lease(self, **kwargs):
                pass

            def set_tenant_policy(self, *args):
                pass

            def set_tenant(self, tid):
                pass

            def get_xray_report(self):
                return {}

            def get_lease_telemetry(self):
                return {}

        fake_adapter_mod = types.ModuleType("integrations.vllm_v1_caught_queue")
        fake_adapter_mod.CaughtKVFreeBlockQueue = _FakeCaughtQueue
        fake_adapter_mod._hash_u64 = lambda x: 123

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            dummy_lib = Path(td) / "libpolicy.so"
            dummy_lib.write_text("", encoding="utf-8")
            with mock.patch.dict(
                sys.modules, {**modules, "integrations.vllm_v1_caught_queue": fake_adapter_mod}
            ):
                with mock.patch.dict(
                    os.environ,
                    {"CAUGHT_MODE": "oblivious", "CAUGHT_KV_POLICY_PATH": str(dummy_lib)},
                    clear=False,
                ):
                    with contextlib.redirect_stdout(buf):
                        caught_vllm.register()
                        blocks = [_MockBlock(i) for i in range(8)]
                        bp_mod.FreeKVCacheBlockQueue(blocks)
                        mgr = kcm_mod.KVCacheManager(blocks)
                        req = types.SimpleNamespace(request_id="req-2", cache_salt="secret-tenant")
                        res = mgr.allocate_slots(req, 16)
                        self.assertEqual(res, "alloc-ok-req-2")
                        # Subsequent calls bypass Caught cleanly
                        res2 = mgr.allocate_slots(req, 16)
                        self.assertEqual(res2, "alloc-ok-req-2")
                        # New queue creation also delegates directly to Stock LRU
                        q_stock = bp_mod.FreeKVCacheBlockQueue(blocks)
                        self.assertTrue(getattr(q_stock, "is_stock", False))
        log_out = buf.getvalue()
        self.assertNotIn("SECRET_PROMPT_TEXT", log_out)
        self.assertNotIn("secret-tenant", log_out)
        stats = caught_vllm.get_fail_closed_stats()
        self.assertTrue(stats["disabled"])
        self.assertEqual(stats["fail_closed_fallbacks"], 1)


if __name__ == "__main__":
    unittest.main()
