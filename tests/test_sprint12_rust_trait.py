"""Sprint 12 contract tests: native Rust EvictionPolicy trait & FailClosedPolicy binding."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSprint12RustTrait(unittest.TestCase):
    def test_a_export_and_lifecycle_conservation(self) -> None:
        from caught_kv_pyo3 import RustTraitPolicy

        pool_size = 256
        pol = RustTraitPolicy(pool_size=pool_size, scratch_reserve=48, kv_min=48, kv_max=159, seed=42)
        self.assertFalse(pol.is_poisoned())

        m0 = pol.metrics()
        self.assertEqual(m0["active_blocks"] + m0["virgin_blocks"] + m0["cached_blocks"], pool_size)
        self.assertFalse(m0["poisoned"])

        tenant_a, tenant_b = 101, 202
        allocated_a: list[int] = []
        for i in range(16):
            bid = pol.on_allocate(tenant_a, 10_000 + i)
            pol.on_touch(tenant_a, bid)
            allocated_a.append(bid)

        allocated_b = [pol.on_allocate(tenant_b, 20_000 + i) for i in range(16)]
        m1 = pol.metrics()
        self.assertEqual(m1["active_blocks"], 32)
        self.assertEqual(m1["active_blocks"] + m1["virgin_blocks"] + m1["cached_blocks"], pool_size)

        for i, bid in enumerate(allocated_a):
            pol.on_free(tenant_a, bid, cacheable=(i % 4 != 0))
        pol.tick_epoch(0)
        pol.tick_epoch(600)
        victim = pol.select_eviction_victim(tenant_b)
        self.assertGreaterEqual(victim, 0)
        self.assertLess(victim, pool_size)

        m2 = pol.metrics()
        self.assertEqual(m2["active_blocks"] + m2["virgin_blocks"] + m2["cached_blocks"], pool_size)
        self.assertGreaterEqual(m2["dp_epochs_total"], 1)

        for bid in allocated_b:
            pol.on_free(tenant_b, bid, cacheable=True)
        m3 = pol.metrics()
        self.assertEqual(m3["active_blocks"], 0)
        self.assertEqual(m3["virgin_blocks"] + m3["cached_blocks"], pool_size)

    def test_b_poison_guard_preserves_active_blocks(self) -> None:
        from caught_kv_pyo3 import RustTraitPolicy

        pool_size = 64
        pol = RustTraitPolicy(pool_size=pool_size, scratch_reserve=16, kv_min=16, kv_max=40, seed=7)
        live = [pol.on_allocate(11, 100 + i) for i in range(10)]
        self.assertEqual(pol.metrics()["active_blocks"], 10)

        pol.trigger_poison()
        self.assertTrue(pol.is_poisoned())
        m = pol.metrics()
        self.assertTrue(m["poisoned"])
        self.assertEqual(m["active_blocks"], 10)
        self.assertEqual(m["active_blocks"] + m["virgin_blocks"] + m["cached_blocks"], pool_size)

        # Fallback StockLruPolicy must keep serving and freeing cleanly after poisoning.
        extra = pol.on_allocate(22, 200)
        self.assertNotIn(extra, live)
        pol.on_touch(22, extra)
        pol.on_free(22, extra, cacheable=True)
        for bid in live:
            pol.on_free(11, bid, cacheable=True)
        m_after = pol.metrics()
        self.assertTrue(m_after["poisoned"])
        self.assertEqual(m_after["active_blocks"], 0)
        self.assertEqual(m_after["virgin_blocks"] + m_after["cached_blocks"], pool_size)

    def test_c_backwards_compat_caught_check_and_adapters(self) -> None:
        from caught_vllm.adapters import ADAPTER_LEGACY, ADAPTER_MODERN, probe_vllm_adapter
        from caught_vllm.cli import run_check

        self.assertIn(ADAPTER_LEGACY, (ADAPTER_LEGACY, ADAPTER_MODERN))
        self.assertTrue(callable(probe_vllm_adapter))
        with mock.patch.dict(os.environ, {"CAUGHT_CONFIG": str(REPO_ROOT / "caught.yaml.example")}, clear=False):
            report, code = run_check()
        self.assertEqual(code, 0, f"caught-check failed: {report['errors']}")
        self.assertTrue(report["abi3_wheel"])
        self.assertEqual(report["shadowing_sos"], [])


if __name__ == "__main__":
    unittest.main()
