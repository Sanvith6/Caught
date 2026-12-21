"""Sprint 9 unit & contract tests: single-source version, abi3-py310 wheel, vLLM 0.19-0.35 adapter."""

from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
WHEELS_DIR = REPO_ROOT / "crates" / "caught-kv-pyo3" / "target" / "wheels"


def _make_bp_mod(*, with_evict: bool = True, rust_kv: bool = False, snapshot_only: bool = False) -> types.ModuleType:
    mod = types.ModuleType("vllm.v1.core.block_pool")
    mod.FreeKVCacheBlockQueue = type("FreeKVCacheBlockQueue", (), {})

    class _BlockPool:
        pass

    if with_evict:
        _BlockPool._maybe_evict_cached_block = lambda self, blk: None  # type: ignore[attr-defined]
    if rust_kv:
        _BlockPool._rust_kv_cache = object()  # type: ignore[attr-defined]
    if snapshot_only:
        _BlockPool.enable_snapshot_cache = True  # type: ignore[attr-defined]
    mod.BlockPool = _BlockPool
    return mod


def _make_kcm_mod(*, valid_sig: bool = True, rust_kv: bool = False) -> types.ModuleType:
    mod = types.ModuleType("vllm.v1.core.kv_cache_manager")

    class _KVCacheManager:
        def get_computed_blocks(self, request, *args, **kwargs):
            return ([], 0)

        def allocate_slots(self, request, num_new_tokens, *args, **kwargs):
            return None

    if not valid_sig:
        _KVCacheManager.allocate_slots = lambda self: None  # type: ignore[attr-defined]
    if rust_kv:
        _KVCacheManager.use_rust_kv_cache = True  # type: ignore[attr-defined]
    mod.KVCacheManager = _KVCacheManager
    return mod


class TestSprint9CompatAbi3(unittest.TestCase):
    def test_a_version_unification(self) -> None:
        import caught_kv_pyo3
        import caught_vllm

        import importlib.metadata

        expected = importlib.metadata.version("caught-kv-pyo3")
        self.assertEqual(caught_vllm.__version__, expected)
        self.assertEqual(caught_kv_pyo3.__version__, expected)
        self.assertEqual(caught_vllm.__version__, caught_kv_pyo3.__version__)

    def test_b_abi3_wheel_and_loaded_so(self) -> None:
        from caught_kv_pyo3 import caught_kv_pyo3 as ext

        so_path = Path(ext.__file__)
        self.assertIn("abi3", so_path.name.lower(), f"Expected abi3 in {so_path.name}")
        for wdir in (REPO_ROOT / "target" / "wheels", WHEELS_DIR):
            if wdir.is_dir() and any(wdir.glob("*.whl")):
                abi3_wheels = sorted(wdir.glob("caught_kv_pyo3-*-cp310-abi3-*.whl"))
                self.assertTrue(abi3_wheels, f"No cp310-abi3 wheel found in {wdir}")
                break

    def test_c_adapter_probing_and_fail_closed_guards(self) -> None:
        import caught_vllm
        from caught_vllm.adapters import (
            ADAPTER_LEGACY,
            ADAPTER_MODERN,
            ADAPTER_UNSUPPORTED,
            apply_queue_patch,
            probe_vllm_adapter,
        )

        # v0.19.0 legacy BlockPool
        bp_19 = _make_bp_mod()
        kcm_19 = _make_kcm_mod()
        kcu_19 = types.ModuleType("vllm.v1.core.kv_cache_utils")
        kcu_19.FreeKVCacheBlockQueue = bp_19.FreeKVCacheBlockQueue
        p19 = probe_vllm_adapter(bp_mod=bp_19, kcm_mod=kcm_19, kcu_mod=kcu_19, vllm_version="0.19.0")
        self.assertTrue(p19.hooks_compatible)
        self.assertEqual(p19.adapter, ADAPTER_LEGACY)
        self.assertTrue(apply_queue_patch(bp_19, kcu_19, object, p19))

        # v0.35.0 modern contract mock
        bp_35 = _make_bp_mod()
        bp_35.BlockPool.evict_blocks = lambda self, blocks: None
        p35 = probe_vllm_adapter(bp_mod=bp_35, kcm_mod=kcm_19, kcu_mod=kcu_19, vllm_version="0.35.0")
        self.assertTrue(p35.hooks_compatible)
        self.assertEqual(p35.adapter, ADAPTER_MODERN)

        # Unsupported: _rust_kv_cache, enable_snapshot_cache, drifted BlockPool, drifted signature
        for label, bp, kcm in (
            ("rust_kv_bp", _make_bp_mod(rust_kv=True), kcm_19),
            ("rust_kv_kcm", _make_bp_mod(), _make_kcm_mod(rust_kv=True)),
            ("snapshot_only", _make_bp_mod(snapshot_only=True), kcm_19),
            ("missing_evict", _make_bp_mod(with_evict=False), kcm_19),
            ("drifted_sig", _make_bp_mod(), _make_kcm_mod(valid_sig=False)),
        ):
            with self.subTest(case=label):
                p = probe_vllm_adapter(bp_mod=bp, kcm_mod=kcm, kcu_mod=kcu_19, vllm_version="0.35.0")
                self.assertFalse(p.hooks_compatible)
                self.assertEqual(p.adapter, ADAPTER_UNSUPPORTED)
                self.assertFalse(apply_queue_patch(bp, kcu_19, object, p))

        # register() fails closed with 0 exceptions and increments fail_closed_fallbacks
        caught_vllm.reset_fail_closed_stats()
        vllm_mod = types.ModuleType("vllm")
        v1_mod = types.ModuleType("vllm.v1")
        core_mod = types.ModuleType("vllm.v1.core")
        bp_rust = _make_bp_mod(rust_kv=True)
        core_mod.block_pool = bp_rust  # type: ignore[attr-defined]
        core_mod.kv_cache_manager = kcm_19  # type: ignore[attr-defined]
        core_mod.kv_cache_utils = kcu_19  # type: ignore[attr-defined]
        v1_mod.core = core_mod  # type: ignore[attr-defined]
        vllm_mod.v1 = v1_mod  # type: ignore[attr-defined]
        fake_mods = {
            "vllm": vllm_mod,
            "vllm.v1": v1_mod,
            "vllm.v1.core": core_mod,
            "vllm.v1.core.block_pool": bp_rust,
            "vllm.v1.core.kv_cache_manager": kcm_19,
            "vllm.v1.core.kv_cache_utils": kcu_19,
        }
        with mock.patch.dict(sys.modules, fake_mods), mock.patch.dict(
            os.environ, {"CAUGHT_MODE": "oblivious"}, clear=False
        ):
            caught_vllm.register()
        stats = caught_vllm.get_fail_closed_stats()
        self.assertGreaterEqual(stats["fail_closed_fallbacks"], 1)
        self.assertTrue(stats["disabled"])
        self.assertIn("adapter_unsupported", stats["last_reason"] or "")
        caught_vllm.reset_fail_closed_stats()

    def test_d_caught_check_reports_abi3_and_adapter(self) -> None:
        import importlib.metadata

        from caught_vllm.adapters import ADAPTER_LEGACY, ADAPTER_MODERN, parse_version_tuple
        from caught_vllm.cli import run_check

        with mock.patch.dict(os.environ, {"CAUGHT_CONFIG": str(REPO_ROOT / "caught.yaml.example")}, clear=False):
            report, code = run_check()
        self.assertEqual(code, 0, f"caught-check failed: {report['errors']}")
        expected_ver = importlib.metadata.version("caught-kv-pyo3")
        self.assertEqual(report["caught_vllm_version"], expected_ver)
        self.assertEqual(report["caught_kv_pyo3_version"], expected_ver)
        self.assertTrue(report["abi3_wheel"])
        self.assertIn("detected_vllm_adapter", report)
        self.assertEqual(report["shadowing_sos"], [])

        if report["vllm"]["installed"]:
            ver_t = parse_version_tuple(report["vllm"]["version"])
            expected = ADAPTER_MODERN if (ver_t is not None and ver_t >= (0, 35, 0)) else ADAPTER_LEGACY
            self.assertEqual(report["detected_vllm_adapter"], expected)
        else:
            self.assertIsNone(report["detected_vllm_adapter"])

        # Explicitly verify CPU-only path (vllm absent) even on GPU dev machines.
        real_version = importlib.metadata.version

        def _fake_version(pkg: str) -> str:
            if pkg == "vllm":
                raise importlib.metadata.PackageNotFoundError("vllm")
            return real_version(pkg)

        with (
            mock.patch.dict(os.environ, {"CAUGHT_CONFIG": str(REPO_ROOT / "caught.yaml.example")}, clear=False),
            mock.patch("importlib.metadata.version", side_effect=_fake_version),
        ):
            cpu_report, cpu_code = run_check()
        self.assertEqual(cpu_code, 0, f"CPU-only caught-check failed: {cpu_report['errors']}")
        self.assertTrue(cpu_report["abi3_wheel"])
        self.assertFalse(cpu_report["vllm"]["installed"])
        self.assertIsNone(cpu_report["detected_vllm_adapter"])


if __name__ == "__main__":
    unittest.main()
