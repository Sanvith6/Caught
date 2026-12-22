"""v1.1.1 verification suite: atomic telemetry flush, sizing validator, K8s/Grafana pack & ARM64 wheels."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
K8S_DIR = REPO_ROOT / "deploy" / "k8s"
RELEASE_WF = REPO_ROOT / ".github" / "workflows" / "release_wheels.yml"


def _load_yaml_docs(path: Path) -> list[dict]:
    import yaml  # type: ignore[import-untyped]

    return [d for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if d is not None]


class TestV111OpsAndK8s(unittest.TestCase):
    def test_a_atomic_telemetry_v111_and_top_backwards_compat(self) -> None:
        from caught_vllm.cli import load_top_snapshot
        from caught_vllm.metrics import CaughtMetrics

        with tempfile.TemporaryDirectory() as td:
            snap_v111 = Path(td) / "snap_v111.json"
            m = CaughtMetrics(
                mode="oblivious",
                total_blocks=2048,
                snapshot_path=str(snap_v111),
                max_total_epsilon=40.0,
            )
            tel = {
                "epochs_completed": 25,
                "cumulative_epsilon": 12.5,
                "sentinel_locked_tenants": 2,
                "tenants": {1: {}, 2: {}, 3: {}},
                "sum_leases": 928,
                "sync_cross_tenant_evictions": 0,
                "emergency_cross_evictions": 0,
                "sentinel_tenants": {
                    1: (True, "track1_mirror_sweep"),
                    2: (True, "track2_churn"),
                    3: (False, "none"),
                },
            }
            out = m.observe(tel, fail_closed_fallbacks=0)
            self.assertEqual(out["schema_version"], "1.1.1")
            self.assertEqual(out["locked_tenants_total"], 2)
            self.assertEqual(out["active_tenants_total"], 3)
            self.assertEqual(out["dp_epochs_total"], 25)
            self.assertAlmostEqual(out["dp_budget_spent"], 12.5, places=5)
            self.assertAlmostEqual(out["dp_budget_remaining"], 27.5, places=5)
            self.assertEqual(out["sentinel_locks_by_track"]["track1_mirror_sweep"], 1)
            self.assertEqual(out["sentinel_locks_by_track"]["track2_slow_drip"], 1)
            self.assertEqual(out["sync_fallbacks"], 0)
            self.assertEqual(out["emergency_fallbacks"], 0)
            self.assertEqual(out["fail_closed_fallbacks"], 0)
            self.assertTrue(snap_v111.exists())
            self.assertFalse(snap_v111.with_suffix(".tmp").exists())

            # Backwards compatibility: caught-top reads both v1.1.1 and v1.1.0 snapshots
            loaded_111 = load_top_snapshot(str(snap_v111))
            self.assertEqual(loaded_111["schema_version"], "1.1.1")
            self.assertEqual(loaded_111["locked_tenants"], 2)
            self.assertEqual(loaded_111["dp_budget_remaining"], 27.5)

            snap_v110 = Path(td) / "snap_v110.json"
            snap_v110.write_text(
                json.dumps(
                    {
                        "mode": "oblivious",
                        "total_blocks": 256,
                        "dp_epochs_total": 100,
                        "active_tenants": 17,
                        "locked_tenants": 1,
                        "sum_leases_blocks": 208,
                        "fail_closed_fallbacks": 0,
                        "sync_fallbacks": 0,
                        "emergency_fallbacks": 0,
                        "lock_reasons": {"0xabc": "track1_mirror_sweep"},
                    }
                ),
                encoding="utf-8",
            )
            loaded_110 = load_top_snapshot(str(snap_v110))
            self.assertEqual(loaded_110["schema_version"], "1.1.0")
            self.assertEqual(loaded_110["active_tenants"], 17)
            self.assertEqual(loaded_110["locked_tenants"], 1)

    def test_b_signal_flush_chains_previous_handler(self) -> None:
        from caught_vllm.metrics import install_signal_flush_handlers, reset_signal_flush_hooks

        events: list[str] = []
        sig = signal.SIGINT
        orig_handler = signal.getsignal(sig)
        try:
            def _prev(_signum, _frame):
                events.append("prev")

            signal.signal(sig, _prev)
            reset_signal_flush_hooks()
            # Force re-registration of our test previous handler by updating module hook table
            import caught_vllm.metrics as metrics_mod

            metrics_mod._SIGNAL_HOOKS_INSTALLED = False
            metrics_mod._SIGNAL_PREV_HANDLERS.clear()
            ok = install_signal_flush_handlers(lambda: events.append("flush"))
            self.assertTrue(ok)
            handler = signal.getsignal(sig)
            self.assertTrue(callable(handler))
            handler(sig, None)
            self.assertEqual(events, ["flush", "prev"])
        finally:
            reset_signal_flush_hooks()
            signal.signal(sig, orig_handler)

    def test_c_sizing_validator_rules(self) -> None:
        from caught_vllm.cli import validate_sizing

        # 1. Properly sized L4 7B -> PASS
        res_ok = validate_sizing(
            {"dp": {"epoch_ms": 20000.0}},
            total_blocks=2048,
            peak_active_blocks=205,
            median_turn_ms=20000,
            scratch_reserve=384,
        )
        self.assertEqual(res_ok["status"], "PASS")
        self.assertEqual(res_ok["errors"], [])
        self.assertEqual(res_ok["warnings"], [])

        # 2. Tight scratch -> WARN with minimum recommendation
        res_scratch = validate_sizing(
            {"dp": {"epoch_ms": 20000.0}},
            total_blocks=2048,
            peak_active_blocks=205,
            scratch_reserve=48,
        )
        self.assertEqual(res_scratch["status"], "WARN")
        self.assertTrue(any("205" in w for w in res_scratch["warnings"]))

        # 3. epoch_ms too short for 7B -> WARN with recommended epoch_ms
        res_epoch = validate_sizing(
            {"dp": {"epoch_ms": 1000.0}},
            total_blocks=2048,
            peak_active_blocks=205,
            median_turn_ms=20000,
            scratch_reserve=384,
        )
        self.assertEqual(res_epoch["status"], "WARN")
        self.assertTrue(any("15000" in w for w in res_epoch["warnings"]))

        # 4. Overcommitted pool -> FAIL
        res_fail = validate_sizing(
            {"dp": {"epoch_ms": 20000.0}},
            total_blocks=256,
            elastic_cap=240,
            scratch_reserve=48,
        )
        self.assertEqual(res_fail["status"], "FAIL")
        self.assertTrue(res_fail["errors"])

    def test_d_k8s_manifests_grafana_and_release_workflow(self) -> None:
        # Validate YAML manifests in deploy/k8s/ (fallback to structural check if PyYAML missing)
        yaml_files = sorted(K8S_DIR.glob("*.yaml"))
        self.assertGreaterEqual(len(yaml_files), 4)
        try:
            import yaml  # noqa: F401

            has_yaml = True
        except ImportError:
            has_yaml = False

        for yf in yaml_files:
            text = yf.read_text(encoding="utf-8")
            self.assertIn("apiVersion:", text, f"Missing apiVersion in {yf.name}")
            self.assertIn("kind:", text, f"Missing kind in {yf.name}")
            if has_yaml:
                docs = _load_yaml_docs(yf)
                self.assertGreaterEqual(len(docs), 1, f"Empty YAML in {yf.name}")

        # Validate Grafana dashboard JSON
        dash = json.loads((K8S_DIR / "grafana-dashboard.json").read_text(encoding="utf-8"))
        self.assertIsInstance(dash.get("panels"), list)
        self.assertGreaterEqual(len(dash["panels"]), 6)
        self.assertTrue((K8S_DIR / "Dockerfile.vllm-caught").exists())
        self.assertTrue((K8S_DIR / "README.md").exists())

        # Validate multi-arch release_wheels.yml & NO --find-interpreter
        wf_text = RELEASE_WF.read_text(encoding="utf-8")
        self.assertNotIn("--find-interpreter", wf_text)
        self.assertIn("x86_64", wf_text)
        self.assertIn("aarch64", wf_text)
        self.assertIn("ubuntu-24.04-arm", wf_text)
        self.assertIn("pypa/gh-action-pypi-publish@release/v1", wf_text)
        self.assertIn("ENABLE_PYPI", wf_text)
        if has_yaml:
            wf_docs = _load_yaml_docs(RELEASE_WF)
            wf = wf_docs[0]
            includes = wf["jobs"]["build-linux-wheels"]["strategy"]["matrix"]["include"]
            targets = {item["target"] for item in includes}
            self.assertEqual(targets, {"x86_64", "aarch64"})


if __name__ == "__main__":
    unittest.main()
