"""Sprint 7 Zero-PII Prometheus Metrics, caught-top CLI & Fail-Closed Observability Tests."""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

PYTHON_SRC = Path(__file__).resolve().parents[1] / "crates" / "caught-kv-pyo3" / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.append(str(PYTHON_SRC))

from caught_vllm.cli import top_main  # noqa: E402
from caught_vllm.metrics import CaughtMetrics  # noqa: E402


class TestSprint7Observability(unittest.TestCase):
    def test_a_prometheus_metrics_survive_unregister_vllm_metrics(self) -> None:
        from prometheus_client import CollectorRegistry, generate_latest

        reg = CollectorRegistry()
        exp = CaughtMetrics(mode="oblivious", total_blocks=256)
        ok = exp.init(registry=reg)
        self.assertTrue(ok)
        exp.observe(
            {
                "epochs_completed": 5,
                "sentinel_locked_tenants": 1,
                "tenants": {111: (0, 10, 48), 222: (0, 10, 159)},
                "sum_leases": 207,
                "sync_cross_tenant_evictions": 0,
                "emergency_cross_evictions": 0,
                "sentinel_tenants": {111: (True, "track1_mirror_sweep", 14, 4, 0)},
            },
            fail_closed_fallbacks=0,
        )

        # Simulate upstream vllm.v1.metrics.prometheus.unregister_vllm_metrics()
        for collector in list(reg._collector_to_names.keys()):
            names = reg._collector_to_names.get(collector, ())
            if any("vllm" in n for n in names):
                reg.unregister(collector)

        expo = generate_latest(reg).decode("utf-8")
        for expected in (
            "caught_oblivious_dp_epochs_total 5.0",
            "caught_oblivious_locked_tenants 1.0",
            "caught_oblivious_active_tenants 2.0",
            "caught_oblivious_sum_leases_blocks 207.0",
            'caught_oblivious_sentinel_locks_total{reason="track1_mirror_sweep"} 1.0',
            "caught_oblivious_fail_closed_fallbacks_total 0.0",
            "caught_oblivious_sync_fallbacks_total 0.0",
            "caught_oblivious_emergency_fallbacks_total 0.0",
        ):
            self.assertIn(expected, expo)

    def test_b_zero_pii_in_prometheus_and_snapshot(self) -> None:
        from prometheus_client import CollectorRegistry, generate_latest

        with tempfile.TemporaryDirectory() as td:
            snap_path = Path(td) / "snap.json"
            reg = CollectorRegistry()
            exp = CaughtMetrics(mode="oblivious", total_blocks=256, snapshot_path=str(snap_path))
            exp.init(registry=reg)
            # Even if upstream passes a weird string in sentinel_tenants, only hashed hex IDs & normalized reasons appear
            exp.observe(
                {
                    "epochs_completed": 3,
                    "sentinel_locked_tenants": 1,
                    "tenants": {987654321: (0, 5, 48)},
                    "sum_leases": 48,
                    "sentinel_tenants": {987654321: (True, "SECRET_USER_PROMPT_LEAK", 10, 4, 0)},
                },
                fail_closed_fallbacks=0,
            )
            expo = generate_latest(reg).decode("utf-8")
            snap_text = snap_path.read_text(encoding="utf-8")
            self.assertNotIn("SECRET_USER_PROMPT_LEAK", expo)
            self.assertNotIn("SECRET_USER_PROMPT_LEAK", snap_text)
            snap_obj = json.loads(snap_text)
            self.assertEqual(list(snap_obj["lock_reasons"].values()), ["other"])

    def test_c_caught_top_once_snapshot_and_http(self) -> None:
        from prometheus_client import CollectorRegistry, generate_latest

        with tempfile.TemporaryDirectory() as td:
            snap_path = Path(td) / "snap.json"
            reg = CollectorRegistry()
            exp = CaughtMetrics(mode="oblivious", total_blocks=256, snapshot_path=str(snap_path))
            exp.init(registry=reg)
            exp.observe(
                {
                    "epochs_completed": 7,
                    "sentinel_locked_tenants": 1,
                    "tenants": {1: (0, 5, 48), 2: (0, 5, 160)},
                    "sum_leases": 208,
                    "sentinel_tenants": {1: (True, "track1_mirror_sweep", 14, 4, 0)},
                },
                fail_closed_fallbacks=0,
            )

            buf_snap = io.StringIO()
            with contextlib.redirect_stdout(buf_snap):
                top_main(["--source", str(snap_path), "--once"])
            self.assertIn("208 / 256", buf_snap.getvalue())
            self.assertIn("track1_mirror_sweep", buf_snap.getvalue())

            expo_bytes = generate_latest(reg)

            class _Handler(http.server.BaseHTTPRequestHandler):
                def do_GET(self):  # noqa: N802
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(expo_bytes)

                def log_message(self, format, *args):  # noqa: A002
                    return

            srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                buf_http = io.StringIO()
                with contextlib.redirect_stdout(buf_http):
                    top_main(["--source", f"http://127.0.0.1:{port}/metrics", "--once"])
                self.assertIn("7", buf_http.getvalue())
                self.assertIn("2 / 1", buf_http.getvalue())
            finally:
                srv.shutdown()
                srv.server_close()

    def test_d_fail_closed_observability_logs_once_and_never_crashes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Point snapshot_path to an existing directory so write fails
            bad_snap = Path(td)
            exp = CaughtMetrics(mode="oblivious", total_blocks=256, snapshot_path=str(bad_snap))
            exp._initialized = True
            exp._dp_epochs_total = object()  # broken collector
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exp.observe({"epochs_completed": 1, "tenants": {}, "sentinel_tenants": {}})
                exp.observe({"epochs_completed": 2, "tenants": {}, "sentinel_tenants": {}})
            lines = [ln for ln in buf.getvalue().splitlines() if "WARN" in ln]
            self.assertEqual(len(lines), 2)  # once for prom, once for snap across 2 calls

    def test_e_canonical_telemetry_schema_keys(self) -> None:
        from integrations.vllm_v1_caught_queue import CaughtKVFreeBlockQueue
        from tests.test_sprint4_sentinel import MockKVCacheBlock

        lib_path = Path(__file__).resolve().parents[1] / "target" / "libpolicy.so"
        if not lib_path.exists():
            lib_path = Path(__file__).resolve().parents[1] / "target" / "libpolicy.dll"
        q = CaughtKVFreeBlockQueue(
            [MockKVCacheBlock(i) for i in range(64)],
            library_path=str(lib_path),
            total_blocks=64,
            use_pyo3=True,
            mode="oblivious",
        )
        lt = q.get_lease_telemetry()
        for key in (
            "sync_cross_tenant_evictions",
            "emergency_cross_evictions",
            "virgin_blocks",
            "total_active_blocks",
            "total_cached_free_blocks",
            "sum_leases",
            "epochs_completed",
            "sentinel_locked_tenants",
        ):
            self.assertIn(key, lt)


if __name__ == "__main__":
    unittest.main()
