"""Sprint 11 tests: stdlib-only multi-tenant surface auditor & secret header redaction."""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import threading
import unittest
from unittest import mock

from caught_vllm.cli import main as cli_main
from caught_vllm.surface_audit import run_surface_audit


def _start_server(handler_cls) -> tuple[http.server.ThreadingHTTPServer, str]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


class _LeakyHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/metrics":
            body = b"# HELP vllm:gpu_prefix_cache_hit_rate hit rate\nvllm:gpu_prefix_cache_hit_rate 0.42\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/load":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"running": 3, "kv_usage": 0.72}')
        elif self.path == "/version":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"version": "0.19.0"}')
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"choices": [{"text": "ok"}]}')

    def log_message(self, format, *args):  # noqa: A002
        return


class _HardenedHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(403)
        self.end_headers()

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if "cache_salt" in payload or "kv_transfer_params" in payload or "vllm_xargs" in payload:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error": "forbidden client control field"}')
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"choices": [{"text": "ok"}]}')

    def log_message(self, format, *args):  # noqa: A002
        return


class TestSprint11SurfaceAudit(unittest.TestCase):
    def test_a_leaky_gateway_fails_exit_1(self) -> None:
        srv, url = _start_server(_LeakyHandler)
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), mock.patch(
                "caught_vllm.cli.run_check", return_value=({"ok": True}, 0)
            ):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main(["--audit-surface", url])
            self.assertEqual(ctx.exception.code, 1)
            out = json.loads(buf.getvalue())
            self.assertFalse(out["surface_ok"])
            by_id = {c["id"]: c for c in out["surface_audit"]["checks"]}
            self.assertEqual(by_id["exposed_metrics_endpoint"]["status"], "FAIL")
            self.assertEqual(by_id["exposed_metrics_endpoint"]["severity"], "HIGH")
            self.assertEqual(by_id["exposed_debug_or_load_endpoints"]["status"], "FAIL")
            self.assertEqual(by_id["client_cache_salt_passthrough"]["status"], "FAIL")
            self.assertEqual(by_id["untrusted_kv_control_fields"]["status"], "FAIL")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_b_hardened_gateway_passes_exit_0(self) -> None:
        srv, url = _start_server(_HardenedHandler)
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), mock.patch(
                "caught_vllm.cli.run_check", return_value=({"ok": True}, 0)
            ):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main(["--audit-surface", url])
            self.assertEqual(ctx.exception.code, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["surface_ok"])
            by_id = {c["id"]: c for c in out["surface_audit"]["checks"]}
            self.assertEqual(by_id["exposed_metrics_endpoint"]["status"], "PASS")
            self.assertEqual(by_id["exposed_debug_or_load_endpoints"]["status"], "PASS")
            self.assertEqual(by_id["client_cache_salt_passthrough"]["status"], "PASS")
            self.assertEqual(by_id["untrusted_kv_control_fields"]["status"], "PASS")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_c_secret_header_redacted_and_http_warn(self) -> None:
        secret = "super-secret-token-123"
        srv, url = _start_server(_HardenedHandler)
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), mock.patch(
                "caught_vllm.cli.run_check", return_value=({"ok": True}, 0)
            ):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main(["--audit-surface", url, "--audit-header", f"Authorization: Bearer {secret}"])
            self.assertEqual(ctx.exception.code, 0)
            raw = buf.getvalue()
            self.assertNotIn(secret, raw)
            out = json.loads(raw)
            self.assertEqual(out["surface_audit"]["auth_headers_sent"], ["Authorization"])

            # Non-localhost plaintext http:// emits WARN
            res = run_surface_audit("http://staging.example.com", timeout=0.2)
            by_id = {c["id"]: c for c in res["checks"]}
            self.assertEqual(by_id["tls_and_headers_hygiene"]["status"], "WARN")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
