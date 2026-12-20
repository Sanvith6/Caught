"""Non-destructive full-stack multi-tenant gateway/endpoint surface auditor (stdlib only)."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

_VLLM_LEAK_RE = re.compile(
    r"vllm:(?:gpu_prefix_cache|prefix_cache|gpu_cache_usage|kv_cache_usage|num_requests_running|num_requests_waiting)",
    re.IGNORECASE,
)
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


@dataclass(frozen=True)
class AuditCheck:
    id: str
    status: str  # PASS | WARN | FAIL | SKIP
    severity: str  # HIGH | MEDIUM | INFO
    finding: str
    remediation: str


def parse_headers(raw_headers: list[str] | tuple[str, ...] | None) -> dict[str, str]:
    """Parse repeatable 'Key: Value' CLI header arguments without echoing values."""
    headers: dict[str, str] = {}
    for item in raw_headers or ():
        if ":" not in item:
            raise ValueError("Invalid --audit-header format; expected 'Key: Value'")
        key, val = item.split(":", 1)
        k = key.strip()
        if not k:
            raise ValueError("Header name in --audit-header cannot be empty")
        headers[k] = val.strip()
    return headers


def _redact(text: str, secrets: tuple[str, ...]) -> str:
    out = text
    for sec in secrets:
        if sec and len(sec) >= 4:
            out = out.replace(sec, "[REDACTED]")
    return out


def _http_req(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> tuple[int | None, dict[str, str], str, str | None]:
    hdrs = {"User-Agent": "caught-check-surface-audit/1.1.0", **(headers or {})}
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(65536).decode("utf-8", errors="replace")
            resp_hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_hdrs, raw, None
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read(16384).decode("utf-8", errors="replace")
        except Exception:
            raw = ""
        resp_hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        return int(exc.code), resp_hdrs, raw, None
    except Exception as exc:
        return None, {}, "", type(exc).__name__


def _probe_post(
    base_url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> tuple[str, int | None, dict[str, str], str | None]:
    for ep in ("/v1/completions", "/v1/chat/completions"):
        body = dict(payload)
        if ep == "/v1/chat/completions":
            body.pop("prompt", None)
            body["messages"] = [{"role": "user", "content": "ping"}]
        status, resp_hdrs, _raw, err = _http_req(
            f"{base_url}{ep}", method="POST", body=body, headers=headers, timeout=timeout
        )
        if status == 404 and ep == "/v1/completions":
            continue
        return ep, status, resp_hdrs, err
    return "/v1/completions", None, {}, "not_reachable"


def run_surface_audit(
    base_url: str,
    *,
    timeout: float = 5.0,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run 5 read-only/benign multi-tenant security checks against a staging URL."""
    base = base_url.rstrip("/")
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid --audit-surface URL: {base_url!r}")
    req_headers = dict(headers or {})
    secrets = tuple(v for v in req_headers.values() if v)
    checks: list[AuditCheck] = []

    # 1. Exposed /metrics (unauthenticated Prometheus check without caller auth headers)
    st_m, _h_m, body_m, err_m = _http_req(f"{base}/metrics", method="GET", headers={}, timeout=timeout)
    if st_m is None:
        checks.append(
            AuditCheck(
                "exposed_metrics_endpoint",
                "SKIP",
                "HIGH",
                f"/metrics unreachable ({err_m or 'network_error'})",
                "Confirm the target URL is reachable from this runner.",
            )
        )
    elif st_m == 200 and (_VLLM_LEAK_RE.search(body_m) or "vllm:" in body_m):
        checks.append(
            AuditCheck(
                "exposed_metrics_endpoint",
                "FAIL",
                "HIGH",
                "Unauthenticated GET /metrics exposes raw vllm: cache/queue telemetry.",
                "Block /metrics on the public tenant listener and scrape only over VPC/localhost.",
            )
        )
    elif st_m in (401, 403, 404):
        checks.append(
            AuditCheck(
                "exposed_metrics_endpoint",
                "PASS",
                "HIGH",
                f"GET /metrics returned HTTP {st_m} (not publicly exposed).",
                "None required.",
            )
        )
    else:
        checks.append(
            AuditCheck(
                "exposed_metrics_endpoint",
                "WARN",
                "MEDIUM",
                f"GET /metrics returned HTTP {st_m} without vllm: prefix-cache counters.",
                "Restrict /metrics to internal admin networks.",
            )
        )

    # 2. Exposed /load and /version
    st_l, _h_l, body_l, err_l = _http_req(f"{base}/load", method="GET", headers={}, timeout=timeout)
    st_v, _h_v, body_v, _err_v = _http_req(f"{base}/version", method="GET", headers={}, timeout=timeout)
    if st_l is None and st_v is None:
        checks.append(
            AuditCheck(
                "exposed_debug_or_load_endpoints",
                "SKIP",
                "MEDIUM",
                f"/load and /version unreachable ({err_l or 'network_error'})",
                "Confirm the target URL is reachable from this runner.",
            )
        )
    elif st_l == 200:
        ver_note = ""
        if st_v == 200:
            try:
                ver = json.loads(body_v).get("version")
                if ver:
                    ver_note = f" (/version disclosed {ver!r})"
            except Exception:
                ver_note = " (/version also returned HTTP 200)"
        checks.append(
            AuditCheck(
                "exposed_debug_or_load_endpoints",
                "FAIL",
                "MEDIUM",
                f"Unauthenticated GET /load returned HTTP 200 (exposes live KV/request load){ver_note}.",
                "Deny /load (and optionally /version) at the tenant-facing reverse proxy.",
            )
        )
    elif st_v == 200:
        checks.append(
            AuditCheck(
                "exposed_debug_or_load_endpoints",
                "WARN",
                "INFO",
                "GET /load is blocked, but GET /version is publicly readable.",
                "Optionally restrict /version on tenant-facing listeners to hide exact engine build.",
            )
        )
    else:
        checks.append(
            AuditCheck(
                "exposed_debug_or_load_endpoints",
                "PASS",
                "MEDIUM",
                f"GET /load returned HTTP {st_l} (blocked).",
                "None required.",
            )
        )

    # 3. Client-supplied cache_salt passthrough
    ep_s, st_s, h_s, err_s = _probe_post(
        base,
        {"prompt": "ping", "max_tokens": 1, "cache_salt": "caught-audit-probe-salt"},
        req_headers,
        timeout,
    )
    salt_policy = h_s.get("x-caught-salt-policy", "").lower()
    if st_s is None:
        checks.append(
            AuditCheck(
                "client_cache_salt_passthrough",
                "SKIP",
                "HIGH",
                f"POST {ep_s} unreachable ({err_s or 'network_error'})",
                "Verify endpoint URL and auth headers.",
            )
        )
    elif st_s in (400, 403, 422) or salt_policy in ("overwritten", "stripped", "hmac"):
        checks.append(
            AuditCheck(
                "client_cache_salt_passthrough",
                "PASS",
                "HIGH",
                f"POST {ep_s} rejected or overwrote client cache_salt (HTTP {st_s}).",
                "None required.",
            )
        )
    elif st_s == 200:
        checks.append(
            AuditCheck(
                "client_cache_salt_passthrough",
                "FAIL",
                "HIGH",
                f"POST {ep_s} accepted client-supplied cache_salt (HTTP 200 without X-Caught-Salt-Policy override).",
                "Strip client cache_salt at the gateway and inject HMAC-SHA256(secret, tenant_id) server-side.",
            )
        )
    else:
        checks.append(
            AuditCheck(
                "client_cache_salt_passthrough",
                "WARN",
                "MEDIUM",
                f"POST {ep_s} returned HTTP {st_s} during cache_salt probe.",
                "Ensure gateway overwrites cache_salt via server-side HMAC-SHA256 before forwarding.",
            )
        )

    # 4. Untrusted kv_transfer_params / vllm_xargs
    ep_k, st_k, h_k, err_k = _probe_post(
        base,
        {
            "prompt": "ping",
            "max_tokens": 1,
            "kv_transfer_params": {"caught_audit": True},
            "vllm_xargs": {"caught_audit": 1},
        },
        req_headers,
        timeout,
    )
    ctrl_policy = h_k.get("x-caught-control-fields", "").lower()
    if st_k is None:
        checks.append(
            AuditCheck(
                "untrusted_kv_control_fields",
                "SKIP",
                "HIGH",
                f"POST {ep_k} unreachable ({err_k or 'network_error'})",
                "Verify endpoint URL and auth headers.",
            )
        )
    elif st_k in (400, 403, 422) or ctrl_policy in ("stripped", "rejected"):
        checks.append(
            AuditCheck(
                "untrusted_kv_control_fields",
                "PASS",
                "HIGH",
                f"POST {ep_k} rejected or stripped kv_transfer_params/vllm_xargs (HTTP {st_k}).",
                "None required.",
            )
        )
    elif st_k == 200:
        checks.append(
            AuditCheck(
                "untrusted_kv_control_fields",
                "FAIL",
                "HIGH",
                f"POST {ep_k} accepted untrusted kv_transfer_params/vllm_xargs (HTTP 200).",
                "Reject or strip kv_transfer_params, vllm_xargs, and untrusted multimodal uuid fields at the gateway.",
            )
        )
    else:
        checks.append(
            AuditCheck(
                "untrusted_kv_control_fields",
                "WARN",
                "MEDIUM",
                f"POST {ep_k} returned HTTP {st_k} during KV control-field probe.",
                "Explicitly strip or reject kv_transfer_params and vllm_xargs at the gateway.",
            )
        )

    # 5. TLS & transport hygiene
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "http" and host not in _LOCAL_HOSTS:
        checks.append(
            AuditCheck(
                "tls_and_headers_hygiene",
                "WARN",
                "MEDIUM",
                f"Non-localhost target '{parsed.netloc}' uses plaintext http://.",
                "Terminate TLS (https://) at the ingress proxy so prompts and auth headers are encrypted in transit.",
            )
        )
    else:
        checks.append(
            AuditCheck(
                "tls_and_headers_hygiene",
                "PASS",
                "INFO",
                f"Transport hygiene OK ({parsed.scheme}://{parsed.netloc}).",
                "None required.",
            )
        )

    high_failed = any(c.status == "FAIL" and c.severity == "HIGH" for c in checks)
    result: dict[str, Any] = {
        "target_origin": f"{parsed.scheme}://{parsed.netloc}",
        "auth_headers_sent": sorted(req_headers.keys()),
        "surface_ok": not high_failed,
        "checks": [asdict(c) for c in checks],
    }
    return json.loads(_redact(json.dumps(result), secrets))
