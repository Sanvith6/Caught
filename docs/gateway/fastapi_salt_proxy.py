"""Reference Zero-Trust HMAC `cache_salt` Proxy for Multi-Tenant vLLM.

Closes the gateway layer in front of Caught-Oblivious:
1. Authenticates tenant identity server-side (replace header extraction with JWT/mTLS in prod).
2. Strips untrusted client `cache_salt`, `kv_transfer_params`, `vllm_xargs`, and multimodal `uuid`.
3. Injects deterministic `cache_salt = HMAC-SHA256(secret, tenant_id)`.
4. Blocks `/metrics` and `/load` on the public tenant-facing listener.

Requires: fastapi, httpx (optional reference example — NOT a core Caught runtime dependency).
"""

from __future__ import annotations

import hashlib
import hmac
import os
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response

UPSTREAM_VLLM = os.environ.get("VLLM_UPSTREAM_URL", "http://127.0.0.1:8001").rstrip("/")
SALT_SECRET = os.environ.get("CAUGHT_PROXY_HMAC_SECRET", "").encode("utf-8")
STRIP_KEYS = ("cache_salt", "kv_transfer_params", "vllm_xargs")
BLOCKED_PATHS = {"/metrics", "/load", "/version"}

app = FastAPI(title="Caught-Oblivious Zero-Trust Salt Proxy", docs_url=None, redoc_url=None)


def _derive_salt(tenant_id: str) -> str:
    if not SALT_SECRET:
        raise RuntimeError("CAUGHT_PROXY_HMAC_SECRET must be set")
    return hmac.new(SALT_SECRET, tenant_id.encode("utf-8"), hashlib.sha256).hexdigest()


def _sanitize_payload(payload: dict[str, Any], tenant_id: str) -> dict[str, Any]:
    cleaned = {k: v for k, v in payload.items() if k not in STRIP_KEYS}
    # Strip untrusted multimodal uuid fields if present in messages
    msgs = cleaned.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                for part in msg["content"]:
                    if isinstance(part, dict):
                        part.pop("uuid", None)
    cleaned["cache_salt"] = _derive_salt(tenant_id)
    return cleaned


@app.api_route("/{full_path:path}", methods=["GET", "POST"])
async def proxy(full_path: str, request: Request) -> Response:
    path = f"/{full_path}"
    if path in BLOCKED_PATHS:
        raise HTTPException(status_code=403, detail="Endpoint disabled on tenant listener")

    tenant_id = request.headers.get("x-tenant-id", "").strip()
    if not tenant_id:
        raise HTTPException(status_code=401, detail="Missing authenticated tenant identity")

    body: bytes | None = None
    extra_headers: dict[str, str] = {}
    if request.method == "POST" and path in ("/v1/completions", "/v1/chat/completions"):
        raw = await request.json()
        if not isinstance(raw, dict):
            raise HTTPException(status_code=400, detail="Expected JSON object")
        sanitized = _sanitize_payload(raw, tenant_id)
        import json

        body = json.dumps(sanitized).encode("utf-8")
        extra_headers = {
            "X-Caught-Salt-Policy": "overwritten",
            "X-Caught-Control-Fields": "stripped",
        }
    else:
        body = await request.body() or None

    async with httpx.AsyncClient(timeout=60.0) as client:
        upstream = await client.request(
            request.method,
            f"{UPSTREAM_VLLM}{path}",
            content=body,
            headers={"Content-Type": request.headers.get("content-type", "application/json")},
        )
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type"),
        headers=extra_headers,
    )
