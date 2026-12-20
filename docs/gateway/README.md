# Zero-Trust Gateway Layer for Caught-Oblivious

Defending multi-tenant `vLLM` requires **both** layers:

1. **Gateway Layer (this directory):** Isolates *reads*, hides raw engine telemetry, and enforces tenant identity.
   - Authenticates tenants server-side and overwrites client `cache_salt` with `HMAC-SHA256(secret, tenant_id)`.
   - Strips untrusted `kv_transfer_params`, `vllm_xargs`, and multimodal `uuid` fields.
   - Blocks `/metrics`, `/load`, and `/version` on the public tenant port (scraping stays on VPC/localhost).
2. **Engine Layer (`Caught-Oblivious`):** Isolates *evictions* inside `vLLM` V1 (`lease.rs`, `dp_epoch.rs`, `sentinel.rs`) so co-resident tenants cannot infer neighbor KV-cache activity via `Prime+Probe` timing.

## Reference Files
- [`fastapi_salt_proxy.py`](fastapi_salt_proxy.py) — Minimal FastAPI/Starlette proxy enforcing HMAC `cache_salt` and stripping control fields.
- [`nginx_hardening.conf`](nginx_hardening.conf) — Minimal Nginx config separating public `/v1/` traffic from internal `/metrics` scraping.

## Verify Your Staging Gateway in CI
```bash
caught-check --audit-surface https://staging.example.com --audit-header "Authorization: Bearer $TOKEN"
```
Exits `0` only when no `HIGH`-severity exposure or passthrough check fails (header values are never printed in output).
