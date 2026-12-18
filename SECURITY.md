# Security Policy

## Reporting a Vulnerability
If you discover a security vulnerability, isolation bypass, or fail-closed safety defect in **Caught-Oblivious**, please do **not** file a public GitHub issue with exploit details first.

- Report via GitHub Private Vulnerability Reporting (Security Advisories) on `Sanvith6/Caught` or contact the maintainers directly with:
  1. Affected version (`caught-check` JSON output) and `vllm` version.
  2. Minimal reproduction steps (preferably a `unittest` case or `caught-bench` configuration).
  3. Observed vs. expected isolation/telemetry metrics (`R2`, `MI`, `sync_cross_tenant_evictions`, `emergency_cross_evictions`, `fail_closed_fallbacks`).

We aim to acknowledge reports within 72 hours and coordinate fixes before public disclosure.

## Hardening Recommendations for Production Deployments
1. **Explicit Plugin Allowlist (`VLLM_PLUGINS`):** Always set `export VLLM_PLUGINS=caught_kv` in production rather than allowing arbitrary `vllm.general_plugins` discovery.
2. **Read-Only Configuration (`caught.yaml`):** Store `caught.yaml` owned by root/service-admin with mode `0644` (or `0444`) so unprivileged workers cannot tamper with `dp.epsilon`, `sentinel.min_track1_reprobes` (`>= 6`), or `safety.fail_closed_fallback`.
3. **Network-Isolated Observability:** Bind Prometheus `/metrics` endpoints and `telemetry.snapshot_path` directories to internal monitoring interfaces only. All `caught_oblivious_*` metrics are zero-PII by design (aggregated counters + truncated `0x...` tenant hashes only).
4. **Shadowing Hygiene:** Run `caught-check` in CI/CD and startup preflight to guarantee no stale in-tree `*.so` binary shadows the installed `site-packages` wheel.
