# Changelog

## `v1.1.1` (2026-12-22)
- **Atomic Telemetry Completeness & Signal Flush:** Added `schema_version: "1.1.1"`, `locked_tenants_total`, `active_tenants_total`, `dp_budget_spent`, `dp_budget_remaining`, and `sentinel_locks_by_track` to atomic JSON snapshots in `caught_vllm/metrics.py`, plus a fail-safe chained `SIGTERM`/`SIGINT` flush hook so fast `EngineCore` exits still persist final telemetry. `caught-top --once` remains backwards-compatible with `v1.1.0` snapshots.
- **Kubernetes / `llm-d` & Grafana Starter Pack (`deploy/k8s/`):** Added multi-arch `Dockerfile.vllm-caught`, 24 GB+ 7B-tuned `configmap.yaml`, Kustomize `deployment-patch.yaml`, `/metrics` isolation `networkpolicy.yaml`, zero-PII `servicemonitor.yaml`, 6-panel `grafana-dashboard.json`, and 5-minute rollout guide.
- **Multi-Arch `x86_64` + `aarch64` Wheels & Opt-In PyPI Trusted Publishing:** Expanded `.github/workflows/release_wheels.yml` to build `manylinux_2_28_x86_64` and `manylinux_2_28_aarch64` `cp310-abi3` wheels with `SHA256SUMS.txt` and added an OIDC `publish-pypi` job gated by `vars.ENABLE_PYPI == 'true'`.
- **Pre-Flight Sizing Validator:** Added `caught-check --validate-sizing` (`--total-blocks`, `--peak-active-blocks`, `--median-turn-ms`) reporting `sizing_audit` status (`PASS`/`WARN`/`FAIL`) for pool conservation, scratch headroom, and 7B/70B `epoch_ms` cadence.
- **Cross-Platform Test Hygiene:** Normalized `\r\n` line endings in `tests/budgets.rs` so Rust tests pass cleanly on both Windows and Linux.

## `v1.1.0` (2026-12-21)
- **Sprint 9 (`abi3-py310` & vLLM 0.19–0.35 Adapter):** Unified single-source versioning via `importlib.metadata`, enabled PyO3 Stable ABI (`cp310-abi3` `manylinux_2_28` wheel workflow in `.github/workflows/release_wheels.yml`), added modular `caught_vllm/adapters.py` (`v1_blockpool_legacy`, `v1_blockpool_modern`, `unsupported_fail_closed`), and extended `caught-check` with `abi3_wheel` and `detected_vllm_adapter`.
- **Sprint 10 (Live NVIDIA L4 7B Benchmark):** Added `--profile {rtx3050-4gb,l4-7b}` to `caught-bench`, `notebooks/caught_l4_bench.ipynb`, `docs/benchmarks/repro_l4_7b/`, and `docs/assets/l4-7b-scaling.png`. Verified on NVIDIA L4 (`Qwen/Qwen2.5-7B-Instruct` bf16, `2,048` blocks, `1664` elastic + `384` scratch): Stock (`R2_all=0.985`, `GT_R2_post=0.991`, `5-Cls%=100.0%`, `honest_hit%=2.91%`) vs. Caught-Oblivious (`R2_all=0.029`, `R2_post=0.000`, `GT_R2_post=0.000`, `MI_mm=0.000`, `5-Cls%=12.0%`, `honest_hit%=17.13%` / 5.9× stock, `locked=1`, `0/0` Test 4A + Test 4B emergency borrows).
- **Sprint 11 (Surface Auditor & Zero-Trust Gateway):** Added stdlib-only `caught_vllm/surface_audit.py` (`caught-check --audit-surface`, secret-redacted `--audit-header`, CI-ready exit code `1` on `HIGH` failures), reference HMAC `cache_salt` proxy & Nginx hardening configs (`docs/gateway/`), and the operational `epoch_ms` sizing rule in `caught.yaml.example` / `README.md`.

## `v1.0.0` (2026-12-19)
- Apache-2.0 `LICENSE`, `SECURITY.md`, `docs/THREAT_MODEL.md`, production `README.md`, and confidential reviewer bundle builder (`scripts/build_reviewer_bundle.py`).
- Finalized package version `1.0.0` in `Cargo.toml` and `pyproject.toml`.
- Verified non-regression: 8/8 Rust tests, 6/6 Red-Team tests, 4/4 Sprint 6 fail-closed tests, 5/5 Sprint 7 observability tests, `caught-check` Exit 0, and `caught-bench --suite cpu`.

## `v1.0.0-rc1` (2026-12-18) — Commit `518056a`
- Added zero-PII Prometheus exporter (`caught_vllm/metrics.py`) with `caught_oblivious_*` metrics resilient to `unregister_vllm_metrics()`.
- Added `caught-top` terminal audit viewer and `caught-bench` (`scripts/repro_audit.py`) reproducible benchmark runner with separate per-phase Test 4A vs. Test 4B telemetry.
- Documented `emergency_cross_evictions` subset semantics and VRAM capacity sizing in `caught.yaml.example`.
- Live RTX 3050 (`vllm==0.19.0`, `num_gpu_blocks_override=256`):
  - **Test 4A (32 concurrent batch requests):** `32/32` bit-exact, `0` crashes, conservation `256` blocks (`delta_sync_4a=43`, `delta_emerg_4a=43` at `205/256` peak in-flight active blocks).
  - **Test 4B (Loaded 6-tenant attack):** Stock vLLM (`R2_all=0.995`, `GT_R2_post=1.000`, `MI_mm=2.208`, `5-Cls%=100.0%`, `honest_hit%=0.00%`) vs. Caught-Oblivious (`R2_all=0.076`, `R2_post=0.057`, `GT_R2_post=0.000`, `MI_mm=0.085`, `5-Cls%=23.3%`, `honest_hit%=27.40%`, `locked=1`, `honest_false_locks=0/4`, `delta_sync_4b=0`, `delta_emerg_4b=0`).

## `v0.9.0-rc1` (2026-12-18) — Commit `1d7b18c`
- Added validated declarative `caught.yaml` loader (`caught_vllm/config.py`) with strict precedence (`CAUGHT_*` env > `CAUGHT_CONFIG` > defaults) and `caught.yaml.example`.
- Hardened fail-closed `vLLM` V1 `BlockPool` / `KVCacheManager` hook boundary (`fail_closed_fallbacks` counter + 4/4 fault-injection tests in `tests/test_sprint6_fail_closed.py`).
- Added `caught-check` operator health & `.so` shadowing detection CLI and clean `maturin` wheel packaging (`caught_kv_pyo3` + `caught_vllm`).

## `sprint5.5-redteam-go` (2026-12-17) — Commit `3e98230`
- Completed Rust KV-Cgroups lease plane (`lease.rs`), exogenous-clock DP rebalancer (`dp_epoch.rs`), and dual-track Sentinel (`sentinel.rs`) in `crates/caught-kv-pyo3`.
- Verified 8/8 Rust unit tests, 6/6 CPU Red-Team attacks (tail mutation, reverse/forward full-block suffix mutation, slow-drip budget freeze, 6-account Sybil collusion with `sum_leases <= 208`), Live Test 4A (`32/32` bit-exact), and Live Test 4B (`GT_R2_post=0.000`, `honest_hit%=27.19%`, `locked=1`, `0/4` honest false-locks).
