# Caught-Oblivious (`v1.0.0`)

**Caught-Oblivious** is a zero-fork vLLM V1 plugin (`vllm.general_plugins`) that mitigates cross-tenant KV prefix-cache eviction side channels (`Prime+Probe` over `cache_salt`) while retaining multi-tenant prefix caching utility under contention.

## Problem: `cache_salt` Eviction Leakage on Global LRU

In Stock vLLM V1 (`v0.19.0`), `cache_salt` hashes tenant IDs into prefix block keys so Tenant A cannot directly hit Tenant B's cached blocks. However, all tenants still share one global `FreeKVCacheBlockQueue` (LRU). An attacker probing a primed prefix bank can measure timing/TTFT shifts caused by cross-tenant LRU evictions to infer another tenant's active prefill volume.

## 3-Layer Zero-Fork Architecture

1. **KV-Cgroups Lease Plane (`crates/caught-kv-pyo3/src/lease.rs`):** Per-tenant virtual free buckets with hard capacity conservation (`sum(leases) <= elastic_capacity`) and an ephemeral active scratch reserve (`scratch_reserve`) so normal allocations never evict across tenant boundaries.
2. **Exogenous-Clock DP Elastic Rebalancer (`crates/caught-kv-pyo3/src/dp_epoch.rs`):** Periodically reallocates slack blocks at randomized/exogenous wall-clock intervals (`epoch_ms`) using Laplace-perturbed tenant demand (`epsilon`), strictly enforced per-epoch privacy budgets, and proportional scaling under N-tenant overcommitment.
3. **Zero-PII Dual/Tri-Track Sentinel (`crates/caught-kv-pyo3/src/sentinel.rs`):** Detects mirror-sweep probing (Track 1) and persistent root/suffix-mutation eviction churn (Tracks 2 & 3) using only block hashes and Ghost metadata—zero raw prompt text or token strings—and isolates offending tenants to a fixed sandbox lease.

## Live RTX 3050 Benchmark (`artifacts/repro_sprint7c/report.json`)

Measured on `NVIDIA GeForce RTX 3050 Laptop GPU` (`vllm==0.19.0`, `Qwen/Qwen2.5-1.5B-Instruct-AWQ`, `num_gpu_blocks_override=256`, `CAUGHT_CONFIG=caught.yaml.example`):

### Test 4A — Overcommit Continuous Batching (32 concurrent requests / 256 blocks)
- **Bit-exact greedy equivalence:** `32 / 32` (`0` crashes)
- **Block conservation at idle:** `256` (`active=1`, `virgin=58`, `cached_free=197`, `sum_leases=208`)
- **`delta_sync_4a` / `delta_emerg_4a`:** `43` / `43` (Branch 4 safety-valve activations when peak in-flight active blocks reached `205 / 256 > scratch_reserve`)

### Test 4B — Loaded 6-Tenant Security Attack (4 honest background tenants + `victim-bank` + `attacker-spy`)
| Metric | Stock vLLM (`cache_salt`) | Caught-Oblivious |
| :--- | ---: | ---: |
| `R2_all` (Blind TTFT) | `0.995` | `0.076` |
| `R2_post` (Post-lock TTFT) | `0.995` | **`0.057`** |
| `GT_R2_post` (Ground-truth cached tokens) | `1.000` | **`0.000`** |
| `MI_mm` (Minimax MI, bits) | `2.208` | **`0.085`** |
| `5-Cls%` (5-class secret accuracy) | `100.0%` | **`23.3%`** |
| `honest_hit%` (Background honest cache hit rate) | `0.00%` | **`27.40%`** |
| `locked` (Sentinel locks) | `0` | **`1`** (`0/4` honest false-locks) |
| `delta_sync_4b` / `delta_emerg_4b` | `0` / `0` | **`0` / `0`** |

## Installation & Quickstart

```bash
# 1. Build & install native Rust + PyO3 plugin wheel cleanly into your active venv
cd crates/caught-kv-pyo3
maturin build --release
pip install --force-reinstall --no-deps target/wheels/caught_kv_pyo3-*.whl
cd ../..

# 2. Verify installation, vLLM hooks, and zero .so shadowing
cp caught.yaml.example caught.yaml
CAUGHT_CONFIG=caught.yaml caught-check
```

### Configuration (`caught.yaml`) & Precedence
Precedence is strictly `CAUGHT_*` env vars > `CAUGHT_CONFIG` (`caught.yaml`) > safe defaults:
- `mode`: `oblivious` | `disabled`
- `dp`: `epsilon` (`> 0`), `delta`, `epoch_ms` (`> 0`), `min_lease_blocks` (`>= 1`)
- `sentinel`: `min_track1_reprobes` (`>= 6`), `mirror_pair_threshold` (`>= 1`)
- `safety`: `fail_closed_fallback: true`, `zero_pii_telemetry: true`
- `telemetry.snapshot_path`: optional atomic JSON snapshot path for `caught-top`

### Production Security Best Practice (`VLLM_PLUGINS`)
Always explicitly allowlist the plugin in production so untrusted third-party `vllm.general_plugins` entrypoints cannot auto-load alongside vLLM:
```bash
export VLLM_PLUGINS=caught_kv
export CAUGHT_CONFIG=/etc/caught/caught.yaml
```

### Capacity Sizing & Fallback Semantics
- **Capacity Sizing Rule:** Keep `total_blocks >= elastic_cap + peak_in_flight_active_blocks` (tuned via vLLM `--max-num-seqs` and `--max-num-batched-tokens`) to avoid emergency borrows under heavy concurrent burst load.
- **`emergency_cross_evictions` Semantics:** `emergency_cross_evictions` is a strict subset of `sync_cross_tenant_evictions`. Branch 4 fires only when `virgin_q == 0` and the requesting tenant has `req_cached == 0`, preserving vLLM's non-empty `popleft` invariant instead of crashing.

## Operator CLI Tools
- **`caught-check`**: Verifies installed `caught_vllm` / `caught_kv_pyo3` versions, active `.so` path and mtime, detects shadowing in-tree `.so` files, validates `vllm` hooks, and prints resolved config with per-field sources.
- **`caught-top --source <snapshot.json | http://host:9090/metrics> [--once]`**: Live zero-PII terminal audit viewer showing DP epochs, active/locked tenants, lease conservation, Sentinel lock reasons, and fallback counters.
- **`caught-bench --suite <cpu | live-gpu>`**: Runs the reproducible security/utility benchmark and writes timestamped `report.md` and `report.json` under `artifacts/`.

## Licensing & Legacy Discovery Research
Core `crates/caught-kv-pyo3`, `caught_vllm`, and release tooling are licensed under **Apache-2.0** (see [LICENSE](LICENSE)). Offline verifier/corpus discovery documentation remains in [docs/corpora.md](docs/corpora.md).
