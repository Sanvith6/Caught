<div align="center">

# Caught-Oblivious

**Zero-fork, differentially private KV-cache isolation for multi-tenant vLLM**

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.75%2B-orange.svg)](https://www.rust-lang.org)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org)
[![vLLM](https://img.shields.io/badge/vLLM-0.19.0%20tested-6E44FF.svg)](https://github.com/vllm-project/vllm)
[![Release](https://img.shields.io/badge/Release-v1.0.0-success.svg)](CHANGELOG.md)

[Architecture](#architecture) | [Benchmarks](#benchmarks) | [Quickstart](#quickstart) | [Configuration](#configuration) | [Security](#security) | [Contributing](#contributing)

</div>

---

## The Problem

- **`cache_salt` isolates reads, not evictions:** In stock `vLLM` V1 (`0.19.0`), `cache_salt` namespaces prefix block hashes across tenants so Tenant A cannot hit Tenant B's cached tokens—but all tenants still share one global LRU `FreeKVCacheBlockQueue`.
- **Global LRU leaks active workload volume:** A co-resident attacker can prime a bank of unique prompts, wait across turns, and re-probe them via wall-clock TTFT (`Prime+Probe`) to recover a victim's prefill size with **`R² = 0.995`**, **`GT_R2_post = 1.000`**, and **`100.0%`** 5-class accuracy on live CUDA hardware.
- **Static partitioning destroys serving economics:** Hard 50/50 KV slicing stops cross-tenant hits but collapses bursty honest prefix-cache hit rates (`85.76%` -> `0.47%`) and inflates median TTFT **`3.47x`** (`18.62 ms` -> `64.53 ms`, measured in `benchmarks/sprint5_live_pareto_results.json`).

---

## Architecture

Caught-Oblivious attaches via `vllm.general_plugins` (`caught_kv = "caught_vllm:register"`) with zero upstream `vLLM` source patches.

```mermaid
flowchart LR
    BP["vLLM V1 BlockPool"] --> FC["caught_vllm Fail-Closed Boundary"]
    subgraph RS["Rust PyO3 Core (crates/caught-kv-pyo3)"]
        direction LR
        L["lease.rs<br/>KV-Cgroups Lease Plane"] --> D["dp_epoch.rs<br/>Exogenous-Clock DP Rebalancer"]
        D --> S["sentinel.rs<br/>Zero-PII Multi-Track Detector"]
    end
    FC --> RS
    RS --> OBS["caught_oblivious_* Prometheus<br/>&amp; caught-top CLI"]
    FC -. "on error / drift" .-> LRU["Stock vLLM LRU"]
```

- **KV-Cgroups Lease Plane (`lease.rs`):** Partitions free blocks into per-tenant virtual buckets bounded by `sum(leases) <= elastic_capacity`, plus an anonymous ephemeral scratch reserve (`scratch_reserve`) so normal allocations never steal from neighbors.
- **Exogenous-Clock DP Elastic Rebalancer (`dp_epoch.rs`):** Reallocates slack capacity on wall-clock epochs (`epoch_ms`) using Laplace-perturbed demand (`epsilon`), enforces a cumulative privacy-budget freeze, and scales floors proportionally under N-tenant overcommitment.
- **Zero-PII Multi-Track Sentinel (`sentinel.rs`):** Detects mirror-sweep probing (Track 1) and persistent root/suffix-mutation eviction churn (Tracks 2 & 3) strictly from block hashes and Ghost metadata—never raw prompts or tenant plaintext—and sandboxes offenders to a fixed lease.
- **Fail-Closed Guarantee:** Any config error, missing `vLLM` attribute, or Rust boundary exception increments `fail_closed_fallbacks`, emits one zero-PII warning, and delegates straight to stock `vLLM` LRU with zero dropped requests.

---

## Benchmarks

Measured on **`NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, 610.60`** (`vllm==0.19.0`, `Qwen/Qwen2.5-1.5B-Instruct-AWQ`, `num_gpu_blocks_override=256`, `CAUGHT_CONFIG=caught.yaml.example`). All values below come directly from `artifacts/repro_sprint7c/report.json`.

### Test 4B — Loaded 6-Tenant Security Attack

Four honest background tenants + `victim-bank` + `attacker-spy` sharing a 256-block pool:

| Metric | Stock vLLM (`cache_salt`) | Caught-Oblivious `v1.0.0` |
| :--- | ---: | ---: |
| `R2_all` (Blind TTFT) | `0.995` | `0.076` |
| `R2_post` (Post-lock TTFT) | `0.995` | **`0.057`** |
| `GT_R2_post` (Ground-truth evicted blocks) | `1.000` | **`0.000`** |
| `MI_mm` (Minimax MI, bits) | `2.208` | **`0.085`** |
| `5-Cls%` (5-class secret accuracy) | `100.0%` | **`23.3%`** |
| `honest_hit%` (Background cache hit rate) | `0.00%` | **`27.40%`** |
| `locked` (Sentinel locks) | `0` | **`1`** |
| `honest_false_locks` | `0` | **`0/4`** |
| `delta_sync_4b` | `0` | **`0`** |
| `delta_emerg_4b` | `0` | **`0`** |

> **Test 4A (Overcommit Continuous Batching — 32 reqs / 256 blocks):** `32/32` bit-exact greedy equivalence, `0` crashes, exact idle block conservation (`256` = `1` active + `58` virgin + `197` cached free; `sum_leases=208`). Peak in-flight active demand (`205/256`) exceeded `scratch_reserve` (`48`), legitimately triggering `delta_sync_4a=43` / `delta_emerg_4a=43` Branch 4 safety-valve borrows to preserve vLLM's non-empty `popleft` invariant without crashing.

### Reproduce

```bash
# Deterministic CPU audit (Red-Team + report artifacts)
caught-bench --suite cpu --config caught.yaml.example

# Full live CUDA audit (Test 4A + Test 4B + telemetry snapshot)
VLLM_PLUGINS=caught_kv caught-bench --suite live-gpu --config caught.yaml.example
```

---

## Quickstart

### Prerequisites
- Rust toolchain (`1.75+`; repo pins `1.99.1` via `rust-toolchain.toml`)
- Python `3.12+` (minimum `>=3.10` in `pyproject.toml`)
- `maturin>=1.16,<2.0`
- `vllm==0.19.0` (for live serving and GPU benchmarks)

### Build & Install

```bash
cd crates/caught-kv-pyo3
maturin build --release
pip install --force-reinstall --no-deps target/wheels/caught_kv_pyo3-*.whl
cd ../..
```

Optional Prometheus exporter dependency:

```bash
pip install "prometheus-client>=0.20.0"
```

### Run with Explicit Plugin Allowlisting

```bash
cp caught.yaml.example caught.yaml
export VLLM_PLUGINS=caught_kv
export CAUGHT_CONFIG="$PWD/caught.yaml"

# Verify wheel health, vLLM hooks, config resolution, and zero .so shadowing
caught-check
```

> Note: The registered `vllm.general_plugins` entrypoint name in `crates/caught-kv-pyo3/pyproject.toml` is `caught_kv`. Always set `VLLM_PLUGINS=caught_kv` in production to prevent untrusted plugins from auto-loading.

### Monitor Live Telemetry

```bash
# Single-frame audit from an atomic JSON snapshot
caught-top --source /path/to/telemetry_snapshot.json --once

# Scrape a Prometheus /metrics endpoint
caught-top --source http://127.0.0.1:9090/metrics --interval 1.0
```

---

## Configuration

Precedence is strictly: **`CAUGHT_*` env vars > `CAUGHT_CONFIG` (`caught.yaml`) > safe defaults**. Invalid values (e.g., `epsilon <= 0`, `min_track1_reprobes < 6`, unknown keys) trigger a startup error or fail-closed fallback to stock LRU.

```yaml
mode: oblivious            # oblivious | disabled

dp:
  epsilon: 0.50            # Privacy budget per exogenous epoch (> 0)
  delta: 0.00001           # DP failure probability (< 1.0)
  epoch_ms: 550.0          # Exogenous epoch interval in ms (> 0)
  min_lease_blocks: 48     # Minimum per-tenant floor blocks (>= 1)

sentinel:
  min_track1_reprobes: 6   # Minimum distinct evicted roots for Track 1 (>= 6)
  mirror_pair_threshold: 4 # Minimum mirror-sweep pairs for Track 1 (>= 1)

safety:
  fail_closed_fallback: true
  zero_pii_telemetry: true

telemetry:
  snapshot_path: ""        # Optional atomic JSON snapshot path for caught-top
```

### Capacity Sizing & Fallback Semantics
- **Capacity Sizing Formula:** Keep `total_blocks >= elastic_cap + peak_in_flight_active_blocks` (tuned via vLLM `--max-num-seqs` and `--max-num-batched-tokens`) to maintain zero emergency borrows under burst load.
- **`emergency_cross_evictions` Subset Semantics:** `emergency_cross_evictions` is a strict subset of `sync_cross_tenant_evictions`. It increments only in Branch 4 when `virgin_q == 0` and the requesting tenant holds `req_cached == 0`.

### Zero-PII Prometheus Metrics
Metrics are lazily registered (never at import time) and prefixed with `caught_oblivious_` so upstream `unregister_vllm_metrics()` cannot strip them:

- `caught_oblivious_dp_epochs_total` (Counter)
- `caught_oblivious_locked_tenants` (Gauge)
- `caught_oblivious_active_tenants` (Gauge)
- `caught_oblivious_sum_leases_blocks` (Gauge)
- `caught_oblivious_sentinel_locks_total{reason}` (Counter: `track1_mirror_sweep`, `track2_slow_drip`, `other`)
- `caught_oblivious_fail_closed_fallbacks_total` (Counter)
- `caught_oblivious_sync_fallbacks_total` (Counter)
- `caught_oblivious_emergency_fallbacks_total` (Counter)

---

## Repository Layout

```text
.
├── crates/caught-kv-pyo3/          # Rust PyO3 core + caught_vllm plugin package
│   ├── src/                        # lease.rs, dp_epoch.rs, sentinel.rs, lib.rs
│   ├── python/caught_vllm/         # __init__.py, config.py, metrics.py, cli.py, bench.py
│   ├── Cargo.toml
│   └── pyproject.toml
├── benchmarks/                     # Live CUDA & offline benchmark harnesses
├── docs/                           # THREAT_MODEL.md, corpora.md
├── integrations/                   # vLLM V1 FreeKVCacheBlockQueue adapter
├── policies/                       # #![no_std] KV eviction policies
├── scripts/                        # repro_audit.py, build_reviewer_bundle.py
├── tests/                          # Red-team, fail-closed, observability & adapter suites
├── caught.yaml.example             # Annotated configuration template
├── CHANGELOG.md
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── LICENSE                         # Apache-2.0
└── SECURITY.md
```

---

## Security

- **Threat Model & Boundary Matrix:** [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md)
- **Vulnerability Disclosure & Hardening:** [SECURITY.md](SECURITY.md)
- **Release History:** [CHANGELOG.md](CHANGELOG.md)

### Roadmap

| Version | Status | Scope |
| :--- | :---: | :--- |
| **v1.0.0** | Complete | Zero-fork vLLM V1 plugin, KV-Cgroups lease plane, exogenous DP rebalancer, zero-PII Sentinel, fail-closed hooks, `caught.yaml`, Prometheus exporter, `caught-check`, `caught-top`, `caught-bench` |
| **v2.0** | Planned | 7B–70B multi-GPU validation, TEE integration, formal `(epsilon, delta)`-DP proof, `SGLang` backend |

---

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) before opening a pull request.

## Citation

```bibtex
@software{caught_oblivious_2026,
  title   = {Caught-Oblivious: Zero-Fork Differentially Private KV-Cache Isolation for Multi-Tenant vLLM},
  author  = {Caught Contributors},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/Sanvith6/Caught},
  license = {Apache-2.0}
}
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
