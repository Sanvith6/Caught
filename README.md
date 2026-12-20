<p align="center">
  <img src="docs/assets/hero-banner.svg" alt="Caught-Oblivious: Zero-Fork Differentially Private KV-Cache Isolation for Multi-Tenant vLLM" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Sanvith6/Caught/actions/workflows/ci.yml"><img src="https://github.com/Sanvith6/Caught/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/release-v1.0.0-3FB950?style=flat-square" alt="Release v1.0.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-58A6FF?style=flat-square" alt="License Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Rust-1.75%2B-F74C00?style=flat-square&logo=rust&logoColor=white" alt="Rust 1.75+">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/vLLM-0.19.0%20tested-6E44FF?style=flat-square" alt="vLLM 0.19.0">
</p>

<p align="center">
  <b>Eliminate cross-tenant KV-cache timing side channels in multi-tenant vLLM—with zero fork, near-stock latency, and fail-closed safety.</b>
</p>

<p align="center">
  <a href="#why-it-exists">Why It Exists</a> •
  <a href="#live-gpu-proof">Live GPU Proof</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#cli--observability">CLI &amp; Observability</a> •
  <a href="#security">Security</a>
</p>

---

## Why It Exists

> [!IMPORTANT]
> **The problem nobody notices:** `vLLM`'s `cache_salt` isolates prefix-cache *reads*, **not** *evictions*. All tenants still share one global LRU `FreeKVCacheBlockQueue`, so a co-resident attacker running `Prime+Probe` over wall-clock TTFT recovers a neighbor's prefill volume at **`R² = 0.995`** (`GT R² = 1.000`, **`100.0%`** 5-class accuracy) on live CUDA hardware.

| Approach | Side-Channel Leakage (`GT R²`) | Honest Cache Reuse | P50 TTFT (vs. Stock) | Upstream Fork? |
| :--- | ---: | ---: | ---: | :---: |
| **Stock vLLM (`cache_salt`)** | `1.000` (Leaky) | `85.76%` | `18.62 ms` (`1.00×`) | None |
| **Static 50/50 Partition** | `0.000` (Safe) | `0.47%` | `64.53 ms` (`3.47×` slower) | Custom |
| **Caught-Oblivious `v1.0.0`** | **`0.000` (Safe)** | **`78.31%`** | **`18.59 ms` (`1.00×`)** | **None** |

<sub>4-arm live Pareto metrics from <a href="benchmarks/sprint5_live_pareto_results.json"><code>benchmarks/sprint5_live_pareto_results.json</code></a> (`Qwen/Qwen2.5-1.5B-Instruct-AWQ`, `vllm==0.19.0`, `num_gpu_blocks_override=256`).</sub>

---

## Live GPU Proof

Measured on **`NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB)`** with `vllm==0.19.0`, `Qwen/Qwen2.5-1.5B-Instruct-AWQ`, `num_gpu_blocks_override=256`, and `CAUGHT_CONFIG=caught.yaml.example`. All numbers are extracted programmatically into [`docs/assets/data/readme_metrics.json`](docs/assets/data/readme_metrics.json) by [`scripts/generate_readme_assets.py`](scripts/generate_readme_assets.py).

<p align="center">
  <img src="docs/assets/attack-vs-defense.png" alt="Live Prime+Probe attack vs. defense on RTX 3050" width="100%">
  <br>
  <sub><b>Test 4B (Loaded 6-Tenant Attack):</b> Caught-Oblivious collapses ground-truth leakage from <code>1.000 → 0.000</code> and 5-class spy accuracy from <code>100.0% → 23.3%</code> (near 20% random chance), locks <code>1/1</code> spy with <code>0/4</code> honest false-locks, and keeps honest background tenants caching at <code>27.40%</code> vs. <code>0.00%</code> on Stock vLLM.</sub>
</p>

<p align="center">
  <img src="docs/assets/pareto-frontier.png" alt="Privacy vs. cache reuse and latency Pareto frontier" width="100%">
  <br>
  <sub><b>4-Arm Privacy / Performance Pareto:</b> Hard static partitioning destroys reuse (<code>0.47%</code>) and inflates P50 TTFT <code>3.47×</code>. Elastic leases without DP still leak (<code>GT R² = 0.774</code>). Caught-Oblivious lands in the sweet spot: <code>GT R² = 0.000</code>, <code>78.31%</code> reuse, and <code>18.59 ms</code> P50 TTFT.</sub>
</p>

### Test 4B — Loaded 6-Tenant Security Attack

Four honest background tenants + `victim-bank` + `attacker-spy` sharing a 256-block pool:

| Metric | Stock vLLM (`cache_salt`) | Caught-Oblivious `v1.0.0` |
| :--- | ---: | ---: |
| `R2_all` (Blind TTFT) | `0.995` | **`0.076`** |
| `R2_post` (Post-lock TTFT) | `0.995` | **`0.057`** |
| `GT_R2_post` (Ground-truth evicted blocks) | `1.000` | **`0.000`** |
| `MI_mm` (Minimax MI, bits) | `2.208` | **`0.085`** |
| `5-Cls%` (5-class secret accuracy; random = `20%`) | `100.0%` | **`23.3%`** |
| `honest_hit%` (Background cache hit rate) | `0.00%` | **`27.40%`** |
| `locked` (Sentinel locks) | `0` | **`1`** |
| `honest_false_locks` | `0` | **`0/4`** |
| `delta_sync_4b` / `delta_emerg_4b` | `0` / `0` | **`0` / `0`** |

> [!NOTE]
> **Test 4A (Overcommit Continuous Batching — 32 reqs / 256 blocks):** `32/32` bit-exact greedy equivalence, `0` crashes, exact idle block conservation (`256` = `1` active + `58` virgin + `197` cached free; `sum_leases=208`). Peak in-flight active demand (`205/256`) exceeded `scratch_reserve` (`48`), legitimately triggering `delta_sync_4a=43` / `delta_emerg_4a=43` Branch 4 safety-valve borrows to preserve vLLM's non-empty `popleft` invariant without crashing.

### Scaling Proof — NVIDIA L4 (24 GB, `Qwen2.5-7B-Instruct`, 2,048 blocks)

Measured live on **`NVIDIA L4 (23034 MiB, FlashAttention 2)`** using the `cp310-abi3` wheel (`vllm==0.19.0`, `dtype="bfloat16"`, `num_gpu_blocks_override=2048`, `elastic_cap=1664`, `scratch_reserve=384`). Raw data: [`docs/benchmarks/repro_l4_7b/report.json`](docs/benchmarks/repro_l4_7b/report.json) • Colab repro: [`notebooks/caught_l4_bench.ipynb`](notebooks/caught_l4_bench.ipynb).

<p align="center">
  <img src="docs/assets/l4-7b-scaling.png" alt="Scaling from 4 GB RTX 3050 to 24 GB NVIDIA L4 (Qwen2.5-7B-Instruct)" width="100%">
  <br>
  <sub>Sizing <code>scratch_reserve=384</code> above peak in-flight demand (~205 blocks) eliminates Test 4A emergency borrows completely (<code>43 → 0</code>) while keeping post-lock leakage at <code>0.000</code> on a 7B bf16 model.</sub>
</p>

| Metric (`l4-7b`, 25 rounds, `epoch_ms=20000`) | Stock vLLM (`cache_salt`) | Caught-Oblivious |
| :--- | ---: | ---: |
| `R2_all` / `R2_post` (Blind TTFT) | `0.985` / `0.984` | **`0.029` / `0.000`** |
| `GT_R2_post` (Ground-truth evicted blocks) | `0.991` | **`0.000`** |
| `MI_mm` (Minimax MI, bits) | `2.170` | **`0.000`** |
| `5-Cls%` (5-class secret accuracy; random = `20%`) | `100.0%` | **`12.0%`** |
| `honest_hit%` (Background cache hit rate) | `2.91%` | **`17.13%` (5.9× stock)** |
| `locked` (Sentinel locks) | `0` | **`1` (`track1_mirror_sweep`)** |
| **Test 4A** `delta_sync_4a` / `delta_emerg_4a` | `0` / `0` | **`0` / `0`** |
| **Test 4B** `delta_sync_4b` / `delta_emerg_4b` | `0` / `0` | **`0` / `0`** |
| **Test 4A** `bit_exact` / `crashes` | — | `31/32`* / **`0`** |

<sub>*Run 2 (`epoch_ms=20000`, `rounds=25`) had 1 seq (`seq=1`) diverge at decode token 1 under bf16 continuous batching; Run 1 (`epoch_ms=1000`, `rounds=30`) achieved `32/32` bit-exact and `0/0` borrows (with `honest_hit%=8.58%` due to dormant reclamation between ~20s rounds).</sub>

```bash
caught-bench --suite cpu --config caught.yaml.example                                                 # deterministic CPU audit
VLLM_PLUGINS=caught_kv caught-bench --suite live-gpu --profile l4-7b --config caught.yaml.example     # 24 GB L4 7B audit
```

---

## Architecture

Caught-Oblivious attaches via `vllm.general_plugins` (`caught_kv = "caught_vllm:register"`) with zero upstream `vLLM` source patches.

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Caught-Oblivious architecture diagram" width="100%">
</p>

- **KV-Cgroups Lease Plane (`lease.rs`):** Partitions free blocks into per-tenant virtual buckets bounded by `sum(leases) <= elastic_capacity` (`208` elastic + `48` anonymous ephemeral scratch blocks in the 256-block profile), so normal allocations never evict neighbors.
- **Exogenous-Clock DP Rebalancer (`dp_epoch.rs`):** Reallocates slack capacity on wall-clock epochs (`epoch_ms`) using Laplace-perturbed demand (`epsilon`), enforces a cumulative privacy-budget freeze, and scales floors proportionally under N-tenant overcommitment.
- **Zero-PII 2-Track Sentinel (`sentinel.rs`):** Detects mirror-sweep probing (Track 1) and persistent root/suffix-mutation eviction churn (Track 2/3) strictly from block hashes and Ghost metadata—never raw prompts or tenant plaintext—and sandboxes offenders to a fixed lease.
- **Fail-Closed Zero-Downtime Boundary (`caught_vllm`):** Any config error, missing `vLLM` attribute, or Rust boundary exception increments `fail_closed_fallbacks`, emits one zero-PII warning, and delegates directly to Stock vLLM LRU with zero dropped requests.

---

## Quickstart

**1. Build the Rust PyO3 wheel** (requires Rust `1.75+`, Python `3.12+` / min `>=3.10`, `maturin>=1.16,<2.0`):

```bash
cd crates/caught-kv-pyo3 && maturin build --release && cd ../..
```

**2. Install the wheel** (plus optional Prometheus exporter):

```bash
pip install --force-reinstall --no-deps crates/caught-kv-pyo3/target/wheels/caught_kv_pyo3-*.whl
pip install "prometheus-client>=0.20.0"   # optional: zero-PII /metrics exporter
```

**3. Enable explicitly via `VLLM_PLUGINS=caught_kv` and serve:**

```bash
cp caught.yaml.example caught.yaml
export VLLM_PLUGINS=caught_kv
export CAUGHT_CONFIG="$PWD/caught.yaml"

caught-check                               # verify wheel, .so shadowing, vLLM hooks & config
caught-check --audit-surface https://staging.example.com --audit-header "Authorization: Bearer $TOKEN"
vllm serve Qwen/Qwen2.5-1.5B-Instruct-AWQ  # zero-fork drop-in launch
```

---

## CLI & Observability

<p align="center">
  <img src="docs/assets/terminal-demo.svg" alt="caught-check and caught-top --once terminal demo" width="100%">
</p>

```bash
caught-top --source /path/to/telemetry_snapshot.json --once         # single-frame audit
caught-top --source http://127.0.0.1:9090/metrics --interval 1.0    # live Prometheus scraper
```

---

## Reference

<details>
<summary><b>Configuration (<code>caught.yaml</code>), Precedence &amp; Capacity Sizing Formula</b></summary>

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

- **Capacity Sizing Formula:** Keep `total_blocks >= elastic_cap + peak_in_flight_active_blocks` (tuned via vLLM `--max-num-seqs` and `--max-num-batched-tokens`) to maintain zero emergency borrows under burst load.
- **`epoch_ms` Tuning Rule:** Match `epoch_ms` to your model's median prefill/turn cadence (e.g., `~1000 ms` for fast `<1B` models, `10000–20000 ms` for heavier `7B–70B` prefill workloads) so active tenants do not trigger `dormant_after_epochs` between normal turns.
- **Zero-Trust Gateway Layer:** Pair `Caught-Oblivious` with [`docs/gateway/`](docs/gateway/README.md) (server-side HMAC `cache_salt`, control-field stripping, blocking `/metrics` & `/load` on tenant ports).
- **`emergency_cross_evictions` Subset Semantics:** `emergency_cross_evictions` is a strict subset of `sync_cross_tenant_evictions`. It increments only in Branch 4 when `virgin_q == 0` and the requesting tenant holds `req_cached == 0`.

</details>

<details>
<summary><b>Zero-PII Prometheus Metrics (<code>caught_oblivious_*</code>)</b></summary>

Metrics are lazily registered (never at import time) and prefixed with `caught_oblivious_` so upstream `unregister_vllm_metrics()` cannot strip them:

- `caught_oblivious_dp_epochs_total` (Counter)
- `caught_oblivious_locked_tenants` (Gauge)
- `caught_oblivious_active_tenants` (Gauge)
- `caught_oblivious_sum_leases_blocks` (Gauge)
- `caught_oblivious_sentinel_locks_total{reason}` (Counter: `track1_mirror_sweep`, `track2_slow_drip`, `other`)
- `caught_oblivious_fail_closed_fallbacks_total` (Counter)
- `caught_oblivious_sync_fallbacks_total` (Counter)
- `caught_oblivious_emergency_fallbacks_total` (Counter)

</details>

<details>
<summary><b>Repository Layout</b></summary>

```text
.
├── crates/caught-kv-pyo3/          # Rust PyO3 core + caught_vllm plugin package
│   ├── src/                        # lease.rs, dp_epoch.rs, sentinel.rs, lib.rs
│   ├── python/caught_vllm/         # __init__.py, config.py, metrics.py, cli.py, bench.py
│   ├── Cargo.toml
│   └── pyproject.toml
├── benchmarks/                     # Live CUDA & offline benchmark harnesses + Pareto JSON
├── docs/                           # THREAT_MODEL.md, corpora.md, assets/ (SVGs, charts, metrics snapshot)
├── integrations/                   # vLLM V1 FreeKVCacheBlockQueue adapter
├── policies/                       # #![no_std] KV eviction policies
├── scripts/                        # generate_readme_assets.py, readme_svg.py, repro_audit.py, build_reviewer_bundle.py
├── tests/                          # Red-team, fail-closed, observability & adapter suites
├── caught.yaml.example             # Annotated configuration template
├── CHANGELOG.md
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── LICENSE                         # Apache-2.0
└── SECURITY.md
```

</details>

<details>
<summary><b>BibTeX Citation</b></summary>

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

</details>

---

## Security

- **Threat Model & Boundary Matrix:** [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md)
- **Vulnerability Disclosure & Hardening:** [SECURITY.md](SECURITY.md)
- **Release History:** [CHANGELOG.md](CHANGELOG.md)
- **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- **License:** [Apache License, Version 2.0](LICENSE)

### Roadmap

| Version | Status | Scope |
| :--- | :---: | :--- |
| **v1.0.0** | Complete | Zero-fork vLLM V1 plugin, KV-Cgroups lease plane, exogenous DP rebalancer, zero-PII Sentinel, fail-closed hooks, `caught.yaml`, Prometheus exporter, `caught-check`, `caught-top`, `caught-bench` |
| **v2.0** | Planned | 7B–70B multi-GPU validation, TEE integration, formal `(ε, δ)`-DP proof, `SGLang` backend |
