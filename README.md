<p align="center">
  <img src="docs/assets/hero-banner.png" alt="Caught-Oblivious v1.1.0: Zero-Fork Differentially Private KV-Cache Isolation for Multi-Tenant vLLM" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Sanvith6/Caught/actions/workflows/ci.yml"><img src="https://github.com/Sanvith6/Caught/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Sanvith6/Caught/releases/latest"><img src="https://img.shields.io/badge/release-v1.1.0-3FB950?style=flat-square" alt="Release v1.1.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-58A6FF?style=flat-square" alt="License Apache-2.0"></a>
  <img src="https://img.shields.io/badge/wheel-cp310--abi3%20%E2%80%A2%20Py%203.10%E2%80%933.14-BC8CFF?style=flat-square" alt="cp310-abi3 Wheel">
  <img src="https://img.shields.io/badge/vLLM-0.19%20%E2%80%93%200.35-6E44FF?style=flat-square" alt="vLLM 0.19 - 0.35">
  <a href="https://colab.research.google.com/github/Sanvith6/Caught/blob/main/notebooks/caught_l4_bench.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

<p align="center">
  <b>Stop cross-tenant KV-cache timing side channels in multi-tenant vLLM—with zero fork, prebuilt <code>cp310-abi3</code> wheels, stock median latency, and fail-closed safety.</b>
</p>

<p align="center">
  <a href="#the-problem">The Problem</a> •
  <a href="#live-gpu-proof">24 GB L4 &amp; 4 GB Proof</a> •
  <a href="#30-second-quickstart">30-Second Quickstart</a> •
  <a href="#cli--gateway">CLI &amp; Gateway</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#docs">Docs</a>
</p>

---

## The Problem

> [!IMPORTANT]
> **`vLLM`'s `cache_salt` isolates prefix *reads*, not the shared global LRU *eviction* queue.** On both 4 GB and 24 GB GPUs, a co-resident spy running `Prime+Probe` over wall-clock TTFT infers neighbor prompt activity at **`100.0%` 5-class accuracy** (`GT R² = 0.991 – 1.000`).

| Approach | Leakage (`GT R²_post`) | Honest Cache Reuse | P50 TTFT (vs. Stock) | Upstream Fork? |
| :--- | ---: | ---: | ---: | :---: |
| **Stock vLLM (`cache_salt`)** | `1.000` (Leaky) | `85.76%` | `18.62 ms` (`1.00×`) | None |
| **Static 50/50 Partition** | `0.000` (Safe) | `0.47%` | `64.53 ms` (`3.47×` slower) | Custom |
| **Caught-Oblivious `v1.1.0`** | **`0.000` (Safe)** | **`78.31%`** | **`18.59 ms` (`1.00×`)** | **None** |

<sub>4-arm Pareto metrics from [`benchmarks/sprint5_live_pareto_results.json`](benchmarks/sprint5_live_pareto_results.json) (`vllm==0.19.0`, `Qwen/Qwen2.5-1.5B-Instruct-AWQ`, `256` blocks).</sub>

---

## Live GPU Proof

<p align="center">
  <img src="docs/assets/l4-24gb-showcase.png" alt="Live 24 GB NVIDIA L4 7B proof and 4 GB to 24 GB scaling" width="100%">
  <br>
  <sub><b>24 GB NVIDIA L4 (`Qwen/Qwen2.5-7B-Instruct` BF16, 2,048 blocks):</b> Post-lock leakage drops <code>0.991 → 0.000</code>, 5-class spy accuracy drops <code>100.0% → 12.0%</code> (20% = random chance), honest cache hits jump <code>5.9×</code>, and sizing <code>scratch_reserve=384</code> eliminates Test 4A emergency borrows completely (<code>41 → 0</code>).</sub>
</p>

<p align="center">
  <img src="docs/assets/l4-7b-scaling.png" alt="Scaling from 4 GB RTX 3050 to 24 GB NVIDIA L4 (Qwen2.5-7B-Instruct)" width="100%">
  <br>
  <sub><b>4 GB → 24 GB Scaling:</b> Consistent zero post-lock leakage (<code>0.000</code>) across 8× pool scale, with Test 4A burst borrows eliminated once <code>scratch_reserve</code> exceeds peak in-flight active blocks.</sub>
</p>

<p align="center">
  <img src="docs/assets/attack-vs-defense.png" alt="Live Prime+Probe attack vs. defense on RTX 3050" width="100%">
  <br>
  <sub><b>Live RTX 3050 Test 4B Attack vs. Defense:</b> Blind-TTFT <code>R²</code> drops <code>0.995 → 0.057</code>, ground-truth <code>R²</code> drops <code>1.000 → 0.000</code>, and honest tenants retain <code>27.40%</code> prefix-cache hit rate (<code>0.00%</code> under stock vLLM).</sub>
</p>

### Side-by-Side Hardware Results (`vllm==0.19.0`, `cp310-abi3` wheel)

| Metric | **NVIDIA L4 — 24 GB VRAM**<br><sub>`Qwen2.5-7B-Instruct` BF16 · `2,048` blocks (`1,664` + `384`)</sub> | **NVIDIA RTX 3050 — 4 GB VRAM**<br><sub>`Qwen2.5-1.5B-Instruct-AWQ` · `256` blocks (`208` + `48`)</sub> |
| :--- | :---: | :---: |
| **`GT_R2_post`** (ground-truth leakage ↓) | `0.991` → **`0.000`** | `1.000` → **`0.000`** |
| **`R2_all` / `R2_post`** (blind TTFT ↓) | `0.985` / `0.984` → **`0.029` / `0.000`** | `0.997` / `0.996` → **`0.047` / `0.000`** |
| **`MI_mm`** (minimax mutual info, bits ↓) | `2.170` → **`0.000`** | `2.208` → **`0.000`** |
| **`5-Cls%`** (random chance = `20%` ↓) | `100.0%` → **`12.0%`** | `100.0%` → **`20.0%`** |
| **`Honest Hit%`** (background utility ↑) | `2.91%` → **`17.13%`** (`5.9×` stock) | `0.00%` → **`26.98%`** |
| **Sentinel Locks / False-Locks** | **`1`** (`track1_mirror_sweep`)† | **`1`** / **`0/4`** honest |
| **Test 4A Emergency Borrows** (`sync`/`emg`) | **`0` / `0`** (burst < `384` scratch) | `41` / `41` (peak `205` > `48` scratch) |
| **Test 4B Cross-Tenant Evictions** (`sync`/`emg`) | **`0` / `0`** | **`0` / `0`** |
| **Test 4A `bit_exact` / `crashes`** | `31/32`* / **`0`** | **`32/32`** / **`0`** |

- **Raw 24 GB L4 artifacts:** [`docs/benchmarks/repro_l4_7b/report.md`](docs/benchmarks/repro_l4_7b/report.md) · [`report.json`](docs/benchmarks/repro_l4_7b/report.json) · [`telemetry_snapshot.json`](docs/benchmarks/repro_l4_7b/telemetry_snapshot.json)
- **1-Click 24 GB L4 reproduction:** [`notebooks/caught_l4_bench.ipynb`](notebooks/caught_l4_bench.ipynb) · [Open In Colab](https://colab.research.google.com/github/Sanvith6/Caught/blob/main/notebooks/caught_l4_bench.ipynb)

<sub>*Run 2 (`epoch_ms=20000`, `rounds=25`) had `seq=1` diverge at decode token 1 under BF16 continuous batching (`0` crashes); Run 1 (`epoch_ms=1000`, `rounds=30`) achieved `32/32` bit-exact and `0/0` borrows (`honest_hit%=8.58%` because `epoch_ms=1000` triggered `dormant_after_epochs=2` between ~20s 7B turns).<br>†`EngineCore` exited with `timeout=0` before `atexit` flushed `CAUGHT_TELEMETRY_OUT`; lock/epoch/fallback counts come directly from the live atomic `telemetry_snapshot.json` (`dp_epochs_total=25`, `sum_leases_blocks=928`, `fail_closed/sync/emg = 0/0/0`).</sub>

<p align="center">
  <img src="docs/assets/pareto-frontier.png" alt="Privacy vs. cache reuse and latency Pareto frontier" width="100%">
  <br>
  <sub><b>4-Arm Privacy / Performance Pareto:</b> Static partitioning crushes cache reuse (<code>0.47%</code>) and inflates P50 TTFT <code>3.47×</code>. Caught-Oblivious retains <code>91.3%</code> of stock reuse (<code>78.31%</code> vs. <code>85.76%</code>) at stock median latency (<code>18.59 ms</code>) with <code>0.000</code> ground-truth leakage.</sub>
</p>

---

## 30-Second Quickstart

**Option A — Install Prebuilt Linux Wheel (No Rust Compiler Needed):**

```bash
pip install "https://github.com/Sanvith6/Caught/releases/download/v1.1.0/caught_kv_pyo3-1.1.0-cp310-abi3-manylinux_2_28_x86_64.whl"
caught-check
```

<sub>Single `cp310-abi3` wheel runs on Python `3.10 – 3.14` across Ubuntu 20.04 / 22.04 / 24.04 (`manylinux_2_28`). Add `"prometheus-client>=0.20.0"` for `/metrics` export.</sub>

**Option B — Audit Your Staging vLLM Cluster Right Now (Read-Only, Zero Restart):**

```bash
caught-check --audit-surface http://127.0.0.1:8000
```

<sub>Checks unauthenticated `/metrics` & `/load`, client `cache_salt` passthrough, untrusted `kv_transfer_params` / `vllm_xargs`, and TLS hygiene. Exits `1` on any `HIGH` failure; auth header values (`--audit-header "Authorization: Bearer ..."`) are never printed.</sub>

**Option C — Enable Zero-Fork Isolation in vLLM (`3` Lines):**

```bash
cp caught.yaml.example caught.yaml
VLLM_PLUGINS=caught_kv CAUGHT_CONFIG=caught.yaml \
  vllm serve Qwen/Qwen2.5-7B-Instruct --enable-prefix-caching
```

<details>
<summary><b>Building from source (developers)</b></summary>

Requires Rust `1.75+`, Python `>=3.10`, and `maturin>=1.16,<2.0`:

```bash
cd crates/caught-kv-pyo3 && maturin build --release && cd ../..
pip install --force-reinstall --no-deps crates/caught-kv-pyo3/target/wheels/caught_kv_pyo3-*.whl
```

</details>

---

## CLI & Gateway

| Command | Purpose |
| :--- | :--- |
| `caught-check` | Verifies wheel version, `abi3_wheel`, `vLLM` adapter (`0.19–0.35`), config, and zero `.so` shadowing |
| `caught-check --validate-sizing` | Pre-flight checks `elastic_cap + scratch_reserve <= total_blocks`, scratch headroom vs `--peak-active-blocks`, and `epoch_ms` vs `--median-turn-ms` |
| `caught-check --audit-surface URL` | Non-destructive CI gate checking `/metrics`, `/load`, `cache_salt`, `kv_transfer_params`, and TLS |
| `caught-top --source PATH\|URL --once` | Zero-PII terminal audit viewer reading JSON snapshots (`v1.1.0` & `v1.1.1`) or Prometheus `/metrics` |
| `caught-bench --suite cpu\|live-gpu` | Reproducible audit runner (`--profile rtx3050-4gb` or `--profile l4-7b`) |

> [!TIP]
> **Gateway HMAC `cache_salt` isolates *reads*; `Caught-Oblivious` isolates *evictions*.** See [`docs/gateway/`](docs/gateway/README.md) for drop-in [`fastapi_salt_proxy.py`](docs/gateway/fastapi_salt_proxy.py) and [`nginx_hardening.conf`](docs/gateway/nginx_hardening.conf) reference configs, and [`deploy/k8s/`](deploy/k8s/README.md) for the Kubernetes / `llm-d` starter pack (ConfigMap, NetworkPolicy, ServiceMonitor, and Grafana dashboard).

---

## Architecture

- **KV-Cgroups Lease Plane (`lease.rs`):** Separates free blocks into per-tenant virtual buckets bounded by `sum(leases) <= elastic_capacity`, plus an anonymous ephemeral `scratch_reserve` for active burst traffic.
- **Exogenous-Clock DP Rebalancer (`dp_epoch.rs`):** Reallocates slack capacity on independent wall-clock epochs (`epoch_ms`) using Laplace-perturbed demand (`epsilon`) with cumulative privacy-budget freezing.
- **Zero-PII 2-Track Sentinel (`sentinel.rs`):** Detects mirror-sweep probing (Track 1) and persistent root/suffix-mutation churn (Tracks 2 & 3) strictly from block hashes and Ghost metadata—never prompt text—and sandboxes offenders.
- **Fail-Closed Boundary (`adapters.py` + `caught_vllm`):** Auto-probes `vLLM` `0.19–0.35+` capabilities; on config errors, drifted hooks, `_rust_kv_cache`, or Rust exceptions, logs one zero-PII warning and falls back to Stock LRU with **`0` dropped requests**.

---

## Reference

<details>
<summary><b>Configuration, Capacity Sizing Formula &amp; 7B <code>epoch_ms</code> Rule</b></summary>

Precedence: **`CAUGHT_*` env vars > `CAUGHT_CONFIG` (`caught.yaml`) > safe defaults**. See [`caught.yaml.example`](caught.yaml.example).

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

- **Capacity Sizing Formula:** Keep `total_blocks >= elastic_cap + peak_in_flight_active_blocks` (tuned via `--max-num-seqs` / `--max-num-batched-tokens`) to achieve `0 / 0` emergency borrows under burst load.
- **7B `epoch_ms` Rule:** Match `epoch_ms` to median prefill/turn cadence (`~1000 ms` for `<1B` models, **`10000–20000 ms` for `7B–70B`** prefill workloads) so active tenants do not trigger `dormant_after_epochs` between normal turns.

</details>

<details>
<summary><b>Zero-PII Prometheus Metrics (<code>caught_oblivious_*</code>)</b></summary>

Lazily registered and prefixed with `caught_oblivious_` so upstream `unregister_vllm_metrics()` cannot strip them:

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
<summary><b>Repository Layout &amp; Roadmap</b></summary>

```text
.
├── .github/workflows/       # ci.yml (8 Rust + 25 Python) & release_wheels.yml (manylinux_2_28)
├── crates/caught-kv-pyo3/   # Rust PyO3 cp310-abi3 core + caught_vllm plugin & CLI
├── benchmarks/              # Live CUDA & offline Pareto harnesses
├── docs/
│   ├── assets/              # Data-driven SVGs, PNG charts & frozen readme_metrics.json
│   ├── benchmarks/repro_l4_7b/  # Verified 24 GB NVIDIA L4 7B report & telemetry snapshot
│   ├── gateway/             # FastAPI HMAC salt proxy & Nginx hardening configs
│   └── THREAT_MODEL.md
├── notebooks/               # caught_l4_bench.ipynb (1-click Colab reproduction)
├── scripts/                 # generate_readme_assets.py, readme_svg.py, build_reviewer_bundle.py
└── tests/                   # Red-team, fail-closed, observability, abi3, scaling & surface audit
```

| Version | Status | Scope |
| :--- | :---: | :--- |
| **`v1.1.0`** | **Shipped** | `cp310-abi3` `manylinux_2_28` wheels, vLLM `0.19–0.35` adapter, live 24 GB L4 7B proof, `--audit-surface`, HMAC gateway reference |
| **`v2.0.0`** | Planned | Upstream Rust trait & snapshot-lease integration (`vllm` RFC `#72875`), 70B multi-GPU validation, formal `(ε, δ)`-DP proof, `SGLang` |

</details>

<details>
<summary><b>BibTeX Citation</b></summary>

```bibtex
@software{caught_oblivious_2026,
  title   = {Caught-Oblivious: Zero-Fork Differentially Private KV-Cache Isolation for Multi-Tenant vLLM},
  author  = {Caught Contributors},
  year    = {2026},
  version = {1.1.0},
  url     = {https://github.com/Sanvith6/Caught},
  license = {Apache-2.0}
}
```

</details>

---

## Docs

[Threat Model](docs/THREAT_MODEL.md) • [Security Policy](SECURITY.md) • [Changelog](CHANGELOG.md) • [Contributing](CONTRIBUTING.md) • [Code of Conduct](CODE_OF_CONDUCT.md) • [Apache-2.0 License](LICENSE)
