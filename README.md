# Caught cache policy discovery

The verifier reads fixed 21-byte little-endian block requests and reports the diagnostic Belady MIN oracle alongside LRU, SIEVE, S3-FIFO, and ScanGuard. Each record contains timestamp (u64), key (u64), size (u32, exactly 4096), and hint (u8, 0 unknown, 1 GET, 2 scan, 3 compaction). Timestamps must be nondecreasing.

On Windows with the preinstalled stable Rust toolchain, set `RUSTUP_TOOLCHAIN=stable` if rustup cannot provision the pinned version. Then run:

```powershell
$env:UV_CACHE_DIR = 'C:\project\Caught\.uv-cache'
uv sync --frozen --offline
$env:RUSTUP_TOOLCHAIN = 'stable'
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
uv run --frozen --offline python -m pipeline.synthetic --seed 17 --requests 2000000 --out target/get-scan.bin
uv run --frozen --offline python -m pipeline.synthetic --seed 17 --requests 2000000 --mode pure-get --out target/pure-get.bin
cargo run --locked --release --bin verifier -- baseline target/get-scan.bin
cargo run --locked --release --bin verifier -- baseline target/pure-get.bin
cargo run --locked --release --bin policy-build -- --source policies/seed.rs --out target/seed.dll
cargo run --locked --release --bin verifier -- eval --policy target/seed.dll --trace target/get-scan.bin
```

The JSON baseline command reports all five policies at 1%, 5%, and 15% of unique pages. The mixed fixture contains 15% scan reads: each 40,000-request cycle has 32,500 GETs followed by a phase with 6,000 scan reads and 1,500 GETs interleaved after groups of four scan reads. The 6,000-page sweeps cycle through 9,000 cold scan pages. GETs draw 80% from a 600-page core, 10% from a 1,600-page warm set, and 10% from an 8,400-page tail. The verifier computes sequence from keys, without trusting the op hint. Run the independent reference comparison on a 100,000-request trace with `uv run --frozen --offline python -m pipeline.differential target/differential.bin target/release/verifier.exe`. The revised Step C.5 harness sanity gate passes; ScanGuard still trails SIEVE and S3-FIFO on mixed traffic. The measured status is in [the Phase 1 plan](plans/phase-1.md).

The validator constrains source compiled by policy-build. The eval command loads native libraries into the verifier process; use libraries produced by policy-build. Process isolation and authenticated build artifacts remain release-qualification work.

Public trace normalization, the lineage-isolated synthetic corpus, and the pinned OpenEvolve Tier 1 runner are documented in [corpora.md](docs/corpora.md). Generate `manifests/splits.toml` with `uv run --frozen python -m pipeline.split --corpus synthetic-multi --out-root target/corpus --manifest manifests/splits.toml --requests 30000`, then run `uv run --frozen python -m pipeline.run_evolve --mock` for the offline accepted/rejected mutation check.

## Live vLLM V1 Benchmark (Tesla T4, Zero vLLM Fork)

Verified on Google Colab Tesla T4 (`vllm==0.19.0`, `Qwen/Qwen2.5-1.5B-Instruct`, `num_gpu_blocks_override=680`, 200-request scan-pollution workload `target/scan_pollution_200.kvbin` via `integrations/vllm_v1_caught_queue.py`, zero vLLM fork):

| Metric | Stock vLLM V1 | Caught-KV vLLM |
| :--- | :---: | :---: |
| **Prefix Cache Hit Rate (%)** | 27.01% | **48.50%** |
| **Cached Tokens** | 59,888 / 221,696 | **107,520 / 221,696** |
| **Mean TTFT (ms)** | 125.10 ms | **97.29 ms** |
| **P95 TTFT (ms)** | **192.86 ms** | 200.76 ms |
| **Total Prefill Time (s)** | 25.02 s | **19.46 s** |
| **Speedup vs. Stock vLLM V1** | — | **+22.23%** |

Offline Mooncake FAST'25 Holdout & `caught compile` benchmarks are also included in `benchmarks/`.
