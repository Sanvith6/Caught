# Phase 1 implementation plan

**Outcome.** Give a storage engineer a reproducible answer to one question. On unseen block-read streams where point reads share a cache with scans, can a small causal policy reduce block misses by at least 10% against both S3-FIFO and SIEVE while using at most 1.2Ã— SIEVEâ€™s replay CPU? Report the measured improvement even when it misses the 10â€“25% target. Phase 1 delivers the instrument and search loop. Discovery is an experimental outcome.

## 1. Define the experiment before evolving code

| Decision | Question on each read | Mixed-regime failure to reproduce |
|---|---|---|
| Admission | Should a missed block occupy a resident slot? | LRU admits a long stream of one-touch blocks that can displace an entire hot set. |
| Promotion and aging | How long should evidence of reuse protect a resident? | S3-FIFO filters short-lived entries through a small FIFO and remembers some evicted keys. A scan can cycle through both probation and ghost history before a useful block's second reference. |
| Victim selection | Which resident gives up its slot now? | SIEVEâ€™s hand clears visited bits as it advances. A scan competing with a previously hot set can spend multiple probes finding a victim, then evict useful blocks before their bits are refreshed. |

These are workload hypotheses. Sweep scan length across cache capacity, hot reuse distance across the S3-FIFO probation window, and scan/GET overlap across SIEVE hand sweeps. Include pure GET, pure scan, and hot-set migration controls. Record misses by class when ground truth exists. [S3-FIFO design](https://s3fifo.com/) Â· [SIEVE paper](https://www.usenix.org/conference/nsdi24/presentation/zhang-yazhuo)

**Replay contract proposed for review**

- One packed 21-byte little-endian record contains timestamp u64, block key u64, size u32 and op_hint u8. No native struct casts. Use a versioned sidecar for timestamp units, page size, hint mapping, source and checksum. Stable file order breaks timestamp ties. Reject truncation, unknown enum values, decreasing timestamps, and empty inputs.
- Primary benchmark unit is one fixed-size block read. Normalize address ranges into touched pages using offset and length, preserving device or file namespace. For opaque object IDs, expand only when the source documents whole-object reads and stable sizes, using collision-free (namespace, object, page-index) identities. Treat these as object-derived proxy workloads. Reject ambiguous units and unsupported write semantics from the primary suite. The size field records normalized page size. Original request and byte counts remain in ingestion provenance.
- Use all reads from cold start. For U distinct normalized pages, capacity is max(1, floor(p Ã— U / 100)) for p in {1,5,15}. Preserve all three labels even when tiny fixtures round to the same capacity. All policies see the same capacities, initial state, sequence and hit definition. A bypass is a miss. One admission displaces at most one page. This defines a block miss ratio and avoids an unbounded victim loop for a single large object.
- Score a hint-blind primary track. Unknown, GET, scan and compaction hints remain available for breakdowns. A separately labeled hint-aware experiment requires evidence that the target storage hook supplies that hint at decision time. A sequential address run alone does not establish DB scan or compaction provenance.

## 2. Build in dependency order

| Step | Work | Exit check |
|---|---|---|
| A. Freeze contracts | Pin stable Rust 1.99.1 with rustfmt and Clippy, Python 3.12 via uv, and dependency locks. Pin OpenEvolve in Step F. Specify binary and JSON schemas, budget, splits and fitness. Target Linux or WSL2 for the isolated search worker. | Clean checkout can provision from locks and then build offline from prefetched dependencies. Hand-computed examples cover rounding, bypass and the regression boundary. |
| B. Deliver first runnable benchmark | Write the deterministic interleaving generator, packed reader, preallocated replay core, counters, CLI and LRU. Synthetic generator varies seeds, burst lengths, overlapping address spaces, skew and hot-set migration. | Golden trace reproduces exact hit/miss sequence. Identical seed reproduces bytes. CI checks truncated input and zero allocations after setup. |
| C. Establish baselines | Implement canonical SIEVE hand movement and S3-FIFO small/main/ghost queues. Pin the libCacheSim revision, policy variant, ghost sizing, promotion threshold and tiny-capacity rounding in the benchmark manifest. Record auxiliary memory for each baseline. | Hand-worked cases cover all visited, hand wrap, ghost hit, counter saturation and capacity one. Compare misses on randomized trace prefixes against pinned libCacheSim wherever configurations coincide. Resolve discrepancies before search. [libCacheSim](https://github.com/1a1a11a/libCacheSim) |
| C.5. Harness sanity — PASSED | Compare ScanGuard against reference baselines and the offline MIN oracle on mixed and pure-GET fixtures. | Baselines match independent reference miss counts; MIN oracle is active; ScanGuard beats LRU by at least 10% at mixed 5% and 15%, and regresses no more than 2% against SIEVE on each pure-GET capacity. This is a harness sanity gate, not a policy-discovery performance claim. |
| D. Constrain mutations — PASSED | Positively validate a candidate Rust AST with syn, splice validated source into a core-only no_std cdylib template and compile directly with rustc. Supply a 40â€“80 line seed. | Verify rejected syntax, dynamic loading, budget enforcement and correctness fixtures. Measure compilation against a 300 ms target. |
| E. Prepare public corpora — converter and split tooling verified; full real corpus pending | Pin a public libCacheSim/CloudPhysics sample for converter tests and independently sourced real workloads for evaluation. Publish exact fetch, checksum, decompress, normalize and split commands for each supported input. Record licenses, source identity, dropped events and adapter version. | Cross-check raw-to-normalized records and counts. Remove future-reference fields from oracleGeneral. Prove split isolation by source group and digest. A storage proxy alone cannot qualify a database-specific claim. [Format and sample documentation](https://github.com/1a1a11a/libCacheSim#traces) Â· [Public trace catalog](https://github.com/cacheMon/cache_dataset) |
| F. Integrate OpenEvolve — Tier 1 verified; Tier 2 pending | Implement evaluate(program_path), strict result validation, build caching, process isolation, resource limits and promotion rules. Tier 1 runs train miss counts with dense lookup, probe and allocation checks, regression gate and a coarse timeout. Tier 2 runs full CPU qualification only for a fixed top-K shortlist that passes validation. Support an offline local model endpoint plus a deterministic mutation fixture for CI. | One accepted and one rejected mutation run through the actual pinned OpenEvolve entry point. Verify rejected candidates never enter the breeding population, checkpoint winners or final selection. [Upstream evaluator interface](https://raw.githubusercontent.com/algorithmicsuperintelligence/openevolve/main/openevolve/evaluator.py) |
| G. Qualify and freeze | Publish clean-start commands, correctness report, laptop measurements and replay artifact hashes. Rehearse the locked workflow on a disposable corpus. Freeze one finalist and the decision rule before opening the real holdout. | Independent rerun reproduces counts and ranking. Report pass, fail or insufficient evidence against each performance target. |

B precedes C and D. C.5 follows C and precedes D. E can proceed after A and the reader contract. F requires C.5, D and a training manifest. G requires all earlier gates. If a contract changes, version it and invalidate dependent caches, fixtures and scores. If holdout results informed the change, retire that holdout from confirmatory use.

**Step G status (2026-12-04): tooling implemented; real discovery readiness blocked.** The verifier now has a resident-sized lookup shared by SIEVE and candidate replay, plus a thread-CPU benchmark command. A 100,000-request differential test across three seeds and all capacities matched dense miss counts with zero candidate hot-path allocations. Tier 2 pins one logical CPU, alternates 20 paired trials per Validation cell, requires at least 200 ms of measured CPU per sample, computes a fixed-seed one-sided 95% bootstrap upper bound on paired median ratio, and freezes source, binary, verifier, qualification, source manifest, split manifest, and shortlist digests. The disposable synthetic corpus completed a CPU-only freeze-and-holdout rehearsal with independent miss-count parity; the later added Validation regression gate correctly rejects that seed at 5% by eight misses above the 2% limit. The full five-VM CloudPhysics corpus is lineage isolated in `manifests/splits.toml`; exact 5% MIN headroom on Train and Validation is 8.47%, 9.05%, 22.29%, and 20.23% for w105, w86, w87, and w89 respectively. The real Train mock run rejected the seed because it exceeded the 2% per-cell miss regression budget on w87. The real locked holdout w103 was ingested and hashed for the manifest but never replayed. No real finalist is frozen; no real holdout result exists. These oracleGeneral captures are block-I/O proxies without read/write labels, so they do not establish database GET-SCAN performance.

## 3. Planned repository

```text
Cargo.toml                     Cargo.lock               rust-toolchain.toml
pyproject.toml                 uv.lock                  .python-version
README.md                      .gitignore
plans/phase-1.md
schemas/evaluation-v1.json     schemas/trace-manifest-v1.json
src/lib.rs                     src/main.rs
src/trace.rs                   src/replay.rs            src/report.rs
src/policy/mod.rs              src/policy/lru.rs        src/policy/sieve.rs
src/policy/s3fifo.rs           src/policy/candidate.rs
src/validator.rs               src/bin/policy-build.rs
policies/seed.rs               config/evolve.yaml
pipeline/synthetic.py          pipeline/ingest.py       pipeline/split.py
pipeline/evaluator.py          pipeline/qualify.py      pipeline/__init__.py
manifests/sources.toml         manifests/splits.toml
tests/replay.rs                tests/baselines.rs       tests/budgets.rs
tests/fixtures/                tests/test_pipeline.py
```

Keep trace payloads, models, build caches and generated reports outside version control. Store locked data under a separate runner identity. The evolution worker gets read-only training inputs and a private scratch directory.

## 4. Candidate boundary and five failure modes

1. **Reward hacking.** A syn-based positive AST whitelist admits bounded integer and boolean literals, wrapping and saturating arithmetic, bitwise operations, if/else, integer match, local let bindings and approved field access. Reject loops, recursion, unsafe, macros, use, closures, extern and all calls outside a short explicit whitelist. Validate source length, nesting, match arms and expression nodes. Only validated source enters a trusted no_std core-only C-ABI cdylib template exporting admit, on_hit, on_insert and victim_step. Invoke rustc --crate-type=cdylib -O --edition=2021 directly, then load the .so in the verifier. A no_std build alone does not sandbox arbitrary native code, so run compilation and replay in an unprivileged isolated worker with memory, CPU and filesystem limits. The engine owns residency, accounting and victim removal.
2. **Unbounded work or hidden state.** PageMeta is one u64 per resident. PolicyState is a fixed 64-byte struct with regs: [u64; 8], zeroed on initialization. AccessContext exposes ghost_hit, ghost_age_bucket in 0..=3, is_sequential, stride_run in 0..=255 and fill_ratio_pct in 0..=100. The host maintains a bounded ghost ring of at most capacity entries and computes sequence with a 32-entry direct-mapped stream tracker. No raw keys, timestamps, trace arrays, capacity constants, candidate heap allocation, loops or recursion reach the policy. A host-owned cursor probes one slot per victim_step and forcibly selects the sixteenth probed slot if no earlier step accepts. Both successful and unsuccessful probes count. The host may move a hit to queue head when on_hit requests promotion. Admit, hit and insert have fixed call counts. Reset PageMeta on slot reuse. State and ghost memory are reported separately from resident metadata. Canonical baselines retain their published traversal behavior.
3. **Single-trace overfitting.** Assign entire workload lineages (deployment, volume, capture and overlapping derivatives) to splits before slicing. For synthetic data, reserve parameter families as well as seeds. Target 60/20/20 by group, document actual counts, and fail corpus qualification when independent groups are insufficient. Train supplies evolutionary feedback. Validation selects among a predeclared shortlist once. Locked holdout is unavailable to both processes. Freeze the binary, manifest and threshold hashes before the one-shot holdout run.
4. **Slow or misleading evaluation.** Read and validate a trace once per verifier invocation, intern keys and replay dense IDs across policies and capacities. Dense membership uses O(U) host scratch for direct lookup and avoids hash growth on the hot path. Report this offline acceleration separately from resident storage and repeat CPU qualification using a preallocated resident-sized lookup backend shared by candidate and SIEVE. Differentially check both backends. Cache builds and deterministic baseline counts by complete source, compiler, flags, trace and manifest digests. Keep CPU measurements fresh. Run one qualification worker per measured core.
5. **Sim-to-real mismatch.** Measure interleaved, single-threaded block decisions. Real contention, pinned blocks, readahead, dirty-page writeback, variable RocksDB block sizes and kernel verifier acceptance require later integration experiments. Report primary DB measurements separately from synthetic and proxy measurements. Publish a porting table for each policy input, state field and primitive. In RocksDB, use per-cache fixed policy state and block-key predecessor state under the cache shard lock, plus a bounded ghost ring next to the shard metadata. In cache_ext, investigate per-CPU BPF array maps for PolicyState and last-folio index and a bounded BPF ghost map. CPU-local state changes semantics under migration, and cache_ext hook availability and key identity must be confirmed before claiming a 1:1 port. Map ghost_hit, ghost_age_bucket, is_sequential, stride_run and fill_ratio_pct explicitly for both targets. A missing hook is a recorded portability gap.

**Adversarial release fixtures.** Exercise an all-bypass mutant, stale slot metadata, a candidate that always advances, a malformed report with duplicate cells, a forged baseline hash, and a holdout path presented to the training runner. Verify the engine records every demand read before invoking the policy. Count allocations, reallocations and deallocations across the entire hot loop in an isolated test binary, including eviction and slot recycling. Independently bound parser, compile and run time, memory and output. Reap the process tree on timeout. Use an unprivileged network-isolated build/replay worker with a read-only toolchain and no credentials. Missing isolation or measurement facilities block qualification.

The 32-entry direct-mapped stream tracker contains 32 (last_key u64, run u8) entries and validity bits. It performs one lookup at index (key >> 4) & 31, increments the run when the stored key is the predecessor, and otherwise overwrites that slot. A collision or 16-key boundary resets the run. The offline verifier keeps this state on the replay stack. Porting requires a stable key namespace and state scope matching the cache scope.

| Input or state | RocksDB block-cache design | Linux cache_ext design to validate |
|---|---|---|
| 32 direct-mapped stream entries | Fixed fields per cache shard, updated under shard synchronization | Fixed BPF array value with 32 entries and validity bits, indexed once by (key >> 4) & 31. A per-CPU value changes behavior when a stream migrates CPUs, so parity requires shared or pinned execution scope. |
| is_sequential and stride_run | Compare the current block-key successor against the indexed entry; saturate run at 255 | Compare a stable folio index and namespace against the indexed predecessor if the hook exposes them. |
| PolicyState and PageMeta | Fixed shard scalar registers and one u64 per resident block | Fixed BPF map value for scalars and one u64 per managed folio, subject to hook verification. |
| ghost_hit and ghost_age_bucket | Bounded shard-local ghost ring and age computation | Bounded BPF map with explicit eviction order and age buckets if supported by available hooks. |
| fill_ratio_pct | Resident blocks divided by shard block capacity | Managed folios divided by configured block quota. |

## 5. Score and acceptance

For each trace and capacity cell, let B be the smaller of S3-FIFO and SIEVE miss counts and C the candidate count. All three have the same request denominator. Reject immediately when 100C > 102B using wide integer arithmetic. With B = 0 only C = 0 passes and the gain is defined as zero. Otherwise g = 1 âˆ’ C/B. LRU remains a reported comparator. Example: with B = 1,000, C = 1,020 passes the regression gate and C = 1,021 fails.

For eligible candidates use **fitness = 0.8 Ã— mean(g) + 0.2 Ã— min(g)**, weighting traces equally and the three capacities equally within each trace. The minimum term penalizes fragile specialists. Time is a separate hard gate so faster misses cannot buy a worse miss ratio. Report aggregate relative gains against each baseline individually. Require mean holdout gain against the stronger per-cell comparator of at least 10% for the discovery claim. A gain above 25% passes and warrants independent replication. Bootstrap whole workload groups for an uncertainty interval and disclose group count.

Tier 1 scores train miss counts only and applies the integer regression, allocation and probe gates with a coarse wall-clock timeout. Target under 1.5 seconds for compile plus replay per candidate and report measured distribution. Tier 2 applies the following CPU gate to the predeclared top-K after train and validation. For the CPU gate use release builds with identical compiler options, resident lookup, and exactly the same trace and capacity. Measure core-pinned single-thread CPU ns/request over replay only. Alternate candidate/SIEVE order in 20 paired trials after warm-up. Predeclare a one-sided 95% upper bootstrap bound on the paired median ratio per cell with a fixed resampling seed. Require every bound â‰¤1.2. Record raw pairs, machine, power mode and compiler. A noisy or missing measurement cannot qualify. Gate train miss counts before paying for timing. Report deterministic count-based fitness and timing eligibility separately.

Trusted JSON contains schema version, status, failure reason, trace/build/config digests, policy, requested and effective capacity, requests, hits, misses, bypasses, evictions, max probes, allocations, CPU samples and composite score. Reject unknown fields, duplicate keys, nonfinite values, incomplete matrices, inconsistent counters, failure exit codes and timeouts. Invalid runs have null fitness in the canonical report and use the pinned frameworkâ€™s failed-evaluation path. Verify population exclusion end to end.

## 6. Verification and first benchmark

These are the CLI contracts to implement. Run the synthetic path without model weights, credentials or public downloads once dependencies are installed.

```sh
uv sync --frozen
cargo fmt --check
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
uv run --frozen python -m unittest discover -s tests -p 'test_*.py'
uv run --frozen python -m pipeline.synthetic --seed 17 --requests 2000000 --out target/get-scan.bin
cargo run --locked --release --bin verifier -- baseline target/get-scan.bin
```

Benchmark the two-million-block fixture at each capacity and for each of the five reported policies, including the diagnostic Belady oracle. The throughput target is under one second **per in-memory policy/capacity replay** on the disclosed laptop. Also publish total time for the fifteen reported replay cells, file decode, setup, compile and end-to-end candidate evaluation, with median and p95 across repetitions. A result measured on another machine or only on LRU cannot establish laptop throughput for the full baseline set.

**Progress after the interleaved stream and MIN revision.** The 2,000,000-request mixed fixture has 300,000 scan reads (15%) in 6,000-page sweeps, with one GET after every four scan reads. Each sweep exceeds twice the 15% cache capacity of 2,940 pages. The 600-page core occupies 61.2% of the 5% cache, and the 2,200-page core plus warm set occupies 74.8% of the 15% cache. The 32-entry direct-mapped stream tracker records 238,347 scan bypasses at 5%, or 79.45% of scan requests; direct-map collisions and 16-key boundaries reset some runs. Independent SIEVE and S3-FIFO references match Rust exactly on 100,000 mixed requests at all three capacities. A small-sequence exhaustive test checks the Belady oracle against brute force.

| Workload | Capacity | MIN oracle | LRU | SIEVE | S3-FIFO | ScanGuard |
|---|---:|---:|---:|---:|---:|---:|
| Mixed GET-SCAN | 1% | 1,071,441 | 1,665,013 | 1,563,514 | 1,573,888 | 1,561,001 |
| Mixed GET-SCAN | 5% | 527,279 | 751,844 | 603,809 | 610,115 | 606,487 |
| Mixed GET-SCAN | 15% | 403,785 | 569,192 | 467,544 | 462,675 | 475,406 |
| Pure GET | 1% | 1,168,743 | 1,775,666 | 1,722,486 | 1,725,716 | 1,721,443 |
| Pure GET | 5% | 426,333 | 973,483 | 614,022 | 715,847 | 609,969 |
| Pure GET | 15% | 198,194 | 331,905 | 287,362 | 307,175 | 292,982 |

MIN leaves 12.67% and 12.73% theoretical headroom relative to the stronger of SIEVE and S3-FIFO at mixed 5% and 15%. Under the revised harness sanity gate, ScanGuard beats LRU by 19.33% and 16.48% at those capacities. Its worst pure-GET regression versus SIEVE is 1.96%, so Step C.5 PASSED. It still trails SIEVE and S3-FIFO on mixed traffic; that is not a discovery claim. Step D now validates four functions with a syn positive whitelist, compiles a no_std cdylib, loads it in verifier eval, and has passing syntax, probe, and end-to-end tests. The final seed rustc invocation measured 190.559 ms on this machine, below the 300 ms target. Allocation instrumentation, public ingestion, CPU qualification, and holdout remain pending.


**Step E/F progress (2026-12-04).** Pinned libCacheSim CloudPhysics CSV and oracleGeneral samples at revision 9fb64effd98517b3939f64b1da806be0ade518fa. The CSV converter processes 113,872 events, drops 66,898 SCSI writes, and emits 485,700 normalized page reads. The oracle converter processes 113,872 events and emits 1,182,153 page requests after stripping next_access_vtime; the source omits read/write semantics, so it is format evidence only. manifests/sources.toml records verified SHA-256 values. The synthetic-multi manifest has three independent Train groups, one Validation group, and one Locked Holdout group; split generation rejects cross-split group and raw/normalized digest reuse. OpenEvolve 0.4.1 is locked, and its actual evaluator dispatcher accepts a valid register-counter mutation and rejects an illegal loop mutation. The pinned population admission hook keeps the failed candidate out of the database and archive. Seed Tier 1 latency across the three Train traces with cached baselines and a forced fresh build was 0.349 seconds (baseline cache warm); the first run rebuilding baseline counts took 5.543 seconds. Full independent public workload qualification, Tier 2 CPU measurement, process isolation, and holdout opening remain pending.
