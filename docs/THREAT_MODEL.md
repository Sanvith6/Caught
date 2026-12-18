# Threat Model (`Caught-Oblivious v1.0.0`)

## Trust Assumptions
- Multi-tenant inference runs inside a single trusted vLLM V1 `EngineCore` process on trusted host OS/CUDA hardware.
- Tenant isolation identifiers arrive via vLLM `cache_salt` (mapped to `u64` hashes; raw strings and prompts are never logged).
- Honest and adversarial tenants share GPU KV block capacity (`total_blocks`) without physical hardware partitioning of every HBM cache bank.

## Security Boundary Matrix

| Threat / Vector | Status | Mechanism & Guarantee | Verification |
| :--- | :---: | :--- | :--- |
| Cross-tenant `Prime+Probe` eviction channel under `cache_salt` | **In Scope & Mitigated** | Per-tenant `LeasePlane` buckets + Branch 1–3 intra-epoch isolation; adaptive `Deep` / `Shadow` probing cannot evict neighbors during normal operation (`delta_sync_4b=0`). | Live RTX 3050 Test 4B (`GT_R2_post=0.000`, `MI_mm=0.085`, `5-Cls%=23.3%`) |
| Fast reverse / shuffled `Prime+Probe` sweeps | **In Scope & Mitigated** | Sentinel Track 1 (`mirror_sweep` with `min_track1_reprobes >= 6`) locks attacker into a fixed sandbox lease (`lock_round <= 2`). | `test_sprint4_sentinel.py`, Attacks 1A/1B, Live Test 4B |
| Unhashed tail or forward-only full-block suffix-mutating probes | **In Scope & Mitigated** | Sentinel Track 2 & Track 3 (`evicted_root_sweep` via block-0 root history) catch probes even when `terminal_block_hash` mutates on every request. | `test_sprint5_5_redteam.py` (Attack 1C: `Locked=True`, `R2_post=0.000`) |
| Stealth slow-drip averaging below Sentinel thresholds | **In Scope & Mitigated** | Exogenous DP-epoch noise (`epsilon`, randomized/wall-clock epochs) + cumulative privacy budget ceiling (`max_total_epsilon`) freeze elastic rebalances (`R2_post_freeze=0.000`). | `test_sprint5_5_redteam.py` (Attack 2B: `frozen_epochs=22`, `R2_all=0.000`) |
| N-tenant Sybil account overcommitment | **In Scope & Mitigated** | Proportional floor scaling (`dp_epoch.rs` + `cap_leases_to` on registration) guarantees `sum(leases) <= elastic_capacity`. | Rust unit tests (`8/8`) + Attack 3 (`max_sum_leases=208 <= 208`) |
| Overcommitted honest background false locks | **In Scope & Mitigated** | `min_track1_reprobes >= 6` cleanly separates small rotating honest working sets from spy probe banks. | Live RTX 3050 Test 4B (`0/4` honest false-locks, `27.40%` hit%) |
| Plugin/config corruption or vLLM signature drift | **In Scope & Mitigated** | Fail-closed boundary catches exceptions, disables plugin hooks, increments `fail_closed_fallbacks`, and delegates to Stock LRU (`0` dropped requests). | `test_sprint6_fail_closed.py` (`4/4` PASS) |
| PII / prompt leakage in telemetry or Prometheus metrics | **In Scope & Mitigated** | Strictly aggregated counts and truncated hex tenant hashes; `caught_oblivious_*` metric prefix survives `unregister_vllm_metrics()`. | `test_sprint7_observability.py` (`5/5` PASS) |
| Burst in-flight concurrency exceeding `scratch_reserve` | **Graceful Degradation** | Branch 4 safety valve (`emergency_cross_evictions`) borrows free blocks instead of panicking/crashing when `virgin_q == 0` (`32/32` bit-exact in Test 4A); mitigated by operator VRAM/concurrency sizing. | Live RTX 3050 Test 4A (`32/32`, `0` crashes) |
| Physical hardware side channels (GPU power, EM, PCIe, Spectre) | **Out of Scope** | Co-resident physical/microarchitectural channels below the KV block allocator layer are out of scope. | — |
| Compromised host OS / root / container breakout | **Out of Scope** | Assumes host OS kernel, CUDA driver, and vLLM worker process isolation are intact. | — |
| Model-weight extraction, prompt injection, jailbreaks | **Out of Scope** | Application/safety alignment layers outside KV allocator timing. | — |
| Intentional single-tenant OOM exceeding physical VRAM | **Out of Scope** | Subject to vLLM admission control (`--max-num-seqs`, `--max-model-len`). | — |
