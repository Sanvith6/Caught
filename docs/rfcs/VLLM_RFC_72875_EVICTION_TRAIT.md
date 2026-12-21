# RFC Proposal: Native Rust `EvictionPolicy` Trait & Poisoned-Core Guard (vLLM RFC #72875 Alignment)

- **Status:** Draft (`v2.0.0-alpha1`, branch `feat/v2.0-sprint12`)
- **Crates:** `crates/caught-eviction-trait` (zero-dependency pure Rust), `crates/caught-kv-pyo3` (`CaughtObliviousPolicy`, `RustTraitPolicy`)
- **Related Upstream Discussions:** vLLM Rust KV Cache (`RFC #72875`), Hybrid KV Multi-Group Layouts (`RFC #75715`), Byte-Budgeted / Variable-Size Caching (`RFC #64401`, `RFC #74727`)

---

## 1. Motivation: Why `cache_salt` Alone Leaks

vLLM's `cache_salt` isolates *reads* across tenants by salting block hashes, preventing Tenant B from hitting Tenant A's cached prefix blocks. However, all tenants still share a **single global eviction queue** (`FreeKVCacheBlockQueue`). Because eviction order is observable through prefix-cache hit/miss timing (`Prime+Probe`), a co-resident attacker can infer a victim's prompt length / KV-block footprint across repeated turns.

Measured live on stock vLLM V1 with `cache_salt` enabled:

| Hardware / Model | Pool Size | `R²` (`GT_R2_post`) | `MI_mm` (bits) | 5-Class Accuracy |
| --- | ---: | ---: | ---: | ---: |
| RTX 3050 4 GB (`Qwen2.5-1.5B-Instruct-AWQ`) | 256 blocks | `0.995` (`1.000`) | `2.208` | `100.0%` |
| NVIDIA L4 24 GB (`Qwen2.5-7B-Instruct` BF16) | 2,048 blocks | `0.991`–`1.000` | `2.208` | `100.0%` |

Caught's `v1.1.0` Python `BlockPool` hooks close this channel on current Python-managed V1 pools (`GT_R2_post = 0.000`), but moving the KV cache pool into native Rust (`_rust_kv_cache`, RFC #72875) removes Python from the hot allocation/eviction path. Upstream needs a narrow, pure-Rust trait interface so isolation policies remain pluggable without forking core engine code.

---

## 2. Proposed Pure-Rust Interface (`caught-eviction-trait`)

The crate `crates/caught-eviction-trait` has **zero dependencies** (no PyO3, no async runtime, no allocator extensions) and defines:

- Strongly typed IDs: `BlockId(u32)`, `TenantHash(u64)`, `BlockKey(u64)`, `GroupId(u16)`
- Error enum: `EvictionError { OutOfBlocks, InvalidBlock, PoisonedCore, InvariantViolation }`
- Snapshot struct: `PolicyMetricsSnapshot` (`active_blocks`, `virgin_blocks`, `cached_blocks`, `evictions_total`, `cross_tenant_evictions`, `emergency_borrows`, `locked_tenants`, `dp_epochs_total`, `poisoned`)

### Core 6-Method Trait

```rust
pub trait EvictionPolicy {
    fn on_allocate(&mut self, tenant: TenantHash, key: BlockKey) -> Result<BlockId, EvictionError>;
    fn on_touch(&mut self, tenant: TenantHash, block_id: BlockId) -> Result<(), EvictionError>;
    fn on_free(
        &mut self,
        tenant: TenantHash,
        block_id: BlockId,
        cacheable: bool,
    ) -> Result<(), EvictionError>;
    fn select_eviction_victim(&mut self, tenant: TenantHash) -> Result<BlockId, EvictionError>;
    fn tick_epoch(&mut self, now_ms: u64);
    fn metrics(&self) -> PolicyMetricsSnapshot;

    fn pool_size(&self) -> usize {
        let m = self.metrics();
        m.active_blocks + m.virgin_blocks + m.cached_blocks
    }
}
```

### Reference Implementations

1. **`StockLruPolicy`**: O(1) doubly-linked-list global LRU baseline matching stock `FreeKVCacheBlockQueue` semantics, plus deterministic `resync_from_active(&[(BlockId, TenantHash, BlockKey)])` for fail-closed recovery.
2. **`CaughtObliviousPolicy`** (in `crates/caught-kv-pyo3/src/trait_adapter.rs`): Wraps the existing validated `LeasePlane`, `DpEpochController`, and `Sentinel` modules verbatim—zero changes to the DP-KV, lease, or Sentinel math.

---

## 3. Poisoned-Core Fail-Closed Guard (`FailClosedPolicy<P>`)

Production inference servers must never crash or drop in-flight requests if a pluggable policy panics or breaks block conservation. `FailClosedPolicy<P: EvictionPolicy>` wraps any policy with:

1. **`std::panic::catch_unwind`** around every mutating trait call.
2. **Post-call conservation assertion**: `active_blocks + virgin_blocks + cached_blocks == pool_size`.
3. **Permanent latch + live ownership resync**: On any panic or invariant failure, `poisoned` latches to `true`, all live active blocks tracked in `shadow_active` are re-registered into `StockLruPolicy` via `resync_from_active`, and serving continues without dropping active requests.

Fault injection is verified in both Rust (`caught-eviction-trait` unit tests, `diff_fuzz.rs`) and Python (`RustTraitPolicy.trigger_poison()` in `tests/test_sprint12_rust_trait.py`).

---

## 4. Verification & Microbenchmark Evidence

### Differential Fuzzer (`crates/caught-kv-pyo3/tests/diff_fuzz.rs`)

- **60,000 randomized operations** (`seeds = [42, 1337, 202612]`, `pool_sizes = [256, 2048]`, `10,000` ops each) asserting `active + virgin + cached == pool_size`, exact `active_blocks` parity, zero double-allocations, and zero unexpected poisons after every op.
- **Note:** During Sprint 12 bring-up, the fuzzer immediately caught an ephemeral-scratch accounting omission at `seed=42, step=583` (`active_count` in `CaughtObliviousPolicy::metrics()`), verifying that `FailClosedPolicy` latches on real conservation drift.
- **Parity & fault tests:** `parity_sentinel_lock_and_burst_safety` (mirror-sweep spy lock + 205-block burst overcommit on 256-block pool) and `fault_injection_panicking_policy_poisons_cleanly`.

### Release Microbenchmark (`docs/benchmarks/sprint12_rust_trait_microbench.json`)

Measured over `100,000` steady-state cycles (`200,000` primary allocate/free ops, 75% cached / 25% active) with `cargo run --release --example trait_microbench --no-default-features`:

| Pool Size | Cycles | `StockLruPolicy` (ns/op) | `FailClosedPolicy<CaughtObliviousPolicy>` (ns/op) | Overhead Ratio | Added Latency (ns/op) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 100,000 | `33.50` | `200.99` | `6.00x` | `+167.49 ns` |
| 2,048 | 100,000 | `58.91` | `159.82` | `2.71x` | `+100.91 ns` |

Even with `catch_unwind`, `shadow_active` tracking, and post-call conservation checks on every call, absolute overhead is ~101–167 ns/op (<0.2 μs), orders of magnitude smaller than millisecond-scale GPU prefill.

---

## 5. Roadmap: Sprint 13 Notes (`RFC #75715`, `RFC #74727`, `RFC #64401`)

- **`GroupId` multi-group KV layouts (RFC #75715):** `GroupId(u16)` is reserved in `caught-eviction-trait` so hybrid attention/SSM/MLA pools can maintain per-group eviction queues without breaking the trait signature.
- **Byte-budgeted / variable-size admission (RFC #64401, RFC #74727):** Extend `EvictionPolicy` with an optional defaulted `on_allocate_bytes` / `byte_budget` hook for quantized/compressed KV pools while preserving backwards compatibility with fixed-block pools.
- **Zero-copy upstream wiring:** Once vLLM exposes a Rust trait hook behind `_rust_kv_cache`, `CaughtObliviousPolicy` can plug in directly with zero PyO3 boundary crossings per block.
