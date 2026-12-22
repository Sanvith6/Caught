//! Deterministic differential fuzzer for `EvictionPolicy`, `FailClosedPolicy`, and `CaughtObliviousPolicy`.

use std::collections::{HashMap, HashSet};

use caught_eviction_trait::{
    BlockId, BlockKey, EvictionError, EvictionPolicy, FailClosedPolicy, PolicyMetricsSnapshot,
    StockLruPolicy, TenantHash,
};
use caught_kv_pyo3::CaughtObliviousPolicy;

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper.max(1)
    }
}

fn check_invariants(
    name: &str,
    pool_size: usize,
    m: PolicyMetricsSnapshot,
    held: &HashMap<u32, (TenantHash, BlockKey)>,
) {
    assert_eq!(
        m.active_blocks + m.virgin_blocks + m.cached_blocks,
        pool_size,
        "{name}: conservation broken ({m:?}) expected {pool_size}"
    );
    assert_eq!(
        m.active_blocks,
        held.len(),
        "{name}: active_blocks mismatch {} != {}",
        m.active_blocks,
        held.len()
    );
    for &bid in held.keys() {
        assert!((bid as usize) < pool_size, "{name}: out-of-range block {bid}");
    }
}

fn run_fuzz(seed: u64, pool_size: usize, ops: usize) {
    let scratch = if pool_size == 256 { 48 } else { 384 };
    let kv_min = if pool_size == 256 { 48 } else { 192 };
    let kv_max = if pool_size == 256 { 159 } else { 1024 };

    let mut caught = FailClosedPolicy::new(
        CaughtObliviousPolicy::new(pool_size, scratch, kv_min, kv_max, seed),
        pool_size,
    );
    let mut stock = StockLruPolicy::new(pool_size);

    let mut c_held: HashMap<u32, (TenantHash, BlockKey)> = HashMap::new();
    let mut c_ids: Vec<u32> = Vec::new();
    let mut s_held: HashMap<u32, (TenantHash, BlockKey)> = HashMap::new();
    let mut s_ids: Vec<u32> = Vec::new();

    let mut rng = Rng(seed);
    let mut now_ms = 0u64;
    let tenants = [1u64, 2, 3, 4, 5, 6]; // 1..=4 honest, 5 victim, 6 spy

    for step in 0..ops {
        let tid = TenantHash(tenants[rng.range(tenants.len())]);
        let choice = rng.range(100);
        // Mixed reuse keys for honest tenants, unique keys for victim/spy bursts
        let key = if tid.0 <= 4 {
            BlockKey(tid.0 * 1000 + rng.range(24) as u64 + 1)
        } else {
            BlockKey(100_000 + step as u64)
        };

        if choice < 48 {
            // Allocate
            if c_held.len() < pool_size {
                if let Ok(bid) = caught.on_allocate(tid, key) {
                    assert!(
                        c_held.insert(bid.0, (tid, key)).is_none(),
                        "caught double-alloc bid={} seed={seed} step={step}",
                        bid.0
                    );
                    c_ids.push(bid.0);
                }
            }
            if s_held.len() < pool_size {
                if let Ok(bid) = stock.on_allocate(tid, key) {
                    assert!(
                        s_held.insert(bid.0, (tid, key)).is_none(),
                        "stock double-alloc bid={} seed={seed} step={step}",
                        bid.0
                    );
                    s_ids.push(bid.0);
                }
            }
        } else if choice < 62 {
            // Touch
            if !c_ids.is_empty() {
                let id = c_ids[rng.range(c_ids.len())];
                let _ = caught.on_touch(tid, BlockId(id));
            }
            if !s_ids.is_empty() {
                let id = s_ids[rng.range(s_ids.len())];
                let _ = stock.on_touch(tid, BlockId(id));
            }
        } else if choice < 94 {
            // Free (cacheable 80%, unhashed/non-cacheable 20%)
            let cacheable = rng.range(10) < 8;
            if !c_ids.is_empty() {
                let idx = rng.range(c_ids.len());
                let id = c_ids.swap_remove(idx);
                if let Some((owner, _)) = c_held.remove(&id) {
                    caught.on_free(owner, BlockId(id), cacheable).unwrap();
                }
            }
            if !s_ids.is_empty() {
                let idx = rng.range(s_ids.len());
                let id = s_ids.swap_remove(idx);
                if let Some((owner, _)) = s_held.remove(&id) {
                    stock.on_free(owner, BlockId(id), cacheable).unwrap();
                }
            }
        } else {
            // Exogenous clock tick
            now_ms += 600;
            caught.tick_epoch(now_ms);
            stock.tick_epoch(now_ms);
        }

        // Hard invariant checks AFTER EVERY SINGLE OPERATION
        check_invariants("caught", pool_size, caught.metrics(), &c_held);
        check_invariants("stock", pool_size, stock.metrics(), &s_held);
        assert!(!caught.is_poisoned(), "caught unexpectedly poisoned at seed={seed} step={step}");
    }

    // Verify no duplicate BlockIds remain anywhere
    let unique_c: HashSet<u32> = c_ids.iter().copied().collect();
    assert_eq!(unique_c.len(), c_ids.len());
    let unique_s: HashSet<u32> = s_ids.iter().copied().collect();
    assert_eq!(unique_s.len(), s_ids.len());
}

#[test]
fn diff_fuzz_256_and_2048_blocks_60k_ops() {
    for &pool_size in &[256usize, 2048usize] {
        for &seed in &[42u64, 1337u64, 202612u64] {
            run_fuzz(seed, pool_size, 10_000);
        }
    }
}

#[test]
fn parity_sentinel_lock_and_burst_safety() {
    let mut pol = CaughtObliviousPolicy::new(256, 48, 48, 159, 2026);
    // Prime + mirror-sweep spy triggers Sentinel lock
    let spy = TenantHash(99);
    for r in 0..4u64 {
        for m in 0..14u64 {
            let root = BlockKey(5000 + m);
            let term = BlockKey(9000 + m);
            pol.observe_request_boundary(spy, root, term, 15, r > 0, 0, r > 0);
        }
        for m in (0..14u64).rev() {
            let root = BlockKey(5000 + m);
            let term = BlockKey(9000 + m);
            pol.observe_request_boundary(spy, root, term, 15, true, 0, true);
        }
    }
    assert!(pol.is_tenant_locked(spy), "Expected spy tenant locked by Sentinel");
    assert_eq!(pol.metrics().locked_tenants, 1);

    // Extreme burst overcommit (205 > 48 scratch_reserve) stays conserved without panic
    let mut burst = FailClosedPolicy::new(CaughtObliviousPolicy::new(256, 48, 48, 159, 42), 256);
    let mut held = Vec::new();
    for i in 0..205u64 {
        let tid = TenantHash((i % 8) + 1);
        let bid = burst.on_allocate(tid, BlockKey(10_000 + i)).unwrap();
        held.push((tid, bid));
    }
    let m = burst.metrics();
    assert_eq!(m.active_blocks + m.virgin_blocks + m.cached_blocks, 256);
    assert_eq!(m.active_blocks, 205);
    for (tid, bid) in held {
        burst.on_free(tid, bid, true).unwrap();
    }
    assert_eq!(burst.metrics().active_blocks, 0);
}

#[test]
fn fault_injection_panicking_policy_poisons_cleanly() {
    struct Bomb(StockLruPolicy, usize);
    impl EvictionPolicy for Bomb {
        fn on_allocate(&mut self, t: TenantHash, k: BlockKey) -> Result<BlockId, EvictionError> {
            self.1 += 1;
            if self.1 == 5 {
                panic!("boom");
            }
            self.0.on_allocate(t, k)
        }
        fn on_touch(&mut self, t: TenantHash, b: BlockId) -> Result<(), EvictionError> {
            self.0.on_touch(t, b)
        }
        fn on_free(&mut self, t: TenantHash, b: BlockId, c: bool) -> Result<(), EvictionError> {
            self.0.on_free(t, b, c)
        }
        fn select_eviction_victim(&mut self, t: TenantHash) -> Result<BlockId, EvictionError> {
            self.0.select_eviction_victim(t)
        }
        fn tick_epoch(&mut self, ms: u64) {
            self.0.tick_epoch(ms);
        }
        fn metrics(&self) -> PolicyMetricsSnapshot {
            self.0.metrics()
        }
    }

    let mut g = FailClosedPolicy::new(Bomb(StockLruPolicy::new(16), 0), 16);
    let mut held = Vec::new();
    for i in 0..8u64 {
        held.push(g.on_allocate(TenantHash(1), BlockKey(i + 1)).unwrap());
    }
    assert!(g.is_poisoned());
    assert!(g.metrics().poisoned);
    assert_eq!(g.live_active_count(), 8);
    let m = g.metrics();
    assert_eq!(m.active_blocks + m.virgin_blocks + m.cached_blocks, 16);
    for b in held {
        g.on_free(TenantHash(1), b, true).unwrap();
    }
    assert_eq!(g.metrics().active_blocks, 0);
}
