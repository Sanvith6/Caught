//! Pure-Rust nanosecond overhead microbenchmark (`StockLruPolicy` vs `FailClosedPolicy<CaughtObliviousPolicy>`).

use std::hint::black_box;
use std::time::Instant;

use caught_eviction_trait::{BlockKey, EvictionPolicy, FailClosedPolicy, StockLruPolicy, TenantHash};
use caught_kv_pyo3::CaughtObliviousPolicy;

const CYCLES: usize = 100_000;

fn bench_policy<P: EvictionPolicy>(mut pol: P, pool_size: usize) -> f64 {
    let mut active = Vec::with_capacity(pool_size);
    // Warm pool to steady state (75% cached, 25% active)
    for i in 0..pool_size {
        let tid = TenantHash((i % 6) as u64 + 1);
        let b = pol.on_allocate(tid, BlockKey(i as u64 + 1)).unwrap();
        active.push((tid, b));
    }
    let split = pool_size * 3 / 4;
    for (tid, b) in active.drain(..split) {
        pol.on_free(tid, b, true).unwrap();
    }

    let start = Instant::now();
    for step in 0..CYCLES {
        let tid = TenantHash((step % 6) as u64 + 1);
        let key = BlockKey(100_000 + step as u64);
        let bid = black_box(pol.on_allocate(tid, key).unwrap());
        let slot = step % active.len();
        let (old_tid, old_bid) = active[slot];
        pol.on_free(old_tid, old_bid, true).unwrap();
        active[slot] = (tid, bid);
        if step % 2048 == 0 {
            pol.tick_epoch((step as u64) * 2);
        }
    }
    let elapsed_ns = start.elapsed().as_nanos() as f64;
    // 2 primary ops per cycle (allocate + free) + occasional evict/epoch
    elapsed_ns / (CYCLES as f64 * 2.0)
}

fn main() {
    let mut entries = Vec::new();
    for &pool_size in &[256usize, 2048usize] {
        let scratch = if pool_size == 256 { 48 } else { 384 };
        let kv_min = if pool_size == 256 { 48 } else { 192 };
        let kv_max = if pool_size == 256 { 159 } else { 1024 };
        let stock_ns = bench_policy(StockLruPolicy::new(pool_size), pool_size);
        let caught_ns = bench_policy(
            FailClosedPolicy::new(
                CaughtObliviousPolicy::new(pool_size, scratch, kv_min, kv_max, 2026),
                pool_size,
            ),
            pool_size,
        );
        let ratio = caught_ns / stock_ns.max(1e-9);
        entries.push(format!(
            "    {{\n      \"pool_size\": {pool_size},\n      \"cycles\": {CYCLES},\n      \"stock_lru_ns_per_op\": {stock_ns:.2},\n      \"caught_guarded_ns_per_op\": {caught_ns:.2},\n      \"overhead_ratio\": {ratio:.2}\n    }}"
        ));
    }
    println!("{{\n  \"benchmark\": \"trait_microbench\",\n  \"results\": [\n{}\n  ]\n}}", entries.join(",\n"));
}
