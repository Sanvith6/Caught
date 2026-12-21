//! Pure-Rust `EvictionPolicy` implementation wrapping frozen `lease.rs`, `dp_epoch.rs`, `sentinel.rs`.
//!
//! Zero edits to the validated DP-KV, lease, or Sentinel math — this adapter exposes
//! `CaughtObliviousPolicy` and the PyO3 `RustTraitPolicy` binding backed by `FailClosedPolicy`.

use std::collections::{HashMap, HashSet};

use caught_eviction_trait::{
    BlockId, BlockKey, EvictionError, EvictionPolicy, FailClosedPolicy, PolicyMetricsSnapshot,
    TenantHash,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::dp_epoch::{DpEpochController, DpLeaseConfig};
use crate::lease::{LeaseMode, LeasePlane};
use crate::sentinel::{Sentinel, SentinelConfig};

#[derive(Clone, Copy, Debug)]
struct BlockMeta {
    owner: TenantHash,
    key: BlockKey,
    active: bool,
    cached: bool,
}

/// Pure-Rust `EvictionPolicy` wrapper around `LeasePlane`, `DpEpochController`, and `Sentinel`.
pub struct CaughtObliviousPolicy {
    pool_size: usize,
    elastic_cap: usize,
    kv_min: usize,
    kv_max: usize,
    epoch_ms: u64,
    last_epoch_ms: Option<u64>,
    op_counter: u64,
    evictions_total: u64,
    active_count: usize,
    pub lease: LeasePlane,
    pub dp: DpEpochController,
    pub sentinel: Sentinel,
    pub locked_tenants: HashSet<u64>,
    blocks: Vec<BlockMeta>,
    key_to_block: HashMap<(TenantHash, BlockKey), u32>,
}

impl CaughtObliviousPolicy {
    pub fn new(pool_size: usize, scratch_reserve: usize, kv_min: usize, kv_max: usize, seed: u64) -> Self {
        let init_ids: Vec<usize> = (0..pool_size).collect();
        let elastic_cap = pool_size.saturating_sub(scratch_reserve);
        let mut lease = LeasePlane::new(&init_ids, pool_size, LeaseMode::StrictLease);
        lease.scratch_reserve = scratch_reserve;
        lease.default_lease_limit = kv_min.max(1);
        let dp_cfg = DpLeaseConfig {
            epoch_min_ops: 1,
            epoch_max_ops: 1,
            epsilon_per_epoch: 0.50,
            max_total_epsilon: 60.0,
            delta_max: 1.0,
            lease_quantum: 8,
            max_step_delta: 128,
            decoy_drop_prob: 0.15,
            scratch_reserve,
            noise_floor: 2.0,
            epoch_vote_cap: 6.0,
            exogenous_clock_only: true,
            dormant_after_epochs: 2,
            disable_dp_noise: false,
            rng_seed: seed,
        };
        let dp = DpEpochController::new(dp_cfg);
        let sentinel = Sentinel::new(SentinelConfig::default());
        Self {
            pool_size,
            elastic_cap,
            kv_min,
            kv_max,
            epoch_ms: 550,
            last_epoch_ms: None,
            op_counter: 0,
            evictions_total: 0,
            active_count: 0,
            lease,
            dp,
            sentinel,
            locked_tenants: HashSet::new(),
            blocks: vec![
                BlockMeta {
                    owner: TenantHash(0),
                    key: BlockKey(0),
                    active: false,
                    cached: false,
                };
                pool_size
            ],
            key_to_block: HashMap::new(),
        }
    }

    pub fn is_tenant_locked(&self, tenant: TenantHash) -> bool {
        self.locked_tenants.contains(&tenant.0)
    }

    pub fn lock_tenant_sandbox(&mut self, tenant: TenantHash) {
        if tenant.0 == 0 || self.locked_tenants.contains(&tenant.0) {
            return;
        }
        self.locked_tenants.insert(tenant.0);
        if let Some(tl) = self.lease.tenants.get_mut(&tenant.0) {
            tl.lease_limit = self.kv_min.min(self.elastic_cap);
        }
        let r = self.dp.rng.next_u64();
        self.lease.eager_enforce_lease(tenant.0, r);
        self.drain_demotions();
    }

    #[inline]
    fn ensure_registered(&mut self, tenant: TenantHash) {
        if tenant.0 == 0 || self.lease.tenants.contains_key(&tenant.0) {
            return;
        }
        let n = self.lease.tenants.len() + 1;
        let fair = (self.elastic_cap / n).max(1);
        let lim = fair.min(self.kv_min.max(1));
        self.lease.set_tenant_policy(tenant.0, self.kv_min, self.kv_max, 0, lim);
        self.lease.cap_leases_to(self.elastic_cap);
    }

    #[inline]
    fn drain_demotions(&mut self) {
        let evicted = std::mem::take(&mut self.lease.pending_hash_evictions);
        for bid in evicted {
            if bid < self.pool_size {
                let b = &mut self.blocks[bid];
                if b.cached && !b.active {
                    if b.key.0 != 0 {
                        self.key_to_block.remove(&(b.owner, b.key));
                    }
                    b.cached = false;
                    b.owner = TenantHash(0);
                    b.key = BlockKey(0);
                    self.evictions_total += 1;
                }
            }
        }
    }

    /// Observe a request boundary against the frozen dual-track `Sentinel`.
    pub fn observe_request_boundary(
        &mut self,
        tenant: TenantHash,
        root_key: BlockKey,
        terminal_key: BlockKey,
        prompt_blocks: u32,
        had_miss: bool,
        first_miss_idx: usize,
        hit_ghost: bool,
    ) -> bool {
        self.op_counter += 1;
        let grace = self.dp.expansion_grace_epochs.get(&tenant.0).copied().unwrap_or(0);
        let newly_locked = self.sentinel.observe_request(
            tenant.0,
            root_key.0,
            terminal_key.0,
            prompt_blocks,
            had_miss,
            first_miss_idx,
            hit_ghost,
            grace,
            self.op_counter,
        );
        if newly_locked {
            self.lock_tenant_sandbox(tenant);
        }
        newly_locked
    }

    #[inline]
    fn run_epoch(&mut self) {
        let _ = self
            .dp
            .advance_epoch_clock(1, &mut self.lease, self.elastic_cap, &self.locked_tenants);
        self.drain_demotions();
        let tids: Vec<u64> = self.lease.tenants.keys().copied().collect();
        for tid in tids {
            let in_grace = self.dp.expansion_grace_epochs.get(&tid).copied().unwrap_or(0) > 0;
            if self.sentinel.evaluate_epoch_track2(tid, in_grace, self.op_counter) {
                self.lock_tenant_sandbox(TenantHash(tid));
            }
        }
    }
}

impl EvictionPolicy for CaughtObliviousPolicy {
    fn on_allocate(&mut self, tenant: TenantHash, key: BlockKey) -> Result<BlockId, EvictionError> {
        self.ensure_registered(tenant);
        self.dp.record_demand(tenant.0, 1.0);
        if key.0 != 0 {
            if let Some(&bid) = self.key_to_block.get(&(tenant, key)) {
                let idx = bid as usize;
                if self.blocks[idx].cached && !self.blocks[idx].active {
                    self.lease.on_remove(idx, tenant.0);
                    self.blocks[idx].cached = false;
                    self.blocks[idx].active = true;
                    self.active_count += 1;
                    self.drain_demotions();
                    return Ok(BlockId(bid));
                }
            }
        }
        let bid = self
            .lease
            .popleft_strict(tenant.0, |_b, _pin| false)
            .ok_or(EvictionError::OutOfBlocks)?;
        if bid >= self.pool_size {
            return Err(EvictionError::InvalidBlock);
        }
        let b = &mut self.blocks[bid];
        if b.cached || b.key.0 != 0 {
            if b.key.0 != 0 {
                self.key_to_block.remove(&(b.owner, b.key));
            }
            self.evictions_total += 1;
        }
        b.owner = tenant;
        b.key = key;
        b.active = true;
        b.cached = false;
        self.active_count += 1;
        if key.0 != 0 {
            self.key_to_block.insert((tenant, key), bid as u32);
        }
        self.drain_demotions();
        Ok(BlockId(bid as u32))
    }

    fn on_touch(&mut self, tenant: TenantHash, block_id: BlockId) -> Result<(), EvictionError> {
        let idx = block_id.0 as usize;
        if idx >= self.pool_size {
            return Err(EvictionError::InvalidBlock);
        }
        let b = self.blocks[idx];
        if !b.active && !b.cached {
            return Err(EvictionError::InvalidBlock);
        }
        self.dp.record_demand(tenant.0, 0.25);
        Ok(())
    }

    fn on_free(
        &mut self,
        tenant: TenantHash,
        block_id: BlockId,
        cacheable: bool,
    ) -> Result<(), EvictionError> {
        let idx = block_id.0 as usize;
        if idx >= self.pool_size || !self.blocks[idx].active {
            return Err(EvictionError::InvalidBlock);
        }
        let old_key = self.blocks[idx].key;
        let old_owner = self.blocks[idx].owner;
        let is_unhashed = !cacheable || old_key.0 == 0;
        self.lease.on_append(idx, tenant.0, true, is_unhashed);
        let b = &mut self.blocks[idx];
        b.active = false;
        self.active_count = self.active_count.saturating_sub(1);
        if is_unhashed || self.lease.block_owner[idx] == 0 {
            if old_key.0 != 0 {
                self.key_to_block.remove(&(old_owner, old_key));
            }
            b.cached = false;
            b.owner = TenantHash(0);
            b.key = BlockKey(0);
        } else {
            b.cached = true;
        }
        self.drain_demotions();
        Ok(())
    }

    fn select_eviction_victim(&mut self, tenant: TenantHash) -> Result<BlockId, EvictionError> {
        self.ensure_registered(tenant);
        let bid = self
            .lease
            .popleft_strict(tenant.0, |_b, _pin| false)
            .ok_or(EvictionError::OutOfBlocks)?;
        self.lease.on_append(bid, 0, true, true);
        if bid < self.pool_size {
            let b = &mut self.blocks[bid];
            if b.key.0 != 0 {
                self.key_to_block.remove(&(b.owner, b.key));
            }
            b.active = false;
            b.cached = false;
            b.owner = TenantHash(0);
            b.key = BlockKey(0);
            self.evictions_total += 1;
        }
        self.drain_demotions();
        Ok(BlockId(bid as u32))
    }

    fn tick_epoch(&mut self, now_ms: u64) {
        let should_tick = match self.last_epoch_ms {
            None => {
                self.last_epoch_ms = Some(now_ms);
                true
            }
            Some(prev) => now_ms.saturating_sub(prev) >= self.epoch_ms,
        };
        if should_tick {
            self.last_epoch_ms = Some(now_ms);
            self.run_epoch();
        }
    }

    fn metrics(&self) -> PolicyMetricsSnapshot {
        let active_blocks = self.active_count;
        let cached_blocks: usize = self.lease.free_buckets.values().map(|q| q.len()).sum();
        let virgin_blocks = self.lease.virgin_q.len();
        PolicyMetricsSnapshot {
            active_blocks,
            virgin_blocks,
            cached_blocks,
            evictions_total: self.evictions_total,
            cross_tenant_evictions: self.lease.sync_cross_tenant_evictions as u64,
            emergency_borrows: self.lease.emergency_cross_evictions as u64,
            locked_tenants: self.locked_tenants.len(),
            dp_epochs_total: self.dp.epochs_completed as u64,
            poisoned: false,
        }
    }

    fn pool_size(&self) -> usize {
        self.pool_size
    }
}

/// PyO3 binding exposing `FailClosedPolicy<CaughtObliviousPolicy>` to Python and future adapters.
#[pyclass(unsendable)]
pub struct RustTraitPolicy {
    inner: FailClosedPolicy<CaughtObliviousPolicy>,
}

#[pymethods]
impl RustTraitPolicy {
    #[new]
    #[pyo3(signature = (pool_size=256, scratch_reserve=48, kv_min=48, kv_max=159, seed=2026))]
    pub fn new(
        pool_size: usize,
        scratch_reserve: usize,
        kv_min: usize,
        kv_max: usize,
        seed: u64,
    ) -> Self {
        let primary = CaughtObliviousPolicy::new(pool_size, scratch_reserve, kv_min, kv_max, seed);
        Self {
            inner: FailClosedPolicy::new(primary, pool_size),
        }
    }

    pub fn on_allocate(&mut self, tenant: u64, key: u64) -> PyResult<u32> {
        self.inner
            .on_allocate(TenantHash(tenant), BlockKey(key))
            .map(|b| b.0)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e:?}")))
    }

    pub fn on_touch(&mut self, tenant: u64, block_id: u32) -> PyResult<()> {
        self.inner
            .on_touch(TenantHash(tenant), BlockId(block_id))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e:?}")))
    }

    #[pyo3(signature = (tenant, block_id, cacheable=true))]
    pub fn on_free(&mut self, tenant: u64, block_id: u32, cacheable: bool) -> PyResult<()> {
        self.inner
            .on_free(TenantHash(tenant), BlockId(block_id), cacheable)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e:?}")))
    }

    pub fn select_eviction_victim(&mut self, tenant: u64) -> PyResult<u32> {
        self.inner
            .select_eviction_victim(TenantHash(tenant))
            .map(|b| b.0)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e:?}")))
    }

    pub fn tick_epoch(&mut self, now_ms: u64) {
        self.inner.tick_epoch(now_ms);
    }

    pub fn trigger_poison(&mut self) {
        self.inner.trigger_poison();
    }

    pub fn is_poisoned(&self) -> bool {
        self.inner.is_poisoned()
    }

    pub fn metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = self.inner.metrics();
        let d = PyDict::new(py);
        d.set_item("active_blocks", m.active_blocks)?;
        d.set_item("virgin_blocks", m.virgin_blocks)?;
        d.set_item("cached_blocks", m.cached_blocks)?;
        d.set_item("evictions_total", m.evictions_total)?;
        d.set_item("cross_tenant_evictions", m.cross_tenant_evictions)?;
        d.set_item("emergency_borrows", m.emergency_borrows)?;
        d.set_item("locked_tenants", m.locked_tenants)?;
        d.set_item("dp_epochs_total", m.dp_epochs_total)?;
        d.set_item("poisoned", m.poisoned)?;
        Ok(d)
    }
}
