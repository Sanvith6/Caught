//! Pure-Rust `EvictionPolicy` trait, `StockLruPolicy` baseline, and `FailClosedPolicy` guard.
//!
//! Zero Python / PyO3 dependencies so this interface can be embedded directly inside
//! upstream engines (e.g., vLLM RFC #72875 `_rust_kv_cache`).

use std::collections::{HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TenantHash(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockKey(pub u64);

/// Forward-compatible multi-group identifier for hybrid KV layouts (RFC #75715).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GroupId(pub u16);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictionError {
    OutOfBlocks,
    InvalidBlock,
    PoisonedCore,
    InvariantViolation,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PolicyMetricsSnapshot {
    pub active_blocks: usize,
    pub virgin_blocks: usize,
    pub cached_blocks: usize,
    pub evictions_total: u64,
    pub cross_tenant_evictions: u64,
    pub emergency_borrows: u64,
    pub locked_tenants: usize,
    pub dp_epochs_total: u64,
    pub poisoned: bool,
}

/// Core 6-method eviction-policy trait aligned with vLLM RFC #72875.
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

    /// Total physical blocks managed by this policy (used for conservation verification).
    fn pool_size(&self) -> usize {
        let m = self.metrics();
        m.active_blocks + m.virgin_blocks + m.cached_blocks
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Virgin,
    Active,
    Cached,
}

#[derive(Clone, Copy, Debug)]
struct LruSlot {
    state: SlotState,
    owner: TenantHash,
    key: BlockKey,
    prev: Option<u32>,
    next: Option<u32>,
}

/// Reference O(1) global-LRU baseline matching stock vLLM `FreeKVCacheBlockQueue` semantics.
pub struct StockLruPolicy {
    pool_size: usize,
    slots: Vec<LruSlot>,
    virgin_q: VecDeque<u32>,
    cached_head: Option<u32>,
    cached_tail: Option<u32>,
    cached_len: usize,
    active_len: usize,
    key_to_block: HashMap<(TenantHash, BlockKey), u32>,
    evictions_total: u64,
    cross_tenant_evictions: u64,
    dp_epochs_total: u64,
}

impl StockLruPolicy {
    pub fn new(pool_size: usize) -> Self {
        let mut virgin_q = VecDeque::with_capacity(pool_size);
        let mut slots = Vec::with_capacity(pool_size);
        for i in 0..pool_size {
            virgin_q.push_back(i as u32);
            slots.push(LruSlot {
                state: SlotState::Virgin,
                owner: TenantHash(0),
                key: BlockKey(0),
                prev: None,
                next: None,
            });
        }
        Self {
            pool_size,
            slots,
            virgin_q,
            cached_head: None,
            cached_tail: None,
            cached_len: 0,
            active_len: 0,
            key_to_block: HashMap::new(),
            evictions_total: 0,
            cross_tenant_evictions: 0,
            dp_epochs_total: 0,
        }
    }

    /// Rebuild queue ownership deterministically after a fail-closed primary core failure.
    pub fn resync_from_active(&mut self, active: &[(BlockId, TenantHash, BlockKey)]) {
        self.virgin_q.clear();
        self.cached_head = None;
        self.cached_tail = None;
        self.cached_len = 0;
        self.active_len = 0;
        self.key_to_block.clear();
        for s in &mut self.slots {
            *s = LruSlot {
                state: SlotState::Virgin,
                owner: TenantHash(0),
                key: BlockKey(0),
                prev: None,
                next: None,
            };
        }
        for &(bid, tenant, key) in active {
            let idx = bid.0 as usize;
            if idx < self.pool_size && self.slots[idx].state == SlotState::Virgin {
                self.slots[idx].state = SlotState::Active;
                self.slots[idx].owner = tenant;
                self.slots[idx].key = key;
                self.active_len += 1;
                if key.0 != 0 {
                    self.key_to_block.insert((tenant, key), bid.0);
                }
            }
        }
        for i in 0..self.pool_size {
            if self.slots[i].state == SlotState::Virgin {
                self.virgin_q.push_back(i as u32);
            }
        }
    }

    #[inline]
    fn list_push_back(&mut self, id: u32) {
        let old_tail = self.cached_tail;
        self.slots[id as usize].prev = old_tail;
        self.slots[id as usize].next = None;
        if let Some(t) = old_tail {
            self.slots[t as usize].next = Some(id);
        } else {
            self.cached_head = Some(id);
        }
        self.cached_tail = Some(id);
        self.cached_len += 1;
    }

    #[inline]
    fn list_remove(&mut self, id: u32) {
        let (prev, next) = {
            let s = &mut self.slots[id as usize];
            let p = s.prev.take();
            let n = s.next.take();
            (p, n)
        };
        if let Some(p) = prev {
            self.slots[p as usize].next = next;
        } else {
            self.cached_head = next;
        }
        if let Some(n) = next {
            self.slots[n as usize].prev = prev;
        } else {
            self.cached_tail = prev;
        }
        self.cached_len = self.cached_len.saturating_sub(1);
    }

    #[inline]
    fn pop_lru_cached(&mut self, requester: TenantHash) -> Option<u32> {
        let id = self.cached_head?;
        self.list_remove(id);
        let old_owner = self.slots[id as usize].owner;
        let old_key = self.slots[id as usize].key;
        if old_key.0 != 0 {
            self.key_to_block.remove(&(old_owner, old_key));
        }
        if old_owner.0 != 0 && old_owner != requester {
            self.cross_tenant_evictions += 1;
        }
        self.evictions_total += 1;
        self.slots[id as usize].state = SlotState::Virgin;
        self.slots[id as usize].owner = TenantHash(0);
        self.slots[id as usize].key = BlockKey(0);
        Some(id)
    }
}

impl EvictionPolicy for StockLruPolicy {
    fn on_allocate(&mut self, tenant: TenantHash, key: BlockKey) -> Result<BlockId, EvictionError> {
        if key.0 != 0 {
            if let Some(&bid) = self.key_to_block.get(&(tenant, key)) {
                let s = &mut self.slots[bid as usize];
                if s.state == SlotState::Cached {
                    self.list_remove(bid);
                    self.slots[bid as usize].state = SlotState::Active;
                    self.active_len += 1;
                    return Ok(BlockId(bid));
                }
            }
        }
        let bid = if let Some(v) = self.virgin_q.pop_front() {
            v
        } else if let Some(c) = self.pop_lru_cached(tenant) {
            c
        } else {
            return Err(EvictionError::OutOfBlocks);
        };
        let s = &mut self.slots[bid as usize];
        s.state = SlotState::Active;
        s.owner = tenant;
        s.key = key;
        self.active_len += 1;
        if key.0 != 0 {
            self.key_to_block.insert((tenant, key), bid);
        }
        Ok(BlockId(bid))
    }

    fn on_touch(&mut self, _tenant: TenantHash, block_id: BlockId) -> Result<(), EvictionError> {
        let idx = block_id.0 as usize;
        if idx >= self.pool_size {
            return Err(EvictionError::InvalidBlock);
        }
        if self.slots[idx].state == SlotState::Cached {
            self.list_remove(block_id.0);
            self.list_push_back(block_id.0);
            Ok(())
        } else if self.slots[idx].state == SlotState::Active {
            Ok(())
        } else {
            Err(EvictionError::InvalidBlock)
        }
    }

    fn on_free(
        &mut self,
        tenant: TenantHash,
        block_id: BlockId,
        cacheable: bool,
    ) -> Result<(), EvictionError> {
        let idx = block_id.0 as usize;
        if idx >= self.pool_size {
            return Err(EvictionError::InvalidBlock);
        }
        if self.slots[idx].state != SlotState::Active {
            return Err(EvictionError::InvalidBlock);
        }
        self.active_len = self.active_len.saturating_sub(1);
        let old_owner = self.slots[idx].owner;
        let old_key = self.slots[idx].key;
        if cacheable && old_key.0 != 0 {
            self.slots[idx].state = SlotState::Cached;
            self.slots[idx].owner = if old_owner.0 != 0 { old_owner } else { tenant };
            self.list_push_back(block_id.0);
        } else {
            if old_key.0 != 0 {
                self.key_to_block.remove(&(old_owner, old_key));
            }
            self.slots[idx].state = SlotState::Virgin;
            self.slots[idx].owner = TenantHash(0);
            self.slots[idx].key = BlockKey(0);
            self.virgin_q.push_back(block_id.0);
        }
        Ok(())
    }

    fn select_eviction_victim(&mut self, tenant: TenantHash) -> Result<BlockId, EvictionError> {
        if let Some(id) = self.pop_lru_cached(tenant) {
            self.virgin_q.push_back(id);
            Ok(BlockId(id))
        } else {
            Err(EvictionError::OutOfBlocks)
        }
    }

    fn tick_epoch(&mut self, _now_ms: u64) {
        self.dp_epochs_total += 1;
    }

    fn metrics(&self) -> PolicyMetricsSnapshot {
        PolicyMetricsSnapshot {
            active_blocks: self.active_len,
            virgin_blocks: self.virgin_q.len(),
            cached_blocks: self.cached_len,
            evictions_total: self.evictions_total,
            cross_tenant_evictions: self.cross_tenant_evictions,
            emergency_borrows: 0,
            locked_tenants: 0,
            dp_epochs_total: self.dp_epochs_total,
            poisoned: false,
        }
    }

    fn pool_size(&self) -> usize {
        self.pool_size
    }
}

/// Fail-closed poisoned-core guard mirroring vLLM RFC #72875.
///
/// Wraps any `EvictionPolicy` with `catch_unwind` + post-call conservation checks.
/// If the primary policy ever panics or violates `active + virgin + cached == pool_size`,
/// `poisoned` is latched permanently and live ownership is resynchronized into
/// `StockLruPolicy` with zero dropped active requests.
pub struct FailClosedPolicy<P: EvictionPolicy> {
    primary: P,
    fallback: StockLruPolicy,
    pool_size: usize,
    poisoned: bool,
    shadow_active: HashMap<BlockId, (TenantHash, BlockKey)>,
    last_primary_metrics: PolicyMetricsSnapshot,
}

impl<P: EvictionPolicy> FailClosedPolicy<P> {
    pub fn new(primary: P, pool_size: usize) -> Self {
        let last_primary_metrics = primary.metrics();
        Self {
            primary,
            fallback: StockLruPolicy::new(pool_size),
            pool_size,
            poisoned: false,
            shadow_active: HashMap::new(),
            last_primary_metrics,
        }
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Expose live active block count tracked across transitions (for tests/diagnostics).
    pub fn live_active_count(&self) -> usize {
        self.shadow_active.len()
    }

    /// Force poisoning (used for fault-injection tests / external kill switches).
    pub fn trigger_poison(&mut self) {
        if !self.poisoned {
            self.poisoned = true;
            let active: Vec<(BlockId, TenantHash, BlockKey)> = self
                .shadow_active
                .iter()
                .map(|(&bid, &(t, k))| (bid, t, k))
                .collect();
            self.fallback.resync_from_active(&active);
        }
    }

    #[inline]
    fn check_conservation(&self, m: PolicyMetricsSnapshot) -> bool {
        m.active_blocks + m.virgin_blocks + m.cached_blocks == self.pool_size
    }

    #[inline]
    fn latch_and_resync(&mut self) {
        self.trigger_poison();
    }
}

impl<P: EvictionPolicy> EvictionPolicy for FailClosedPolicy<P> {
    fn on_allocate(&mut self, tenant: TenantHash, key: BlockKey) -> Result<BlockId, EvictionError> {
        if self.poisoned {
            let bid = self.fallback.on_allocate(tenant, key)?;
            self.shadow_active.insert(bid, (tenant, key));
            return Ok(bid);
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let res = self.primary.on_allocate(tenant, key);
            let m = self.primary.metrics();
            (res, m)
        }));
        match outcome {
            Ok((res, m)) if self.check_conservation(m) => {
                self.last_primary_metrics = m;
                if let Ok(bid) = res {
                    self.shadow_active.insert(bid, (tenant, key));
                }
                res
            }
            _ => {
                self.latch_and_resync();
                let bid = self.fallback.on_allocate(tenant, key)?;
                self.shadow_active.insert(bid, (tenant, key));
                Ok(bid)
            }
        }
    }

    fn on_touch(&mut self, tenant: TenantHash, block_id: BlockId) -> Result<(), EvictionError> {
        if self.poisoned {
            return self.fallback.on_touch(tenant, block_id);
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let res = self.primary.on_touch(tenant, block_id);
            let m = self.primary.metrics();
            (res, m)
        }));
        match outcome {
            Ok((res, m)) if self.check_conservation(m) => {
                self.last_primary_metrics = m;
                res
            }
            _ => {
                self.latch_and_resync();
                self.fallback.on_touch(tenant, block_id)
            }
        }
    }

    fn on_free(
        &mut self,
        tenant: TenantHash,
        block_id: BlockId,
        cacheable: bool,
    ) -> Result<(), EvictionError> {
        if self.poisoned {
            let res = self.fallback.on_free(tenant, block_id, cacheable);
            if res.is_ok() {
                self.shadow_active.remove(&block_id);
            }
            return res;
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let res = self.primary.on_free(tenant, block_id, cacheable);
            let m = self.primary.metrics();
            (res, m)
        }));
        match outcome {
            Ok((res, m)) if self.check_conservation(m) => {
                self.last_primary_metrics = m;
                if res.is_ok() {
                    self.shadow_active.remove(&block_id);
                }
                res
            }
            _ => {
                self.latch_and_resync();
                let res = self.fallback.on_free(tenant, block_id, cacheable);
                if res.is_ok() {
                    self.shadow_active.remove(&block_id);
                }
                res
            }
        }
    }

    fn select_eviction_victim(&mut self, tenant: TenantHash) -> Result<BlockId, EvictionError> {
        if self.poisoned {
            return self.fallback.select_eviction_victim(tenant);
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let res = self.primary.select_eviction_victim(tenant);
            let m = self.primary.metrics();
            (res, m)
        }));
        match outcome {
            Ok((res, m)) if self.check_conservation(m) => {
                self.last_primary_metrics = m;
                res
            }
            _ => {
                self.latch_and_resync();
                self.fallback.select_eviction_victim(tenant)
            }
        }
    }

    fn tick_epoch(&mut self, now_ms: u64) {
        if self.poisoned {
            self.fallback.tick_epoch(now_ms);
            return;
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            self.primary.tick_epoch(now_ms);
            self.primary.metrics()
        }));
        match outcome {
            Ok(m) if self.check_conservation(m) => {
                self.last_primary_metrics = m;
            }
            _ => {
                self.latch_and_resync();
                self.fallback.tick_epoch(now_ms);
            }
        }
    }

    fn metrics(&self) -> PolicyMetricsSnapshot {
        if self.poisoned {
            let mut m = self.fallback.metrics();
            m.poisoned = true;
            m.locked_tenants = self.last_primary_metrics.locked_tenants;
            m.emergency_borrows = self.last_primary_metrics.emergency_borrows;
            m
        } else {
            self.primary.metrics()
        }
    }

    fn pool_size(&self) -> usize {
        self.pool_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct PanickingPolicy {
        inner: StockLruPolicy,
        panic_after: usize,
        ops: usize,
    }

    impl EvictionPolicy for PanickingPolicy {
        fn on_allocate(&mut self, tenant: TenantHash, key: BlockKey) -> Result<BlockId, EvictionError> {
            self.ops += 1;
            if self.ops >= self.panic_after {
                panic!("simulated primary core panic");
            }
            self.inner.on_allocate(tenant, key)
        }
        fn on_touch(&mut self, tenant: TenantHash, block_id: BlockId) -> Result<(), EvictionError> {
            self.inner.on_touch(tenant, block_id)
        }
        fn on_free(&mut self, tenant: TenantHash, block_id: BlockId, cacheable: bool) -> Result<(), EvictionError> {
            self.inner.on_free(tenant, block_id, cacheable)
        }
        fn select_eviction_victim(&mut self, tenant: TenantHash) -> Result<BlockId, EvictionError> {
            self.inner.select_eviction_victim(tenant)
        }
        fn tick_epoch(&mut self, now_ms: u64) {
            self.inner.tick_epoch(now_ms);
        }
        fn metrics(&self) -> PolicyMetricsSnapshot {
            self.inner.metrics()
        }
    }

    #[test]
    fn stock_lru_basic_conservation_and_cross_eviction() {
        let mut p = StockLruPolicy::new(4);
        let a = p.on_allocate(TenantHash(1), BlockKey(10)).unwrap();
        let b = p.on_allocate(TenantHash(1), BlockKey(11)).unwrap();
        let c = p.on_allocate(TenantHash(1), BlockKey(12)).unwrap();
        let d = p.on_allocate(TenantHash(1), BlockKey(13)).unwrap();
        for blk in [a, b, c, d] {
            p.on_free(TenantHash(1), blk, true).unwrap();
        }
        let e = p.on_allocate(TenantHash(2), BlockKey(20)).unwrap();
        assert_eq!(e, a); // LRU victim
        let m = p.metrics();
        assert_eq!(m.active_blocks + m.virgin_blocks + m.cached_blocks, 4);
        assert_eq!(m.cross_tenant_evictions, 1);
    }

    #[test]
    fn poisoned_guard_survives_panic_and_preserves_active_blocks() {
        let primary = PanickingPolicy {
            inner: StockLruPolicy::new(8),
            panic_after: 4,
            ops: 0,
        };
        let mut g = FailClosedPolicy::new(primary, 8);
        let b1 = g.on_allocate(TenantHash(1), BlockKey(1)).unwrap();
        let b2 = g.on_allocate(TenantHash(1), BlockKey(2)).unwrap();
        let b3 = g.on_allocate(TenantHash(2), BlockKey(3)).unwrap();
        assert!(!g.is_poisoned());
        // 4th allocate panics inside primary -> latched poisoned, live active preserved!
        let b4 = g.on_allocate(TenantHash(2), BlockKey(4)).unwrap();
        assert!(g.is_poisoned());
        assert_eq!(g.live_active_count(), 4);
        assert!(![b1, b2, b3].contains(&b4));
        let m = g.metrics();
        assert!(m.poisoned);
        assert_eq!(m.active_blocks + m.virgin_blocks + m.cached_blocks, 8);
        // Clean continuation on StockLruPolicy
        g.on_free(TenantHash(1), b1, true).unwrap();
        assert_eq!(g.metrics().active_blocks, 3);
    }
}
