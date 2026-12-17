use std::collections::{HashMap, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseMode {
    Off,
    StrictLease,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TenantLease {
    pub kv_min: usize,
    pub kv_max: usize,
    pub pin_prefix_blocks: u32,
    pub lease_limit: usize,
    pub active_blocks: usize,
    pub cached_free_blocks: usize,
}

pub struct LeasePlane {
    pub mode: LeaseMode,
    pub default_lease_limit: usize,
    pub scratch_reserve: usize,
    pub block_owner: Vec<u64>,
    pub block_ephemeral: Vec<bool>,
    pub pending_hash_evictions: Vec<usize>,
    pub virgin_q: VecDeque<usize>,
    pub free_buckets: HashMap<u64, VecDeque<usize>>,
    pub tenants: HashMap<u64, TenantLease>,
    pub sync_cross_tenant_evictions: usize,
    pub emergency_cross_evictions: usize,
    pub pin_protected_skips: usize,
}

impl LeasePlane {
    pub fn new(init_block_ids: &[usize], total_blocks: usize, mode: LeaseMode) -> Self {
        let max_id = init_block_ids.iter().copied().max().unwrap_or(0);
        let mut virgin_q = VecDeque::with_capacity(init_block_ids.len());
        for &bid in init_block_ids {
            virgin_q.push_back(bid);
        }
        Self {
            mode,
            default_lease_limit: (total_blocks / 2).max(1),
            scratch_reserve: 0,
            block_owner: vec![0; max_id + 1],
            block_ephemeral: vec![false; max_id + 1],
            pending_hash_evictions: Vec::new(),
            virgin_q,
            free_buckets: HashMap::new(),
            tenants: HashMap::new(),
            sync_cross_tenant_evictions: 0,
            emergency_cross_evictions: 0,
            pin_protected_skips: 0,
        }
    }

    #[inline]
    pub fn ensure_block(&mut self, bid: usize) {
        if bid >= self.block_owner.len() {
            self.block_owner.resize(bid + 1, 0);
            self.block_ephemeral.resize(bid + 1, false);
        }
    }

    pub fn set_tenant_policy(
        &mut self,
        tenant_hash: u64,
        kv_min: usize,
        kv_max: usize,
        pin_prefix_blocks: u32,
        lease_limit: usize,
    ) {
        let entry = self.tenants.entry(tenant_hash).or_insert_with(|| TenantLease {
            kv_min,
            kv_max,
            pin_prefix_blocks,
            lease_limit,
            active_blocks: 0,
            cached_free_blocks: 0,
        });
        entry.kv_min = kv_min;
        entry.kv_max = kv_max;
        entry.pin_prefix_blocks = pin_prefix_blocks;
        entry.lease_limit = lease_limit;
    }

    pub fn cap_leases_to(&mut self, max_sum: usize) {
        let sum: usize = self.tenants.values().map(|t| t.lease_limit).sum();
        if sum <= max_sum || sum == 0 {
            return;
        }
        for tl in self.tenants.values_mut() {
            tl.lease_limit = (tl.lease_limit * max_sum) / sum;
        }
    }

    #[inline]
    fn ensure_tenant(&mut self, tenant_hash: u64) -> TenantLease {
        let def = self.default_lease_limit;
        *self.tenants.entry(tenant_hash).or_insert(TenantLease {
            kv_min: 0,
            kv_max: def * 2,
            pin_prefix_blocks: 0,
            lease_limit: def,
            active_blocks: 0,
            cached_free_blocks: 0,
        })
    }

    pub fn num_free_blocks(&self) -> usize {
        self.virgin_q.len() + self.free_buckets.values().map(|q| q.len()).sum::<usize>()
    }

    pub fn get_all_free_block_ids(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.num_free_blocks());
        out.extend(self.virgin_q.iter().copied());
        for q in self.free_buckets.values() {
            out.extend(q.iter().copied());
        }
        out
    }

    /// Route a freed/returned block back to its true owner's free bucket (or virgin if ephemeral/unhashed).
    pub fn on_append(&mut self, bid: usize, fallback_owner: u64, was_active: bool, is_unhashed: bool) {
        self.ensure_block(bid);
        if self.block_ephemeral[bid] || is_unhashed {
            self.block_ephemeral[bid] = false;
            let old_owner = self.block_owner[bid];
            if old_owner != 0 && was_active {
                if let Some(t) = self.tenants.get_mut(&old_owner) {
                    t.active_blocks = t.active_blocks.saturating_sub(1);
                }
            }
            self.block_owner[bid] = 0;
            self.virgin_q.push_back(bid);
            self.pending_hash_evictions.push(bid);
            return;
        }
        let mut owner = self.block_owner[bid];
        if owner == 0 && fallback_owner != 0 {
            owner = fallback_owner;
            self.block_owner[bid] = owner;
        }
        if owner == 0 {
            self.virgin_q.push_back(bid);
            self.pending_hash_evictions.push(bid);
            return;
        }
        self.ensure_tenant(owner);
        if was_active {
            if let Some(t) = self.tenants.get_mut(&owner) {
                t.active_blocks = t.active_blocks.saturating_sub(1);
                t.cached_free_blocks += 1;
            }
        } else if let Some(t) = self.tenants.get_mut(&owner) {
            t.cached_free_blocks += 1;
        }
        self.free_buckets.entry(owner).or_default().push_back(bid);
    }

    pub fn on_prepend(&mut self, bid: usize) {
        self.ensure_block(bid);
        let owner = self.block_owner[bid];
        if owner == 0 {
            self.virgin_q.push_front(bid);
        } else {
            if let Some(t) = self.tenants.get_mut(&owner) {
                t.active_blocks = t.active_blocks.saturating_sub(1);
                t.cached_free_blocks += 1;
            }
            self.free_buckets.entry(owner).or_default().push_front(bid);
        }
    }

    /// Remove a cached block on prefix-cache hit (becomes active for `tenant`).
    pub fn on_remove(&mut self, bid: usize, current_tenant: u64) {
        self.ensure_block(bid);
        let owner = self.block_owner[bid];
        if owner == 0 {
            if let Some(pos) = self.virgin_q.iter().position(|&x| x == bid) {
                self.virgin_q.remove(pos);
            }
            if current_tenant != 0 {
                self.ensure_tenant(current_tenant);
                self.block_owner[bid] = current_tenant;
                if let Some(t) = self.tenants.get_mut(&current_tenant) {
                    t.active_blocks += 1;
                }
            }
            return;
        }

        if let Some(q) = self.free_buckets.get_mut(&owner) {
            if let Some(pos) = q.iter().position(|&x| x == bid) {
                q.remove(pos);
            }
        }
        if let Some(t) = self.tenants.get_mut(&owner) {
            t.cached_free_blocks = t.cached_free_blocks.saturating_sub(1);
            t.active_blocks += 1;
        }
    }

    /// Eagerly demote surplus non-pinned blocks from `tenant_u` to `virgin_q` at epoch boundaries.
    pub fn eager_enforce_lease(&mut self, tenant_u: u64, rand_val: u64) {
        let Some(tl) = self.tenants.get(&tenant_u).copied() else {
            return;
        };
        let total = tl.active_blocks + tl.cached_free_blocks;
        if total <= tl.lease_limit {
            return;
        }
        let mut to_demote = total - tl.lease_limit;
        let Some(q) = self.free_buckets.get_mut(&tenant_u) else {
            return;
        };
        let mut r = rand_val ^ 0x9E3779B97F4A7C15;
        while to_demote > 0 && !q.is_empty() {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
            let idx = (r as usize) % q.len();
            if let Some(bid) = q.remove(idx) {
                self.block_owner[bid] = 0;
                self.virgin_q.push_back(bid);
                self.pending_hash_evictions.push(bid);
                if let Some(t_mut) = self.tenants.get_mut(&tenant_u) {
                    t_mut.cached_free_blocks = t_mut.cached_free_blocks.saturating_sub(1);
                }
            }
            to_demote -= 1;
        }
    }

    /// Pop one victim block for `current_tenant` under strict intra-epoch lease rules.
    pub fn popleft_strict<F>(&mut self, current_tenant: u64, is_pinned: F) -> Option<usize>
    where
        F: Fn(usize, u32) -> bool,
    {
        let t_info = self.ensure_tenant(current_tenant);
        let total_owned = t_info.active_blocks + t_info.cached_free_blocks;
        let within_lease = total_owned < t_info.lease_limit;

        if within_lease {
            // 1a. Virgin/unassigned pool first
            if let Some(bid) = self.virgin_q.pop_front() {
                self.block_owner[bid] = current_tenant;
                if let Some(t) = self.tenants.get_mut(&current_tenant) {
                    t.active_blocks += 1;
                }
                return Some(bid);
            }
            // 1b. Current tenant's own cached_free bucket (never steal from other tenants)
            if let Some(bid) = self.pop_from_bucket(current_tenant, &is_pinned) {
                if let Some(t) = self.tenants.get_mut(&current_tenant) {
                    t.active_blocks += 1;
                }
                return Some(bid);
            }
        } else {
            // 2a. At or over lease: evict strictly from current_tenant's own bucket
            if let Some(bid) = self.pop_from_bucket(current_tenant, &is_pinned) {
                if let Some(t) = self.tenants.get_mut(&current_tenant) {
                    t.active_blocks += 1;
                }
                return Some(bid);
            }
            // 2b. Ephemeral active scratch from virgin pool (never charged to cached_free or stolen)
            if let Some(bid) = self.virgin_q.pop_front() {
                self.block_owner[bid] = 0;
                self.block_ephemeral[bid] = true;
                return Some(bid);
            }
        }

        // 3. Fail-safe vLLM invariant guard: never fail popleft when num_free_blocks > 0
        if let Some(bid) = self.virgin_q.pop_front() {
            self.block_owner[bid] = current_tenant;
            if let Some(t) = self.tenants.get_mut(&current_tenant) {
                t.active_blocks += 1;
            }
            return Some(bid);
        }

        let emergency_t = self
            .tenants
            .iter()
            .filter(|(&tid, _)| {
                tid != current_tenant
                    && self.free_buckets.get(&tid).map_or(false, |q| !q.is_empty())
            })
            .max_by_key(|(_, tl)| {
                let total = tl.active_blocks + tl.cached_free_blocks;
                total.saturating_sub(tl.kv_min)
            })
            .map(|(&tid, _)| tid);

        if let Some(victim_t) = emergency_t {
            if let Some(bid) = self.pop_from_bucket(victim_t, &is_pinned) {
                self.emergency_cross_evictions += 1;
                self.sync_cross_tenant_evictions += 1;
                self.block_owner[bid] = current_tenant;
                if let Some(t) = self.tenants.get_mut(&current_tenant) {
                    t.active_blocks += 1;
                }
                return Some(bid);
            }
        }
        None
    }

    fn pop_from_bucket<F>(&mut self, tenant_hash: u64, is_pinned: &F) -> Option<usize>
    where
        F: Fn(usize, u32) -> bool,
    {
        let pin_k = self
            .tenants
            .get(&tenant_hash)
            .map(|t| t.pin_prefix_blocks)
            .unwrap_or(0);
        let q = self.free_buckets.get_mut(&tenant_hash)?;
        if q.is_empty() {
            return None;
        }
        let mut chosen_idx = 0;
        if pin_k > 0 {
            let mut found_unpinned = false;
            for (idx, &bid) in q.iter().enumerate() {
                if !is_pinned(bid, pin_k) {
                    chosen_idx = idx;
                    found_unpinned = true;
                    break;
                } else {
                    self.pin_protected_skips += 1;
                }
            }
            if !found_unpinned {
                chosen_idx = 0;
            }
        }
        let bid = q.remove(chosen_idx)?;
        if let Some(t) = self.tenants.get_mut(&tenant_hash) {
            t.cached_free_blocks = t.cached_free_blocks.saturating_sub(1);
        }
        Some(bid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuzz_10k_ops_conservation_and_isolation() {
        let cap = 192usize;
        let ids: Vec<usize> = (0..cap).collect();
        let mut lp = LeasePlane::new(&ids, cap, LeaseMode::StrictLease);
        for tid in 1..=6u64 {
            lp.set_tenant_policy(tid, 16, 64, 0, 32);
        }
        let mut in_flight: Vec<(usize, u64)> = Vec::new();
        let mut rng: u64 = 0x123456789ABCDEF;
        let mut next_rand = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for _ in 0..10_000 {
            let tid = (next_rand() % 6) + 1;
            let op = next_rand() % 3;
            if op == 0 && lp.num_free_blocks() >= 4 {
                for _ in 0..4 {
                    let bid = lp.popleft_strict(tid, |_, _| false).unwrap();
                    in_flight.push((bid, tid));
                }
            } else if op == 1 && !in_flight.is_empty() {
                let idx = (next_rand() as usize) % in_flight.len();
                let (bid, owner) = in_flight.swap_remove(idx);
                lp.on_append(bid, owner, true, false);
            } else {
                let free = lp.get_all_free_block_ids();
                if !free.is_empty() {
                    let bid = free[(next_rand() as usize) % free.len()];
                    lp.on_remove(bid, tid);
                    in_flight.push((bid, lp.block_owner[bid]));
                }
            }

            let sum_tenants: usize = lp
                .tenants
                .values()
                .map(|t| t.active_blocks + t.cached_free_blocks)
                .sum();
            let eph_count = lp.block_ephemeral.iter().filter(|&&e| e).count();
            assert_eq!(sum_tenants + lp.virgin_q.len() + eph_count, cap);
            assert_eq!(lp.num_free_blocks() + in_flight.len(), cap);
        }
    }
}
