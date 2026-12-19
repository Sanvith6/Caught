use crate::lease::LeasePlane;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E3779B97F4A7C15 } else { seed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Uniform in (0, 1)
        let u = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    #[inline]
    pub fn laplace(&mut self, scale: f64) -> f64 {
        if scale <= 0.0 {
            return 0.0;
        }
        let u = self.next_f64() - 0.5;
        let sign = if u < 0.0 { -1.0 } else { 1.0 };
        -scale * sign * (1.0 - 2.0 * u.abs()).max(1e-12).ln()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DpLeaseConfig {
    pub epoch_min_ops: u64,
    pub epoch_max_ops: u64,
    pub epsilon_per_epoch: f64,
    pub max_total_epsilon: f64,
    pub delta_max: f64,
    pub lease_quantum: usize,
    pub max_step_delta: usize,
    pub decoy_drop_prob: f64,
    pub scratch_reserve: usize,
    pub noise_floor: f64,
    pub epoch_vote_cap: f64,
    pub exogenous_clock_only: bool,
    pub dormant_after_epochs: u32,
    pub disable_dp_noise: bool,
    pub rng_seed: u64,
}

impl Default for DpLeaseConfig {
    fn default() -> Self {
        Self {
            epoch_min_ops: 12,
            epoch_max_ops: 18,
            epsilon_per_epoch: 0.50,
            max_total_epsilon: 50.0,
            delta_max: 1.0,
            lease_quantum: 8,
            max_step_delta: 128,
            decoy_drop_prob: 0.15,
            scratch_reserve: 0,
            noise_floor: 2.0,
            epoch_vote_cap: 6.0,
            exogenous_clock_only: false,
            dormant_after_epochs: 2,
            disable_dp_noise: false,
            rng_seed: 42,
        }
    }
}

pub struct DpEpochController {
    pub cfg: DpLeaseConfig,
    pub rng: SplitMix64,
    pub ops_since_rebalance: u64,
    pub next_epoch_threshold: u64,
    pub epochs_completed: usize,
    pub cumulative_epsilon: f64,
    pub budget_frozen_epochs: usize,
    pub decoy_drops: usize,
    pub slack_random_evictions: usize,
    pub demand: HashMap<u64, f64>,
    pub expansion_grace_epochs: HashMap<u64, usize>,
    pub ema_noisy_score: HashMap<u64, f64>,
    pub was_idle_prev_epoch: HashMap<u64, bool>,
    pub consecutive_idle_epochs: HashMap<u64, u32>,
}

impl DpEpochController {
    pub fn new(cfg: DpLeaseConfig) -> Self {
        let mut rng = SplitMix64::new(cfg.rng_seed);
        let span = cfg.epoch_max_ops.saturating_sub(cfg.epoch_min_ops) + 1;
        let next_epoch_threshold = cfg.epoch_min_ops + (rng.next_u64() % span.max(1));
        Self {
            cfg,
            rng,
            ops_since_rebalance: 0,
            next_epoch_threshold,
            epochs_completed: 0,
            cumulative_epsilon: 0.0,
            budget_frozen_epochs: 0,
            decoy_drops: 0,
            slack_random_evictions: 0,
            demand: HashMap::new(),
            expansion_grace_epochs: HashMap::new(),
            ema_noisy_score: HashMap::new(),
            was_idle_prev_epoch: HashMap::new(),
            consecutive_idle_epochs: HashMap::new(),
        }
    }

    #[inline]
    pub fn record_demand(&mut self, tenant_hash: u64, delta: f64) {
        if tenant_hash == 0 {
            return;
        }
        if !self.expansion_grace_epochs.contains_key(&tenant_hash) {
            self.expansion_grace_epochs.insert(tenant_hash, 2);
        } else if self.was_idle_prev_epoch.get(&tenant_hash).copied().unwrap_or(false) {
            self.was_idle_prev_epoch.insert(tenant_hash, false);
            self.expansion_grace_epochs
                .entry(tenant_hash)
                .and_modify(|g| *g = (*g).max(2))
                .or_insert(2);
        }
        *self.demand.entry(tenant_hash).or_insert(0.0) += delta;
    }

    #[inline]
    pub fn tick_op(
        &mut self,
        lease: &mut LeasePlane,
        total_blocks: usize,
        locked_tenants: &HashSet<u64>,
    ) -> Option<Vec<(u64, bool)>> {
        if self.cfg.exogenous_clock_only {
            return None;
        }
        self.ops_since_rebalance += 1;
        if self.ops_since_rebalance >= self.next_epoch_threshold {
            return Some(self.maybe_rebalance_epoch(lease, total_blocks, locked_tenants));
        }
        None
    }

    #[inline]
    pub fn advance_epoch_clock(
        &mut self,
        delta_units: u64,
        lease: &mut LeasePlane,
        total_blocks: usize,
        locked_tenants: &HashSet<u64>,
    ) -> Option<Vec<(u64, bool)>> {
        self.ops_since_rebalance += delta_units;
        if self.ops_since_rebalance >= self.next_epoch_threshold {
            return Some(self.maybe_rebalance_epoch(lease, total_blocks, locked_tenants));
        }
        None
    }

    pub fn maybe_rebalance_epoch(
        &mut self,
        lease: &mut LeasePlane,
        total_blocks: usize,
        locked_tenants: &HashSet<u64>,
    ) -> Vec<(u64, bool)> {
        self.ops_since_rebalance = 0;
        let span = self.cfg.epoch_max_ops.saturating_sub(self.cfg.epoch_min_ops) + 1;
        self.next_epoch_threshold = self.cfg.epoch_min_ops + (self.rng.next_u64() % span.max(1));

        let is_dp = !self.cfg.disable_dp_noise
            && self.cfg.epsilon_per_epoch > 0.0
            && self.cfg.epsilon_per_epoch.is_finite();
        if is_dp && self.cumulative_epsilon + self.cfg.epsilon_per_epoch > self.cfg.max_total_epsilon + 1e-12 {
            self.budget_frozen_epochs += 1;
            self.demand.clear();
            return Vec::new();
        }

        let mut tids: Vec<u64> = lease
            .tenants
            .keys()
            .copied()
            .filter(|tid| !locked_tenants.contains(tid))
            .collect();
        tids.sort_unstable();
        if tids.is_empty() {
            return Vec::new();
        }
        let locked_reserved: usize = locked_tenants
            .iter()
            .filter_map(|tid| lease.tenants.get(tid))
            .map(|tl| tl.lease_limit)
            .sum();
        let avail_blocks = total_blocks.saturating_sub(locked_reserved);

        let scale = if is_dp {
            1.0 / self.cfg.epsilon_per_epoch
        } else {
            0.0
        };

        let alpha = if is_dp { 0.75 } else { 1.0 };
        let mut weights: Vec<(u64, f64)> = Vec::with_capacity(tids.len());
        let mut eff_floors: HashMap<u64, usize> = HashMap::with_capacity(tids.len());
        let mut total_weight = 0.0;
        for &tid in &tids {
            let raw_unclipped = self.demand.get(&tid).copied().unwrap_or(0.0);
            self.was_idle_prev_epoch.insert(tid, raw_unclipped == 0.0);
            let active_now = lease.tenants.get(&tid).map(|t| t.active_blocks).unwrap_or(0);
            let raw_d = if is_dp { raw_unclipped.min(self.cfg.epoch_vote_cap) } else { raw_unclipped };
            let noise = if is_dp { self.rng.laplace(scale) } else { 0.0 };
            let noisy_u = raw_d + noise;
            let prev_ema = self.ema_noisy_score.get(&tid).copied().unwrap_or(0.0);
            let ema_raw = alpha * noisy_u + (1.0 - alpha) * prev_ema;
            let ema = if is_dp { ema_raw.clamp(0.0, self.cfg.epoch_vote_cap) } else { ema_raw };
            self.ema_noisy_score.insert(tid, ema);
            let eff = if is_dp { (ema - self.cfg.noise_floor).max(0.0) } else { ema.max(0.0) };
            let is_zero_eff = if is_dp { eff == 0.0 && active_now == 0 } else { raw_unclipped == 0.0 && active_now == 0 };
            let idle_cnt = if is_zero_eff {
                let c = self.consecutive_idle_epochs.get(&tid).copied().unwrap_or(0) + 1;
                self.consecutive_idle_epochs.insert(tid, c);
                c
            } else {
                self.consecutive_idle_epochs.insert(tid, 0);
                0
            };
            if self.cfg.dormant_after_epochs > 0 && idle_cnt >= self.cfg.dormant_after_epochs {
                eff_floors.insert(tid, 0);
                self.ema_noisy_score.insert(tid, 0.0);
                weights.push((tid, 0.0));
                continue;
            }
            eff_floors.insert(tid, lease.tenants[&tid].kv_min);
            let w = if is_dp { eff * eff * eff } else { eff };
            weights.push((tid, w));
            total_weight += w;
        }

        let elastic_cap = avail_blocks.saturating_sub(self.cfg.scratch_reserve);
        let raw_sum_min: usize = tids.iter().map(|&tid| lease.tenants[&tid].kv_min).sum();
        let is_overcommitted = raw_sum_min > elastic_cap && !tids.is_empty();
        let mut sum_min: usize = tids.iter().map(|tid| eff_floors[tid]).sum();
        if is_overcommitted {
            let equal_share = elastic_cap / tids.len();
            for &tid in &tids {
                eff_floors.insert(tid, equal_share);
            }
            sum_min = equal_share * tids.len();
            total_weight = 0.0;
        } else if sum_min > elastic_cap && sum_min > 0 {
            for &tid in &tids {
                let f = eff_floors[&tid];
                if f > 0 {
                    eff_floors.insert(tid, (f * elastic_cap) / sum_min);
                }
            }
            sum_min = tids.iter().map(|tid| eff_floors[tid]).sum();
        }
        let slack = elastic_cap.saturating_sub(sum_min);
        let q = self.cfg.lease_quantum.max(1);

        let mut new_leases: HashMap<u64, usize> = HashMap::with_capacity(tids.len());
        let mut used = 0usize;
        for &(tid, w) in &weights {
            let tl = lease.tenants[&tid];
            let floor = eff_floors[&tid];
            let non_dormant_count = eff_floors.values().filter(|&&f| f > 0).count();
            let mut target = if floor == 0 {
                0
            } else if total_weight > 0.0 {
                let share = ((slack as f64) * (w / total_weight)).round() as usize;
                let t = (floor + share).clamp(floor, tl.kv_max.max(floor));
                ((t / q) * q).clamp(floor, tl.kv_max.max(floor))
            } else if non_dormant_count == 1 {
                tl.kv_max.max(floor)
            } else {
                tl.lease_limit.clamp(floor, tl.kv_max.max(floor))
            };
            // Clamp step delta (allow dormant wake-up from old == 0 to jump straight to target)
            let old = tl.lease_limit;
            if old > 0 {
                if target > old + self.cfg.max_step_delta {
                    target = old + self.cfg.max_step_delta;
                } else if old > target + self.cfg.max_step_delta {
                    target = old - self.cfg.max_step_delta;
                }
            }
            target = target.clamp(floor, tl.kv_max.max(floor));
            new_leases.insert(tid, target);
            used += target;
        }

        // Strictly conserve sum(new_lease) <= elastic_cap
        if used > elastic_cap {
            let mut excess = used - elastic_cap;
            for &tid in &tids {
                if excess == 0 {
                    break;
                }
                let floor = eff_floors[&tid];
                let cur = new_leases[&tid];
                let reducible = cur.saturating_sub(floor);
                let take = reducible.min(excess);
                new_leases.insert(tid, cur - take);
                excess -= take;
            }
        }

        let mut ramp_grace_out = Vec::with_capacity(tids.len());
        for &tid in &tids {
            let old_lease = lease.tenants.get(&tid).map(|t| t.lease_limit).unwrap_or(0);
            let new_l = new_leases[&tid];
            let budget = self.expansion_grace_epochs.get(&tid).copied().unwrap_or(0);
            let in_grace = if budget > 0 {
                self.expansion_grace_epochs.insert(tid, budget - 1);
                true
            } else {
                self.expansion_grace_epochs.insert(tid, 0);
                false
            };
            ramp_grace_out.push((tid, in_grace));
            if let Some(tl) = lease.tenants.get_mut(&tid) {
                tl.lease_limit = new_l;
            }
            let r = self.rng.next_u64();
            lease.eager_enforce_lease(tid, r);
            // Stochastic decoy drop on borrowed slack
            if self.cfg.decoy_drop_prob > 0.0 && self.rng.next_f64() < self.cfg.decoy_drop_prob {
                let tl = lease.tenants[&tid];
                if tl.active_blocks + tl.cached_free_blocks > tl.kv_min {
                    if let Some(q_vec) = lease.free_buckets.get_mut(&tid) {
                        if !q_vec.is_empty() {
                            let idx = (self.rng.next_u64() as usize) % q_vec.len();
                            if let Some(bid) = q_vec.remove(idx) {
                                lease.block_owner[bid] = 0;
                                lease.virgin_q.push_back(bid);
                                lease.pending_hash_evictions.push(bid);
                                if let Some(t_mut) = lease.tenants.get_mut(&tid) {
                                    t_mut.cached_free_blocks = t_mut.cached_free_blocks.saturating_sub(1);
                                }
                                self.decoy_drops += 1;
                            }
                        }
                    }
                }
            }
        }

        self.cumulative_epsilon += self.cfg.epsilon_per_epoch;
        self.epochs_completed += 1;
        self.demand.clear();
        ramp_grace_out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lease::LeaseMode;

    #[test]
    fn laplace_distribution_sanity() {
        let mut rng = SplitMix64::new(12345);
        let scale = 10.0;
        let n = 10_000;
        let mut sum = 0.0;
        let mut sq_sum = 0.0;
        for _ in 0..n {
            let x = rng.laplace(scale);
            sum += x;
            sq_sum += x * x;
        }
        let mean = sum / n as f64;
        let var = sq_sum / n as f64 - mean * mean;
        // Laplace(0, b) has mean 0 and variance 2*b^2 = 200
        assert!(mean.abs() < 0.6, "mean={mean}");
        assert!((var - 200.0).abs() < 30.0, "var={var}");
    }

    #[test]
    fn fuzz_dp_lease_10k_ops_conservation() {
        let cap = 192usize;
        let ids: Vec<usize> = (0..cap).collect();
        let mut lp = LeasePlane::new(&ids, cap, LeaseMode::StrictLease);
        for tid in 1..=6u64 {
            lp.set_tenant_policy(tid, 16, 64, 0, 32);
        }
        let cfg = DpLeaseConfig {
            epoch_min_ops: 10,
            epoch_max_ops: 20,
            epsilon_per_epoch: 0.5,
            max_total_epsilon: 5.0,
            ..Default::default()
        };
        let mut dp = DpEpochController::new(cfg);
        let mut in_flight: Vec<(usize, u64)> = Vec::new();
        let mut rng = SplitMix64::new(999);

        for _ in 0..10_000 {
            let tid = (rng.next_u64() % 6) + 1;
            let op = rng.next_u64() % 3;
            if op == 0 && lp.num_free_blocks() >= 4 {
                for _ in 0..4 {
                    let bid = lp.popleft_strict(tid, |_, _| false).unwrap();
                    in_flight.push((bid, tid));
                }
                dp.record_demand(tid, 4.0);
            } else if op == 1 && !in_flight.is_empty() {
                let idx = (rng.next_u64() as usize) % in_flight.len();
                let (bid, owner) = in_flight.swap_remove(idx);
                lp.on_append(bid, owner, true, false);
            } else {
                let free = lp.get_all_free_block_ids();
                if !free.is_empty() {
                    let bid = free[(rng.next_u64() as usize) % free.len()];
                    lp.on_remove(bid, tid);
                    in_flight.push((bid, lp.block_owner[bid]));
                }
            }
            dp.tick_op(&mut lp, cap, &HashSet::new());

            let sum_lease: usize = lp.tenants.values().map(|t| t.lease_limit).sum();
            assert!(sum_lease <= cap, "sum_lease={sum_lease} > cap={cap}");
            assert_eq!(lp.num_free_blocks() + in_flight.len(), cap);
        }
        assert!(dp.cumulative_epsilon <= cfg.max_total_epsilon + 1e-9);
        assert!(dp.budget_frozen_epochs > 0);
    }

    #[test]
    fn dormant_tenant_reclamation_hands_capacity_to_active() {
        let cap = 255usize;
        let mut lp = LeasePlane::new(&(0..cap).collect::<Vec<_>>(), cap, crate::lease::LeaseMode::StrictLease);
        lp.set_tenant_policy(1, 48, 159, 0, 48); // warmup
        lp.set_tenant_policy(2, 48, 159, 0, 48); // alpha
        lp.set_tenant_policy(3, 48, 159, 0, 48); // beta
        let mut cfg = DpLeaseConfig::default();
        cfg.epoch_min_ops = 1;
        cfg.epoch_max_ops = 1;
        cfg.scratch_reserve = 48;
        cfg.dormant_after_epochs = 2;
        cfg.exogenous_clock_only = true;
        cfg.disable_dp_noise = true;
        cfg.noise_floor = 0.0;
        let mut dp = DpEpochController::new(cfg);
        let locked = HashSet::new();
        // Warmup tenant 1 idle, tenant 2 & 3 active for 3 epochs
        for _ in 0..3 {
            for _ in 0..20 {
                dp.record_demand(2, 1.0);
                dp.record_demand(3, 1.0);
            }
            dp.advance_epoch_clock(1, &mut lp, cap, &locked);
        }
        assert_eq!(lp.tenants[&1].lease_limit, 0);
        // Now tenant 2 goes idle for 3 epochs, tenant 3 stays active -> tenant 3 reaches 159
        for _ in 0..3 {
            for _ in 0..20 {
                dp.record_demand(3, 1.0);
            }
            dp.advance_epoch_clock(1, &mut lp, cap, &locked);
        }
        assert_eq!(lp.tenants[&2].lease_limit, 0);
        assert!(lp.tenants[&3].lease_limit >= 152, "lease={}", lp.tenants[&3].lease_limit);
        assert_eq!(lp.num_free_blocks(), cap);
    }

    #[test]
    fn overcommitted_six_tenant_proportional_scaling() {
        let cap = 256usize;
        let ids: Vec<usize> = (0..cap).collect();
        let mut lp = LeasePlane::new(&ids, cap, LeaseMode::StrictLease);
        for tid in 1..=6 {
            lp.set_tenant_policy(tid, 48, 159, 0, 48);
        }
        let mut dp = DpEpochController::new(DpLeaseConfig {
            scratch_reserve: 48,
            epoch_min_ops: 1,
            epoch_max_ops: 1,
            exogenous_clock_only: true,
            ..DpLeaseConfig::default()
        });
        let locked = std::collections::HashSet::new();
        for tid in 1..=6 {
            dp.record_demand(tid, 1.0);
        }
        dp.advance_epoch_clock(1, &mut lp, cap, &locked);
        let sum_leases: usize = lp.tenants.values().map(|t| t.lease_limit).sum();
        let min_lease = lp.tenants.values().map(|t| t.lease_limit).min().unwrap_or(0);
        assert!(sum_leases <= 208, "sum_leases={sum_leases} > 208");
        assert!(min_lease >= 30, "min_lease={min_lease} < 30");
        assert_eq!(lp.sync_cross_tenant_evictions, 0);
        assert_eq!(lp.emergency_cross_evictions, 0);
    }

    #[test]
    fn initial_registration_never_overcommits_elastic_capacity() {
        let cap = 256usize;
        let scratch = 48usize;
        let elastic_cap = cap - scratch;
        let ids: Vec<usize> = (0..cap).collect();
        let mut lp = LeasePlane::new(&ids, cap, LeaseMode::StrictLease);
        for tid in 1..=7 {
            lp.set_tenant_policy(tid, 48, 159, 0, 48);
            lp.cap_leases_to(elastic_cap);
        }
        let sum_leases: usize = lp.tenants.values().map(|t| t.lease_limit).sum();
        assert!(sum_leases <= elastic_cap, "sum_leases={sum_leases} > {elastic_cap}");
    }
}
