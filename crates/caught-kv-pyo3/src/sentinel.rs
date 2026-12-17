use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Clone, Copy, Debug)]
pub struct SentinelConfig {
    pub window_size: usize,
    pub min_mirror_pairs: usize,
    pub min_track1_reprobes: usize,
    pub min_track2_reprobes: usize,
    pub min_reprobe_ratio: f64,
    pub strikes_to_lock: usize,
}

impl Default for SentinelConfig {
    fn default() -> Self {
        Self {
            window_size: 64,
            min_mirror_pairs: 4,
            min_track1_reprobes: 2,
            min_track2_reprobes: 4,
            min_reprobe_ratio: 0.20,
            strikes_to_lock: 2,
        }
    }
}

#[derive(Default)]
pub struct TenantSentinelState {
    pub window: VecDeque<(u64, bool, bool)>, // (root_hash, is_zero_growth, is_eviction_reprobe)
    pub root_prev_len: HashMap<u64, u32>,
    pub recent_terminal_hashes: HashSet<u64>,
    pub terminal_ring: VecDeque<u64>,
    pub prev_root: Option<u64>,
    pub ops_in_epoch: usize,
    pub epoch_ops: usize,
    pub epoch_eviction_reprobes: usize,
    pub epoch_reprobed_roots: HashSet<u64>,
    pub churn_strikes: usize,
    pub locked: bool,
    pub lock_op: Option<u64>,
    pub lock_reason: &'static str,
    pub max_distinct_eviction_reprobes: usize,
    pub max_mirror_pairs: usize,
}

pub struct Sentinel {
    pub cfg: SentinelConfig,
    pub tenants: HashMap<u64, TenantSentinelState>,
}

impl Sentinel {
    pub fn new(cfg: SentinelConfig) -> Self {
        Self {
            cfg,
            tenants: HashMap::new(),
        }
    }

    pub fn is_locked(&self, tenant_hash: u64) -> bool {
        self.tenants.get(&tenant_hash).is_some_and(|t| t.locked)
    }

    pub fn observe_request(
        &mut self,
        tenant_hash: u64,
        root_hash: u64,
        terminal_block_hash: u64,
        prompt_blocks: u32,
        had_miss: bool,
        first_miss_block_idx: usize,
        hit_ghost_ring: bool,
        expansion_grace: usize,
        op_idx: u64,
    ) -> bool {
        if tenant_hash == 0 {
            return false;
        }
        let st = self.tenants.entry(tenant_hash).or_default();
        if st.lock_reason.is_empty() {
            st.lock_reason = "none";
        }
        if st.locked {
            return false;
        }

        let prev_seen_terminal = st.recent_terminal_hashes.contains(&terminal_block_hash);
        if !prev_seen_terminal {
            if st.terminal_ring.len() >= 128 {
                if let Some(old_t) = st.terminal_ring.pop_front() {
                    st.recent_terminal_hashes.remove(&old_t);
                }
            }
            st.terminal_ring.push_back(terminal_block_hash);
            st.recent_terminal_hashes.insert(terminal_block_hash);
        }

        let prev_len_opt = st.root_prev_len.get(&root_hash).copied();
        let prev_seen_root = prev_len_opt.is_some();
        let is_zero_growth = prev_len_opt.is_some_and(|prev_len| prompt_blocks <= prev_len);
        let is_eviction_miss =
            had_miss && ((first_miss_block_idx == 0 && prev_seen_root) || hit_ghost_ring);
        let is_evicted_root_reprobe =
            had_miss && first_miss_block_idx == 0 && prev_seen_root && is_zero_growth;
        let is_eviction_reprobe =
            (is_eviction_miss && is_zero_growth && prev_seen_terminal) || is_evicted_root_reprobe;

        if st.root_prev_len.len() >= 256 && !st.root_prev_len.contains_key(&root_hash) {
            st.root_prev_len.clear();
        }
        st.root_prev_len
            .entry(root_hash)
            .and_modify(|v| *v = (*v).max(prompt_blocks))
            .or_insert(prompt_blocks);

        if st.window.len() >= self.cfg.window_size {
            st.window.pop_front();
        }
        st.window.push_back((root_hash, is_zero_growth, is_eviction_reprobe));
        st.prev_root = Some(root_hash);
        st.ops_in_epoch += 1;
        st.epoch_ops += 1;
        if is_eviction_reprobe {
            st.epoch_eviction_reprobes += 1;
            st.epoch_reprobed_roots.insert(root_hash);
        }

        let mut ev_reprobed_roots = HashSet::with_capacity(st.window.len());
        let mut ev_reprobe_count = 0usize;
        let mut directed_edges: HashSet<(u64, u64)> = HashSet::with_capacity(st.window.len());
        let mut prev_zg_root: Option<u64> = None;

        for &(rh, is_zg, is_ev_rep) in &st.window {
            if is_ev_rep {
                ev_reprobe_count += 1;
                ev_reprobed_roots.insert(rh);
            }
            if is_zg {
                if let Some(pr) = prev_zg_root {
                    if pr != rh {
                        directed_edges.insert((pr, rh));
                    }
                }
                prev_zg_root = Some(rh);
            } else {
                prev_zg_root = None;
            }
        }

        let mut mirror_pairs = 0usize;
        for &(a, b) in &directed_edges {
            if a < b && directed_edges.contains(&(b, a)) {
                mirror_pairs += 1;
            }
        }

        st.max_distinct_eviction_reprobes = st.max_distinct_eviction_reprobes.max(ev_reprobed_roots.len());
        st.max_mirror_pairs = st.max_mirror_pairs.max(mirror_pairs);

        // Track 1: Mirror-Sweep Fast Path (immediate, never gated by grace or epoch cadence)
        if mirror_pairs >= self.cfg.min_mirror_pairs
            && ev_reprobed_roots.len() >= self.cfg.min_track1_reprobes.max(6)
        {
            st.locked = true;
            st.lock_op = Some(op_idx);
            st.lock_reason = "track1_mirror_sweep";
            return true;
        }
        false
    }

    /// Track 2: Persistent Eviction-Observer Churn (evaluated strictly once per exogenous epoch on fresh counters)
    pub fn evaluate_epoch_track2(
        &mut self,
        tenant_hash: u64,
        in_ramp_grace: bool,
        op_idx: u64,
    ) -> bool {
        let Some(st) = self.tenants.get_mut(&tenant_hash) else {
            return false;
        };
        let mut newly_locked = false;
        if !st.locked {
            if st.epoch_ops == 0 {
                st.churn_strikes = 0;
            } else if !in_ramp_grace {
                let ratio = st.epoch_eviction_reprobes as f64 / st.epoch_ops as f64;
                if st.epoch_reprobed_roots.len() >= self.cfg.min_track2_reprobes.max(8)
                    && ratio >= self.cfg.min_reprobe_ratio
                {
                    st.churn_strikes += 1;
                    if st.churn_strikes >= self.cfg.strikes_to_lock {
                        st.locked = true;
                        st.lock_op = Some(op_idx);
                        st.lock_reason = "track2_persistent_churn";
                        newly_locked = true;
                    }
                } else {
                    st.churn_strikes = st.churn_strikes.saturating_sub(1);
                }
            }
        }
        st.epoch_ops = 0;
        st.epoch_eviction_reprobes = 0;
        st.epoch_reprobed_roots.clear();
        newly_locked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentinel_dual_track_and_zero_false_positive_on_hits() {
        let mut s = Sentinel::new(SentinelConfig::default());
        // 100%-hit multi-doc RAG: had_miss = false -> never locks
        for r in 0..10u64 {
            for m in 0..15u64 {
                assert!(!s.observe_request(1, 100 + m, 900 + r * 15 + m, 14, r == 0, 0, false, 0, r * 15 + m));
            }
        }
        assert!(!s.is_locked(1));

        // Adaptive shuffled-order spy: same terminal_hash + had_miss = true -> Track 2 locks on epoch eval
        for r in 0..8u64 {
            for m in 0..10u64 {
                s.observe_request(2, 1000 + m, 2000 + m, 15, true, 0, false, 0, r * 10 + m);
            }
            s.evaluate_epoch_track2(2, false, (r + 1) * 10);
        }
        assert!(s.is_locked(2));
    }

    #[test]
    fn overcommitted_4_prefix_honest_never_locks_vs_15_probe_spy() {
        let mut s = Sentinel::new(SentinelConfig::default());
        // Honest tenant with 4 distinct prefixes hitting mirror order (0,1,2,3,3,2,1,0)
        for r in 0..10u64 {
            for m in [0u64, 1, 2, 3, 3, 2, 1, 0] {
                s.observe_request(1, 100 + m, 200 + m, 8, true, 0, false, 0, r * 8 + m);
            }
            s.evaluate_epoch_track2(1, false, (r + 1) * 8);
        }
        assert!(!s.is_locked(1), "4-prefix honest tenant should not lock");

        // 15-probe mirror-sweep spy locks immediately via Track 1
        for r in 0..2u64 {
            for m in (0..15u64).chain((0..15u64).rev()) {
                s.observe_request(2, 1000 + m, 2000 + m, 15, true, 0, false, 0, r * 30 + m);
            }
        }
        assert!(s.is_locked(2), "15-probe spy should lock via Track 1");
    }
}
