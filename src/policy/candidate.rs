use crate::lookup::{LookupMode, ResidentLookup};
use crate::replay::{Counts, OpCounts};
use crate::trace::Trace;

const NONE: usize = usize::MAX;

#[repr(C)]
#[derive(Default)]
pub struct PolicyState {
    pub regs: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AccessContext {
    pub ghost_hit: bool,
    pub ghost_age_bucket: u8,
    pub is_sequential: bool,
    pub stride_run: u8,
    pub fill_ratio_pct: u8,
    pub prefix_depth: u16,
    pub prompt_blocks: u16,
    pub prefill_cost_bucket: u8,
}

pub type PageMeta = u64;

#[derive(Default)]
struct StreamTracker {
    entries: [(u64, u8); 32],
    valid: [bool; 32],
}

impl StreamTracker {
    fn observe(&mut self, key: u64) -> (bool, u8) {
        let index = ((key >> 4) & 31) as usize;
        let run = if self.valid[index] && self.entries[index].0.checked_add(1) == Some(key) {
            self.entries[index].1.saturating_add(1)
        } else {
            0
        };
        self.entries[index] = (key, run);
        self.valid[index] = true;
        if run > 0 {
            (true, run)
        } else {
            (false, 0)
        }
    }
}

struct GhostRing {
    present: Vec<bool>,
    previous: Vec<usize>,
    next: Vec<usize>,
    birth: Vec<usize>,
    head: usize,
    tail: usize,
    len: usize,
    capacity: usize,
}

impl GhostRing {
    fn new(unique_pages: usize, capacity: usize) -> Self {
        Self {
            present: vec![false; unique_pages],
            previous: vec![NONE; unique_pages],
            next: vec![NONE; unique_pages],
            birth: vec![0; unique_pages],
            head: NONE,
            tail: NONE,
            len: 0,
            capacity,
        }
    }
    fn remove(&mut self, id: usize) {
        if !self.present[id] {
            return;
        }
        let before = self.previous[id];
        let after = self.next[id];
        if before == NONE {
            self.head = after;
        } else {
            self.next[before] = after;
        }
        if after == NONE {
            self.tail = before;
        } else {
            self.previous[after] = before;
        }
        self.present[id] = false;
        self.len -= 1;
    }
    fn insert(&mut self, id: usize, clock: usize) {
        if self.present[id] {
            self.remove(id);
        }
        if self.len == self.capacity {
            self.remove(self.head);
        }
        self.previous[id] = self.tail;
        self.next[id] = NONE;
        if self.tail == NONE {
            self.head = id;
        } else {
            self.next[self.tail] = id;
        }
        self.tail = id;
        self.present[id] = true;
        self.birth[id] = clock;
        self.len += 1;
    }
    fn age_bucket(&self, id: usize, clock: usize) -> u8 {
        if !self.present[id] {
            0
        } else {
            (clock.saturating_sub(self.birth[id]) * 4 / self.capacity).min(3) as u8
        }
    }
}

pub trait CandidatePolicy {
    fn admit(&mut self, state: &mut PolicyState, context: AccessContext) -> u8;
    fn on_hit(
        &mut self,
        state: &mut PolicyState,
        meta: &mut PageMeta,
        tier: u8,
        context: AccessContext,
    );
    fn on_insert(
        &mut self,
        state: &mut PolicyState,
        meta: &mut PageMeta,
        tier: u8,
        context: AccessContext,
    );
    fn small_step(&mut self, state: &mut PolicyState, meta: &mut PageMeta) -> u8;
    fn main_step(&mut self, state: &mut PolicyState, meta: &mut PageMeta) -> u8;
}

pub struct ScanGuard;

#[derive(Debug, Default)]
pub struct CandidateDiagnostics {
    pub bypasses: usize,
    pub scan_bypasses: usize,
    pub get_bypasses: usize,
    pub forced_evictions: usize,
    pub max_probes: usize,
    pub hot_path_allocations: usize,
}

impl CandidatePolicy for ScanGuard {
    fn admit(&mut self, state: &mut PolicyState, context: AccessContext) -> u8 {
        let _ = state;
        if context.stride_run >= 3 && !context.ghost_hit && context.fill_ratio_pct >= 90 {
            0
        } else {
            1
        }
    }
    fn on_hit(
        &mut self,
        state: &mut PolicyState,
        meta: &mut PageMeta,
        _tier: u8,
        context: AccessContext,
    ) {
        *meta = 1;
        let _ = (state, context);
    }
    fn on_insert(&mut self, _: &mut PolicyState, meta: &mut PageMeta, _: u8, _: AccessContext) {
        *meta = 0;
    }
    fn small_step(&mut self, state: &mut PolicyState, meta: &mut PageMeta) -> u8 {
        let _ = state;
        if *meta == 0 {
            0
        } else {
            *meta = 0;
            1
        }
    }
    fn main_step(&mut self, state: &mut PolicyState, meta: &mut PageMeta) -> u8 {
        let _ = state;
        if *meta == 0 {
            0
        } else {
            *meta = 0;
            1
        }
    }
}

pub fn replay<P: CandidatePolicy>(
    trace: &Trace,
    capacity: usize,
    policy: &mut P,
) -> Result<Counts, String> {
    replay_with_diagnostics(trace, capacity, policy).map(|(counts, _)| counts)
}

pub fn replay_with_diagnostics<P: CandidatePolicy>(
    trace: &Trace,
    capacity: usize,
    policy: &mut P,
) -> Result<(Counts, CandidateDiagnostics), String> {
    replay_with_lookup(trace, capacity, policy, LookupMode::Dense)
}

pub fn replay_with_lookup<P: CandidatePolicy>(
    trace: &Trace,
    capacity: usize,
    policy: &mut P,
    lookup: LookupMode,
) -> Result<(Counts, CandidateDiagnostics), String> {
    let mut diagnostics = CandidateDiagnostics::default();
    let mut state = PolicyState::default();
    let mut resident = ResidentLookup::new(lookup, trace.unique_pages, capacity);
    let mut keys = vec![NONE; capacity];
    let mut meta = vec![0; capacity];
    let mut tier = vec![1u8; capacity];
    let q_cap = capacity + 1;
    let mut small_q = vec![NONE; q_cap];
    let (mut small_head, mut small_tail, mut small_len) = (0usize, 0usize, 0usize);
    let mut main_q = vec![NONE; q_cap];
    let (mut main_head, mut main_tail, mut main_len) = (0usize, 0usize, 0usize);
    let mut ghosts = GhostRing::new(trace.unique_pages, capacity);
    let (mut len, mut hits, mut evictions) = (0usize, 0usize, 0usize);
    let mut streams = StreamTracker::default();
    let mut ops = OpCounts::default();
    crate::allocation::begin();
    for (clock, request) in trace.requests.iter().enumerate() {
        let (sequential, stride_run) = streams.observe(request.key);
        let id = request.dense_id;
        let slot = resident.get(id);
        let is_miss = slot == NONE;
        ops.observe(request.op_hint, is_miss);
        let fill_ratio_pct = if len >= capacity {
            100
        } else {
            (len * 100 / capacity) as u8
        };
        if !is_miss {
            hits += 1;
            let context = AccessContext {
                ghost_hit: false,
                ghost_age_bucket: 0,
                is_sequential: sequential,
                stride_run,
                fill_ratio_pct,
                prefix_depth: 0,
                prompt_blocks: 0,
                prefill_cost_bucket: 0,
            };
            policy.on_hit(&mut state, &mut meta[slot], tier[slot], context);
            continue;
        }
        let context = AccessContext {
            ghost_hit: ghosts.present[id],
            ghost_age_bucket: ghosts.age_bucket(id, clock),
            is_sequential: sequential,
            stride_run,
            fill_ratio_pct,
            prefix_depth: 0,
            prompt_blocks: 0,
            prefill_cost_bucket: 0,
        };
        let admit_tier = policy.admit(&mut state, context);
        if admit_tier == 0 {
            diagnostics.bypasses += 1;
            diagnostics.scan_bypasses += usize::from(request.op_hint == 2);
            diagnostics.get_bypasses += usize::from(request.op_hint == 1);
            ghosts.insert(id, clock);
            continue;
        }
        let small_pct = if state.regs[7] == 0 {
            10usize
        } else {
            state.regs[7].clamp(5, 40) as usize
        };
        let small_target = (capacity * small_pct / 100).max(1);
        let slot = if len < capacity {
            let slot = len;
            len += 1;
            slot
        } else {
            let mut chosen = None;
            let mut last = NONE;
            let mut last_from_small = false;
            let mut probes = 0usize;
            let mut evict_from_small =
                small_len > 0 && (small_len >= small_target || main_len == 0);
            for _ in 0..16 {
                probes += 1;
                if evict_from_small && small_len > 0 {
                    let s = small_q[small_head];
                    small_head = (small_head + 1) % q_cap;
                    small_len -= 1;
                    last = s;
                    last_from_small = true;
                    if policy.small_step(&mut state, &mut meta[s]) == 1 && capacity > 1 {
                        meta[s] = 0;
                        tier[s] = 2;
                        main_q[main_tail] = s;
                        main_tail = (main_tail + 1) % q_cap;
                        main_len += 1;
                        if small_len == 0 {
                            evict_from_small = false;
                        }
                    } else {
                        chosen = Some((s, true));
                        break;
                    }
                } else if main_len > 0 {
                    let s = main_q[main_head];
                    main_head = (main_head + 1) % q_cap;
                    main_len -= 1;
                    last = s;
                    last_from_small = false;
                    let act = policy.main_step(&mut state, &mut meta[s]);
                    if act == 1 {
                        main_q[main_tail] = s;
                        main_tail = (main_tail + 1) % q_cap;
                        main_len += 1;
                    } else if act == 2 {
                        tier[s] = 1;
                        small_q[small_tail] = s;
                        small_tail = (small_tail + 1) % q_cap;
                        small_len += 1;
                    } else {
                        chosen = Some((s, false));
                        break;
                    }
                }
            }
            diagnostics.max_probes = diagnostics.max_probes.max(probes);
            let (slot, to_ghost) = match chosen {
                Some(v) => v,
                None => {
                    diagnostics.forced_evictions += 1;
                    (last, last_from_small)
                }
            };
            let old = keys[slot];
            resident.remove(old);
            evictions += 1;
            if to_ghost {
                ghosts.insert(old, clock);
            }
            slot
        };
        ghosts.remove(id);
        keys[slot] = id;
        resident.insert(id, slot);
        meta[slot] = 0;
        let insert_tier = if admit_tier == 2 && capacity > 1 {
            2
        } else {
            1
        };
        tier[slot] = insert_tier;
        if insert_tier == 2 {
            main_q[main_tail] = slot;
            main_tail = (main_tail + 1) % q_cap;
            main_len += 1;
        } else {
            small_q[small_tail] = slot;
            small_tail = (small_tail + 1) % q_cap;
            small_len += 1;
        }
        policy.on_insert(&mut state, &mut meta[slot], insert_tier, context);
    }
    diagnostics.hot_path_allocations = crate::allocation::end();
    Ok((
        Counts {
            requests: trace.requests.len(),
            hits,
            misses: trace.requests.len() - hits,
            evictions,
            ops,
        },
        diagnostics,
    ))
}

#[cfg(test)]
mod tests {
    use super::StreamTracker;

    #[test]
    fn continues_stream_across_interleaved_gets() {
        let mut tracker = StreamTracker::default();
        assert_eq!(tracker.observe(100), (false, 0));
        assert_eq!(tracker.observe(1_000), (false, 0));
        assert_eq!(tracker.observe(101), (true, 1));
        assert_eq!(tracker.observe(2_000), (false, 0));
        assert_eq!(tracker.observe(102), (true, 2));
        assert_eq!(tracker.observe(3_000), (false, 0));
        assert_eq!(tracker.observe(103), (true, 3));
    }

    #[test]
    fn direct_mapped_collision_and_block_boundary() {
        let mut tracker = StreamTracker::default();
        assert_eq!(tracker.observe(16), (false, 0));
        assert_eq!(tracker.observe(17), (true, 1));
        assert_eq!(tracker.observe(528), (false, 0));
        assert_eq!(tracker.observe(18), (false, 0));
        for key in 19..31 {
            tracker.observe(key);
        }
        assert_eq!(tracker.observe(31), (true, 13));
        assert_eq!(tracker.observe(32), (false, 0));
        tracker.observe(u64::MAX);
        assert_eq!(tracker.observe(0), (false, 0));
    }

    #[test]
    fn scan_stream_survives_repeated_interleaved_gets() {
        let mut tracker = StreamTracker::default();
        tracker.observe(10_600);
        for index in 1..=40 {
            tracker.observe(1_000 + index * 512);
            let (sequential, run) = tracker.observe(10_600 + index);
            assert_eq!(sequential, (10_600 + index) % 16 != 0);
            assert!(run <= 15);
        }
    }
}
