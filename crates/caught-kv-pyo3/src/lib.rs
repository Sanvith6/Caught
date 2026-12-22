use libloading::{Library, Symbol};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::{HashMap, HashSet, VecDeque};

pub mod dp_epoch;
pub mod lease;
pub mod sentinel;
pub mod trait_adapter;
use dp_epoch::{DpEpochController, DpLeaseConfig};
use lease::{LeaseMode, LeasePlane};
use sentinel::{Sentinel, SentinelConfig};
pub use trait_adapter::{CaughtObliviousPolicy, RustTraitPolicy};

#[repr(C)]
#[derive(Clone, Copy)]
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

type AdmitFn = unsafe extern "C" fn(&mut PolicyState, AccessContext) -> u8;
type OnHitFn = unsafe extern "C" fn(&mut PolicyState, &mut u64, u8, AccessContext);
type OnInsertFn = unsafe extern "C" fn(&mut PolicyState, &mut u64, u8, AccessContext);
type StepFn = unsafe extern "C" fn(&mut PolicyState, &mut u64) -> u8;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CaughtMode {
    Observe,
    Shadow,
    Auto,
    Shield,
    StrictLease,
    ElasticNoDp,
    DpLease,
    Oblivious,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActivePolicy {
    Lru,
    Gdsf,
}

#[derive(Clone, Copy, Default)]
struct Slot {
    meta: u64,
    tier: u8,
    has_hash: bool,
    block_hash: u64,
    depth: u32,
    prompt_len: u32,
    owner_tenant: u64,
}

#[derive(Clone, Copy)]
struct GhostEntry {
    evictor_tenant: u64,
    evicted_step: u64,
    prefix_depth: u32,
    prompt_blocks: u32,
}

#[derive(Clone, Default)]
struct TenantXRay {
    requests: usize,
    hits: usize,
    total_flops: u128,
    wasted_flops: u128,
    evicted_noisy_neighbor: usize,
    evicted_pressure: usize,
    cold_start: usize,
    prompt_diverged: usize,
    new_suffix: usize,
    prefix_watermark: usize,
    break_block_hist: HashMap<usize, usize>,
    evicted_by: HashMap<u64, usize>,
}

#[pyclass(unsendable)]
pub struct NativeCaughtQueue {
    _lib: Library,
    admit_fn: AdmitFn,
    on_hit_fn: OnHitFn,
    on_insert_fn: OnInsertFn,
    small_step_fn: StepFn,
    main_step_fn: StepFn,
    state: PolicyState,
    total_blocks: usize,
    ghost_cap: usize,
    mode: CaughtMode,
    active_policy: ActivePolicy,
    current_tenant: u64,
    step_counter: u64,
    lru_q: VecDeque<usize>,
    bypass_q: VecDeque<usize>,
    small_q: VecDeque<usize>,
    main_q: VecDeque<usize>,
    ghost_ring: VecDeque<u64>,
    ghost_map: HashMap<u64, GhostEntry>,
    slots: Vec<Slot>,
    resident_state: HashMap<u64, (u64, u8, u32, u32)>,
    has_evicted: bool,
    total_admits: usize,
    bypass_count: usize,
    ghost_hits: usize,
    small_promotions: usize,
    xray: HashMap<u64, TenantXRay>,
    shadow_window: VecDeque<Vec<u64>>,
    shadow_lru_flop_pct: f64,
    shadow_gdsf_flop_pct: f64,
    projected_gain_pp: f64,
    transitions: Vec<String>,
    lease: LeasePlane,
    dp: DpEpochController,
    sentinel: Sentinel,
    locked_tenants: HashSet<u64>,
}

impl NativeCaughtQueue {
    #[inline]
    fn ensure_slot(&mut self, bid: usize) {
        if bid >= self.slots.len() {
            self.slots.resize(bid + 1, Slot::default());
        }
    }

    #[inline]
    fn make_ctx(&self, ghost_hit: bool, prefix_depth: usize, prompt_blocks: usize) -> AccessContext {
        let fill_ratio_pct = if self.has_evicted {
            100
        } else {
            ((self.resident_state.len() * 100) / self.total_blocks.max(1)).min(100) as u8
        };
        let cost_bucket = if prompt_blocks > 0 {
            ((prefix_depth * 4) / prompt_blocks).min(3) as u8
        } else {
            0
        };
        AccessContext {
            ghost_hit,
            ghost_age_bucket: 0,
            is_sequential: true,
            stride_run: 0,
            fill_ratio_pct,
            prefix_depth: prefix_depth.min(65535) as u16,
            prompt_blocks: prompt_blocks.min(65535) as u16,
            prefill_cost_bucket: cost_bucket,
        }
    }

    #[inline]
    fn record_ghost(&mut self, bhash: u64, depth: u32, prompt_len: u32) {
        if self.ghost_map.contains_key(&bhash) {
            return;
        }
        if self.ghost_ring.len() >= self.ghost_cap {
            if let Some(old) = self.ghost_ring.pop_front() {
                self.ghost_map.remove(&old);
            }
        }
        self.ghost_ring.push_back(bhash);
        self.ghost_map.insert(
            bhash,
            GhostEntry {
                evictor_tenant: self.current_tenant,
                evicted_step: self.step_counter,
                prefix_depth: depth,
                prompt_blocks: prompt_len,
            },
        );
    }

    #[inline]
    fn subtree_score(meta: u64, depth: u32, prompt_len: u32) -> u128 {
        let l = (prompt_len.max(1)) as u128;
        let i = (depth as u128).min(l - 1);
        (meta as u128 + 1) * (l - i) * (l + i + 1)
    }

    fn evict_one_internal(&mut self) -> Option<usize> {
        if self.lease.mode == LeaseMode::StrictLease {
            let slots = &self.slots;
            let bid = self.lease.popleft_strict(self.current_tenant, |b, pin_k| {
                b < slots.len() && slots[b].has_hash && slots[b].depth < pin_k
            })?;
            self.ensure_slot(bid);
            let (has_h, bhash, d, l) = {
                let s = &mut self.slots[bid];
                let res = (s.has_hash, s.block_hash, s.depth, s.prompt_len);
                s.has_hash = false;
                s.tier = 0;
                s.meta = 0;
                res
            };
            if has_h {
                self.has_evicted = true;
                self.resident_state.remove(&bhash);
                self.record_ghost(bhash, d, l);
            }
            return Some(bid);
        }

        if self.active_policy == ActivePolicy::Lru {
            let bid = self.lru_q.pop_front()?;
            self.ensure_slot(bid);
            let (has_h, bhash, d, l) = {
                let s = &mut self.slots[bid];
                let res = (s.has_hash, s.block_hash, s.depth, s.prompt_len);
                s.has_hash = false;
                s.tier = 0;
                s.meta = 0;
                res
            };
            if has_h {
                self.has_evicted = true;
                self.resident_state.remove(&bhash);
                self.record_ghost(bhash, d, l);
            }
            return Some(bid);
        }

        if let Some(bid) = self.bypass_q.pop_front() {
            self.ensure_slot(bid);
            let (has_h, bhash) = {
                let s = &mut self.slots[bid];
                let res = (s.has_hash, s.block_hash);
                s.has_hash = false;
                s.tier = 0;
                s.meta = 0;
                res
            };
            if has_h {
                self.resident_state.remove(&bhash);
            }
            return Some(bid);
        }

        let max_steps = (self.small_q.len() + self.main_q.len()) * 5 + 4;
        for _ in 0..max_steps {
            if !self.small_q.is_empty() {
                let bid = self.small_q.pop_front().unwrap();
                let mut m = self.slots[bid].meta;
                let action = unsafe { (self.small_step_fn)(&mut self.state, &mut m) };
                self.slots[bid].meta = m;
                if action == 1 {
                    let s = &mut self.slots[bid];
                    s.tier = 2;
                    if s.has_hash {
                        self.resident_state
                            .insert(s.block_hash, (m, 2, s.depth, s.prompt_len));
                    }
                    self.main_q.push_back(bid);
                    self.small_promotions += 1;
                } else {
                    self.has_evicted = true;
                    let (has_h, bhash, d, l) = {
                        let s = &mut self.slots[bid];
                        let res = (s.has_hash, s.block_hash, s.depth, s.prompt_len);
                        s.has_hash = false;
                        s.tier = 0;
                        s.meta = 0;
                        res
                    };
                    if has_h {
                        self.resident_state.remove(&bhash);
                        self.record_ghost(bhash, d, l);
                    }
                    return Some(bid);
                }
            } else if !self.main_q.is_empty() {
                let scan_len = self.main_q.len().min(8);
                let mut best_idx = 0;
                let mut best_score = u128::MAX;
                for idx in 0..scan_len {
                    let cand_id = self.main_q[idx];
                    let s = self.slots[cand_id];
                    let score = Self::subtree_score(s.meta, s.depth, s.prompt_len);
                    if score < best_score {
                        best_score = score;
                        best_idx = idx;
                    }
                }
                let bid = self.main_q.remove(best_idx).unwrap();
                let mut m = self.slots[bid].meta;
                let action = unsafe { (self.main_step_fn)(&mut self.state, &mut m) };
                self.slots[bid].meta = m;
                if action == 1 {
                    let s = self.slots[bid];
                    if s.has_hash {
                        self.resident_state
                            .insert(s.block_hash, (m, 2, s.depth, s.prompt_len));
                    }
                    self.main_q.push_back(bid);
                } else {
                    self.has_evicted = true;
                    let (has_h, bhash, d, l) = {
                        let s = &mut self.slots[bid];
                        let res = (s.has_hash, s.block_hash, s.depth, s.prompt_len);
                        s.has_hash = false;
                        s.tier = 0;
                        s.meta = 0;
                        res
                    };
                    if has_h {
                        self.resident_state.remove(&bhash);
                        self.record_ghost(bhash, d, l);
                    }
                    return Some(bid);
                }
            } else {
                break;
            }
        }
        None
    }

    #[inline]
    fn append_one_internal(
        &mut self,
        block_id: usize,
        block_hash: Option<u64>,
        prefix_depth: usize,
        prompt_blocks: usize,
    ) {
        self.ensure_slot(block_id);
        if self.lease.mode == LeaseMode::StrictLease {
            if let Some(bhash) = block_hash {
                let l = (prompt_blocks.max(1)) as u32;
                let d = (prefix_depth as u32).min(l - 1);
                let s = &mut self.slots[block_id];
                s.tier = 1;
                s.has_hash = true;
                s.block_hash = bhash;
                s.depth = d;
                s.prompt_len = l;
                self.resident_state.insert(bhash, (0, 1, d, l));
            } else {
                self.slots[block_id].has_hash = false;
            }
            self.lease.on_append(block_id, self.current_tenant, true, block_hash.is_none());
            return;
        }

        let Some(bhash) = block_hash else {
            if self.active_policy == ActivePolicy::Lru {
                self.lru_q.push_back(block_id);
            } else {
                self.bypass_q.push_back(block_id);
            }
            let s = &mut self.slots[block_id];
            s.tier = 0;
            s.has_hash = false;
            return;
        };

        if self.active_policy == ActivePolicy::Lru {
            let l = (prompt_blocks.max(1)) as u32;
            let d = (prefix_depth as u32).min(l - 1);
            let s = &mut self.slots[block_id];
            s.tier = 1;
            s.has_hash = true;
            s.block_hash = bhash;
            s.depth = d;
            s.prompt_len = l;
            s.owner_tenant = self.current_tenant;
            self.resident_state.insert(bhash, (0, 1, d, l));
            self.lru_q.push_back(block_id);
            return;
        }

        if let Some(&(m, t, prev_d, prev_l)) = self.resident_state.get(&bhash) {
            let l = prev_l.max(prompt_blocks as u32).max(1);
            let d = prev_d.min(l - 1);
            let s = &mut self.slots[block_id];
            s.meta = m;
            s.tier = t;
            s.has_hash = true;
            s.block_hash = bhash;
            s.depth = d;
            s.prompt_len = l;
            s.owner_tenant = self.current_tenant;
            match t {
                2 => self.main_q.push_back(block_id),
                1 => self.small_q.push_back(block_id),
                _ => self.bypass_q.push_front(block_id),
            }
            return;
        }

        let ghost_hit = self.ghost_map.remove(&bhash).is_some();
        if ghost_hit {
            self.ghost_hits += 1;
        }

        let l = (prompt_blocks.max(1)) as u32;
        let d = (prefix_depth as u32).min(l - 1);
        let ctx = self.make_ctx(ghost_hit, d as usize, l as usize);
        let tier = unsafe { (self.admit_fn)(&mut self.state, ctx) };
        let mut m: u64 = 0;
        unsafe { (self.on_insert_fn)(&mut self.state, &mut m, tier, ctx) };

        let s = &mut self.slots[block_id];
        s.meta = m;
        s.tier = tier;
        s.has_hash = true;
        s.block_hash = bhash;
        s.depth = d;
        s.prompt_len = l;
        s.owner_tenant = self.current_tenant;
        self.resident_state.insert(bhash, (m, tier, d, l));
        self.total_admits += 1;

        match tier {
            0 => {
                self.bypass_count += 1;
                self.bypass_q.push_front(block_id);
            }
            2 => self.main_q.push_back(block_id),
            _ => self.small_q.push_back(block_id),
        }
    }

    fn eval_shadow_window(&mut self) {
        if self.shadow_window.len() < 16 {
            return;
        }
        let cap = self.total_blocks.max(1);
        // Arm 0: Stock LRU
        let mut lru_res: HashMap<u64, ()> = HashMap::with_capacity(cap);
        let mut lru_q: VecDeque<u64> = VecDeque::with_capacity(cap);
        let mut lru_total: u128 = 0;
        let mut lru_saved: u128 = 0;
        for req in &self.shadow_window {
            for (d, &h) in req.iter().enumerate() {
                let w = (2 * d + 1) as u128;
                lru_total += w;
                if lru_res.contains_key(&h) {
                    lru_saved += w;
                    if let Some(pos) = lru_q.iter().position(|&x| x == h) {
                        lru_q.remove(pos);
                    }
                    lru_q.push_back(h);
                } else {
                    if lru_q.len() >= cap {
                        if let Some(ev) = lru_q.pop_front() {
                            lru_res.remove(&ev);
                        }
                    }
                    lru_res.insert(h, ());
                    lru_q.push_back(h);
                }
            }
        }

        // Arm 1: Subtree-GDSF (2-hit gated Small -> Main + Ghost)
        let mut g_small: VecDeque<u64> = VecDeque::with_capacity(cap);
        let mut g_main: VecDeque<u64> = VecDeque::with_capacity(cap);
        let mut g_meta: HashMap<u64, (u8, u64, u32, u32)> = HashMap::with_capacity(cap);
        let mut g_ghost: std::collections::HashSet<u64> = std::collections::HashSet::with_capacity(cap);
        let mut g_saved: u128 = 0;
        for req in &self.shadow_window {
            let l = req.len().max(1) as u32;
            for (d, &h) in req.iter().enumerate() {
                let w = (2 * d + 1) as u128;
                if let Some(&(tier, meta, prev_d, prev_l)) = g_meta.get(&h) {
                    g_saved += w;
                    let new_m = meta.saturating_add(1).min(4);
                    let new_l = prev_l.max(l);
                    let new_d = prev_d.min(new_l - 1);
                    if tier == 1 {
                        if let Some(pos) = g_small.iter().position(|&x| x == h) {
                            g_small.remove(pos);
                        }
                        if new_m >= 1 {
                            g_meta.insert(h, (2, new_m, new_d, new_l));
                            g_main.push_back(h);
                        } else {
                            g_meta.insert(h, (1, new_m, new_d, new_l));
                            g_small.push_back(h);
                        }
                    } else {
                        g_meta.insert(h, (2, new_m, new_d, new_l));
                    }
                } else {
                    while g_small.len() + g_main.len() >= cap {
                        if let Some(ev) = g_small.pop_front() {
                            g_meta.remove(&ev);
                            g_ghost.insert(ev);
                        } else if !g_main.is_empty() {
                            let scan = g_main.len().min(8);
                            let mut best_i = 0;
                            let mut best_s = u128::MAX;
                            for i in 0..scan {
                                let ch = g_main[i];
                                let (_, m, cd, cl) = g_meta[&ch];
                                let sc = Self::subtree_score(m, cd, cl);
                                if sc < best_s {
                                    best_s = sc;
                                    best_i = i;
                                }
                            }
                            let ev = g_main.remove(best_i).unwrap();
                            g_meta.remove(&ev);
                            g_ghost.insert(ev);
                        } else {
                            break;
                        }
                    }
                    if g_ghost.remove(&h) {
                        g_meta.insert(h, (2, 1, (d as u32).min(l - 1), l));
                        g_main.push_back(h);
                    } else {
                        g_meta.insert(h, (1, 0, (d as u32).min(l - 1), l));
                        g_small.push_back(h);
                    }
                }
            }
        }

        let tot = lru_total.max(1) as f64;
        self.shadow_lru_flop_pct = (lru_saved as f64 * 100.0) / tot;
        self.shadow_gdsf_flop_pct = (g_saved as f64 * 100.0) / tot;
        self.projected_gain_pp = self.shadow_gdsf_flop_pct - self.shadow_lru_flop_pct;

        if self.mode == CaughtMode::Auto {
            if self.active_policy == ActivePolicy::Lru && self.projected_gain_pp >= 5.0 {
                self.active_policy = ActivePolicy::Gdsf;
                // Migrate lru_q into small_q so no blocks are lost
                while let Some(bid) = self.lru_q.pop_front() {
                    self.slots[bid].tier = 1;
                    self.small_q.push_back(bid);
                }
                let msg = format!(
                    "[caught_autopilot] step={} transition=LRU->Subtree-GDSF shadow_lru={:.2}% shadow_gdsf={:.2}% gain={:+.2}pp",
                    self.step_counter, self.shadow_lru_flop_pct, self.shadow_gdsf_flop_pct, self.projected_gain_pp
                );
                println!("{msg}");
                self.transitions.push(msg);
            } else if self.active_policy == ActivePolicy::Gdsf && self.projected_gain_pp < 1.0 {
                self.active_policy = ActivePolicy::Lru;
                while let Some(bid) = self.bypass_q.pop_front() {
                    self.lru_q.push_back(bid);
                }
                while let Some(bid) = self.small_q.pop_front() {
                    self.lru_q.push_back(bid);
                }
                while let Some(bid) = self.main_q.pop_front() {
                    self.lru_q.push_back(bid);
                }
                let msg = format!(
                    "[caught_autopilot] step={} transition=Subtree-GDSF->LRU shadow_lru={:.2}% shadow_gdsf={:.2}% gain={:+.2}pp",
                    self.step_counter, self.shadow_lru_flop_pct, self.shadow_gdsf_flop_pct, self.projected_gain_pp
                );
                println!("{msg}");
                self.transitions.push(msg);
            }
        }
    }
}

#[pymethods]
impl NativeCaughtQueue {
    #[new]
    #[pyo3(signature = (library_path, init_block_ids, total_blocks=None, small_pct_override=None, mode="shield"))]
    pub fn new(
        library_path: &str,
        init_block_ids: Vec<usize>,
        total_blocks: Option<usize>,
        small_pct_override: Option<usize>,
        mode: &str,
    ) -> PyResult<Self> {
        let _ = small_pct_override;
        let lib = unsafe { Library::new(library_path) }
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to load {library_path}: {e}")))?;

        let (admit_fn, on_hit_fn, on_insert_fn, small_step_fn, main_step_fn) = unsafe {
            let admit: Symbol<AdmitFn> = lib
                .get(b"admit")
                .map_err(|e| PyRuntimeError::new_err(format!("Missing symbol admit: {e}")))?;
            let on_hit: Symbol<OnHitFn> = lib
                .get(b"on_hit")
                .map_err(|e| PyRuntimeError::new_err(format!("Missing symbol on_hit: {e}")))?;
            let on_insert: Symbol<OnInsertFn> = lib
                .get(b"on_insert")
                .map_err(|e| PyRuntimeError::new_err(format!("Missing symbol on_insert: {e}")))?;
            let small_step: Symbol<StepFn> = lib
                .get(b"small_step")
                .map_err(|e| PyRuntimeError::new_err(format!("Missing symbol small_step: {e}")))?;
            let main_step: Symbol<StepFn> = lib
                .get(b"main_step")
                .map_err(|e| PyRuntimeError::new_err(format!("Missing symbol main_step: {e}")))?;
            (*admit, *on_hit, *on_insert, *small_step, *main_step)
        };

        let parsed_mode = match mode {
            "observe" => CaughtMode::Observe,
            "shadow" => CaughtMode::Shadow,
            "auto" => CaughtMode::Auto,
            "strict_lease" => CaughtMode::StrictLease,
            "elastic_no_dp" => CaughtMode::ElasticNoDp,
            "dp_lease" => CaughtMode::DpLease,
            "oblivious" => CaughtMode::Oblivious,
            _ => CaughtMode::Shield,
        };
        let lease_mode = if matches!(parsed_mode, CaughtMode::StrictLease | CaughtMode::ElasticNoDp | CaughtMode::DpLease | CaughtMode::Oblivious) {
            LeaseMode::StrictLease
        } else {
            LeaseMode::Off
        };
        let active_policy = match parsed_mode {
            CaughtMode::Shield => ActivePolicy::Gdsf,
            _ => ActivePolicy::Lru,
        };

        let cap = total_blocks.unwrap_or_else(|| init_block_ids.len().max(1));
        let max_id = init_block_ids.iter().copied().max().unwrap_or(0);
        let mut slots = vec![Slot::default(); max_id + 1];
        let lease = LeasePlane::new(&init_block_ids, cap, lease_mode);
        let mut lru_q = VecDeque::with_capacity(init_block_ids.len());
        let mut bypass_q = VecDeque::with_capacity(init_block_ids.len());
        for bid in init_block_ids {
            if active_policy == ActivePolicy::Lru {
                lru_q.push_back(bid);
            } else {
                bypass_q.push_back(bid);
            }
            slots[bid].tier = 0;
        }

        let ghost_cap = (cap * 4).max(2048);
        Ok(Self {
            _lib: lib,
            admit_fn,
            on_hit_fn,
            on_insert_fn,
            small_step_fn,
            main_step_fn,
            state: PolicyState { regs: [0; 8] },
            total_blocks: cap,
            ghost_cap,
            mode: parsed_mode,
            active_policy,
            current_tenant: 0,
            step_counter: 0,
            lru_q,
            bypass_q,
            small_q: VecDeque::with_capacity(cap),
            main_q: VecDeque::with_capacity(cap),
            ghost_ring: VecDeque::with_capacity(ghost_cap),
            ghost_map: HashMap::with_capacity(ghost_cap),
            slots,
            resident_state: HashMap::with_capacity(cap),
            has_evicted: false,
            total_admits: 0,
            bypass_count: 0,
            ghost_hits: 0,
            small_promotions: 0,
            xray: HashMap::new(),
            shadow_window: VecDeque::with_capacity(40),
            shadow_lru_flop_pct: 0.0,
            shadow_gdsf_flop_pct: 0.0,
            projected_gain_pp: 0.0,
            transitions: Vec::new(),
            lease,
            dp: DpEpochController::new(DpLeaseConfig::default()),
            sentinel: Sentinel::new(SentinelConfig::default()),
            locked_tenants: HashSet::new(),
        })
    }

    pub fn set_tenant(&mut self, tenant_id_hash: u64) {
        self.current_tenant = tenant_id_hash;
    }

    pub fn active_policy_name(&self) -> &'static str {
        match self.active_policy {
            ActivePolicy::Lru => "lru",
            ActivePolicy::Gdsf => "gdsf",
        }
    }

    pub fn num_free_blocks(&self) -> usize {
        if self.lease.mode == LeaseMode::StrictLease {
            return self.lease.num_free_blocks();
        }
        if self.active_policy == ActivePolicy::Lru {
            self.lru_q.len()
        } else {
            self.bypass_q.len() + self.small_q.len() + self.main_q.len()
        }
    }

    pub fn append_id(
        &mut self,
        block_id: usize,
        block_hash: Option<u64>,
        prefix_depth: usize,
        prompt_blocks: usize,
    ) {
        self.append_one_internal(block_id, block_hash, prefix_depth, prompt_blocks);
    }

    pub fn append_n_ids(&mut self, block_ids: Vec<usize>, block_hashes: Vec<Option<u64>>) {
        let prompt_blocks = block_ids.len();
        for (rev_idx, (&bid, &bhash)) in block_ids.iter().zip(block_hashes.iter()).enumerate() {
            let prefix_depth = prompt_blocks.saturating_sub(1 + rev_idx);
            self.append_one_internal(bid, bhash, prefix_depth, prompt_blocks);
        }
    }

    pub fn prepend_n_ids(&mut self, block_ids: Vec<usize>) {
        for &bid in block_ids.iter().rev() {
            self.ensure_slot(bid);
            if self.lease.mode == LeaseMode::StrictLease {
                self.lease.on_prepend(bid);
            } else if self.active_policy == ActivePolicy::Lru {
                self.lru_q.push_front(bid);
            } else {
                self.bypass_q.push_front(bid);
            }
            self.slots[bid].tier = 0;
            self.slots[bid].has_hash = false;
        }
    }

    pub fn popleft_id(&mut self) -> PyResult<usize> {
        self.evict_one_internal()
            .ok_or_else(|| PyRuntimeError::new_err("No free blocks available"))
    }

    pub fn popleft_n_ids(&mut self, n: usize) -> PyResult<Vec<usize>> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let bid = self
                .evict_one_internal()
                .ok_or_else(|| PyRuntimeError::new_err("Not enough free blocks"))?;
            out.push(bid);
        }
        Ok(out)
    }

    pub fn tick_dp_request(&mut self, tenant_hash: u64) {
        if matches!(self.mode, CaughtMode::ElasticNoDp | CaughtMode::DpLease | CaughtMode::Oblivious) {
            if !self.locked_tenants.contains(&tenant_hash) {
                self.dp.record_demand(tenant_hash, 1.0);
            }
            if let Some(grace_vec) = self.dp.tick_op(&mut self.lease, self.total_blocks, &self.locked_tenants) {
                if self.mode == CaughtMode::Oblivious {
                    for (tid, in_grace) in grace_vec {
                        if self.sentinel.evaluate_epoch_track2(tid, in_grace, self.step_counter) {
                            self.locked_tenants.insert(tid);
                            if let Some(tl) = self.lease.tenants.get_mut(&tid) {
                                tl.lease_limit = tl.kv_min;
                            }
                            self.lease.eager_enforce_lease(tid, self.step_counter);
                        }
                    }
                }
            }
        }
    }

    pub fn advance_epoch_clock(&mut self, delta_units: u64) -> bool {
        if matches!(self.mode, CaughtMode::ElasticNoDp | CaughtMode::DpLease | CaughtMode::Oblivious) {
            if let Some(grace_vec) = self.dp.advance_epoch_clock(
                delta_units,
                &mut self.lease,
                self.total_blocks,
                &self.locked_tenants,
            ) {
                if self.mode == CaughtMode::Oblivious {
                    for (tid, in_grace) in grace_vec {
                        if self.sentinel.evaluate_epoch_track2(tid, in_grace, self.step_counter) {
                            self.locked_tenants.insert(tid);
                            if let Some(tl) = self.lease.tenants.get_mut(&tid) {
                                tl.lease_limit = tl.kv_min;
                            }
                            self.lease.eager_enforce_lease(tid, self.step_counter);
                        }
                    }
                }
                return true;
            }
        }
        false
    }

    #[pyo3(signature = (tenant_hash, root_hash, prompt_blocks, had_miss=true, first_miss_block_idx=0, hit_ghost_ring=false, terminal_block_hash=0))]
    pub fn sentinel_observe_request(
        &mut self,
        tenant_hash: u64,
        root_hash: u64,
        prompt_blocks: u32,
        had_miss: bool,
        first_miss_block_idx: usize,
        hit_ghost_ring: bool,
        terminal_block_hash: u64,
    ) -> bool {
        if self.mode != CaughtMode::Oblivious {
            return false;
        }
        self.step_counter += 1;
        let grace = self.dp.expansion_grace_epochs.get(&tenant_hash).copied().unwrap_or(1);
        let in_ghost = hit_ghost_ring || self.ghost_map.contains_key(&root_hash);
        let term = if terminal_block_hash == 0 { root_hash } else { terminal_block_hash };
        let newly_locked = self.sentinel.observe_request(
            tenant_hash,
            root_hash,
            term,
            prompt_blocks,
            had_miss,
            first_miss_block_idx,
            in_ghost,
            grace,
            self.step_counter,
        );
        if newly_locked {
            self.locked_tenants.insert(tenant_hash);
            if let Some(tl) = self.lease.tenants.get_mut(&tenant_hash) {
                tl.lease_limit = tl.kv_min;
            }
            self.lease.eager_enforce_lease(tenant_hash, self.step_counter);
        }
        newly_locked
    }

    pub fn remove_id(&mut self, block_id: usize, block_hash: Option<u64>) {
        self.ensure_slot(block_id);
        if self.lease.mode == LeaseMode::StrictLease {
            self.lease.on_remove(block_id, self.current_tenant);
            return;
        }
        if self.active_policy == ActivePolicy::Lru {
            if let Some(pos) = self.lru_q.iter().position(|&x| x == block_id) {
                self.lru_q.remove(pos);
            }
            return;
        }

        let t = self.slots[block_id].tier;
        match t {
            1 => {
                if let Some(pos) = self.small_q.iter().position(|&x| x == block_id) {
                    self.small_q.remove(pos);
                }
            }
            2 => {
                if let Some(pos) = self.main_q.iter().position(|&x| x == block_id) {
                    self.main_q.remove(pos);
                }
            }
            _ => {
                if let Some(pos) = self.bypass_q.iter().position(|&x| x == block_id) {
                    self.bypass_q.remove(pos);
                }
            }
        }

        if let Some(bhash) = block_hash {
            let s = self.slots[block_id];
            let ctx = self.make_ctx(false, s.depth as usize, s.prompt_len as usize);
            let mut m = s.meta;
            unsafe { (self.on_hit_fn)(&mut self.state, &mut m, t, ctx) };
            self.slots[block_id].meta = m;
            self.resident_state
                .insert(bhash, (m, t, s.depth, s.prompt_len));
        }
    }

    pub fn record_request_attribution(
        &mut self,
        tenant_id_hash: u64,
        block_hashes: Vec<u64>,
        first_miss_hash: Option<u64>,
        first_miss_block_idx: usize,
        prompt_blocks: usize,
    ) {
        self.current_tenant = tenant_id_hash;
        self.step_counter += 1;

        let l = prompt_blocks.max(1);
        let req_flops = (l as u128) * (l as u128);
        let entry = self.xray.entry(tenant_id_hash).or_default();
        entry.requests += 1;
        entry.total_flops += req_flops;

        if let Some(miss_h) = first_miss_hash {
            let saved_flops = (first_miss_block_idx as u128) * (first_miss_block_idx as u128);
            entry.wasted_flops += req_flops.saturating_sub(saved_flops);
            if let Some(ge) = self.ghost_map.get(&miss_h) {
                if ge.evictor_tenant != tenant_id_hash {
                    entry.evicted_noisy_neighbor += 1;
                    *entry.evicted_by.entry(ge.evictor_tenant).or_insert(0) += 1;
                } else {
                    entry.evicted_pressure += 1;
                }
            } else if first_miss_block_idx == 0 {
                entry.cold_start += 1;
            } else if first_miss_block_idx < entry.prefix_watermark {
                entry.prompt_diverged += 1;
                *entry.break_block_hist.entry(first_miss_block_idx).or_insert(0) += 1;
            } else {
                entry.new_suffix += 1;
                entry.prefix_watermark = entry.prefix_watermark.max(first_miss_block_idx);
            }
        } else {
            entry.hits += 1;
            entry.prefix_watermark = entry.prefix_watermark.max(prompt_blocks);
        }

        if matches!(self.mode, CaughtMode::Shadow | CaughtMode::Auto) {
            if self.shadow_window.len() >= 25 {
                self.shadow_window.pop_front();
            }
            self.shadow_window.push_back(block_hashes);
            if self.step_counter % 5 == 0 {
                self.eval_shadow_window();
            }
        }
    }

    pub fn get_xray_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("active_policy", self.active_policy_name())?;
        out.set_item("shadow_lru_flop_pct", self.shadow_lru_flop_pct)?;
        out.set_item("shadow_gdsf_flop_pct", self.shadow_gdsf_flop_pct)?;
        out.set_item("projected_gain_pp", self.projected_gain_pp)?;
        let trans = PyList::new(py, &self.transitions)?;
        out.set_item("transitions", trans)?;

        let tenants = PyDict::new(py);
        for (&tid, tx) in &self.xray {
            let td = PyDict::new(py);
            td.set_item("requests", tx.requests)?;
            td.set_item("hits", tx.hits)?;
            td.set_item("hit_rate_pct", (tx.hits as f64 * 100.0) / tx.requests.max(1) as f64)?;
            td.set_item("wasted_flop_pct", (tx.wasted_flops as f64 * 100.0) / tx.total_flops.max(1) as f64)?;
            td.set_item("evicted_noisy_neighbor", tx.evicted_noisy_neighbor)?;
            td.set_item("evicted_pressure", tx.evicted_pressure)?;
            td.set_item("cold_start", tx.cold_start)?;
            td.set_item("prompt_diverged", tx.prompt_diverged)?;
            td.set_item("new_suffix", tx.new_suffix)?;
            let top_break = tx
                .break_block_hist
                .iter()
                .max_by_key(|(_, &c)| c)
                .map(|(&b, &c)| (b, c));
            td.set_item("top_break_block", top_break)?;
            let top_evictor = tx
                .evicted_by
                .iter()
                .max_by_key(|(_, &c)| c)
                .map(|(&ev, &c)| (ev, c));
            td.set_item("top_evictor", top_evictor)?;
            tenants.set_item(tid, td)?;
        }
        out.set_item("tenants", tenants)?;
        Ok(out)
    }

    pub fn get_all_free_block_ids(&self) -> Vec<usize> {
        if self.lease.mode == LeaseMode::StrictLease {
            return self.lease.get_all_free_block_ids();
        }
        if self.active_policy == ActivePolicy::Lru {
            return self.lru_q.iter().copied().collect();
        }
        let mut out = Vec::with_capacity(self.num_free_blocks());
        out.extend(self.bypass_q.iter().copied());
        out.extend(self.small_q.iter().copied());
        out.extend(self.main_q.iter().copied());
        out
    }

    pub fn set_tenant_policy(
        &mut self,
        tenant_hash: u64,
        kv_min: usize,
        kv_max: usize,
        pin_prefix_blocks: u32,
        lease_limit: usize,
    ) {
        self.lease
            .set_tenant_policy(tenant_hash, kv_min, kv_max, pin_prefix_blocks, lease_limit);
        let elastic_cap = self.total_blocks.saturating_sub(self.dp.cfg.scratch_reserve);
        self.lease.cap_leases_to(elastic_cap);
    }

    pub fn set_default_lease_mode(&mut self, mode: &str) {
        self.lease.mode = match mode {
            "strict_lease" => LeaseMode::StrictLease,
            _ => LeaseMode::Off,
        };
    }

    #[pyo3(signature = (epoch_min_ops=12, epoch_max_ops=18, epsilon_per_epoch=0.40, max_total_epsilon=25.0, delta_max=1.0, lease_quantum=8, max_step_delta=128, decoy_drop_prob=0.15, scratch_reserve=0, noise_floor=1.5, epoch_vote_cap=4.0, rng_seed=42, exogenous_clock_only=None, dormant_after_epochs=None, disable_dp_noise=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_dp_lease(
        &mut self,
        epoch_min_ops: u64,
        epoch_max_ops: u64,
        epsilon_per_epoch: f64,
        max_total_epsilon: f64,
        delta_max: f64,
        lease_quantum: usize,
        max_step_delta: usize,
        decoy_drop_prob: f64,
        scratch_reserve: usize,
        noise_floor: f64,
        epoch_vote_cap: f64,
        rng_seed: u64,
        exogenous_clock_only: Option<bool>,
        dormant_after_epochs: Option<u32>,
        disable_dp_noise: Option<bool>,
    ) {
        self.lease.scratch_reserve = scratch_reserve;
        self.dp = DpEpochController::new(DpLeaseConfig {
            epoch_min_ops,
            epoch_max_ops,
            epsilon_per_epoch,
            max_total_epsilon,
            delta_max,
            lease_quantum,
            max_step_delta,
            decoy_drop_prob,
            scratch_reserve,
            noise_floor,
            epoch_vote_cap,
            exogenous_clock_only: exogenous_clock_only.unwrap_or(false),
            dormant_after_epochs: dormant_after_epochs.unwrap_or(2),
            disable_dp_noise: disable_dp_noise.unwrap_or(false),
            rng_seed,
        });
    }

    pub fn drain_pending_hash_evictions(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.lease.pending_hash_evictions)
    }

    pub fn get_lease_telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("sync_cross_tenant_evictions", self.lease.sync_cross_tenant_evictions)?;
        out.set_item("emergency_cross_evictions", self.lease.emergency_cross_evictions)?;
        out.set_item("pin_protected_skips", self.lease.pin_protected_skips)?;
        out.set_item("virgin_free", self.lease.virgin_q.len())?;
        out.set_item("epochs_completed", self.dp.epochs_completed)?;
        out.set_item("cumulative_epsilon", self.dp.cumulative_epsilon)?;
        out.set_item("budget_frozen_epochs", self.dp.budget_frozen_epochs)?;
        out.set_item("decoy_drops", self.dp.decoy_drops)?;
        out.set_item("slack_random_evictions", self.dp.slack_random_evictions)?;
        out.set_item("sentinel_locked_tenants", self.locked_tenants.len())?;
        let sentinel_stats = PyDict::new(py);
        for (&tid, st) in &self.sentinel.tenants {
            sentinel_stats.set_item(
                tid,
                (
                    st.locked,
                    st.lock_reason,
                    st.max_distinct_eviction_reprobes,
                    st.max_mirror_pairs,
                    st.churn_strikes,
                ),
            )?;
        }
        out.set_item("sentinel_tenants", sentinel_stats)?;
        let td = PyDict::new(py);
        let tenant_leases = PyDict::new(py);
        let mut sum_leases = 0usize;
        let mut total_active = 0usize;
        let mut total_cached_free = 0usize;
        for (&tid, tl) in &self.lease.tenants {
            td.set_item(tid, (tl.active_blocks, tl.cached_free_blocks, tl.lease_limit))?;
            tenant_leases.set_item(tid, tl.lease_limit)?;
            sum_leases += tl.lease_limit;
            total_active += tl.active_blocks;
            total_cached_free += tl.cached_free_blocks;
        }
        out.set_item("tenants", td)?;
        out.set_item("tenant_leases", tenant_leases)?;
        out.set_item("sum_leases", sum_leases)?;
        out.set_item("total_active_blocks", total_active)?;
        out.set_item("virgin_blocks", self.lease.virgin_q.len())?;
        out.set_item("total_cached_free_blocks", total_cached_free)?;
        Ok(out)
    }

    pub fn telemetry(&self) -> (usize, usize, usize, usize) {
        (
            self.total_admits,
            self.bypass_count,
            self.ghost_hits,
            self.small_promotions,
        )
    }
}

#[pymodule]
fn caught_kv_pyo3(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeCaughtQueue>()?;
    m.add_class::<RustTraitPolicy>()?;
    Ok(())
}
