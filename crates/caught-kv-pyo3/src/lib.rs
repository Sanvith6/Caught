use libloading::{Library, Symbol};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};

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
    small_pct_override: Option<usize>,
    bypass_q: VecDeque<usize>,
    small_q: VecDeque<usize>,
    main_q: VecDeque<usize>,
    ghost_ring: VecDeque<u64>,
    ghost_set: HashSet<u64>,
    meta: HashMap<usize, u64>,
    tier: HashMap<usize, u8>,
    block_hashes: HashMap<usize, u64>,
    resident_state: HashMap<u64, (u64, u8)>,
    has_evicted: bool,
    total_admits: usize,
    bypass_count: usize,
    ghost_hits: usize,
    small_promotions: usize,
}

impl NativeCaughtQueue {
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

    fn record_ghost(&mut self, bhash: u64) {
        if self.ghost_set.contains(&bhash) {
            return;
        }
        if self.ghost_ring.len() >= self.ghost_cap {
            if let Some(old) = self.ghost_ring.pop_front() {
                self.ghost_set.remove(&old);
            }
        }
        self.ghost_ring.push_back(bhash);
        self.ghost_set.insert(bhash);
    }

    fn small_cap(&self) -> usize {
        if let Some(pct) = self.small_pct_override {
            return ((self.total_blocks * pct) / 100).max(1);
        }
        let regs_pct = self.state.regs[7] as usize;
        let base = (self.total_blocks * regs_pct) / 100;
        let floor = ((self.total_blocks * 15) / 100).min(128);
        base.max(floor).max(1)
    }

    fn evict_one_internal(&mut self) -> Option<usize> {
        if let Some(bid) = self.bypass_q.pop_front() {
            if let Some(bhash) = self.block_hashes.remove(&bid) {
                self.resident_state.remove(&bhash);
            }
            self.tier.remove(&bid);
            self.meta.remove(&bid);
            return Some(bid);
        }

        let small_cap = self.small_cap();
        let max_steps = self.small_q.len() + self.main_q.len() + 2;
        for _ in 0..max_steps {
            if self.small_q.len() >= small_cap && !self.small_q.is_empty() {
                let bid = self.small_q.pop_front().unwrap();
                let mut m = self.meta.get(&bid).copied().unwrap_or(0);
                let action = unsafe { (self.small_step_fn)(&mut self.state, &mut m) };
                self.meta.insert(bid, m);
                if action == 1 {
                    self.tier.insert(bid, 2);
                    if let Some(&bhash) = self.block_hashes.get(&bid) {
                        self.resident_state.insert(bhash, (m, 2));
                    }
                    self.main_q.push_back(bid);
                    self.small_promotions += 1;
                } else {
                    self.has_evicted = true;
                    if let Some(bhash) = self.block_hashes.remove(&bid) {
                        self.resident_state.remove(&bhash);
                        self.record_ghost(bhash);
                    }
                    self.tier.remove(&bid);
                    self.meta.remove(&bid);
                    return Some(bid);
                }
            } else if let Some(bid) = self.main_q.pop_front() {
                let mut m = self.meta.get(&bid).copied().unwrap_or(0);
                let action = unsafe { (self.main_step_fn)(&mut self.state, &mut m) };
                self.meta.insert(bid, m);
                if action == 1 {
                    if let Some(&bhash) = self.block_hashes.get(&bid) {
                        self.resident_state.insert(bhash, (m, 2));
                    }
                    self.main_q.push_back(bid);
                } else {
                    self.has_evicted = true;
                    if let Some(bhash) = self.block_hashes.remove(&bid) {
                        self.resident_state.remove(&bhash);
                        self.record_ghost(bhash);
                    }
                    self.tier.remove(&bid);
                    self.meta.remove(&bid);
                    return Some(bid);
                }
            } else if let Some(bid) = self.small_q.pop_front() {
                self.has_evicted = true;
                if let Some(bhash) = self.block_hashes.remove(&bid) {
                    self.resident_state.remove(&bhash);
                    self.record_ghost(bhash);
                }
                self.tier.remove(&bid);
                self.meta.remove(&bid);
                return Some(bid);
            } else {
                break;
            }
        }
        None
    }
}

#[pymethods]
impl NativeCaughtQueue {
    #[new]
    #[pyo3(signature = (library_path, init_block_ids, total_blocks=None, small_pct_override=None))]
    pub fn new(
        library_path: &str,
        init_block_ids: Vec<usize>,
        total_blocks: Option<usize>,
        small_pct_override: Option<usize>,
    ) -> PyResult<Self> {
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

        let cap = total_blocks.unwrap_or_else(|| init_block_ids.len().max(1));
        let mut bypass_q = VecDeque::with_capacity(init_block_ids.len());
        let mut tier = HashMap::with_capacity(init_block_ids.len());
        for bid in init_block_ids {
            bypass_q.push_back(bid);
            tier.insert(bid, 0);
        }

        Ok(Self {
            _lib: lib,
            admit_fn,
            on_hit_fn,
            on_insert_fn,
            small_step_fn,
            main_step_fn,
            state: PolicyState { regs: [0; 8] },
            total_blocks: cap,
            ghost_cap: cap,
            small_pct_override,
            bypass_q,
            small_q: VecDeque::new(),
            main_q: VecDeque::new(),
            ghost_ring: VecDeque::new(),
            ghost_set: HashSet::new(),
            meta: HashMap::new(),
            tier,
            block_hashes: HashMap::new(),
            resident_state: HashMap::new(),
            has_evicted: false,
            total_admits: 0,
            bypass_count: 0,
            ghost_hits: 0,
            small_promotions: 0,
        })
    }

    pub fn num_free_blocks(&self) -> usize {
        self.bypass_q.len() + self.small_q.len() + self.main_q.len()
    }

    pub fn append_id(
        &mut self,
        block_id: usize,
        block_hash: Option<u64>,
        prefix_depth: usize,
        prompt_blocks: usize,
    ) {
        let Some(bhash) = block_hash else {
            self.bypass_q.push_back(block_id);
            self.tier.insert(block_id, 0);
            self.block_hashes.remove(&block_id);
            return;
        };

        self.block_hashes.insert(block_id, bhash);

        if let Some(&(m, t)) = self.resident_state.get(&bhash) {
            self.meta.insert(block_id, m);
            self.tier.insert(block_id, t);
            match t {
                2 => self.main_q.push_back(block_id),
                1 => self.small_q.push_back(block_id),
                _ => self.bypass_q.push_front(block_id),
            }
            return;
        }

        let ghost_hit = self.ghost_set.remove(&bhash);
        if ghost_hit {
            self.ghost_hits += 1;
        }

        let ctx = self.make_ctx(ghost_hit, prefix_depth, prompt_blocks);
        let tier = unsafe { (self.admit_fn)(&mut self.state, ctx) };
        let mut m: u64 = 0;
        unsafe { (self.on_insert_fn)(&mut self.state, &mut m, tier, ctx) };
        self.meta.insert(block_id, m);
        self.tier.insert(block_id, tier);
        self.resident_state.insert(bhash, (m, tier));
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

    pub fn append_n_ids(&mut self, block_ids: Vec<usize>, block_hashes: Vec<Option<u64>>) {
        let prompt_blocks = block_ids.len();
        for (rev_idx, (&bid, &bhash)) in block_ids.iter().zip(block_hashes.iter()).enumerate() {
            let prefix_depth = prompt_blocks.saturating_sub(1 + rev_idx);
            self.append_id(bid, bhash, prefix_depth, prompt_blocks);
        }
    }

    pub fn prepend_n_ids(&mut self, block_ids: Vec<usize>) {
        for &bid in block_ids.iter().rev() {
            self.bypass_q.push_front(bid);
            self.tier.insert(bid, 0);
            self.block_hashes.remove(&bid);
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

    pub fn remove_id(&mut self, block_id: usize, block_hash: Option<u64>) {
        let t = self.tier.get(&block_id).copied().unwrap_or(0);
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
            let ctx = self.make_ctx(false, 0, 0);
            let mut m = self.meta.get(&block_id).copied().unwrap_or(0);
            unsafe { (self.on_hit_fn)(&mut self.state, &mut m, t, ctx) };
            self.meta.insert(block_id, m);
            self.resident_state.insert(bhash, (m, t));
        }
    }

    pub fn get_all_free_block_ids(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.num_free_blocks());
        out.extend(self.bypass_q.iter().copied());
        out.extend(self.small_q.iter().copied());
        out.extend(self.main_q.iter().copied());
        out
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
    Ok(())
}
