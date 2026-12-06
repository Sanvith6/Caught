use crate::policy::candidate::{AccessContext, CandidatePolicy, PolicyState};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::fs;
use std::path::Path;

pub struct KvRequest {
    pub timestamp_ms: u64,
    pub input_length: u32,
    pub output_length: u32,
    pub blocks: Vec<usize>,
}

pub struct KvTrace {
    pub unique_blocks: usize,
    pub requests: Vec<KvRequest>,
    pub total_blocks: usize,
    pub total_prefill_cost: u128,
}

#[derive(Debug, Clone)]
pub struct KvCounts {
    pub policy: &'static str,
    pub percent: usize,
    pub capacity: usize,
    pub requests: usize,
    pub total_blocks: usize,
    pub block_hits: usize,
    pub block_hit_rate_pct: f64,
    pub prefill_cost_saved_pct: f64,
}

impl KvTrace {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("read kvbin: {e}"))?;
        if bytes.len() < 12 || &bytes[0..4] != b"CKV1" {
            return Err("invalid CKV1 header".into());
        }
        let num_requests = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let mut pos = 12usize;
        let mut intern: HashMap<u64, usize> = HashMap::new();
        let mut requests = Vec::with_capacity(num_requests);
        let mut total_blocks = 0usize;
        let mut total_prefill_cost = 0u128;

        for _ in 0..num_requests {
            if pos + 20 > bytes.len() {
                return Err("truncated kvbin request header".into());
            }
            let timestamp_ms = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
            let input_length = u32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
            let output_length = u32::from_le_bytes(bytes[pos + 12..pos + 16].try_into().unwrap());
            let n = u32::from_le_bytes(bytes[pos + 16..pos + 20].try_into().unwrap()) as usize;
            pos += 20;
            if pos + n * 8 > bytes.len() {
                return Err("truncated kvbin block ids".into());
            }
            let mut blocks = Vec::with_capacity(n);
            for i in 0..n {
                let raw =
                    u64::from_le_bytes(bytes[pos + i * 8..pos + (i + 1) * 8].try_into().unwrap());
                let next_id = intern.len();
                let id = *intern.entry(raw).or_insert(next_id);
                blocks.push(id);
            }
            pos += n * 8;
            total_blocks += n;
            total_prefill_cost += (n as u128) * (n as u128);
            requests.push(KvRequest {
                timestamp_ms,
                input_length,
                output_length,
                blocks,
            });
        }

        Ok(Self {
            unique_blocks: intern.len(),
            requests,
            total_blocks,
            total_prefill_cost,
        })
    }
}

pub fn replay_vllm_lru(trace: &KvTrace, percent: usize) -> KvCounts {
    let cap = ((trace.unique_blocks * percent) / 100).max(1);
    let mut present = vec![false; trace.unique_blocks];
    let mut pos_in_lru = vec![0usize; trace.unique_blocks];
    let mut prev = vec![usize::MAX; cap];
    let mut next = vec![usize::MAX; cap];
    let mut keys = vec![usize::MAX; cap];
    let (mut head, mut tail, mut len) = (usize::MAX, usize::MAX, 0usize);

    let mut block_hits = 0usize;
    let mut saved_cost = 0u128;

    let touch_or_insert = |id: usize,
                           present: &mut [bool],
                           pos_in_lru: &mut [usize],
                           prev: &mut [usize],
                           next: &mut [usize],
                           keys: &mut [usize],
                           head: &mut usize,
                           tail: &mut usize,
                           len: &mut usize| {
        let slot = if present[id] {
            let s = pos_in_lru[id];
            if s == *head {
                return;
            }
            if prev[s] != usize::MAX {
                next[prev[s]] = next[s];
            }
            if next[s] != usize::MAX {
                prev[next[s]] = prev[s];
            } else {
                *tail = prev[s];
            }
            s
        } else if *len < cap {
            let s = *len;
            *len += 1;
            present[id] = true;
            pos_in_lru[id] = s;
            keys[s] = id;
            s
        } else {
            let s = *tail;
            let old = keys[s];
            present[old] = false;
            if prev[s] != usize::MAX {
                next[prev[s]] = usize::MAX;
                *tail = prev[s];
            } else {
                *head = usize::MAX;
                *tail = usize::MAX;
            }
            present[id] = true;
            pos_in_lru[id] = s;
            keys[s] = id;
            s
        };
        prev[slot] = usize::MAX;
        next[slot] = *head;
        if *head != usize::MAX {
            prev[*head] = slot;
        } else {
            *tail = slot;
        }
        *head = slot;
    };

    for req in &trace.requests {
        let mut prefix_broken = false;
        for (i, &id) in req.blocks.iter().enumerate() {
            if !prefix_broken && present[id] {
                block_hits += 1;
                saved_cost += (2 * i as u128) + 1;
            } else {
                prefix_broken = true;
            }
        }
        // vLLM Reverse-Order LRU: touch/insert in reverse order so leaf blocks are closest to LRU tail.
        for &id in req.blocks.iter().rev() {
            touch_or_insert(
                id,
                &mut present,
                &mut pos_in_lru,
                &mut prev,
                &mut next,
                &mut keys,
                &mut head,
                &mut tail,
                &mut len,
            );
        }
    }

    KvCounts {
        policy: "vllm_lru",
        percent,
        capacity: cap,
        requests: trace.requests.len(),
        total_blocks: trace.total_blocks,
        block_hits,
        block_hit_rate_pct: (block_hits as f64) * 100.0 / (trace.total_blocks.max(1) as f64),
        prefill_cost_saved_pct: (saved_cost as f64) * 100.0
            / (trace.total_prefill_cost.max(1) as f64),
    }
}

pub fn replay_s3fifo(trace: &KvTrace, percent: usize) -> KvCounts {
    let cap = ((trace.unique_blocks * percent) / 100).max(1);
    let small_limit = (cap / 10).max(1);
    let main_limit = cap.saturating_sub(small_limit);
    let mut in_small = vec![false; trace.unique_blocks];
    let mut in_main = vec![false; trace.unique_blocks];
    let mut freq = vec![0u8; trace.unique_blocks];
    let mut ghost = vec![false; trace.unique_blocks];
    let mut small: VecDeque<usize> = VecDeque::with_capacity(small_limit + 2);
    let mut main: VecDeque<usize> = VecDeque::with_capacity(main_limit + 2);
    let mut ghosts: VecDeque<usize> = VecDeque::with_capacity(cap + 2);

    let mut block_hits = 0usize;
    let mut saved_cost = 0u128;

    for req in &trace.requests {
        let mut miss_idx = req.blocks.len();
        for (i, &id) in req.blocks.iter().enumerate() {
            if in_small[id] || in_main[id] {
                block_hits += 1;
                saved_cost += (2 * i as u128) + 1;
                freq[id] = (freq[id] + 1).min(3);
            } else {
                miss_idx = i;
                break;
            }
        }
        for &id in req.blocks[miss_idx..].iter().rev() {
            if in_small[id] || in_main[id] {
                freq[id] = (freq[id] + 1).min(3);
                continue;
            }
            let ghost_hit = ghost[id];
            if ghost_hit {
                ghost[id] = false;
            }
            while small.len() + main.len() >= cap {
                if main.is_empty() || small.len() >= small_limit {
                    if let Some(old) = small.pop_front() {
                        in_small[old] = false;
                        if freq[old] >= 2 && main_limit > 0 {
                            freq[old] = 0;
                            in_main[old] = true;
                            main.push_back(old);
                        } else {
                            freq[old] = 0;
                            if !ghost[old] {
                                if ghosts.len() >= cap {
                                    if let Some(g) = ghosts.pop_front() {
                                        ghost[g] = false;
                                    }
                                }
                                ghost[old] = true;
                                ghosts.push_back(old);
                            }
                        }
                    }
                } else if let Some(old) = main.pop_front() {
                    if freq[old] > 0 {
                        freq[old] -= 1;
                        main.push_back(old);
                    } else {
                        in_main[old] = false;
                    }
                }
            }
            if main_limit > 0 && ghost_hit {
                in_main[id] = true;
                main.push_back(id);
            } else {
                in_small[id] = true;
                small.push_back(id);
            }
            freq[id] = 0;
        }
    }

    KvCounts {
        policy: "s3fifo",
        percent,
        capacity: cap,
        requests: trace.requests.len(),
        total_blocks: trace.total_blocks,
        block_hits,
        block_hit_rate_pct: (block_hits as f64) * 100.0 / (trace.total_blocks.max(1) as f64),
        prefill_cost_saved_pct: (saved_cost as f64) * 100.0
            / (trace.total_prefill_cost.max(1) as f64),
    }
}

pub fn replay_oracle_min(trace: &KvTrace, percent: usize) -> KvCounts {
    let cap = ((trace.unique_blocks * percent) / 100).max(1);
    let mut flat_ids = Vec::with_capacity(trace.total_blocks);
    for req in &trace.requests {
        flat_ids.extend_from_slice(&req.blocks);
    }
    let mut next_use = vec![usize::MAX; flat_ids.len()];
    let mut last_seen = vec![usize::MAX; trace.unique_blocks];
    for idx in (0..flat_ids.len()).rev() {
        let id = flat_ids[idx];
        next_use[idx] = last_seen[id];
        last_seen[id] = idx;
    }

    let mut present = vec![false; trace.unique_blocks];
    let mut current_next = vec![usize::MAX; trace.unique_blocks];
    let mut heap: BinaryHeap<(usize, Reverse<usize>)> = BinaryHeap::with_capacity(cap + 4);
    let mut resident_len = 0usize;

    let mut block_hits = 0usize;
    let mut saved_cost = 0u128;
    let mut flat_idx = 0usize;

    for req in &trace.requests {
        let mut prefix_broken = false;
        for (i, &id) in req.blocks.iter().enumerate() {
            let nu = next_use[flat_idx];
            flat_idx += 1;
            if present[id] {
                if !prefix_broken {
                    block_hits += 1;
                    saved_cost += (2 * i as u128) + 1;
                }
                current_next[id] = nu;
                heap.push((nu, Reverse(id)));
                continue;
            }
            prefix_broken = true;
            if resident_len >= cap {
                while let Some((ev_nu, Reverse(ev_id))) = heap.pop() {
                    if present[ev_id] && current_next[ev_id] == ev_nu {
                        present[ev_id] = false;
                        resident_len -= 1;
                        break;
                    }
                }
            }
            present[id] = true;
            current_next[id] = nu;
            heap.push((nu, Reverse(id)));
            resident_len += 1;
        }
    }

    KvCounts {
        policy: "oracle_min",
        percent,
        capacity: cap,
        requests: trace.requests.len(),
        total_blocks: trace.total_blocks,
        block_hits,
        block_hit_rate_pct: (block_hits as f64) * 100.0 / (trace.total_blocks.max(1) as f64),
        prefill_cost_saved_pct: (saved_cost as f64) * 100.0
            / (trace.total_prefill_cost.max(1) as f64),
    }
}

pub fn replay_kv_candidate<P: CandidatePolicy>(
    trace: &KvTrace,
    percent: usize,
    policy: &mut P,
) -> (KvCounts, usize) {
    const NONE: usize = usize::MAX;
    let cap = ((trace.unique_blocks * percent) / 100).max(1);
    let mut state = PolicyState::default();
    let mut resident_slot = vec![NONE; trace.unique_blocks];
    let mut keys = vec![NONE; cap];
    let mut meta = vec![0u64; cap];
    let mut tier = vec![1u8; cap];
    let q_cap = cap + 1;
    let mut small_q = vec![NONE; q_cap];
    let (mut small_head, mut small_tail, mut small_len) = (0usize, 0usize, 0usize);
    let mut main_q = vec![NONE; q_cap];
    let (mut main_head, mut main_tail, mut main_len) = (0usize, 0usize, 0usize);
    let mut ghost_present = vec![false; trace.unique_blocks];
    let mut ghost_ring = vec![NONE; cap];
    let mut ghost_head = 0usize;
    let mut ghost_len = 0usize;
    let mut len = 0usize;
    let mut block_hits = 0usize;
    let mut saved_cost = 0u128;

    crate::allocation::begin();
    for req in &trace.requests {
        let prompt_blocks = req.blocks.len().min(u16::MAX as usize) as u16;
        let mut miss_idx = req.blocks.len();
        for (i, &id) in req.blocks.iter().enumerate() {
            let slot = resident_slot[id];
            if slot != NONE {
                block_hits += 1;
                saved_cost += (2 * i as u128) + 1;
                let fill_ratio_pct = if len >= cap {
                    100
                } else {
                    (len * 100 / cap) as u8
                };
                let prefix_depth = i.min(u16::MAX as usize) as u16;
                let prefill_cost_bucket = ((i * 4) / req.blocks.len().max(1)).min(3) as u8;
                let ctx = AccessContext {
                    ghost_hit: false,
                    ghost_age_bucket: 0,
                    is_sequential: true,
                    stride_run: 0,
                    fill_ratio_pct,
                    prefix_depth,
                    prompt_blocks,
                    prefill_cost_bucket,
                };
                policy.on_hit(&mut state, &mut meta[slot], tier[slot], ctx);
            } else {
                miss_idx = i;
                break;
            }
        }
        for (i, &id) in req.blocks.iter().enumerate().skip(miss_idx).rev() {
            let slot = resident_slot[id];
            let fill_ratio_pct = if len >= cap {
                100
            } else {
                (len * 100 / cap) as u8
            };
            let prefix_depth = i.min(u16::MAX as usize) as u16;
            let prefill_cost_bucket = ((i * 4) / req.blocks.len().max(1)).min(3) as u8;
            if slot != NONE {
                let ctx = AccessContext {
                    ghost_hit: false,
                    ghost_age_bucket: 0,
                    is_sequential: true,
                    stride_run: 0,
                    fill_ratio_pct,
                    prefix_depth,
                    prompt_blocks,
                    prefill_cost_bucket,
                };
                policy.on_hit(&mut state, &mut meta[slot], tier[slot], ctx);
                continue;
            }
            let ctx = AccessContext {
                ghost_hit: ghost_present[id],
                ghost_age_bucket: 0,
                is_sequential: true,
                stride_run: 0,
                fill_ratio_pct,
                prefix_depth,
                prompt_blocks,
                prefill_cost_bucket,
            };
            let admit_tier = policy.admit(&mut state, ctx);
            if admit_tier == 0 {
                if !ghost_present[id] {
                    if ghost_len == cap {
                        let evicted_g = ghost_ring[ghost_head];
                        ghost_present[evicted_g] = false;
                        ghost_ring[ghost_head] = id;
                        ghost_head = (ghost_head + 1) % cap;
                    } else {
                        let tail_g = (ghost_head + ghost_len) % cap;
                        ghost_ring[tail_g] = id;
                        ghost_len += 1;
                    }
                    ghost_present[id] = true;
                }
                continue;
            }
            let small_pct = if state.regs[7] == 0 {
                10usize
            } else {
                state.regs[7].clamp(5, 40) as usize
            };
            let small_target = (cap * small_pct / 100).max(1);
            let new_slot = if len < cap {
                let s = len;
                len += 1;
                s
            } else {
                let mut chosen = None;
                let mut last = NONE;
                let mut last_from_small = false;
                let mut evict_from_small =
                    small_len > 0 && (small_len >= small_target || main_len == 0);
                for _ in 0..16 {
                    if evict_from_small && small_len > 0 {
                        let s = small_q[small_head];
                        small_head = (small_head + 1) % q_cap;
                        small_len -= 1;
                        last = s;
                        last_from_small = true;
                        if policy.small_step(&mut state, &mut meta[s]) == 1 && cap > 1 {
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
                let (ev_slot, to_ghost) = chosen.unwrap_or((last, last_from_small));
                let old = keys[ev_slot];
                resident_slot[old] = NONE;
                if to_ghost && !ghost_present[old] {
                    if ghost_len == cap {
                        let evicted_g = ghost_ring[ghost_head];
                        ghost_present[evicted_g] = false;
                        ghost_ring[ghost_head] = old;
                        ghost_head = (ghost_head + 1) % cap;
                    } else {
                        let tail_g = (ghost_head + ghost_len) % cap;
                        ghost_ring[tail_g] = old;
                        ghost_len += 1;
                    }
                    ghost_present[old] = true;
                }
                ev_slot
            };
            ghost_present[id] = false;
            keys[new_slot] = id;
            resident_slot[id] = new_slot;
            meta[new_slot] = 0;
            let insert_tier = if admit_tier == 2 && cap > 1 { 2 } else { 1 };
            tier[new_slot] = insert_tier;
            if insert_tier == 2 {
                main_q[main_tail] = new_slot;
                main_tail = (main_tail + 1) % q_cap;
                main_len += 1;
            } else {
                small_q[small_tail] = new_slot;
                small_tail = (small_tail + 1) % q_cap;
                small_len += 1;
            }
            policy.on_insert(&mut state, &mut meta[new_slot], insert_tier, ctx);
        }
    }
    let allocs = crate::allocation::end();
    (
        KvCounts {
            policy: "candidate",
            percent,
            capacity: cap,
            requests: trace.requests.len(),
            total_blocks: trace.total_blocks,
            block_hits,
            block_hit_rate_pct: (block_hits as f64) * 100.0 / (trace.total_blocks.max(1) as f64),
            prefill_cost_saved_pct: (saved_cost as f64) * 100.0
                / (trace.total_prefill_cost.max(1) as f64),
        },
        allocs,
    )
}
