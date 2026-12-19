use crate::replay::{Counts, OpCounts};
use crate::trace::Trace;
use std::collections::BinaryHeap;

/// Offline lower bound for a fixed-block cache with optional bypass admission.
pub fn belady(trace: &Trace, capacity: usize) -> Counts {
    assert!(capacity > 0);
    let mut next = vec![usize::MAX; trace.requests.len()];
    let mut last = vec![usize::MAX; trace.unique_pages];
    for (position, request) in trace.requests.iter().enumerate().rev() {
        next[position] = last[request.dense_id];
        last[request.dense_id] = position;
    }

    let mut present = vec![false; trace.unique_pages];
    let mut generation = vec![0_u64; trace.unique_pages];
    let mut next_for_resident = vec![usize::MAX; trace.unique_pages];
    let mut future = BinaryHeap::new();
    let (mut resident, mut hits, mut evictions) = (0, 0, 0);
    let mut ops = OpCounts::default();

    for (position, request) in trace.requests.iter().enumerate() {
        let key = request.dense_id;
        ops.observe(request.op_hint, !present[key]);
        let next_use = next[position];
        if present[key] {
            hits += 1;
        } else if resident == capacity {
            while let Some(&(victim_next, victim, version)) = future.peek() {
                if present[victim]
                    && generation[victim] == version
                    && next_for_resident[victim] == victim_next
                {
                    break;
                }
                future.pop();
            }
            let &(victim_next, victim, _) = future.peek().expect("full cache has a victim");
            if next_use >= victim_next {
                continue;
            }
            future.pop();
            present[victim] = false;
            evictions += 1;
        } else {
            resident += 1;
        }
        present[key] = true;
        generation[key] = generation[key].wrapping_add(1);
        next_for_resident[key] = next_use;
        future.push((next_use, key, generation[key]));
    }
    Counts {
        requests: trace.requests.len(),
        hits,
        misses: trace.requests.len() - hits,
        evictions,
        ops,
    }
}
