use crate::lookup::{LookupMode, ResidentLookup};
use crate::replay::{Counts, OpCounts};
use crate::trace::Trace;

const NONE: usize = usize::MAX;

pub fn sieve(trace: &Trace, capacity: usize) -> Counts {
    sieve_with_lookup(trace, capacity, LookupMode::Dense)
}

pub fn sieve_with_lookup(trace: &Trace, capacity: usize, lookup: LookupMode) -> Counts {
    let mut resident = ResidentLookup::new(lookup, trace.unique_pages, capacity);
    let mut keys = vec![NONE; capacity];
    let mut prev = vec![NONE; capacity];
    let mut next = vec![NONE; capacity];
    let mut visited = vec![false; capacity];
    let mut len = 0;
    let (mut head, mut tail, mut hand) = (NONE, NONE, NONE);
    let (mut hits, mut evictions) = (0, 0);
    let mut ops = OpCounts::default();
    for request in &trace.requests {
        let id = request.dense_id;
        ops.observe(request.op_hint, resident.get(id) == NONE);
        if resident.get(id) != NONE {
            hits += 1;
            visited[resident.get(id)] = true;
            continue;
        }
        let slot = if len < capacity {
            let slot = len;
            len += 1;
            slot
        } else {
            if hand == NONE {
                hand = tail;
            }
            while visited[hand] {
                visited[hand] = false;
                hand = if prev[hand] == NONE { tail } else { prev[hand] };
            }
            let slot = hand;
            hand = prev[slot];
            resident.remove(keys[slot]);
            if prev[slot] == NONE {
                head = next[slot];
            } else {
                next[prev[slot]] = next[slot];
            }
            if next[slot] == NONE {
                tail = prev[slot];
            } else {
                prev[next[slot]] = prev[slot];
            }
            evictions += 1;
            slot
        };
        keys[slot] = id;
        resident.insert(id, slot);
        visited[slot] = false;
        prev[slot] = NONE;
        next[slot] = head;
        if head == NONE {
            tail = slot;
        } else {
            prev[head] = slot;
        }
        head = slot;
    }
    Counts {
        requests: trace.requests.len(),
        hits,
        misses: trace.requests.len() - hits,
        evictions,
        ops,
    }
}
