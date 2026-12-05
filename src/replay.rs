use crate::trace::Trace;

const NONE: usize = usize::MAX;

#[derive(Debug, PartialEq, Eq)]
pub struct Counts {
    pub requests: usize,
    pub hits: usize,
    pub misses: usize,
    pub evictions: usize,
    pub ops: OpCounts,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct OpCounts {
    pub get_requests: usize,
    pub get_misses: usize,
    pub scan_requests: usize,
    pub scan_misses: usize,
}

impl OpCounts {
    pub fn observe(&mut self, hint: u8, miss: bool) {
        match hint {
            1 => {
                self.get_requests += 1;
                self.get_misses += usize::from(miss);
            }
            2 => {
                self.scan_requests += 1;
                self.scan_misses += usize::from(miss);
            }
            _ => {}
        }
    }
}

pub fn lru(trace: &Trace, capacity: usize) -> Counts {
    let mut resident = vec![NONE; trace.unique_pages];
    let mut slot_keys = vec![NONE; capacity];
    let mut older = vec![NONE; capacity];
    let mut newer = vec![NONE; capacity];
    let mut free = (0..capacity).rev().collect::<Vec<_>>();
    let (mut head, mut tail) = (NONE, NONE);
    let (mut hits, mut evictions) = (0, 0);
    let mut ops = OpCounts::default();

    for request in &trace.requests {
        let id = request.dense_id;
        let slot = resident[id];
        ops.observe(request.op_hint, slot == NONE);
        if slot != NONE {
            hits += 1;
            if slot == tail {
                continue;
            }
            let before = older[slot];
            let after = newer[slot];
            if before == NONE {
                head = after;
            } else {
                newer[before] = after;
            }
            if after != NONE {
                older[after] = before;
            }
        } else if let Some(empty) = free.pop() {
            slot_keys[empty] = id;
            resident[id] = empty;
        } else {
            let victim = head;
            resident[slot_keys[victim]] = NONE;
            slot_keys[victim] = id;
            resident[id] = victim;
            head = newer[victim];
            if head == NONE {
                tail = NONE;
            } else {
                older[head] = NONE;
            }
            evictions += 1;
        }
        let slot = resident[id];
        older[slot] = tail;
        newer[slot] = NONE;
        if tail == NONE {
            head = slot;
        } else {
            newer[tail] = slot;
        }
        tail = slot;
    }
    Counts {
        requests: trace.requests.len(),
        hits,
        misses: trace.requests.len() - hits,
        evictions,
        ops,
    }
}
