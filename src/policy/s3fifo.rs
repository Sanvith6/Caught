use crate::replay::{Counts, OpCounts};
use crate::trace::Trace;
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Queue {
    None,
    Small,
    Main,
}

pub fn s3fifo(trace: &Trace, capacity: usize) -> Counts {
    let small_limit = (capacity / 10).max(1);
    let main_limit = capacity - small_limit;
    let mut queue = vec![Queue::None; trace.unique_pages];
    let mut freq = vec![0_u8; trace.unique_pages];
    let mut ghost = vec![false; trace.unique_pages];
    let mut small: VecDeque<usize> = VecDeque::with_capacity(capacity + 1);
    let mut main: VecDeque<usize> = VecDeque::with_capacity(capacity + 1);
    let mut ghosts: VecDeque<usize> = VecDeque::with_capacity(capacity + 1);
    let (mut hits, mut evictions) = (0, 0);
    let mut ops = OpCounts::default();
    for request in &trace.requests {
        let id = request.dense_id;
        ops.observe(request.op_hint, queue[id] == Queue::None);
        if queue[id] != Queue::None {
            hits += 1;
            freq[id] = saturating_frequency(freq[id]);
            continue;
        }
        let ghost_hit = ghost[id];
        if ghost_hit {
            ghost[id] = false;
            if let Some(position) = ghosts.iter().position(|&entry| entry == id) {
                ghosts.remove(position);
            }
        }
        let had_evicted = small.len() + main.len() == capacity;
        while small.len() + main.len() == capacity {
            let evict_small = !small.is_empty() && main.len() <= main_limit;
            if evict_small {
                while let Some(old) = small.pop_front() {
                    if freq[old] >= 2 && main_limit > 0 {
                        queue[old] = Queue::Main;
                        freq[old] = 0;
                        main.push_back(old);
                    } else {
                        queue[old] = Queue::None;
                        freq[old] = 0;
                        evictions += 1;
                        if !ghost[old] {
                            if ghosts.len() == capacity {
                                ghost[ghosts.pop_front().expect("full ghost queue")] = false;
                            }
                            ghost[old] = true;
                            ghosts.push_back(old);
                        }
                        break;
                    }
                }
            } else {
                evict_main(&mut main, &mut queue, &mut freq, &mut evictions);
            }
        }
        if main_limit > 0 && (ghost_hit || (!had_evicted && small.len() >= small_limit)) {
            queue[id] = Queue::Main;
            main.push_back(id);
        } else {
            queue[id] = Queue::Small;
            small.push_back(id);
        }
        freq[id] = 0;
    }
    Counts {
        requests: trace.requests.len(),
        hits,
        misses: trace.requests.len() - hits,
        evictions,
        ops,
    }
}

#[must_use]
pub fn saturating_frequency(current: u8) -> u8 {
    current.saturating_add(1).min(3)
}

fn evict_main(
    main: &mut VecDeque<usize>,
    queue: &mut [Queue],
    freq: &mut [u8],
    evictions: &mut usize,
) {
    loop {
        let old = main.pop_front().expect("main queue has victim");
        if freq[old] > 0 {
            freq[old] -= 1;
            main.push_back(old);
        } else {
            queue[old] = Queue::None;
            *evictions += 1;
            break;
        }
    }
}
