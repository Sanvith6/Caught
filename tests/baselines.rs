use caught_verifier::policy::candidate::{
    replay, AccessContext, CandidatePolicy, PageMeta, PolicyState, ScanGuard,
};
use caught_verifier::policy::s3fifo::{s3fifo, saturating_frequency};
use caught_verifier::policy::sieve::sieve;
use caught_verifier::trace::Trace;

fn trace(keys: &[u64]) -> Trace {
    let mut bytes = Vec::new();
    for (timestamp, &key) in keys.iter().enumerate() {
        bytes.extend((timestamp as u64).to_le_bytes());
        bytes.extend(key.to_le_bytes());
        bytes.extend(4096_u32.to_le_bytes());
        bytes.push(0);
    }
    Trace::from_bytes(&bytes).unwrap()
}

#[test]
fn sieve_clears_all_visited_and_wraps() {
    let counts = sieve(&trace(&[1, 2, 3, 1, 2, 3, 4, 2, 5]), 3);
    assert_eq!(counts.requests, 9);
    assert_eq!(counts.hits, 4);
    assert_eq!(counts.evictions, 2);
}

#[test]
fn s3fifo_promotes_ghost_hit() {
    let counts = s3fifo(&trace(&[1, 2, 3, 1, 4, 1]), 2);
    assert_eq!(counts.requests, 6);
    assert_eq!(counts.hits, 1);
    assert!(counts.evictions >= 2);
}

#[test]
fn s3fifo_counter_saturates_at_three() {
    let mut frequency = 0;
    for _ in 0..10 {
        frequency = saturating_frequency(frequency);
    }
    assert_eq!(frequency, 3);
}

#[test]
fn capacity_one_is_valid() {
    let input = trace(&[1, 1, 2, 1, 2]);
    assert_eq!(sieve(&input, 1).misses, 4);
    assert_eq!(s3fifo(&input, 1).misses, 4);
    assert_eq!(replay(&input, 1, &mut ScanGuard).unwrap().misses, 4);
}

#[test]
fn scanguard_marks_hit_and_ages_once() {
    let mut policy = ScanGuard;
    let mut state = PolicyState::default();
    let mut meta: PageMeta = 0;
    let context = AccessContext {
        ghost_hit: false,
        ghost_age_bucket: 0,
        is_sequential: false,
        stride_run: 0,
        fill_ratio_pct: 100,
        prefix_depth: 0,
        prompt_blocks: 0,
        prefill_cost_bucket: 0,
    };
    policy.on_hit(&mut state, &mut meta, 1, context);
    assert_eq!(policy.small_step(&mut state, &mut meta), 1);
    assert_eq!(policy.small_step(&mut state, &mut meta), 0);
    assert_eq!(std::mem::size_of::<PolicyState>(), 64);
}
