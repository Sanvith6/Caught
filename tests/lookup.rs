use caught_verifier::lookup::LookupMode;
use caught_verifier::policy::candidate::{replay_with_lookup, ScanGuard};
use caught_verifier::policy::sieve::sieve_with_lookup;
use caught_verifier::trace::Trace;

fn trace(seed: u64) -> Trace {
    let mut bytes = Vec::with_capacity(21 * 100_000);
    let mut state = seed;
    for timestamp in 0..100_000_u64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let key = if timestamp % 5 == 0 {
            timestamp / 5 % 3_000 + 20_000
        } else {
            (state >> 32) % 1_200
        };
        bytes.extend(timestamp.to_le_bytes());
        bytes.extend(key.to_le_bytes());
        bytes.extend(4_096_u32.to_le_bytes());
        bytes.push(if timestamp % 5 == 0 { 2 } else { 1 });
    }
    Trace::from_bytes(&bytes).expect("valid generated trace")
}

#[test]
fn resident_lookup_has_exact_dense_miss_parity() {
    for seed in [1, 7, 42] {
        let input = trace(seed);
        for percent in [1, 5, 15] {
            let capacity = input.capacity(percent);
            let dense = sieve_with_lookup(&input, capacity, LookupMode::Dense);
            let resident = sieve_with_lookup(&input, capacity, LookupMode::Resident);
            assert_eq!(dense.misses, resident.misses);
            let (dense, _) =
                replay_with_lookup(&input, capacity, &mut ScanGuard, LookupMode::Dense).unwrap();
            let (resident, diagnostics) =
                replay_with_lookup(&input, capacity, &mut ScanGuard, LookupMode::Resident).unwrap();
            assert_eq!(dense.misses, resident.misses);
            assert_eq!(diagnostics.hot_path_allocations, 0);
        }
    }
}
