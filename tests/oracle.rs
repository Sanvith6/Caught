use caught_verifier::policy::oracle::belady;
use caught_verifier::trace::Trace;

fn trace(keys: &[u64]) -> Trace {
    let mut bytes = Vec::with_capacity(keys.len() * 21);
    for (timestamp, key) in keys.iter().enumerate() {
        bytes.extend((timestamp as u64).to_le_bytes());
        bytes.extend(key.to_le_bytes());
        bytes.extend(4096_u32.to_le_bytes());
        bytes.push(0);
    }
    Trace::from_bytes(&bytes).unwrap()
}

fn brute_force(keys: &[u64], capacity: u32, position: usize, resident: u8) -> usize {
    if position == keys.len() {
        return 0;
    }
    let bit = 1_u8 << keys[position];
    if resident & bit != 0 {
        return brute_force(keys, capacity, position + 1, resident);
    }
    let bypass = brute_force(keys, capacity, position + 1, resident);
    let admit = if resident.count_ones() < capacity {
        brute_force(keys, capacity, position + 1, resident | bit)
    } else {
        (0..3)
            .map(|victim| 1_u8 << victim)
            .filter(|victim| resident & victim != 0)
            .map(|victim| brute_force(keys, capacity, position + 1, (resident & !victim) | bit))
            .min()
            .unwrap()
    };
    1 + bypass.min(admit)
}

#[test]
fn belady_matches_exhaustive_optimum() {
    for pattern in 0..3_usize.pow(6) {
        let mut pattern = pattern;
        let mut keys = [0_u64; 6];
        for key in &mut keys {
            *key = (pattern % 3) as u64;
            pattern /= 3;
        }
        let input = trace(&keys);
        for capacity in 1..=2 {
            assert_eq!(
                belady(&input, capacity).misses,
                brute_force(&keys, capacity as u32, 0, 0),
                "keys={keys:?}, capacity={capacity}"
            );
        }
    }
}
