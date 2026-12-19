use caught_verifier::replay::{lru, Counts, OpCounts};
use caught_verifier::trace::Trace;

fn record(timestamp: u64, key: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend(timestamp.to_le_bytes());
    bytes.extend(key.to_le_bytes());
    bytes.extend(4096_u32.to_le_bytes());
    bytes.push(1);
    bytes
}

#[test]
fn golden_lru() {
    let bytes = [
        record(0, 1),
        record(1, 2),
        record(2, 1),
        record(3, 3),
        record(4, 2),
    ]
    .concat();
    let trace = Trace::from_bytes(&bytes).unwrap();
    assert_eq!(
        lru(&trace, 2),
        Counts {
            requests: 5,
            hits: 1,
            misses: 4,
            evictions: 2,
            ops: OpCounts {
                get_requests: 5,
                get_misses: 4,
                scan_requests: 0,
                scan_misses: 0,
            },
        }
    );
    assert_eq!(trace.capacity(1), 1);
}

#[test]
fn rejects_bad_records() {
    assert!(Trace::from_bytes(&[0]).is_err());
    let bytes = [record(2, 1), record(1, 2)].concat();
    assert!(Trace::from_bytes(&bytes).is_err());
}
