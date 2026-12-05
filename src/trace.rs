use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const RECORD_BYTES: usize = 21;
pub const PAGE_SIZE: u32 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub timestamp: u64,
    pub key: u64,
    pub size: u32,
    pub op_hint: u8,
    pub dense_id: usize,
}

#[derive(Debug)]
pub struct Trace {
    pub requests: Vec<Request>,
    pub unique_pages: usize,
}

impl Trace {
    pub fn read(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|error| error.to_string())?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() || !bytes.len().is_multiple_of(RECORD_BYTES) {
            return Err("trace must contain complete 21-byte records".into());
        }
        let mut requests = Vec::with_capacity(bytes.len() / RECORD_BYTES);
        let mut keys = HashMap::new();
        let mut previous_timestamp = 0;
        for record in bytes.as_chunks::<RECORD_BYTES>().0 {
            let timestamp = u64::from_le_bytes(record[0..8].try_into().expect("fixed slice"));
            let key = u64::from_le_bytes(record[8..16].try_into().expect("fixed slice"));
            let size = u32::from_le_bytes(record[16..20].try_into().expect("fixed slice"));
            let op_hint = record[20];
            if !requests.is_empty() && timestamp < previous_timestamp {
                return Err("timestamps must be nondecreasing".into());
            }
            if size != PAGE_SIZE {
                return Err("size must equal fixed page size".into());
            }
            if op_hint > 3 {
                return Err("unknown operation hint".into());
            }
            let next_id = keys.len();
            let dense_id = *keys.entry(key).or_insert(next_id);
            requests.push(Request {
                timestamp,
                key,
                size,
                op_hint,
                dense_id,
            });
            previous_timestamp = timestamp;
        }
        Ok(Self {
            requests,
            unique_pages: keys.len(),
        })
    }

    #[must_use]
    pub fn capacity(&self, percent: usize) -> usize {
        (self.unique_pages * percent / 100).max(1)
    }
}
