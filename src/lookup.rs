use std::collections::HashMap;

const NONE: usize = usize::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookupMode {
    Dense,
    Resident,
}

pub enum ResidentLookup {
    Dense(Vec<usize>),
    Resident(HashMap<usize, usize>),
}

impl ResidentLookup {
    pub fn new(mode: LookupMode, unique_pages: usize, capacity: usize) -> Self {
        match mode {
            LookupMode::Dense => Self::Dense(vec![NONE; unique_pages]),
            LookupMode::Resident => {
                Self::Resident(HashMap::with_capacity(capacity.saturating_mul(4)))
            }
        }
    }

    #[inline]
    pub fn get(&self, id: usize) -> usize {
        match self {
            Self::Dense(slots) => slots[id],
            Self::Resident(slots) => slots.get(&id).copied().unwrap_or(NONE),
        }
    }

    #[inline]
    pub fn insert(&mut self, id: usize, slot: usize) {
        match self {
            Self::Dense(slots) => slots[id] = slot,
            Self::Resident(slots) => {
                slots.insert(id, slot);
            }
        }
    }

    #[inline]
    pub fn remove(&mut self, id: usize) {
        match self {
            Self::Dense(slots) => slots[id] = NONE,
            Self::Resident(slots) => {
                slots.remove(&id);
            }
        }
    }
}
