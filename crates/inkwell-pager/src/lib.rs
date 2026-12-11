//! Expert pager: the single expert pool (V0.1's duplicate in the runner is
//! gone). Intrusive per-class doubly-linked buckets give O(1) eviction, the
//! online hit counters replace the per-quant fitted table, and the prefetch
//! budget rides the high-priority h2d stream (DESIGN §4).

/// Resident-set entry for one expert.
#[derive(Debug, Clone, Copy)]
pub struct ExpertSlot {
    /// expert id within its layer
    pub expert: u32,
    /// layer visit the expert belongs to
    pub visit: u32,
    /// occupancy generation; 0 marks a free slot
    pub gen: u64,
}

/// The LFU pool over the host-mmap expert tier.
#[derive(Debug)]
pub struct ExpertPool {
    /// pool capacity in experts
    pub capacity: u32,
    /// resident slots, `gen != 0` means occupied
    pub slots: Vec<ExpertSlot>,
}

impl ExpertPool {
    /// A pool of `capacity` empty slots.
    #[must_use]
    pub fn new(capacity: u32) -> Self {
        ExpertPool {
            capacity,
            slots: Vec::new(),
        }
    }
}
