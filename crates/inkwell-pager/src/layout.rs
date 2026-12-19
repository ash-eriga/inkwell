/// Per-layer expert byte geometry.
#[derive(Debug, Clone)]
pub struct ExpertLayout {
    /// bytes of one expert on a given layer (`gate_up` + `down` + scales) / `n_expert`
    pub bytes_per_expert: Vec<usize>,
    /// experts per layer
    pub n_expert: usize,
    /// experts used per token per layer
    pub n_expert_used: usize,
}

impl ExpertLayout {
    /// Maximum expert size over all layers — the bank/slot size.
    #[must_use]
    pub fn slot_bytes(&self) -> usize {
        self.bytes_per_expert.iter().copied().max().unwrap_or(0)
    }
}
