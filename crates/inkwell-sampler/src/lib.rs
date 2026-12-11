//! Sampler: one fused pass over the logits - penalties, bounded-u16 top-k
//! heap over the (up to) 248k-entry vocab, temperature, and pick. The V0.1
//! two-full-array + sort chain is replaced by a single temp buffer (DESIGN
//! §4); P0 ships the parameter types, the chain lands with the engine phase.

/// Sampling parameters for one request.
#[derive(Debug, Clone)]
pub struct Params {
    /// temperature, 0 = greedy
    pub temp: f32,
    /// top-k cut; 0 disables
    pub top_k: u32,
    /// nucleus cut
    pub top_p: f32,
    /// repeat penalty
    pub repeat_penalty: f32,
    /// window the repeat penalty looks back over
    pub repeat_window: u32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            temp: 0.7,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.05,
            repeat_window: 64,
        }
    }
}
