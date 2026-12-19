//! Benchmark sampling contract.

/// Validated settings for an official, non-greedy benchmark.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OfficialSampling {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
}

impl OfficialSampling {
    /// Validate the benchmark settings.
    ///
    /// # Errors
    /// The temperature must be finite and strictly positive.
    pub fn new(temperature: f32, top_k: usize, top_p: f32, min_p: f32) -> Result<Self, &'static str> {
        if !(temperature.is_finite() && temperature > 0.0) {
            return Err("official benchmark temperature must be finite and greater than zero");
        }
        Ok(Self { temperature, top_k, top_p, min_p })
    }

    /// Return the validated temperature and sampling filters.
    #[must_use]
    pub const fn settings(self) -> (f32, usize, f32, f32) {
        (self.temperature, self.top_k, self.top_p, self.min_p)
    }
}

/// Explicit non-official deterministic parity mode.
#[derive(Debug, Clone, Copy)]
pub struct ParityGreedy;

#[test]
fn official_temperature_is_strictly_positive_and_finite() {
    for invalid in [0.0, -0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert!(OfficialSampling::new(invalid, 20, 0.95, 0.0).is_err());
    }
    assert!(OfficialSampling::new(0.01, 20, 0.95, 0.0).is_ok());
}
