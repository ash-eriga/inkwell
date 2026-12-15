//! Element formats the engine stores weights and state in. The loader reads
//! the per-tensor format from the shard map; kernels switch on these enums.

/// Element type of a tensor as stored or computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    /// IEEE binary32, the compute dtype of every kernel
    F32,
    /// IEEE binary16 (KV default, scales)
    F16,
    /// brain float 16 (indexer weights, Engram)
    BF16,
    /// E4M3 float8, opt-in KV format
    E4M3,
    /// GGUF-native `Q8_0` blocks (32 values, one f16 scale), opt-in KV format
    Q8_0,
    /// EXL3 trellis-packed weights at a per-tensor bit rate
    Exl3(Exl3K),
}

/// EXL3 trellis bit rate `K`. The kernel set covers the seven shipped rates;
/// K=1.5 and 2.5 pack two values per nibble family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exl3K {
    /// 1.5 bits per weight
    K1_5,
    /// 2 bits per weight
    K2,
    /// 2.5 bits per weight
    K2_5,
    /// 3 bits per weight
    K3,
    /// 3.5 bits per weight
    K3_5,
    /// 4 bits per weight
    K4,
    /// 5 bits per weight
    K5,
}

impl Exl3K {
    /// Trellis dimension `2^K` of this rate.
    #[must_use]
    pub fn trellis_size(self) -> u32 {
        match self {
            Exl3K::K1_5 | Exl3K::K2 => 4,
            Exl3K::K2_5 | Exl3K::K3 => 8,
            Exl3K::K3_5 | Exl3K::K4 => 16,
            Exl3K::K5 => 32,
        }
    }

    /// Exact bits per weight.
    #[must_use]
    pub fn bpw(self) -> f32 {
        match self {
            Exl3K::K1_5 => 1.5,
            Exl3K::K2 => 2.0,
            Exl3K::K2_5 => 2.5,
            Exl3K::K3 => 3.0,
            Exl3K::K3_5 => 3.5,
            Exl3K::K4 => 4.0,
            Exl3K::K5 => 5.0,
        }
    }

    /// Parse the `K` field of an `ExLlamaV3` tensor name (`3.0` -> [`Exl3K::K3`]).
    ///
    /// # Errors
    /// [`crate::ConfigError::Invalid`] for a rate outside the seven shipped ones.
    pub fn from_bpw(bpw: f32) -> Result<Self, crate::ConfigError> {
        let doubled = bpw * 2.0;
        if !(doubled.is_finite() && (0.0..=20.0).contains(&doubled)) {
            return Err(crate::ConfigError::Invalid(format!(
                "unsupported EXL3 bit rate {bpw}"
            )));
        }
        #[allow(clippy::cast_possible_truncation)] // range-checked above
        Ok(match doubled.round() as i32 {
            3 => Exl3K::K1_5,
            4 => Exl3K::K2,
            5 => Exl3K::K2_5,
            6 => Exl3K::K3,
            7 => Exl3K::K3_5,
            8 => Exl3K::K4,
            10 => Exl3K::K5,
            _ => {
                return Err(crate::ConfigError::Invalid(format!(
                    "unsupported EXL3 bit rate {bpw}"
                )))
            }
        })
    }
}

/// KV cache storage format of a layer. FP16 is the exact default; the
/// quantized formats are opt-in and gated by the parity suite (DESIGN §6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvFormat {
    /// IEEE binary16 K and V, exact
    #[default]
    F16,
    /// E4M3 K and V, opt-in
    E4M3,
    /// Q8_0-blocked K and V, opt-in
    Q8_0,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exl3_rates_round_trip() {
        for bpw in [1.5f32, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0] {
            let k = Exl3K::from_bpw(bpw).expect("shipped rate");
            assert_eq!(k.bpw().to_bits(), bpw.to_bits());
        }
        assert_eq!(Exl3K::K3.trellis_size(), 8);
        assert!(Exl3K::from_bpw(6.0).is_err());
    }
}
