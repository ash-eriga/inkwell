use inkwell_core::{Error, Exl3K, Result};

/// Tile word count -> trellis bit rate (`16*ka` words, `+8` for half-K).
#[must_use]
pub fn exl3_k(words: u32) -> Option<Exl3K> {
    Some(match words {
        24 => Exl3K::K1_5,
        32 => Exl3K::K2,
        40 => Exl3K::K2_5,
        48 => Exl3K::K3,
        56 => Exl3K::K3_5,
        64 => Exl3K::K4,
        80 => Exl3K::K5,
        _ => return None,
    })
}

/// The decoded `mul1` codebook: all 65,536 trellis states as `f32`, built once.
///
/// # Panics
/// Never.
#[must_use]
pub fn mul1_codebook() -> &'static [f32; 65_536] {
    static LUT: std::sync::OnceLock<Box<[f32; 65_536]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| Box::new(std::array::from_fn(|i| mul1_value(u16::try_from(i).expect("state fits u16")))))
}

/// Decode one Engram/PLE ngram ring row into `out` (`row_dim` f32 values).
///  `packed` is `1 + row_dim * K / 16` little-endian u16 words: word 0 is the
/// ring's f16 scale, the rest the `row_dim * K` bit ring where bits  `[i*K, (i+1)*K)` are the low `K` bits of position `i`'s 16-bit trellis
/// state. `bias`, when given, is added element-wise (the per-head bias the  caller gathers). Allocation-free: one LUT lookup per weight.
///  # Errors
/// [`Error::Format`] when `packed` does not hold a whole row.
///  # Panics
/// Never.
pub fn decode_ngram_row(packed: &[u8], k: u32, bias: Option<&[f32]>, out: &mut [f32]) -> Result<()> {
    let k = usize::from(u8::try_from(k).map_err(|_| Error::Format("K must fit u8".to_owned()))?);
    if !(1..=8).contains(&k) {
        return Err(Error::Format(format!("unsupported ngram ring K {k}")));
    }
    if packed.len() < 2 || !packed.len().is_multiple_of(2) {
        return Err(Error::Format("ring row is not a whole u16 count".to_owned()));
    }
    let word = |w: usize| {
        let at = w * 2;
        u16::from_le_bytes([packed[at], packed[at + 1]])
    };
    let n_words = packed.len() / 2;
    let scale = half::f16::from_bits(word(0)).to_f32();
    let dim = (n_words - 1) * 16 / k;
    if out.len() < dim {
        return Err(Error::Format(format!(
            "row output needs {dim} slots, got {}",
            out.len()
        )));
    }
    let mask = u32::from(u16::try_from((1u32 << k) - 1).expect("k <= 8, mask fits u16"));
    // The symbol of position i spans stream bits [i*k, i*k+k); a two-word
    // window covers it (k <= 8, so at most one word boundary is crossed).
    let sym = |i: usize| -> u32 {
        let bit = i * k;
        let w = 1 + bit / 16;
        // The last symbol never spills past the final word (its low bits
        // start at 16-k), so the high word may legitimately not exist.
        let lo = u32::from(word(w));
        let hi = w + 1 < n_words;
        let window = lo | (if hi { u32::from(word(w + 1)) } else { 0 } << 16);
        (window >> (bit & 15)) & mask
    };
    // state_i stacks the symbols of positions i, i-1, ... from bit 0 up
    // (tail-biting mod dim), truncated to 16 bits. One forward pass: the
    // state is primed with the last `taps` symbols, then each step shifts
    // one symbol out and the next one in.
    let taps = (16 + k - 1).div_ceil(k);
    let mut state: u32 = 0;
    for j in 0..taps {
        state |= sym((dim - j) % dim) << (j * k);
    }
    state &= 0xFFFF;
    let lut = mul1_codebook();
    for (i, slot) in out.iter_mut().enumerate().take(dim) {
        // The window slides up: sym[i] moves to bit k, sym[i+1] enters at 0.
        let mut value = lut[state as usize] * scale;
        if let Some(bias) = bias {
            value += bias[i];
        }
        *slot = value;
        state = ((state << k) & 0xFFFF) | sym((i + 1) % dim);
    }
    Ok(())
}

/// The decoded `mul1` value of one 16-bit trellis state: the f16 evaluation
/// of `decode_3inst<2>` (bytesum into `1024 + bsum`, then `* 0x1eee + 0xc931`
/// in f16). Computed inline: one L2-resident 256 KiB LUT loses to ~6 ALU ops
/// on the random state sequence of a real row.
///
/// # Panics
/// Never.
#[inline]
#[must_use]
pub fn mul1_value(state: u16) -> f32 {
    let prod = u32::from(state).wrapping_mul(0x83DC_D12D);
    let bsum = (prod & 0xff)
        + ((prod >> 8) & 0xff)
        + ((prod >> 16) & 0xff)
        + ((prod >> 24) & 0xff);
    let bsum = u16::try_from(bsum).expect("bytesum of one u32 stays under 1021");
    let h = half::f16::from_f32(1024.0 + f32::from(bsum));
    (h * half::f16::from_bits(0x1eee) + half::f16::from_bits(0xc931)).to_f32()
}
