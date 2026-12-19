#[cfg(feature = "host-glue")]
use super::*;

/// D2H a device f32 plane into a fresh host vec through the pinned ring.
#[cfg(feature = "host-glue")]
pub(super) fn d2h(src: &DeviceSlice, n: usize, ring: &mut PinnedRing, stream: &CudaStream) -> Result<Vec<f32>> {
    let block = ring.alloc(n * 4)?;
    // `src` is a live device buffer of n f32; the pinned block outlives the
    // copy, which is synchronized below.
    sys::memcpy_async(
        block.ptr().cast(),
        src.as_const_ptr().cast(),
        n * 4,
        sys::MEMCPY_D2H,
        stream.raw(),
    )?;
    stream.synchronize()?;
    ring.reset();
    Ok(block.as_slice()[..n * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// H2D a host f32 vec into a device plane through the pinned ring.
#[cfg(feature = "host-glue")]
pub(super) fn h2d(dst: &DeviceSlice, vals: &[f32], ring: &mut PinnedRing, stream: &CudaStream) -> Result<()> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut block = ring.alloc(bytes.len())?;
    block.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
    // `dst` is a live device buffer of at least vals.len() f32.
    sys::memcpy_async(
        dst.as_ptr().cast(),
        block.ptr().cast(),
        bytes.len(),
        sys::MEMCPY_H2D,
        stream.raw(),
    )?;
    stream.synchronize()?;
    ring.reset();
    Ok(())
}

#[cfg(feature = "host-glue")]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the kernel's operand order"
)]
#[expect(
    clippy::many_single_char_names,
    reason = "m/n/k and x/y are the GEMM's own names"
)]
pub(super) fn host_gemv(
    wb: &[u8],
    x: &DeviceSlice,
    y: &DeviceSlice,
    m: usize,
    n: usize,
    k: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let xs = d2h(x, m * k, ring, stream)?;
    debug_assert_eq!(wb.len(), n * k * 2, "f16 weight byte length");
    let mut ys = vec![0.0f32; m * n];
    for r in 0..m {
        let xr = &xs[r * k..(r + 1) * k];
        for row in 0..n {
            let wrow = &wb[row * k * 2..(row + 1) * k * 2];
            let mut acc = 0.0f32;
            for c in 0..k {
                let bits = u16::from_le_bytes([wrow[c * 2], wrow[c * 2 + 1]]);
                acc += f16_to_f32(bits) * xr[c];
            }
            ys[r * n + row] = acc;
        }
    }
    h2d(y, &ys, ring, stream)
}

#[cfg(feature = "host-glue")]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the kernel's operand order"
)]
pub(super) fn host_pack(
    dst: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    n_kvh: usize,
    dh: usize,
    cells: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let ks = d2h(k, cells * n_kvh * dh, ring, stream)?;
    let vs = d2h(v, cells * n_kvh * dh, ring, stream)?;
    let mut out = vec![0u16; cells * 2 * n_kvh * dh];
    let cvt = |x: f32| -> u16 {
        // f32 -> f16, round-to-nearest-even via the simple two-step route.
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff).cast_signed();
        let man = bits & 0x007f_ffff;
        if exp == 0xff {
            return sign | 0x7c00 | (u16::from(man != 0) * 0x0200);
        }
        let e = exp - 127 + 15;
        if e >= 0x1f {
            return sign | 0x7c00;
        }
        if e <= 0 {
            // subnormal / zero
            if e < -10 {
                return sign;
            }
            let m = (man | 0x0080_0000) >> (1 - e + 13);
            return sign | u16::try_from(m).unwrap_or(0);
        }
        let m = man >> 13;
        // round to nearest even
        let round = ((man >> 12) & 1) != 0 && (m & 1 == 1 || (man & 0x0fff) != 0);
        let m = if round { m + 1 } else { m };
        let m = if m == 0x400 { 0 } else { m };
        let e = if m == 0 { e + 1 } else { e };
        let e = e.cast_unsigned();
        sign | u16::try_from((e << 10) | m).unwrap_or(0x7bff)
    };
    for c in 0..cells {
        for h in 0..n_kvh {
            for d in 0..dh {
                out[c * 2 * n_kvh * dh + h * dh + d] =
                    cvt(ks[c * n_kvh * dh + h * dh + d]);
                out[c * 2 * n_kvh * dh + (n_kvh + h) * dh + d] =
                    cvt(vs[c * n_kvh * dh + h * dh + d]);
            }
        }
    }
    let mut bytes = Vec::with_capacity(out.len() * 2);
    for w in &out {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut block = ring.alloc(bytes.len())?;
    block.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
    // `dst` is a live device buffer of at least bytes.len() bytes.
    sys::memcpy_async(
        dst.as_ptr().cast(),
        block.ptr().cast(),
        bytes.len(),
        sys::MEMCPY_H2D,
        stream.raw(),
    )?;
    stream.synchronize()?;
    ring.reset();
    Ok(())
}

#[cfg(feature = "host-glue")]
pub(super) fn host_cvt(
    dst: &DeviceSlice,
    src: &DeviceSlice,
    n: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let xs = d2h(src, n, ring, stream)?;
    let mut out = vec![0u16; n];
    for (o, x) in out.iter_mut().zip(&xs) {
        *o = host_pack_f16_one(*x);
    }
    let mut bytes = Vec::with_capacity(n * 2);
    for w in &out {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut block = ring.alloc(bytes.len())?;
    block.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
    // `dst` is a live device buffer of at least n halfs.
    sys::memcpy_async(
        dst.as_ptr().cast(),
        block.ptr().cast(),
        bytes.len(),
        sys::MEMCPY_H2D,
        stream.raw(),
    )?;
    stream.synchronize()?;
    ring.reset();
    Ok(())
}

/// One f32 -> f16 round-to-nearest-even conversion.
#[must_use]
pub fn pack_f16_one(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7e00;
    }
    if x.is_infinite() {
        return if x > 0.0 { 0x7c00 } else { 0xfc00 };
    }
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff).cast_signed();
    let man = bits & 0x007f_ffff;
    if exp == 0 {
        return sign;
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let significand = man | 0x0080_0000;
        let shift = 14 - e;
        let m = significand >> shift;
        let halfway = 1 << (shift - 1);
        let remainder = significand & ((1 << shift) - 1);
        let round = remainder > halfway || (remainder == halfway && m & 1 != 0);
        let m = u16::try_from(m + u32::from(round)).unwrap_or(0);
        return sign | m;
    }
    let m = man >> 13;
    let round = ((man >> 12) & 1) != 0 && (m & 1 == 1 || (man & 0x0fff) != 0);
    let m = if round { m + 1 } else { m };
    if m == 0x400 {
        let e = (e + 1).cast_unsigned();
        return sign | u16::try_from(e << 10).unwrap_or(0x7bff);
    }
    let e = e.cast_unsigned();
    sign | u16::try_from((e << 10) | m).unwrap_or(0x7bff)
}

#[cfg(feature = "host-glue")]
pub(super) fn host_pack_f16_one(x: f32) -> u16 {
    pack_f16_one(x)
}

#[cfg(feature = "host-glue")]
pub(super) fn host_gate_mul(
    gates: &DeviceSlice,
    src: &DeviceSlice,
    dst: &DeviceSlice,
    m: usize,
    n: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let g = d2h(gates, m, ring, stream)?;
    let s = d2h(src, m * n, ring, stream)?;
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        let sig = 1.0 / (1.0 + (-g[r]).exp());
        for c in 0..n {
            out[r * n + c] = s[r * n + c] * sig;
        }
    }
    h2d(dst, &out, ring, stream)
}

#[cfg(feature = "host-glue")]
pub(super) fn host_argmax(
    logits: &DeviceSlice,
    out: &DeviceSlice,
    vocab: usize,
    rows: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let ls = d2h(logits, rows * vocab, ring, stream)?;
    let mut ids = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &ls[r * vocab..(r + 1) * vocab];
        let mut best = 0usize;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        ids.push(i32::try_from(best).unwrap_or(0));
    }
    // the h2d helper moves f32 words; the ids ride as their own bit patterns
    let words: Vec<f32> = ids
        .iter()
        .map(|i| f32::from_bits(u32::from_ne_bytes(i.to_ne_bytes())))
        .collect();
    h2d(out, &words, ring, stream)
}

/// The `StDType` re-export the host fallback's dtype checks read.
#[cfg(feature = "host-glue")]
#[allow(dead_code)]
pub(super) fn dtype_is_f16(e: &TensorEntry) -> bool {
    e.dtype == StDType::F16
}

#[test]
pub(super) fn half_subnormals_round_to_even_with_carry() {
    for (value, bits) in [(0.5, 0), (0.75, 1), (1.5, 2), (1023.75, 0x0400)] {
        let value = value * 2f32.powi(-24);
        assert_eq!(pack_f16_one(value), bits);
        assert_eq!(pack_f16_one(-value), bits | 0x8000);
    }
}
