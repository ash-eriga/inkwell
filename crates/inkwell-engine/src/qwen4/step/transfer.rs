use super::{Result, Error, DeviceSlice, PinnedRing, CudaStream, sys};

/// Option helper naming the missing tensor.
#[expect(
    clippy::ref_option,
    reason = "call sites all hold `&Option<T>` from a weight struct and pass it straight through"
)]
pub(super) fn need<'a, T>(v: &'a Option<T>, what: &str) -> Result<&'a T> {
    v.as_ref()
        .ok_or_else(|| Error::Invalid(format!("layer missing {what}")))
}

/// Host-exact `Q8_0` quantization (the pooled indexer keys' block format):
/// per 32-value block, the signed max achieving the block's amax (earliest
/// win) over 127, the scale stored as `f16`, and round-to-nearest-ties-away
/// quants clamped to ±127.
pub fn q8_quantize(x: &[f32], out: &mut [u8]) {
    let nb = x.len().div_ceil(32);
    for b in 0..nb {
        let src = &x[b * 32..(b * 32 + 32).min(x.len())];
        let (max, amax) = amax_block(src);
        let d = if amax == 0.0 { 0.0 } else { max / 127.0 };
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        let base = b * 34;
        out[base..base + 2].copy_from_slice(&f16_bits(d).to_le_bytes());
        for i in 0..32 {
            let q = if i < src.len() {
                let v = src[i] * inv;
                let r = v.round();
                #[expect(clippy::cast_possible_truncation, reason = "the clamp bounds it")]
                let r = r as i32;
                r.clamp(-127, 127)
            } else {
                0
            };
            #[expect(
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                reason = "stored as the i8's two's complement, clamped to ±127"
            )]
            {
                out[base + 2 + i] = q as u8;
            }
        }
    }
}

/// `(signed max achieving amax, amax)` over one 32-value block, earliest win.
pub(super) fn amax_block(src: &[f32]) -> (f32, f32) {
    let mut m = 0.0f32;
    let mut a = 0.0f32;
    for &v in src {
        let av = v.abs();
        if av > a {
            a = av;
            m = v;
        }
    }
    (m, a)
}

/// `f32` -> `f16` bits, round-to-nearest-even: the glue converter.
#[must_use]
pub fn f16_bits(v: f32) -> u16 {
    crate::qwen4::glue::pack_f16_one(v)
}

/// Indexer norm on the host, the reference's f64 chain.
///
/// # Errors
/// Never in practice: the `Result` lets call sites `?` it between the
/// device calls that do fail.
pub fn idx_rmsnorm(x: &[f32], gamma: &[f32]) -> Result<Vec<f32>> {
    let mut out = vec![0.0; x.len()];
    idx_rmsnorm_into(x, gamma, &mut out);
    Ok(out)
}

/// [`idx_rmsnorm`] into a caller's buffer.
pub fn idx_rmsnorm_into(x: &[f32], gamma: &[f32], out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        ss += f64::from(v) * f64::from(v);
    }
    let inv = 1.0 / (ss / f64::from(u32::try_from(n).unwrap_or(1)) + 1e-6);
    for i in 0..n {
        let normed = f64::from(x[i]) * inv;
        #[expect(clippy::cast_possible_truncation, reason = "the reference narrows here too")]
        let narrowed = normed as f32;
        out[i] = narrowed * gamma[i];
    }
}

/// D2H a device f32 plane through the pinned ring (one sync).
pub(super) fn d2h_f32(
    src: &DeviceSlice,
    n: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<Vec<f32>> {
    let block = read_to_host(src, n * 4, ring, stream)?;
    let v = block.as_slice()[..n * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    ring.reset();
    Ok(v)
}

/// D2H a device i32 plane through the pinned ring (one sync).
pub(super) fn d2h_selection(
    counts: &DeviceSlice, ids: &DeviceSlice, dense: usize, sparse: usize,
    ring: &mut PinnedRing, stream: &CudaStream,
) -> Result<(Vec<i32>, Vec<i32>)> {
    if sparse == 0 { return Ok((Vec::new(), Vec::new())); }
    let stride = crate::qwen4::kv_ram::STRIDE * 4;
    let (count_b, id_b) = (sparse * 4, sparse * stride);
    let block = ring.alloc(count_b + id_b)?;
    let count_src = counts.range(dense * 4, count_b);
    let id_src = ids.range(dense * stride, id_b);
    sys::memcpy_async(block.ptr().cast(), count_src.as_const_ptr().cast(),
        count_b, sys::MEMCPY_D2H, stream.raw())?;
    let queued = sys::memcpy_async(block.ptr().wrapping_add(count_b).cast(), id_src.as_const_ptr().cast(),
        id_b, sys::MEMCPY_D2H, stream.raw());
    stream.synchronize()?;
    queued?;
    let decode = |bytes: &[u8]| bytes.as_chunks::<4>().0.iter().copied().map(i32::from_le_bytes).collect();
    let result = (decode(&block.as_slice()[..count_b]), decode(&block.as_slice()[count_b..count_b + id_b]));
    ring.reset();
    Ok(result)
}

/// Read one device i32 plane.
pub(super) fn d2h_i32(
    src: &DeviceSlice,
    n: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<Vec<i32>> {
    let block = read_to_host(src, n * 4, ring, stream)?;
    let v = block.as_slice()[..n * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    ring.reset();
    Ok(v)
}

/// Queue the D2H, sync, and hand back the host bytes (valid until the next
/// ring recycle; the block keeps its chunk alive either way).
pub(super) fn read_to_host(
    src: &DeviceSlice,
    bytes: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<inkwell_cuda::arena::PinnedBlock> {
    let block = ring.alloc(bytes)?;
    // `src` is a live device buffer of at least `bytes`; the sync below
    // bounds the copy before the block's bytes are read.
    sys::memcpy_async(
        block.ptr().cast(),
        src.as_const_ptr().cast(),
        bytes,
        sys::MEMCPY_D2H,
        stream.raw(),
    )?;
    stream.synchronize()?;
    Ok(block)
}

/// H2D f32 values through the pinned ring onto the compute stream.
pub(super) fn h2d_f32(
    dst: &DeviceSlice,
    vals: &[f32],
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    h2d_bytes(dst, &bytes, ring, stream)
}

/// H2D i32 values through the pinned ring onto the compute stream.
/// H2D raw bytes through the pinned ring onto the compute stream.
pub(super) fn h2d_bytes(
    dst: &DeviceSlice,
    bytes: &[u8],
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let mut block = ring.alloc(bytes.len())?;
    block.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    // `dst` is a live device allocation of at least bytes.len(). The sync
    // bounds the transfer before the ring rewinds: a later refill of the
    // same pinned bytes must not race the copy still in flight.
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
