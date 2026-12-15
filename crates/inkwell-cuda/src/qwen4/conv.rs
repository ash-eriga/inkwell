use super::{CudaStream, DeviceSlice, Result, check, dim, inkwell_qwen4_conv1d_ring, inkwell_qwen4_conv1d_rows, inkwell_qwen4_conv_copy, pitch};

/// Causal depthwise conv1d + silu with the `k-1` taps in a ring, in place for
/// the state: tap `j` of position `pos` lives at slot `(pos + j) % (k-1)`.
///
/// `state` holds `(k - 1) * channels` f32, `w` holds `k * channels` (channel-major:
/// `w[j + k * c]`), `x`/`out` hold `channels`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn conv1d_ring(
    state: &DeviceSlice,
    x: &DeviceSlice,
    w: &DeviceSlice,
    out: &DeviceSlice,
    channels: usize,
    k: usize,
    pos: u32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_conv1d_ring";
    let c = dim(ctx, "channels", channels)?;
    let kk = dim(ctx, "k", k)?;
    // SAFETY: the arena slices are live device buffers of the sizes above.
    unsafe {
        inkwell_qwen4_conv1d_ring(
            state.as_f32(),
            x.as_f32(),
            w.as_f32(),
            out.as_f32(),
            c,
            kk,
            pos,
            stream.raw(),
        );
    }
    check(ctx)
}

/// The same conv over `rows` chunk rows from ring position `pos0`, pitched
/// `x`/`out` planes. Row `t` is bit-identical to the single-row launch.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn conv1d_rows(
    state: &DeviceSlice,
    x: &DeviceSlice,
    w: &DeviceSlice,
    out: &DeviceSlice,
    channels: usize,
    k: usize,
    pos0: u32,
    rows: usize,
    x_pitch: usize,
    o_pitch: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_conv1d_rows";
    let c = dim(ctx, "channels", channels)?;
    let kk = dim(ctx, "k", k)?;
    let r = dim(ctx, "rows", rows)?;
    let xp = pitch(ctx, "x_pitch", x_pitch)?;
    let op = pitch(ctx, "o_pitch", o_pitch)?;
    // SAFETY: the slices are live device buffers sized by the caller for `rows`
    // pitched planes of at least `channels`.
    unsafe {
        inkwell_qwen4_conv1d_rows(
            state.as_f32(),
            x.as_f32(),
            w.as_f32(),
            out.as_f32(),
            c,
            kk,
            pos0,
            r,
            xp,
            op,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Copy the conv ring state: `dst = src` over `n` f32.
///
/// This is the `MTP` conv snapshot (`dst` = the snapshot, `src` = the live ring)
/// and the rewind (arguments swapped), one launch either way, so rolling back a
/// rejected draft never leaves the device for the copy.
///
/// # Errors
/// [`Error::Invalid`] on a bad length, [`Error::Cuda`] on launch failure.
pub fn conv_copy(
    dst: &DeviceSlice,
    src: &DeviceSlice,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_conv_copy";
    let n = dim(ctx, "n", n)?;
    // SAFETY: both slices are live device buffers of at least n f32.
    unsafe { inkwell_qwen4_conv_copy(dst.as_f32(), src.as_f32(), n, stream.raw()) };
    check(ctx)
}

unsafe extern "C" {
    fn inkwell_qwen4_conv_verify(state: *mut f32, x: *const f32, w: *const f32,
        out: *mut f32, s0: *mut f32, s1: *mut f32, s2: *mut f32, s3: *mut f32,
        channels: i32, pos: u32, stream: crate::sys::cudaStream_t);
}

/// Five contiguous verify rows with four pre-row rollback snapshots.
///
/// # Errors
/// Invalid extents or a CUDA launch failure.
#[allow(clippy::too_many_arguments, reason = "convolution operands and rollback buffers")]
pub fn conv_verify(state: &DeviceSlice, x: &DeviceSlice, w: &DeviceSlice,
    out: &DeviceSlice, snaps: &[DeviceSlice; 4], channels: usize, pos: u32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_conv_verify";
    let c = dim(ctx, "channels", channels)?;
    if channels == 0 || channels > (i32::MAX as usize) / 5
        || state.len() < channels * 12 || x.len() < channels * 20
        || w.len() < channels * 16 || out.len() < channels * 20
        || snaps.iter().any(|s| s.len() < channels * 12)
    {
        return Err(inkwell_core::Error::Invalid("verify convolution extents".into()));
    }
    // SAFETY: caller supplies disjoint live arena planes; extents are checked above.
    unsafe {
        inkwell_qwen4_conv_verify(state.as_f32(), x.as_f32(), w.as_f32(), out.as_f32(),
            snaps[0].as_f32(), snaps[1].as_f32(), snaps[2].as_f32(), snaps[3].as_f32(),
            c, pos, stream.raw());
    }
    check(ctx)
}
