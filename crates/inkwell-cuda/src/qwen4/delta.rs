use super::{CudaStream, DELTANET_PENDING, DeviceSlice, Error, NormGate, Result, SSM_CONV_CHANNELS, SSM_D_STATE, SSM_N_K_HEAD, SSM_N_V_HEAD, c_void, check, dim, inkwell_qwen4_deltanet_chunk, inkwell_qwen4_deltanet_fold, inkwell_qwen4_deltanet_fold_layers, inkwell_qwen4_deltanet_gate, inkwell_qwen4_deltanet_step, inkwell_qwen4_deltanet_step_multi, inkwell_qwen4_deltanet_step_multi_folded, inkwell_qwen4_deltanet_step_multi5_folded, inkwell_qwen4_deltanet_step_pending, inkwell_qwen4_gated_rmsnorm, pitch};

/// The two per-head scalars of the delta rule over `rows` tokens:
/// `beta = sigmoid(ba[v])`, `gate = softplus(ba[n + v] + dt_bias[v]) * a[v]`.
///
/// `ba` is the ssm beta/alpha GEMV output, `2 * n` wide per row (beta then
/// alpha). Both writable planes are pitched by `g_pitch`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn deltanet_gate(
    ba: &DeviceSlice, dt_bias: &DeviceSlice, a: &DeviceSlice, beta: &DeviceSlice,
    gate: &DeviceSlice, n: usize, rows: usize, ba_pitch: usize, g_pitch: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_gate";
    let (n, r) = (dim(ctx, "n", n)?, dim(ctx, "rows", rows)?);
    let (bp, gp) = (pitch(ctx, "ba_pitch", ba_pitch)?, pitch(ctx, "g_pitch", g_pitch)?);
    // SAFETY: live device buffers; `ba` holds rows planes of 2n from `ba_pitch`.
    unsafe {
        inkwell_qwen4_deltanet_gate(
            ba.as_f32(), dt_bias.as_f32(), a.as_f32(), beta.as_f32(), gate.as_f32(),
            n, r, bp, gp, stream.raw(),
        );
    }
    check(ctx)
}

/// `out = rmsnorm_dh(x) * w * f(z)` per head-block over `rows` tokens, with `f`
/// chosen by [`NormGate`]. `z_off` is the head-block offset into the `z` plane;
/// the three planes are pitched in f32 elements.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn gated_rmsnorm(
    x: &DeviceSlice, z: &DeviceSlice, w: &DeviceSlice, out: &DeviceSlice,
    n_heads: usize, dh: usize, rows: usize, eps: f32, z_off: usize,
    gate: NormGate, pitches: [usize; 3], stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_gated_rmsnorm";
    let (nh, d) = (dim(ctx, "n_heads", n_heads)?, dim(ctx, "dh", dh)?);
    let (r, zo) = (dim(ctx, "rows", rows)?, dim(ctx, "z_off", z_off)?);
    let xp = pitch(ctx, "x_pitch", pitches[0])?;
    let zp = pitch(ctx, "z_pitch", pitches[1])?;
    let op = pitch(ctx, "o_pitch", pitches[2])?;
    // SAFETY: live device buffers sized by the caller for rows x n_heads blocks.
    unsafe {
        inkwell_qwen4_gated_rmsnorm(
            x.as_f32(), z.as_f32(), w.as_f32(), out.as_f32(),
            nh, d, r, eps, zo, gate.flag(), xp, zp, op, stream.raw(),
        );
    }
    check(ctx)
}

/// One committed delta-rule step over `n_vh` value heads: the state
/// (`[n_vh][dv][dk]` f32) decays by `exp(gate)`, takes the rank-1 update
/// `k (x) ((v - S^T k) * beta)`, and `out` receives `(S^T q) / sqrt(dk)`.
///
/// The head geometry is compiled for `dk == dv == 128`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn deltanet_step(
    state: &DeviceSlice,
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    gate: &DeviceSlice,
    beta: &DeviceSlice,
    out: &DeviceSlice,
    n_kh: usize,
    n_vh: usize,
    l2_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_step";
    let nkh = dim(ctx, "n_kh", n_kh)?;
    let nvh = dim(ctx, "n_vh", n_vh)?;
    // SAFETY: live device buffers for the validated head geometry.
    unsafe {
        inkwell_qwen4_deltanet_step(
            state.as_f32(),
            q.as_f32(),
            k.as_f32(),
            v.as_f32(),
            gate.as_f32(),
            beta.as_f32(),
            out.as_f32(),
            nkh,
            nvh,
            dim(ctx, "dk", SSM_D_STATE)?,
            dim(ctx, "dv", SSM_D_STATE)?,
            l2_eps,
            stream.raw(),
        );
    }
    check(ctx)
}

/// The speculator's arm of [`deltanet_step`]: the same `out`, but the rank-1
/// update is withheld into `pending` ([`DELTANET_PENDING`] f32) instead of
/// applied, so a rejected draft needs no copy to undo.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn deltanet_step_pending(
    state: &DeviceSlice,
    q: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    gate: &DeviceSlice,
    beta: &DeviceSlice,
    out: &DeviceSlice,
    pending: &DeviceSlice,
    n_kh: usize,
    n_vh: usize,
    l2_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_step_pending";
    let nkh = dim(ctx, "n_kh", n_kh)?;
    let nvh = dim(ctx, "n_vh", n_vh)?;
    // SAFETY: live device buffers; `pending` holds DELTANET_PENDING f32.
    unsafe {
        inkwell_qwen4_deltanet_step_pending(
            state.as_f32(),
            q.as_f32(),
            k.as_f32(),
            v.as_f32(),
            gate.as_f32(),
            beta.as_f32(),
            out.as_f32(),
            pending.as_f32(),
            nkh,
            nvh,
            dim(ctx, "dk", SSM_D_STATE)?,
            dim(ctx, "dv", SSM_D_STATE)?,
            l2_eps,
            stream.raw(),
        );
    }
    check(ctx)
}

/// The `M` verify rows of [`deltanet_step_multi`]: one slice per row, all of the
/// same length.
#[derive(Debug, Clone, Copy)]
pub struct DeltaRows<'a> {
    /// Per-row q planes, `[n_kh][dk]` each.
    pub q: &'a [DeviceSlice],
    /// Per-row k planes, `[n_kh][dk]` each.
    pub k: &'a [DeviceSlice],
    /// Per-row v planes, `[n_vh][dv]` each.
    pub v: &'a [DeviceSlice],
    /// Per-row decay pre-activations, `n_vh` each.
    pub gate: &'a [DeviceSlice],
    /// Per-row already-sigmoided betas, `n_vh` each.
    pub beta: &'a [DeviceSlice],
    /// Per-row outputs, `[n_vh][dv]` each.
    pub out: &'a [DeviceSlice],
}

/// `M = 1..=4` verify rows through one pass over the state.
///
/// Row 0 commits; rows 1..M-1 update the registers (so the next row sees them)
/// and stage their own rank-1 update into slots `0..M-1` of `pending`, each
/// `pending_stride` f32 apart. The result matches `M` sequential
/// [`deltanet_step`] calls bit for bit, and rolling back to an accepted prefix
/// `k` is `k-1` [`deltanet_fold`] launches over slots `0..k-1`. `M == 1` is
/// exactly [`deltanet_step`].
///
/// # Errors
/// [`Error::Invalid`] on a bad shape or row count, [`Error::Cuda`] on launch
/// failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn deltanet_step_multi(
    state: &DeviceSlice,
    rows: &DeltaRows<'_>,
    pending: &DeviceSlice,
    pending_stride: usize,
    n_kh: usize,
    n_vh: usize,
    l2_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_step_multi";
    let m = rows.q.len();
    if rows.k.len() != m || rows.v.len() != m || rows.gate.len() != m || rows.beta.len() != m || rows.out.len() != m {
        return Err(Error::Invalid(format!("{ctx}: row slice lengths disagree")));
    }
    if m == 0 || m > 5 {
        return Err(Error::Invalid(format!("{ctx}: rows {m} outside 1..=5")));
    }
    let nkh = dim(ctx, "n_kh", n_kh)?;
    let nvh = dim(ctx, "n_vh", n_vh)?;
    if m == 1 {
        return deltanet_step(
            state,
            &rows.q[0],
            &rows.k[0],
            &rows.v[0],
            &rows.gate[0],
            &rows.beta[0],
            &rows.out[0],
            n_kh,
            n_vh,
            l2_eps,
            stream,
        );
    }
    if pending_stride < DELTANET_PENDING {
        return Err(Error::Invalid(format!(
            "{ctx}: pending_stride {pending_stride} below {DELTANET_PENDING}"
        )));
    }
    let stride = dim(ctx, "pending_stride", pending_stride)?;
    // Field-major pointer table, with five slots per operand.
    let mut ptrs = [core::ptr::null::<c_void>(); 30];
    for (i, row) in rows.q.iter().enumerate() {
        ptrs[i] = row.as_const_ptr().cast();
        ptrs[5 + i] = rows.k[i].as_const_ptr().cast();
        ptrs[10 + i] = rows.v[i].as_const_ptr().cast();
        ptrs[15 + i] = rows.gate[i].as_const_ptr().cast();
        ptrs[20 + i] = rows.beta[i].as_const_ptr().cast();
        ptrs[25 + i] = rows.out[i].as_f32().cast();
    }
    // SAFETY: every pointer is a live device buffer for its row, and the slice
    // of pointers outlives the launch (the wrapper copies them into the
    // argument block synchronously).
    unsafe {
        inkwell_qwen4_deltanet_step_multi(
            state.as_f32(),
            ptrs.as_ptr(),
            pending.as_f32(),
            stride,
            dim(ctx, "rows", m)?,
            nkh,
            nvh,
            dim(ctx, "dk", SSM_D_STATE)?,
            dim(ctx, "dv", SSM_D_STATE)?,
            l2_eps,
            stream.raw(),
        );
    }
    check(ctx)
}

/// `1..=5` verify rows through one state pass, folding `prev_slots` updates
/// from `prev_pending` into registers before row 0.
///
/// # Errors
/// [`Error::Invalid`] on bad dimensions/slots, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn deltanet_step_multi_folded(
    state: &DeviceSlice, rows: &DeltaRows<'_>, pending: &DeviceSlice,
    prev_pending: &DeviceSlice, prev_slots: usize, n_kh: usize, n_vh: usize,
    l2_eps: f32, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_step_multi_folded";
    let m = rows.q.len();
    if !(1..=5).contains(&m) || rows.k.len() != m || rows.v.len() != m
        || rows.gate.len() != m || rows.beta.len() != m || rows.out.len() != m
        || prev_slots > 4
    {
        return Err(Error::Invalid(format!("{ctx}: invalid rows {m} or prev_slots {prev_slots}")));
    }
    let mut ptrs = [core::ptr::null::<c_void>(); 30];
    for i in 0..m {
        ptrs[i] = rows.q[i].as_const_ptr().cast();
        ptrs[5 + i] = rows.k[i].as_const_ptr().cast();
        ptrs[10 + i] = rows.v[i].as_const_ptr().cast();
        ptrs[15 + i] = rows.gate[i].as_const_ptr().cast();
        ptrs[20 + i] = rows.beta[i].as_const_ptr().cast();
        ptrs[25 + i] = rows.out[i].as_f32().cast();
    }
    // SAFETY: caller provides live device buffers; `prev_pending` is distinct from `pending`.
    unsafe {
        inkwell_qwen4_deltanet_step_multi_folded(
            state.as_f32(), ptrs.as_ptr(), pending.as_f32(),
            dim(ctx, "pending_stride", DELTANET_PENDING)?,
            if prev_slots > 0 { prev_pending.as_f32() } else { core::ptr::null() },
            dim(ctx, "prev_slots", prev_slots)?,
            dim(ctx, "rows", m)?,
            dim(ctx, "n_kh", n_kh)?, dim(ctx, "n_vh", n_vh)?,
            dim(ctx, "dk", SSM_D_STATE)?, dim(ctx, "dv", SSM_D_STATE)?,
            l2_eps, stream.raw(),
        );
    }
    check(ctx)
}

/// Five verify rows through one state pass, folding `prev_slots` updates from
/// `prev_pending` into registers before row 0.
///
/// # Errors
/// [`Error::Invalid`] on bad dimensions/slots, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn deltanet_step_multi5_folded(
    state: &DeviceSlice, rows: &DeltaRows<'_>, pending: &DeviceSlice,
    prev_pending: &DeviceSlice, prev_slots: usize, n_kh: usize, n_vh: usize,
    l2_eps: f32, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_step_multi5_folded";
    if rows.q.len() != 5 || rows.k.len() != 5 || rows.v.len() != 5
        || rows.gate.len() != 5 || rows.beta.len() != 5 || rows.out.len() != 5
        || prev_slots > 4
    {
        return Err(Error::Invalid(format!("{ctx}: invalid rows or prev_slots {prev_slots}")));
    }
    let mut ptrs = [core::ptr::null::<c_void>(); 30];
    for i in 0..5 {
        ptrs[i] = rows.q[i].as_const_ptr().cast();
        ptrs[5 + i] = rows.k[i].as_const_ptr().cast();
        ptrs[10 + i] = rows.v[i].as_const_ptr().cast();
        ptrs[15 + i] = rows.gate[i].as_const_ptr().cast();
        ptrs[20 + i] = rows.beta[i].as_const_ptr().cast();
        ptrs[25 + i] = rows.out[i].as_f32().cast();
    }
    // SAFETY: caller provides live device buffers; `prev_pending` is distinct from `pending`.
    unsafe {
        inkwell_qwen4_deltanet_step_multi5_folded(
            state.as_f32(), ptrs.as_ptr(), pending.as_f32(),
            dim(ctx, "pending_stride", DELTANET_PENDING)?,
            if prev_slots > 0 { prev_pending.as_f32() } else { core::ptr::null() },
            dim(ctx, "prev_slots", prev_slots)?,
            dim(ctx, "n_kh", n_kh)?, dim(ctx, "n_vh", n_vh)?,
            dim(ctx, "dk", SSM_D_STATE)?, dim(ctx, "dv", SSM_D_STATE)?,
            l2_eps, stream.raw(),
        );
    }
    check(ctx)
}

/// Commit contiguous prefill rows in token order.
///
/// # Errors
/// Invalid dimensions or a CUDA launch failure.
pub fn deltanet_chunk(
    state: &DeviceSlice,
    qkv: &DeviceSlice,
    bg: &DeviceSlice,
    out: &DeviceSlice,
    rows: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_chunk";
    if !(2..=512).contains(&rows)
        || qkv.len() < rows * SSM_CONV_CHANNELS * 4
        || bg.len() < rows * 2 * SSM_N_V_HEAD * 4
        || out.len() < rows * SSM_N_V_HEAD * SSM_D_STATE * 4
        || state.len() < SSM_N_V_HEAD * SSM_D_STATE * SSM_D_STATE * 4
    {
        return Err(Error::Invalid(format!("{ctx}: invalid chunk buffers")));
    }
    // SAFETY: the contiguous planes cover all rows at the fixed Qwen geometry.
    unsafe {
        inkwell_qwen4_deltanet_chunk(
            state.as_f32(), qkv.as_f32(), bg.as_f32(), out.as_f32(),
            dim(ctx, "rows", rows)?, dim(ctx, "n_kh", SSM_N_K_HEAD)?,
            dim(ctx, "n_vh", SSM_N_V_HEAD)?, eps, stream.raw(),
        );
    }
    check(ctx)
}

/// Apply one withheld rank-1 update: `state = state * decay + ks (x) delta`,
/// character for character the expression the committing step writes, so a
/// folded step leaves the state in exactly the committed bits.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn deltanet_fold(
    state: &DeviceSlice,
    pending: &DeviceSlice,
    n_kh: usize,
    n_vh: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_fold";
    let nkh = dim(ctx, "n_kh", n_kh)?;
    let nvh = dim(ctx, "n_vh", n_vh)?;
    // SAFETY: live device buffers; `pending` holds DELTANET_PENDING f32.
    unsafe {
        inkwell_qwen4_deltanet_fold(
            state.as_f32(),
            pending.as_f32(),
            nkh,
            nvh,
            dim(ctx, "dk", SSM_D_STATE)?,
            dim(ctx, "dv", SSM_D_STATE)?,
            stream.raw(),
        );
    }
    check(ctx)
}

#[repr(C)]
pub(super) struct DnFoldLayer {
    state: *mut f32,
    pending: *const f32,
}

/// Fold the accepted prefix of withheld updates across several recurrent layers
/// in one pass over each layer's state.
///
/// Each layer's state bits equal `n_slots` sequential [`deltanet_fold`] calls
/// over slots `0..n_slots` in ascending order; `n_slots == 0` launches nothing.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn deltanet_fold_layers(
    layers: &[(&DeviceSlice, &DeviceSlice)],
    n_slots: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_deltanet_fold_layers";
    if n_slots == 0 || layers.is_empty() {
        return Ok(());
    }
    if n_slots > 4 {
        return Err(Error::Invalid(format!("{ctx}: n_slots {n_slots} outside 1..=4")));
    }
    const WORD: usize = std::mem::size_of::<f32>();
    const STATE_BYTES: usize = SSM_N_V_HEAD * SSM_D_STATE * SSM_D_STATE * WORD;
    let pending_bytes = n_slots * DELTANET_PENDING * WORD;
    let mut raw = Vec::with_capacity(layers.len());
    let mut ranges = Vec::with_capacity(layers.len().saturating_mul(2));
    for &(state, pending) in layers {
        for (buffer, bytes) in [(state, STATE_BYTES), (pending, pending_bytes)] {
            let addr = buffer.as_ptr() as usize;
            if buffer.len() < bytes || !addr.is_multiple_of(WORD) {
                return Err(Error::Invalid(format!("{ctx}: short or unaligned layer buffer")));
            }
            let end = addr.checked_add(bytes)
                .ok_or_else(|| Error::Invalid(format!("{ctx}: layer buffer address overflow")))?;
            ranges.push((addr, end));
        }
        raw.push(DnFoldLayer { state: state.as_f32(), pending: pending.as_f32() });
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err(Error::Invalid(format!("{ctx}: overlapping layer buffers")));
    }
    // SAFETY: validated disjoint live buffers; CUDA copies the pointer array
    // into the launch parameters before the wrapper returns.
    unsafe {
        inkwell_qwen4_deltanet_fold_layers(
            raw.as_ptr(),
            dim(ctx, "layers", layers.len())?,
            dim(ctx, "pending_stride", DELTANET_PENDING)?,
            dim(ctx, "n_slots", n_slots)?,
            dim(ctx, "n_kh", SSM_N_K_HEAD)?,
            dim(ctx, "n_vh", SSM_N_V_HEAD)?,
            dim(ctx, "dk", SSM_D_STATE)?,
            dim(ctx, "dv", SSM_D_STATE)?,
            stream.raw(),
        );
    }
    check(ctx)
}
