use super::{CudaStream, DeviceSlice, Error, Result, RouterGate, check, dim, inkwell_q4_moe_down, inkwell_q4_moe_gate_up, inkwell_q4_mtp_route, inkwell_qwen4_moe_combine, inkwell_qwen4_moe_gather, inkwell_qwen4_moe_route, inkwell_qwen4_moe_scatter};

/// Router over `rows` tokens: `gate = softmax(logits)` (or `sigmoid`), `ids` the
/// top `n_use` experts with ties to the lower id, `weights` renormalised to 1.
///
/// `ids`/`weights` are `rows * n_use`; `prob_out`, when present, is the full
/// `rows * n_experts` gate plane.
///
/// # Errors
/// [`Error::Invalid`] on an unsupported expert count (over the 256-thread block),
/// [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn moe_route(
    logits: &DeviceSlice,
    ids: &DeviceSlice,
    weights: &DeviceSlice,
    n_experts: usize,
    n_use: usize,
    rows: usize,
    gate: RouterGate,
    prob_out: Option<&DeviceSlice>,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_moe_route";
    let ne = dim(ctx, "n_experts", n_experts)?;
    let nu = dim(ctx, "n_use", n_use)?;
    let r = dim(ctx, "rows", rows)?;
    let prob = prob_out.map_or(core::ptr::null_mut(), crate::arena::DeviceSlice::as_f32);
    // SAFETY: live device buffers of rows x n_experts logits and rows x n_use ids.
    unsafe {
        inkwell_qwen4_moe_route(
            logits.as_f32(),
            ids.as_ptr().cast(),
            weights.as_f32(),
            ne,
            nu,
            r,
            gate.flag(),
            prob,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Gather `n_rows` rows of a `[n_experts][ncols]` f32 table into slot order:
/// `dst[s][c] = src[ids[s]][c]`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
pub fn moe_gather(
    dst: &DeviceSlice,
    src: &DeviceSlice,
    ids: &DeviceSlice,
    n_rows: usize,
    ncols: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_moe_gather";
    let r = dim(ctx, "n_rows", n_rows)?;
    let c = dim(ctx, "ncols", ncols)?;
    // SAFETY: live device buffers; `ids` holds n_rows expert indices.
    unsafe {
        inkwell_qwen4_moe_gather(
            dst.as_f32(),
            src.as_f32(),
            ids.as_const_ptr().cast(),
            r,
            c,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Scatter contiguous rows to distinct pair slots.
///
/// # Safety
/// Every device index must be distinct and address a full output row.
///
/// # Errors
/// Invalid dimensions or CUDA launch failure.
pub unsafe fn moe_scatter(
    dst: &DeviceSlice, src: &DeviceSlice, pairs: &DeviceSlice, rows: usize, cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_moe_scatter";
    unsafe {
        inkwell_qwen4_moe_scatter(dst.as_f32(), src.as_f32(), pairs.as_const_ptr().cast(),
            dim(ctx, "rows", rows)?, dim(ctx, "cols", cols)?, stream.raw());
    }
    check(ctx)
}

/// `out[r][c] = sum_s w[r][s] * dn[r][s][c] + shared[r][c]`: the routed
/// experts' weighted sum with the shared expert folded in, all rows in one
/// launch (`dn` is `rows` x `n_slots` x `ncols`, `w` `rows` x `n_slots`).
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[expect(
    clippy::too_many_arguments,
    reason = "the launch ABI mirrors the C signature"
)]
pub fn moe_combine(
    dn: &DeviceSlice,
    w: &DeviceSlice,
    shared: Option<&DeviceSlice>,
    out: &DeviceSlice,
    ncols: usize,
    n_slots: usize,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_moe_combine";
    let c = dim(ctx, "ncols", ncols)?;
    let s = dim(ctx, "n_slots", n_slots)?;
    let r = dim(ctx, "rows", rows)?;
    let sh: *const f32 = shared.map_or(core::ptr::null(), |s| s.as_const_ptr().cast());
    // SAFETY: live device buffers; `dn` is rows x n_slots x ncols, `w` rows x n_slots.
    unsafe {
        inkwell_qwen4_moe_combine(
            dn.as_f32(),
            w.as_f32(),
            sh,
            out.as_f32(),
            c,
            s,
            r,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Fused routed-expert gate/up chain for one row-count group: grid
/// `(n_items, 2)`, one expert's gate and up projections (all its rows,
/// decode amortized) into the pair-adjacent `gu` plane, bit-identical to
/// the per-expert `had_in -> gemv_m1 -> had_out` chain.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn moe_gate_up(
    bank: &DeviceSlice,
    slot_bytes: usize,
    item_slot: &DeviceSlice,
    item_pairs: &DeviceSlice,
    item_np: &DeviceSlice,
    seg: &DeviceSlice,
    np: usize,
    x: &DeviceSlice,
    gu: &DeviceSlice,
    xh: &DeviceSlice,
    n_items: usize,
    rows: usize,
    n_use: usize,
    k: usize,
    n: usize,
    rate: crate::exl3::Rate,
    offs: [usize; 6],
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "q4_moe_gate_up";
    if !(1..=5).contains(&np) || n_items == 0 {
        return Err(Error::Invalid(format!("{ctx}: np {np} / items {n_items}")));
    }
    // the fused kernels stage np activation planes in 48 KB of smem
    if np * k * 4 > 48 * 1024 {
        return Err(Error::Invalid(format!(
            "{ctx}: np {np} x k {k} exceeds the 48 KB staged-plane budget"
        )));
    }
    let o = |v: usize| -> Result<i64> {
        i64::try_from(v).map_err(|_| Error::Invalid(format!("{ctx}: offset {v}")))
    };
    // SAFETY: live device buffers laid out per the pager slot contract.
    // The nvcc module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::moe_gu(
            bank.as_const_ptr().cast(),
            i64::try_from(slot_bytes)
                .map_err(|_| Error::Invalid(format!("{ctx}: slot_bytes {slot_bytes}")))?,
            item_slot.as_const_ptr().cast(),
            item_pairs.as_const_ptr().cast(),
            item_np.as_const_ptr().cast(),
            seg.as_const_ptr().cast(),
            i32::try_from(np).map_err(|_| Error::Invalid(format!("{ctx}: np {np}")))?,
            x.as_f32(),
            gu.as_f32(),
            xh.as_f32(),
            i32::try_from(n_items).map_err(|_| Error::Invalid(format!("{ctx}: items")))?,
            i32::try_from(rows).map_err(|_| Error::Invalid(format!("{ctx}: rows")))?,
            i32::try_from(n_use).map_err(|_| Error::Invalid(format!("{ctx}: n_use")))?,
            i32::try_from(k).map_err(|_| Error::Invalid(format!("{ctx}: k")))?,
            i32::try_from(n).map_err(|_| Error::Invalid(format!("{ctx}: n")))?,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            [
                o(offs[0])?,
                o(offs[1])?,
                o(offs[2])?,
                o(offs[3])?,
                o(offs[4])?,
                o(offs[5])?,
            ],
            stream,
        ) {
            return Ok(());
        }
        inkwell_q4_moe_gate_up(
            bank.as_const_ptr().cast(),
            i64::try_from(slot_bytes)
                .map_err(|_| Error::Invalid(format!("{ctx}: slot_bytes {slot_bytes}")))?,
            item_slot.as_const_ptr().cast(),
            item_pairs.as_const_ptr().cast(),
            item_np.as_const_ptr().cast(),
            seg.as_const_ptr().cast(),
            i32::try_from(np).map_err(|_| Error::Invalid(format!("{ctx}: np {np}")))?,
            x.as_f32(),
            gu.as_f32(),
            xh.as_f32(),
            i32::try_from(n_items).map_err(|_| Error::Invalid(format!("{ctx}: items")))?,
            i32::try_from(rows).map_err(|_| Error::Invalid(format!("{ctx}: rows")))?,
            i32::try_from(n_use).map_err(|_| Error::Invalid(format!("{ctx}: n_use")))?,
            i32::try_from(k).map_err(|_| Error::Invalid(format!("{ctx}: k")))?,
            i32::try_from(n).map_err(|_| Error::Invalid(format!("{ctx}: n")))?,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            o(offs[0])?,
            o(offs[1])?,
            o(offs[2])?,
            o(offs[3])?,
            o(offs[4])?,
            o(offs[5])?,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Fused routed-expert down chain for one row-count group: grid
/// `(n_items, n/128)`, one 128-output chunk per block, input activations
/// already silu'd.
///
/// # Errors
/// As [`moe_gate_up`].
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn moe_down(
    bank: &DeviceSlice,
    slot_bytes: usize,
    item_slot: &DeviceSlice,
    item_pairs: &DeviceSlice,
    item_np: &DeviceSlice,
    seg: &DeviceSlice,
    np: usize,
    act: &DeviceSlice,
    dn: &DeviceSlice,
    n_items: usize,
    rows: usize,
    n_use: usize,
    k: usize,
    n: usize,
    rate: crate::exl3::Rate,
    offs: [usize; 3],
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "q4_moe_down";
    if !(1..=5).contains(&np) || n_items == 0 {
        return Err(Error::Invalid(format!("{ctx}: np {np} / items {n_items}")));
    }
    // the fused kernels stage np activation planes in 48 KB of smem
    if np * k * 4 > 48 * 1024 {
        return Err(Error::Invalid(format!(
            "{ctx}: np {np} x k {k} exceeds the 48 KB staged-plane budget"
        )));
    }
    let o = |v: usize| -> Result<i64> {
        i64::try_from(v).map_err(|_| Error::Invalid(format!("{ctx}: offset {v}")))
    };
    // SAFETY: live device buffers laid out per the pager slot contract.
    // The nvcc module copy is tried first (fail-closed).
    unsafe {
        if super::q4cubin::moe_dn(
            bank.as_const_ptr().cast(),
            i64::try_from(slot_bytes)
                .map_err(|_| Error::Invalid(format!("{ctx}: slot_bytes {slot_bytes}")))?,
            item_slot.as_const_ptr().cast(),
            item_pairs.as_const_ptr().cast(),
            item_np.as_const_ptr().cast(),
            seg.as_const_ptr().cast(),
            i32::try_from(np).map_err(|_| Error::Invalid(format!("{ctx}: np {np}")))?,
            act.as_f32(),
            dn.as_f32(),
            i32::try_from(n_items).map_err(|_| Error::Invalid(format!("{ctx}: items")))?,
            i32::try_from(rows).map_err(|_| Error::Invalid(format!("{ctx}: rows")))?,
            i32::try_from(n_use).map_err(|_| Error::Invalid(format!("{ctx}: n_use")))?,
            i32::try_from(k).map_err(|_| Error::Invalid(format!("{ctx}: k")))?,
            i32::try_from(n).map_err(|_| Error::Invalid(format!("{ctx}: n")))?,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            [o(offs[0])?, o(offs[1])?, o(offs[2])?],
            stream,
        ) {
            return Ok(());
        }
        inkwell_q4_moe_down(
            bank.as_const_ptr().cast(),
            i64::try_from(slot_bytes)
                .map_err(|_| Error::Invalid(format!("{ctx}: slot_bytes {slot_bytes}")))?,
            item_slot.as_const_ptr().cast(),
            item_pairs.as_const_ptr().cast(),
            item_np.as_const_ptr().cast(),
            seg.as_const_ptr().cast(),
            i32::try_from(np).map_err(|_| Error::Invalid(format!("{ctx}: np {np}")))?,
            act.as_f32(),
            dn.as_f32(),
            i32::try_from(n_items).map_err(|_| Error::Invalid(format!("{ctx}: items")))?,
            i32::try_from(rows).map_err(|_| Error::Invalid(format!("{ctx}: rows")))?,
            i32::try_from(n_use).map_err(|_| Error::Invalid(format!("{ctx}: n_use")))?,
            i32::try_from(k).map_err(|_| Error::Invalid(format!("{ctx}: k")))?,
            i32::try_from(n).map_err(|_| Error::Invalid(format!("{ctx}: n")))?,
            i32::from(rate.ka),
            i32::from(rate.halfk),
            o(offs[0])?,
            o(offs[1])?,
            o(offs[2])?,
            stream.raw(),
        );
    }
    check(ctx)
}

/// Build `NP=1` fused-MoE descriptors on GPU for the fully-resident MTP bank
/// (invariant: slot == expert for `0..n_expert`).
///
/// # Errors
/// [`Error::Invalid`] on an unsupported geometry or [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn mtp_route(
    ids: &DeviceSlice,
    islot: &DeviceSlice,
    ipairs: &DeviceSlice,
    inp: &DeviceSlice,
    seg: &DeviceSlice,
    n_use: usize,
    pair_stride: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "q4_mtp_route";
    if n_use == 0 || n_use > 32 || pair_stride == 0 || pair_stride > 8 {
        return Err(Error::Invalid(format!("{ctx}: n_use={n_use} pair_stride={pair_stride}")));
    }
    let i = |v: usize, name: &str| -> Result<i32> {
        i32::try_from(v).map_err(|_| Error::Invalid(format!("{ctx}: {name} {v}")))
    };
    // SAFETY: caller passes live scratch descriptor planes sized for n_use and pair_stride.
    unsafe {
        inkwell_q4_mtp_route(
            ids.as_const_ptr().cast(),
            islot.as_ptr().cast(),
            ipairs.as_ptr().cast(),
            inp.as_ptr().cast(),
            seg.as_ptr().cast(),
            i(n_use, "n_use")?,
            i(pair_stride, "pair_stride")?,
            stream.raw(),
        );
    }
    check(ctx)
}
