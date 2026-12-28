use super::{ATTN_SCALE, CudaStream, DeviceSlice, Error, HEAD_DIM, KV_NVFP4_CELL_BYTES, N_HEAD, N_HEAD_KV, Result, check, dim, inkwell_qwen4_attn_dp4a_fp16_rows, inkwell_qwen4_attn_dp4a_nvfp4_rows, inkwell_qwen4_attn_fp16_rows, inkwell_qwen4_attn_nvfp4_rows, inkwell_qwen4_attn_online_fp16_rows, inkwell_qwen4_attn_online_nvfp4_rows, inkwell_qwen4_attn_online_rows, inkwell_qwen4_attn_paged_q8, inkwell_qwen4_kv_pack_nvfp4, inkwell_qwen4_kv_scatter_nvfp4, pitch};
use super::attention::{nvfp4_capacity, nvfp4_extent};

/// Pack post-RoPE K and projected V. Nonfinite channels encode as zero.
///
/// # Errors
/// Invalid extents, alignment, or a CUDA launch failure.
pub fn kv_pack_nvfp4(
    k: &DeviceSlice,
    v: &DeviceSlice,
    dst: &DeviceSlice,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "kv_pack_nvfp4";
    if !(1..=256).contains(&rows)
        || ![k, v].iter().all(|x| nvfp4_extent(x, rows * N_HEAD_KV * HEAD_DIM * 4, 4))
        || !nvfp4_extent(dst, rows * KV_NVFP4_CELL_BYTES, 16)
    {
        return Err(Error::Invalid("invalid NVFP4 pack extents or alignment".into()));
    }
    // SAFETY: row buffers are aligned and sized for the bounded launch.
    unsafe { inkwell_qwen4_kv_pack_nvfp4(k.as_f32(), v.as_f32(), dst.as_ptr(), dim(ctx, "rows", rows)?, stream.raw()) };
    check(ctx)
}

/// Scatter compact cells to distinct slab slots. Out-of-range slots are ignored.
/// Source and destination must not overlap.
///
/// # Errors
/// Invalid extents, alignment, or a CUDA launch failure.
pub fn kv_scatter_nvfp4(
    src: &DeviceSlice,
    dst_slots: &DeviceSlice,
    slab: &DeviceSlice,
    n_entrants: usize,
    stream: &CudaStream,
) -> Result<()> {
    if n_entrants == 0 {
        return Ok(());
    }
    let ctx = "kv_scatter_nvfp4";
    if n_entrants > 10_560
        || !nvfp4_extent(src, n_entrants * KV_NVFP4_CELL_BYTES, 16)
        || !nvfp4_extent(dst_slots, n_entrants * 4, 4)
    {
        return Err(Error::Invalid("invalid NVFP4 scatter extents or alignment".into()));
    }
    let slots = nvfp4_capacity(slab)?;
    // SAFETY: aligned input bounds checked above; the kernel bounds each slot.
    unsafe { inkwell_qwen4_kv_scatter_nvfp4(src.as_const_ptr(), dst_slots.as_const_ptr().cast(), slab.as_ptr(), dim(ctx, "entrants", n_entrants)?, slots, stream.raw()) };
    check(ctx)
}

fn nvfp4_attention_capacity(slab: &DeviceSlice, ids: &DeviceSlice, counts: &DeviceSlice,
    planes: [&DeviceSlice; 3], rows: usize) -> Result<i32> {
    if !nvfp4_extent(ids, rows * 2056 * 4, 4)
        || !nvfp4_extent(counts, rows * 4, 4)
        || !planes.iter().all(|x| nvfp4_extent(x, rows * N_HEAD * HEAD_DIM * 4, 4))
    {
        return Err(Error::Invalid("invalid NVFP4 attention extents or alignment".into()));
    }
    nvfp4_capacity(slab)
}

/// Split-K attention over explicit causal slab slots (2,056 i32 IDs per row).
/// Counts are clamped to 0–2,056. Invalid slots are ignored. Gate is already sigmoided.
///
/// # Errors
/// Invalid extents, alignment, or a CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_nvfp4_rows(
    slab: &DeviceSlice,
    slot_ids: &DeviceSlice,
    counts: &DeviceSlice,
    q: &DeviceSlice,
    gate: &DeviceSlice,
    out: &DeviceSlice,
    scratch: &DeviceSlice,
    rows: usize,
    split_cap: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_nvfp4_rows";
    if !(1..=8).contains(&rows) || !matches!(split_cap, 4 | 8 | 32)
        || !nvfp4_extent(scratch, rows * N_HEAD * split_cap * (HEAD_DIM + 2) * 4, 4)
    {
        return Err(Error::Invalid("invalid NVFP4 split attention geometry".into()));
    }
    let slots = nvfp4_attention_capacity(slab, slot_ids, counts, [q, gate, out], rows)?;
    // SAFETY: all planes are sized and aligned; the kernels bound counts and slots.
    unsafe {
        inkwell_qwen4_attn_nvfp4_rows(slab.as_const_ptr(), slot_ids.as_const_ptr().cast(),
            counts.as_const_ptr().cast(), q.as_f32(), gate.as_f32(), out.as_f32(),
            scratch.as_f32(), slots, dim(ctx, "rows", rows)?, dim(ctx, "split cap", split_cap)?, stream.raw());
    }
    check(ctx)
}

/// Online attention over explicit causal slab slots, with the same layout as
/// split-K attention and no scratch allocation.
///
/// # Errors
/// Invalid extents, alignment, or a CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_online_nvfp4_rows(
    slab: &DeviceSlice,
    slot_ids: &DeviceSlice,
    counts: &DeviceSlice,
    q: &DeviceSlice,
    gate: &DeviceSlice,
    out: &DeviceSlice,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_online_nvfp4_rows";
    if !(1..=256).contains(&rows) {
        return Err(Error::Invalid("invalid NVFP4 online attention rows".into()));
    }
    let slots = nvfp4_attention_capacity(slab, slot_ids, counts, [q, gate, out], rows)?;
    // SAFETY: all planes are sized and aligned; the kernel bounds counts and slots.
    unsafe {
        inkwell_qwen4_attn_online_nvfp4_rows(slab.as_const_ptr(), slot_ids.as_const_ptr().cast(),
            counts.as_const_ptr().cast(), q.as_f32(), gate.as_f32(), out.as_f32(),
            slots, dim(ctx, "rows", rows)?, stream.raw());
    }
    check(ctx)
}

/// Row, position and plane checks shared by both int8 attention formats. The
/// kernels load ids, queries and gates (and store outputs) 16 bytes at a time.
fn dp4a_extents(
    ids: &DeviceSlice, counts: &DeviceSlice, planes: [&DeviceSlice; 3],
    pos0: usize, dense: usize, rows: usize, slots: usize,
) -> Result<()> {
    if !(1..=256).contains(&rows)
        || dense > rows
        || slots == 0
        || (dense > 0 && pos0.saturating_add(dense) > slots)
        || i32::try_from(pos0.saturating_add(rows)).is_err()
    {
        return Err(Error::Invalid("invalid int8 attention geometry".into()));
    }
    if !nvfp4_extent(ids, rows * 2056 * 4, 16)
        || !nvfp4_extent(counts, rows * 4, 4)
        || !planes.iter().all(|x| nvfp4_extent(x, rows * N_HEAD * HEAD_DIM * 4, 16))
    {
        return Err(Error::Invalid("invalid int8 attention extents or alignment".into()));
    }
    Ok(())
}

/// Int8 `dp4a` prefill attention over an NVFP4 slab, approximating
/// [`attn_online_nvfp4_rows`].
///
/// Rows `0..dense` attend slots `0..=pos0 + row`, so the slab must hold cell `i`
/// in slot `i` for them; their ids and counts are not read. The remaining rows
/// attend their own slot lists (2,056 i32 IDs per row), with counts clamped to
/// 0–2,056 and invalid slots ignored. Gate is already sigmoided.
///
/// # Errors
/// Invalid geometry, extents, alignment, or a CUDA launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_dp4a_nvfp4_rows(
    slab: &DeviceSlice, slot_ids: &DeviceSlice, counts: &DeviceSlice, q: &DeviceSlice,
    gate: &DeviceSlice, out: &DeviceSlice, pos0: usize, dense: usize, rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_dp4a_nvfp4_rows";
    let capacity = nvfp4_capacity(slab)?;
    dp4a_extents(slot_ids, counts, [q, gate, out], pos0, dense, rows, slab.len() / KV_NVFP4_CELL_BYTES)?;
    // SAFETY: extents and vector-load alignment were validated above; the kernels
    // bound dense rows by the slab capacity and check each listed slot.
    unsafe {
        inkwell_qwen4_attn_dp4a_nvfp4_rows(
            slab.as_const_ptr().cast(), slot_ids.as_const_ptr().cast(), counts.as_const_ptr().cast(),
            q.as_f32(), gate.as_f32(), out.as_f32(),
            dim(ctx, "position", pos0)?, dim(ctx, "dense", dense)?, dim(ctx, "rows", rows)?,
            capacity, stream.raw(),
        );
    }
    check(ctx)
}

/// Int8 `dp4a` prefill attention over the flat FP16 cache, approximating
/// [`attn_online_fp16_rows`].
///
/// Rows `0..dense` attend cells `0..=pos0 + row`; their ids and counts are not
/// read. The remaining rows attend their own cell lists (2,056 i32 IDs per row),
/// ignoring cells past the row's position or the cache. Gate is already sigmoided.
///
/// # Errors
/// Invalid geometry, extents, alignment, or a CUDA launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_dp4a_fp16_rows(
    kv: &DeviceSlice, ids: &DeviceSlice, counts: &DeviceSlice, q: &DeviceSlice,
    gate: &DeviceSlice, out: &DeviceSlice, pos0: usize, dense: usize, rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "attn_dp4a_fp16_rows";
    let slots = kv.len() / (4 * N_HEAD_KV * HEAD_DIM);
    if !(kv.as_const_ptr() as usize).is_multiple_of(16) {
        return Err(Error::Invalid("misaligned FP16 KV cache".into()));
    }
    dp4a_extents(ids, counts, [q, gate, out], pos0, dense, rows, slots)?;
    // SAFETY: extents and vector-load alignment were validated above; the kernels
    // bound every row by the cache capacity and check each listed cell.
    unsafe {
        inkwell_qwen4_attn_dp4a_fp16_rows(
            kv.as_const_ptr().cast(), ids.as_const_ptr().cast(), counts.as_const_ptr().cast(),
            q.as_f32(), gate.as_f32(), out.as_f32(),
            dim(ctx, "position", pos0)?, dim(ctx, "dense", dense)?, dim(ctx, "rows", rows)?,
            dim(ctx, "slots", slots)?, stream.raw(),
        );
    }
    check(ctx)
}

/// Flat FP16 causal attention without split-K partials.
///
/// # Errors
/// Invalid extents or a CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_online_fp16_rows(
    kv: &DeviceSlice, ids: &DeviceSlice, counts: &DeviceSlice, q: &DeviceSlice,
    gate: &DeviceSlice, out: &DeviceSlice, pos0: usize, rows: usize, stream: &CudaStream,
) -> Result<()> {
    static PINGPONG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let ctx = "qwen4_attn_online_fp16_rows";
    if !(16..=256).contains(&rows)
        || counts.len() < rows * 4 || ids.len() < rows * 2056 * 4
        || [q, gate, out].iter().any(|x| x.len() < rows * N_HEAD * HEAD_DIM * 4)
        || pos0.saturating_add(rows) > kv.len() / (4 * N_HEAD_KV * HEAD_DIM)
        || pos0.saturating_add(rows) > i32::MAX as usize
        || !(kv.as_const_ptr() as usize).is_multiple_of(16)
    {
        return Err(Error::Invalid("invalid online attention extents".into()));
    }
    // SAFETY: extents and vector-load alignment were validated above. The
    // kernel clamps list lengths and checks each sparse cell before loading.
    let pingpong = *PINGPONG.get_or_init(|| {
        inkwell_core::runtime_config::startup_var("INKWELL_Q4_ATTN_ONLINE_PP").as_deref() != Ok("0")
    });
    unsafe {
        inkwell_qwen4_attn_online_fp16_rows(
            kv.as_const_ptr().cast(), ids.as_const_ptr().cast(), counts.as_const_ptr().cast(),
            q.as_f32(), gate.as_f32(), out.as_f32(),
            dim(ctx, "position", pos0)?, dim(ctx, "rows", rows)?,
            dim(ctx, "heads", N_HEAD)?, dim(ctx, "kv_heads", N_HEAD_KV)?,
            ATTN_SCALE, i32::from(pingpong), stream.raw(),
        );
    }
    check(ctx)
}

/// Flat FP16 causal attention, retaining each row's split and combine order.
///
/// # Errors
/// Invalid extents or a CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub fn attn_fp16_rows(
    kv: &DeviceSlice, ids: &DeviceSlice, counts: &DeviceSlice, q: &DeviceSlice,
    gate: &DeviceSlice, out: &DeviceSlice, scratch: &DeviceSlice,
    pos0: usize, rows: usize, split_cap: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_attn_fp16_rows";
    if !(1..=8).contains(&rows)
        || !matches!(split_cap, 4 | 8 | 32)
        || scratch.len() < rows * N_HEAD * split_cap * (HEAD_DIM + 2) * 4
        || counts.len() < rows * 4 || ids.len() < rows * 2056 * 4
        || [q, gate, out].iter().any(|x| x.len() < rows * N_HEAD * HEAD_DIM * 4)
        || pos0.saturating_add(rows) > kv.len() / (4 * N_HEAD_KV * HEAD_DIM)
    {
        return Err(Error::Invalid("invalid batched attention extents".into()));
    }
    // SAFETY: row planes and cache extents were validated above. Counts and
    // causally bounded sparse IDs are prepared by the layer traversal.
    unsafe {
        inkwell_qwen4_attn_fp16_rows(
            kv.as_const_ptr().cast(), ids.as_const_ptr().cast(), counts.as_const_ptr().cast(),
            q.as_f32(), gate.as_f32(), out.as_f32(), scratch.as_f32(),
            i32::try_from(pos0).map_err(|_| Error::Invalid("position exceeds i32".into()))?, dim(ctx, "rows", rows)?,
            dim(ctx, "heads", N_HEAD)?, dim(ctx, "kv_heads", N_HEAD_KV)?,
            dim(ctx, "split cap", split_cap)?, ATTN_SCALE, stream.raw(),
        );
    }
    check(ctx)
}

/// The same attention over a paged `Q8_0` KV cache (opt-in): 34-byte ggml blocks,
/// dequantized once per cell into shared and read by all `n_qh / n_kvh` heads.
///
/// A `Q8_0` cell is `2 * page_tokens * n_kvh * (dh / 32)` blocks; the scale gate
/// for this path is the format's measured KLD bound, not the parity suite alone.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape or a short scratch, [`Error::Cuda`] on
/// launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_paged_q8(
    kv: &DeviceSlice,
    block_table: &DeviceSlice,
    page_tokens: usize,
    ids: &DeviceSlice,
    n_ids: usize,
    n_kv: usize,
    q: &DeviceSlice,
    gate: &DeviceSlice,
    out: &DeviceSlice,
    n_qh: usize,
    n_kvh: usize,
    dh: usize,
    scale: f32,
    scratch: &DeviceSlice,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_attn_paged_q8";
    let page = dim(ctx, "page_tokens", page_tokens)?;
    let ni = dim(ctx, "n_ids", n_ids)?;
    let nkv = dim(ctx, "n_kv", n_kv)?;
    let nh = dim(ctx, "n_qh", n_qh)?;
    let nkvh = dim(ctx, "n_kvh", n_kvh)?;
    let d = dim(ctx, "dh", dh)?;
    let sb = pitch(ctx, "scratch_bytes", scratch.len())?;
    // SAFETY: live device buffers; `scratch` is at least the validated size.
    unsafe {
        inkwell_qwen4_attn_paged_q8(
            kv.as_const_ptr().cast(),
            block_table.as_const_ptr().cast(),
            page,
            ids.as_const_ptr().cast(),
            ni,
            nkv,
            q.as_f32(),
            gate.as_f32(),
            out.as_f32(),
            nh,
            nkvh,
            d,
            scale,
            scratch.as_f32(),
            sb,
            stream.raw(),
        );
    }
    check(ctx)
}

/// The per-row cell list of a selected (`QSA`) prefill chunk.
#[derive(Debug, Clone, Copy)]
pub struct CellList<'a> {
    /// `rows x stride` cell positions, row-major.
    pub ids: &'a DeviceSlice,
    /// Positions per row: the list length of each row is `n_ids_per_row[row]`.
    pub stride: usize,
    /// `rows` u32/i32 counts, one per row.
    pub n_ids_per_row: &'a DeviceSlice,
}

/// Exact f32-softmax prefill attention over flat f32 KV planes: one block per
/// (row, kv head), online softmax, ascending cell order.
///
/// Dense mode walks the causal cells `0 ..= pos0 + row`; with a [`CellList`] it
/// walks each row's own selected list instead (the caller builds it causal-safe).
/// `gate` already holds `sigmoid(gate)`.
///
/// # Errors
/// [`Error::Invalid`] on a bad shape, [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "mirrors the C ABI")]
pub fn attn_online_rows(
    q: &DeviceSlice,
    kc: &DeviceSlice,
    vc: &DeviceSlice,
    gate: &DeviceSlice,
    out: &DeviceSlice,
    cells: Option<CellList<'_>>,
    rows: usize,
    pos0: usize,
    n_kv: usize,
    n_kh: usize,
    n_qh: usize,
    scale: f32,
    pitches: [usize; 4],
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "qwen4_attn_online_rows";
    let r = dim(ctx, "rows", rows)?;
    let p0 = dim(ctx, "pos0", pos0)?;
    let nkv = dim(ctx, "n_kv", n_kv)?;
    let nkh = dim(ctx, "n_kh", n_kh)?;
    let nh = dim(ctx, "n_qh", n_qh)?;
    let qp = pitch(ctx, "q_pitch", pitches[0])?;
    let kp = pitch(ctx, "kv_pitch", pitches[1])?;
    let gp = pitch(ctx, "g_pitch", pitches[2])?;
    let op = pitch(ctx, "o_pitch", pitches[3])?;
    let (ids, stride, per_row) = cells.map_or((core::ptr::null(), 0, core::ptr::null()), |c| {
        (
            c.ids.as_const_ptr().cast::<i32>(),
            c.stride,
            c.n_ids_per_row.as_const_ptr().cast::<i32>(),
        )
    });
    let stride = dim(ctx, "ids_stride", stride)?;
    // SAFETY: live device buffers sized by the caller for `rows` pitched planes;
    // the cell list, when present, is `rows x rows` positions.
    unsafe {
        inkwell_qwen4_attn_online_rows(
            q.as_f32(),
            kc.as_f32(),
            vc.as_f32(),
            gate.as_f32(),
            out.as_f32(),
            ids,
            stride,
            per_row,
            r,
            p0,
            nkv,
            nkh,
            nh,
            dim(ctx, "dh", HEAD_DIM)?,
            scale,
            qp,
            kp,
            gp,
            op,
            stream.raw(),
        );
    }
    check(ctx)
}
