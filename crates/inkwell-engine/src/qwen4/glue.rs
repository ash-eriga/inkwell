//! Fused-glue call sites: the small device helpers the P2-Glue kernel pass
//! owns (`gemv_f16`, `kv_pack_f16`, `f32_to_f16`, `gate_mul_f32`,
//! `argmax_rows`).
//!
//! The device path (default features) is the only supported configuration:
//! the kernels live in `kernels/shared/elementwise.cu` and run entirely in
//! VRAM. The `host-glue` feature swaps every call site for a slow host
//! implementation (D2H the input, compute on the CPU from the checkpoint's
//! own mmap, H2D the result — two stream syncs per call). It exists so the
//! engine compiles and can be correctness-brought-up before the kernels
//! land; do not benchmark or ship it.

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedRing};
use inkwell_cuda::stream::CudaStream;
#[cfg(feature = "host-glue")]
use inkwell_cuda::sys;
use inkwell_st::ModelDir;

#[cfg(feature = "host-glue")]
use inkwell_st::{StDType, TensorEntry};

#[cfg(feature = "host-glue")]
use super::weights::f16_to_f32;
#[cfg(not(feature = "host-glue"))]
use super::weights::n32;

#[cfg(not(feature = "host-glue"))]
mod dev {
    use core::ffi::c_void;

    use inkwell_cuda::sys::cudaStream_t;

    unsafe extern "C" {
        pub fn inkwell_try_gemm_f16_dp4a(
            w: *const c_void, x: *const f32, y: *mut f32, scratch: *mut c_void,
            scratch_bytes: usize, m: i32, n: i32, k: i32, stream: cudaStream_t,
        ) -> i32;
        pub fn inkwell_gemv_f16(
            w: *const c_void,
            x: *const f32,
            y: *mut f32,
            n: i32,
            k: i32,
            stream: cudaStream_t,
        );
        pub fn inkwell_gemv_f16_b(
            w: *const c_void,
            x: *const f32,
            y: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: cudaStream_t,
        );
        pub fn inkwell_kv_pack_f16(
            dst: *mut c_void,
            k: *const f32,
            v: *const f32,
            n_kvh: i32,
            dh: i32,
            cells: i32,
            k_stride: i32,
            v_stride: i32,
            stream: cudaStream_t,
        );
        pub fn inkwell_f32_to_f16(
            dst: *mut c_void,
            src: *const f32,
            n: i64,
            stream: cudaStream_t,
        );
        pub fn inkwell_gate_mul_f32(
            gates: *const f32,
            src: *const f32,
            dst: *mut f32,
            m: i32,
            n: i32,
            stream: cudaStream_t,
        );
        pub fn inkwell_argmax_f32(
            logits: *const f32,
            out_id: *mut i32,
            out_val: *mut f32,
            vocab: i32,
            rows: i32,
            stream: cudaStream_t,
        );
    }
}

#[cfg(not(feature = "host-glue"))]
unsafe extern "C" {
    #[link_name = "cudaPeekAtLastError"]
    fn cuda_peek_last_error() -> i32;
}

/// The launch error surface (zero under the host fallback).
#[cfg_attr(
    feature = "host-glue",
    expect(dead_code, reason = "the host fallback never launches a kernel")
)]
fn last_error() -> i32 {
    #[cfg(not(feature = "host-glue"))]
    {
        // SAFETY: the runtime call only reads the thread's last-error slot.
        unsafe { cuda_peek_last_error() }
    }
    #[cfg(feature = "host-glue")]
    {
        0
    }
}

#[cfg_attr(
    feature = "host-glue",
    expect(dead_code, reason = "the host fallback never launches a kernel")
)]
fn check(context: &'static str, code: i32) -> Result<()> {
    if code != 0 {
        return Err(Error::Cuda {
            code,
            context,
            message: inkwell_cuda::sys::error_string(code),
        });
    }
    Ok(())
}

/// `y[m][n] = W[n][k] @ x[m][k]`, `W` f16 row-major, accumulate f32.
///
/// # Errors
/// [`Error::Cuda`] on launch failure; [`Error::Invalid`] on a bad shape.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the kernel's operand order"
)]
#[expect(
    clippy::many_single_char_names,
    reason = "m/n/k and x/y are the GEMM's own names"
)]
pub fn gemv_f16(
    md: &ModelDir,
    wf: &super::weights::F16W,
    x: &DeviceSlice,
    y: &DeviceSlice,
    m: usize,
    n: usize,
    k: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    debug_assert_eq!(wf.n, n, "gemv_f16 n mismatch");
    debug_assert_eq!(wf.k, k, "gemv_f16 k mismatch");
    #[cfg(not(feature = "host-glue"))]
    let _ = (&md, &wf.src, &ring);
    #[cfg(not(feature = "host-glue"))]
    {
        let ctx = "glue_gemv_f16";
        // SAFETY: live device buffers sized m*k, n*k*2, m*n. The nvcc module
        // copy is tried first (fail-closed).
        unsafe {
            if inkwell_cuda::q4cubin::gemv_f16_b(
                wf.w.as_const_ptr().cast(),
                x.as_f32(),
                y.as_f32(),
                n32(m),
                n32(n),
                n32(k),
                stream,
            ) {
                return Ok(());
            }
            if m == 1 {
                dev::inkwell_gemv_f16(
                    wf.w.as_const_ptr().cast(),
                    x.as_f32(),
                    y.as_f32(),
                    n32(n),
                    n32(k),
                    stream.raw(),
                );
            } else {
                dev::inkwell_gemv_f16_b(
                    wf.w.as_const_ptr().cast(),
                    x.as_f32(),
                    y.as_f32(),
                    n32(m),
                    n32(n),
                    n32(k),
                    stream.raw(),
                );
            }
        }
        check(ctx, last_error())
    }
    #[cfg(feature = "host-glue")]
    {
        let bytes: std::borrow::Cow<'_, [u8]> = match &wf.concat {
            Some(c) => std::borrow::Cow::Borrowed(c),
            None => std::borrow::Cow::Owned(md.data(&wf.src)?.to_vec()),
        };
        host_gemv(&bytes, x, y, m, n, k, ring, stream)
    }
}

pub(super) fn hc_f16_dp4a_enabled() -> bool {
    !cfg!(feature = "host-glue") && {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| inkwell_core::runtime_config::startup_var_os("INKWELL_Q4_HC_F16_DP4A").is_some_and(|v| v == "1"))
    }
}

#[test]
#[expect(clippy::cast_precision_loss, clippy::cast_possible_truncation, reason = "Bounded fixture values and rounded int8 conversions mirror device quantization")]
fn f16_dp4a_panel_and_dot_oracle() {
    fn source(row: usize, block: usize, j: usize) -> i32 {
        if block == 0 { return 0; }
        if j == 31 { return 127; }
        i32::try_from((row * 13 + block * 7 + j * 19) % 51).expect("remainder fits") - 25
    }
    fn panel(rows: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
        let mut bytes = vec![0; rows * k];
        let mut scales = vec![0.0; rows * k / 32];
        for r in 0..rows {
            for b in 0..k / 32 {
                let vals: [i32; 32] = std::array::from_fn(|j| source(r, b, j));
                let scale = vals.iter().map(|v| v.abs()).max().unwrap() as f32 / 127.0;
                let p = b * rows + r;
                scales[p] = scale;
                for (j, v) in vals.into_iter().enumerate() {
                    bytes[p * 32 + j] = if scale == 0.0 { 0 } else {
                        ((v as f32 / scale).round_ties_even().clamp(-127.0, 127.0)) as i8
                    };
                }
            }
        }
        (bytes, scales)
    }
    for (n, k) in [(256, 8192), (8192, 256), (256, 2048), (512, 2048), (64, 2048)] {
        let (w, wd) = panel(n, k);
        for m in [17, 64, 65, 256, 257, 512] {
            let (x, xd) = panel(m, k);
            assert!(w.len() + x.len() + 4 * (wd.len() + xd.len()) <= 16 * 1024 * 1024);
            for (r, c) in [(0, 0), (m / 2, n / 2), (m - 1, n - 1)] {
                let mut actual = 0f32;
                let mut expected = 0i32;
                for b in 0..k / 32 {
                    let xp = b * m + r;
                    let wp = b * n + c;
                    let mut dot = 0i32;
                    for j in 0..32 {
                        dot += i32::from(x[xp * 32 + j]) * i32::from(w[wp * 32 + j]);
                        expected += source(r, b, j) * source(c, b, j);
                    }
                    actual = (dot as f32).mul_add(xd[xp] * wd[wp], actual);
                }
                assert_eq!(actual.to_bits(), (expected as f32).to_bits());
            }
        }
    }
}

#[allow(clippy::too_many_arguments, reason = "matches the existing operand order")]
pub(super) fn gemv_f16_pf(
    scratch: Option<&DeviceSlice>, md: &ModelDir, wf: &super::weights::F16W,
    input: &DeviceSlice, output: &DeviceSlice, rows: usize, n: usize, k: usize,
    ring: &mut PinnedRing, stream: &CudaStream,
) -> Result<()> {
    #[cfg(feature = "host-glue")]
    let _ = scratch;
    #[cfg(not(feature = "host-glue"))]
    if let Some(s) = scratch.filter(|_| rows >= 16 && hc_f16_dp4a_enabled()) {
        if wf.n != n || wf.k != k || wf.w.len() < n * k * 2
            || input.len() < rows * k * 4 || output.len() < rows * n * 4 {
            return Err(Error::Invalid("F16 DP4A projection shape mismatch".into()));
        }
        // SAFETY: operand lengths are checked and the disjoint scratch is stream-ordered.
        let launched = unsafe {
            dev::inkwell_try_gemm_f16_dp4a(wf.w.as_const_ptr().cast(), input.as_f32(), output.as_f32(),
                s.as_ptr().cast(), s.len(), n32(rows), n32(n), n32(k), stream.raw())
        };
        if launched != 0 {
            return check("glue_gemm_f16_dp4a", last_error());
        }
    }
    gemv_f16(md, wf, input, output, rows, n, k, ring, stream)
}

/// `dst` gets `cells` fp16 cells, each `[n_kvh][dh]` of K then `[n_kvh][dh]`
/// of V, from the f32 planes `k`/`v` (`cells * n_kvh * dh` each).
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the kernel's operand order"
)]
pub fn kv_pack_f16(
    dst: &DeviceSlice,
    k: &DeviceSlice,
    v: &DeviceSlice,
    n_kvh: usize,
    dh: usize,
    cells: usize,
    k_stride: usize,
    v_stride: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let _ = (k_stride, v_stride);
    if cells == 0 {
        return Ok(());
    }
    #[cfg(not(feature = "host-glue"))]
    let _ = ring;
    #[cfg(not(feature = "host-glue"))]
    {
        let ctx = "glue_kv_pack_f16";
        // SAFETY: live device buffers sized by the caller for `cells` cells.
        unsafe {
            dev::inkwell_kv_pack_f16(
                dst.as_ptr().cast(),
                k.as_f32(),
                v.as_f32(),
                n32(n_kvh),
                n32(dh),
                n32(cells),
                n32(k_stride),
                n32(v_stride),
                stream.raw(),
            );
        }
        check(ctx, last_error())
    }
    #[cfg(feature = "host-glue")]
    {
        host_pack(dst, k, v, n_kvh, dh, cells, ring, stream)
    }
}

/// `dst[i] = f16(src[i])` over `n` elements.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
pub fn f32_to_f16(
    dst: &DeviceSlice,
    src: &DeviceSlice,
    n: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    #[cfg(not(feature = "host-glue"))]
    let _ = ring;
    #[cfg(not(feature = "host-glue"))]
    {
        let ctx = "glue_f32_to_f16";
        // SAFETY: live device buffers of n elements / n halfs.
        unsafe {
            dev::inkwell_f32_to_f16(dst.as_ptr().cast(), src.as_f32(), i64::try_from(n).unwrap_or(i64::MAX), stream.raw());
        }
        check(ctx, last_error())
    }
    #[cfg(feature = "host-glue")]
    {
        host_cvt(dst, src, n, ring, stream)
    }
}

/// `dst[i] = src[i] * sigmoid(gates[i])` over `m` rows of `n`.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
pub fn gate_mul_f32(
    gates: &DeviceSlice,
    src: &DeviceSlice,
    dst: &DeviceSlice,
    m: usize,
    n: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    #[cfg(not(feature = "host-glue"))]
    let _ = ring;
    #[cfg(not(feature = "host-glue"))]
    {
        let ctx = "glue_gate_mul_f32";
        // SAFETY: live device buffers of m*n and m elements.
        unsafe {
            dev::inkwell_gate_mul_f32(
                gates.as_f32(),
                src.as_f32(),
                dst.as_f32(),
                n32(m),
                n32(n),
                stream.raw(),
            );
        }
        check(ctx, last_error())
    }
    #[cfg(feature = "host-glue")]
    {
        host_gate_mul(gates, src, dst, m, n, ring, stream)
    }
}

/// Per-row argmax over `rows` rows of `vocab` logits, first index on ties.
/// The row ids land in `out_id` (u32 each), the values in `out_val`.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
pub fn argmax_rows(
    logits: &DeviceSlice,
    out_id: &DeviceSlice,
    out_val: &DeviceSlice,
    vocab: usize,
    rows: usize,
    ring: &mut PinnedRing,
    stream: &CudaStream,
) -> Result<()> {
    let _ = out_val;
    if rows > 5 {
        return Err(Error::Invalid(format!("argmax_rows: rows {rows} exceeds the batched limit of 5")));
    }
    if rows == 0 {
        return Ok(());
    }
    #[cfg(not(feature = "host-glue"))]
    let _ = ring;
    #[cfg(not(feature = "host-glue"))]
    {
        let ctx = "glue_argmax_rows";
        // SAFETY: live device buffers of rows * vocab logits and rows ids.
        unsafe {
            dev::inkwell_argmax_f32(
                logits.as_f32(),
                out_id.as_ptr().cast(),
                out_val.as_f32(),
                n32(vocab),
                n32(rows),
                stream.raw(),
            );
        }
        check(ctx, last_error())
    }
    #[cfg(feature = "host-glue")]
    {
        host_argmax(logits, out_id, vocab, rows, ring, stream)
    }
}

// -- host fallbacks (feature `host-glue`) ------------------------------------

/// D2H a device f32 plane into a fresh host vec through the pinned ring.
#[cfg(feature = "host-glue")]
fn d2h(src: &DeviceSlice, n: usize, ring: &mut PinnedRing, stream: &CudaStream) -> Result<Vec<f32>> {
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
fn h2d(dst: &DeviceSlice, vals: &[f32], ring: &mut PinnedRing, stream: &CudaStream) -> Result<()> {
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
fn host_gemv(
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
fn host_pack(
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
fn host_cvt(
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
fn host_pack_f16_one(x: f32) -> u16 {
    pack_f16_one(x)
}

#[cfg(feature = "host-glue")]
fn host_gate_mul(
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
fn host_argmax(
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
fn dtype_is_f16(e: &TensorEntry) -> bool {
    e.dtype == StDType::F16
}

#[test]
fn half_subnormals_round_to_even_with_carry() {
    for (value, bits) in [(0.5, 0), (0.75, 1), (1.5, 2), (1023.75, 0x0400)] {
        let value = value * 2f32.powi(-24);
        assert_eq!(pack_f16_one(value), bits);
        assert_eq!(pack_f16_one(-value), bits | 0x8000);
    }
}
