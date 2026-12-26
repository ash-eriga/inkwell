//! Shared FFI declarations, upload/download helpers, and exact bitwise checks.

use inkwell_cuda::exl3::Rate;
use inkwell_cuda::DeviceSlice;

use crate::common::Ctx;
use crate::refops::f64_to_f16;

pub(crate) const SCALE: f32 = 0.088_388_35; // 1 / sqrt(128)

unsafe extern "C" {
    pub(crate) fn inkwell_aux_init() -> i32;
    pub(crate) fn inkwell_moe_ch2_init() -> i32;
    pub(crate) fn inkwell_inkling_moe_gemv_ch2_gu(
        mdescs: *const u64,
        ids: *const i32,
        xh: *const f32,
        gu: *mut f32,
        stream: inkwell_cuda::sys::cudaStream_t,
    ) -> i32;
    pub(crate) fn inkwell_inkling_moe_gemv_ch2_dn(
        mdescs: *const u64,
        ids: *const i32,
        hid: *const f32,
        dn: *mut f32,
        stream: inkwell_cuda::sys::cudaStream_t,
    ) -> i32;
    pub(crate) fn inkwell_conv_post(
        x_in: *const f32,
        state: *mut f32,
        w: *const f32,
        res: *const f32,
        scale: f32,
        out: *mut f32,
        n: i32,
        stream: inkwell_cuda::sys::cudaStream_t,
    );
    pub(crate) fn inkwell_inkling_moe_had_in(
        x: *const f32,
        xrstride: i64,
        suh_rows: *const u64,
        xh: *mut f32,
        k: i32,
        n_rows: i32,
        stream: inkwell_cuda::sys::cudaStream_t,
    );
    pub(crate) fn inkwell_inkling_moe_epilogue_gu_had_in(
        t: *const f32,
        svhg_rows: *const u64,
        svhu_rows: *const u64,
        suhd_rows: *const u64,
        xh: *mut f32,
        n: i32,
        nky: i32,
        zrows: i32,
        n_rows: i32,
        beta: f32,
        lin_beta: f32,
        stream: inkwell_cuda::sys::cudaStream_t,
    );
    pub(crate) fn inkwell_inkling_moe_had_out_wsum(
        t: *const f32,
        svh_rows: *const u64,
        w8: *const f32,
        out: *mut f32,
        n: i32,
        nky: i32,
        stream: inkwell_cuda::sys::cudaStream_t,
    );
}

pub(crate) fn assert_bits_eq(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    if let Some(i) = (0..want.len()).find(|&i| got[i].to_bits() != want[i].to_bits()) {
        panic!(
            "{what}: bit diff at [{i}]: got={} ({:#010x}) want={} ({:#010x})",
            got[i],
            got[i].to_bits(),
            want[i],
            want[i].to_bits()
        );
    }
}

pub(crate) fn assert_u16_bits_eq(got: &[u16], want: &[u16], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
        panic!(
            "{what}: u16 bit diff at [{i}]: got={:#06x} want={:#06x}",
            got[i], want[i]
        );
    }
}

pub(crate) fn halves(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f64_to_f16(f64::from(x))).collect()
}

pub(crate) fn upload_bits(c: &mut Ctx, bits: &[u16]) -> DeviceSlice {
    let bytes: Vec<u8> = bits.iter().flat_map(|w| w.to_le_bytes()).collect();
    c.upload_bytes(&bytes)
}

pub(crate) fn upload_i32(c: &mut Ctx, data: &[i32]) -> DeviceSlice {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    c.upload_bytes(&bytes)
}

pub(crate) fn upload_u64(c: &mut Ctx, data: &[u64]) -> DeviceSlice {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    c.upload_bytes(&bytes)
}

pub(crate) fn download_bytes(c: &mut Ctx, d: DeviceSlice, n: usize) -> Vec<u8> {
    let pin = c.ring.alloc(n).expect("pinned download alloc");
    inkwell_cuda::sys::memcpy_async(
        pin.ptr().cast(),
        d.as_const_ptr().cast(),
        n,
        inkwell_cuda::sys::MEMCPY_D2H,
        c.gpu.streams.compute.raw(),
    )
    .expect("d2h");
    c.gpu.streams.compute.synchronize().expect("d2h sync");
    pin.as_slice()[..n].to_vec()
}

pub(crate) fn download_u16(c: &mut Ctx, d: DeviceSlice, n: usize) -> Vec<u16> {
    let bytes = download_bytes(c, d, n * 2);
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

pub(crate) fn alloc_zero_f32(c: &mut Ctx, n: usize) -> DeviceSlice {
    let d = c.arena.alloc(n.max(1) * 4).expect("alloc zero");
    inkwell_cuda::sys::memset_async(
        d.as_ptr().cast(),
        0,
        d.len(),
        c.gpu.streams.compute.raw(),
    )
    .expect("memset zero");
    d
}

pub(crate) fn make_trellis_bytes(k: usize, n: usize, rate: Rate, seed: u64) -> Vec<u8> {
    let tiles = (k / 16) * (n / 16);
    let words = tiles * rate.words();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(words * 4);
    for _ in 0..words {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let w = (s >> 32) as u32;
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}
