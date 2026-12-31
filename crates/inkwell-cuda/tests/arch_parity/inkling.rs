//! Parity suite for the ported Inkling kernels vs f64 refops (DESIGN §6):
//! cosine >= 0.99999, SQNR >= 60 dB, entry-wise finiteness agreement, on real
//! Inkling geometry (24 query / 8 KV heads, `head_dim` 128), on non-multiple
//! tail shapes, and on extreme inputs.

#![allow(dead_code)]


use crate::common::{assert_parity, cosine_sqnr, Ctx};
use inkwell_cuda::inkling::{self, AttnStrides, InkKvSlot, KvFormat, KvRing, HEAD_DIM};
use crate::refops;
use crate::refops::f64_to_f16;
use inkwell_cuda::DeviceSlice;

/// Query/KV head geometry of one attention case.
#[derive(Clone, Copy)]
struct Geo {
    nh: usize,
    hkv: usize,
}

/// Real Inkling: 24 query heads over 8 KV heads.
const REAL: Geo = Geo { nh: 24, hkv: 8 };
/// GQA3 with fewer heads (24/8 else divided), non-multiple KV length.
const TAIL: Geo = Geo { nh: 12, hkv: 4 };
/// head-group ratio 4 > kMaxQg, so the split kernel runs two head sub-blocks.
const RATIO4: Geo = Geo { nh: 8, hkv: 2 };

const SCALE: f32 = 0.088_388_35; // 1 / sqrt(128)

/// Where the split kernel reads its live KV length from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Len {
    /// Host-side launch argument.
    Host,
    /// Device `i32` scalar, the shape-invariant graph path.
    Device,
}

fn i32_of(v: usize) -> i32 {
    i32::try_from(v).expect("test dimension fits i32")
}

/// Smallest per-head cosine, which localises a bad head or KV grouping that a
/// whole-tensor cosine hides.
fn worst_head_cosine(want: &[f32], got: &[f32], nh: usize) -> (usize, f64) {
    let mut worst = (0usize, 1.0f64);
    for h in 0..nh {
        let lo = h * HEAD_DIM;
        let hi = lo + HEAD_DIM;
        let (cos, _) = cosine_sqnr(&want[lo..hi], &got[lo..hi]);
        if cos < worst.1 {
            worst = (h, cos);
        }
    }
    worst
}

/// Record the measured margin: `--nocapture` prints it, `assert_parity`
/// gates it. Keeping the number visible is what makes a gate regression
/// diagnosable without a bisect.
fn report(what: &str, want: &[f32], got: &[f32]) {
    let (cos, sqnr) = cosine_sqnr(want, got);
    eprintln!("[parity] {what}: cos={cos:.9} sqnr={sqnr:.1} dB");
}

/// Byte-exact comparison that reports the first mismatch instead of dumping
/// two kilobyte vectors.
fn assert_bytes_eq(got: &[u8], want: &[u8], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(at) = (0..want.len()).find(|&i| got[i] != want[i]) {
        let lo = at.saturating_sub(4);
        let hi = (at + 5).min(want.len());
        panic!(
            "{what}: first mismatch at byte {at}: got {:?} want {:?}",
            &got[lo..hi],
            &want[lo..hi]
        );
    }
}

fn halves(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f64_to_f16(f64::from(x))).collect()
}

fn bits_bytes(bits: &[u16]) -> Vec<u8> {
    bits.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn upload_bits(c: &mut Ctx, bits: &[u16]) -> DeviceSlice {
    c.upload_bytes(&bits_bytes(bits))
}

/// Stream-ordered D2H of `n` raw bytes through the pinned ring, so format
/// bits (fp16 halves, E4M3 bytes) can be compared exactly instead of as
/// rounded floats.
fn download_bytes(c: &mut Ctx, d: DeviceSlice, n: usize) -> Vec<u8> {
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

/// Deterministic attention inputs: Q, K, V, and a per-head bias of the same
/// order as `inkwell_scale * score`.
fn attn_inputs(geo: Geo, n_kv: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let q = refops::lcg_f32(seed, geo.nh * HEAD_DIM);
    let k = refops::lcg_f32(seed + 1, n_kv * geo.hkv * HEAD_DIM);
    let v = refops::lcg_f32(seed + 2, n_kv * geo.hkv * HEAD_DIM);
    let bias = refops::lcg_f32(seed + 3, n_kv * geo.nh)
        .iter()
        .map(|x| x * 0.25)
        .collect::<Vec<_>>();
    (q, k, v, bias)
}

fn alloc_out(c: &mut Ctx, geo: Geo) -> DeviceSlice {
    c.arena.alloc(geo.nh * HEAD_DIM * 4).expect("alloc out")
}

fn alloc_partials(c: &mut Ctx, geo: Geo, n_kv: usize, chunk_len: usize) -> DeviceSlice {
    let nchunks = n_kv.div_ceil(chunk_len);
    c.arena
        .alloc(inkling::split_partials_len(geo.nh, nchunks) * 4)
        .expect("alloc partials")
}

// ---------------------------------------------------------------- decode

/// Run one decode case through the single-block exact kernel and compare
/// against the f64 reference over the same fp16 rows.
fn check_exact(geo: Geo, n_kv: usize, sink: f32, window: Option<usize>, seed: u64) {
    crate::common::with_ctx(|c: &mut Ctx| {
        let (q, k, v, bias) = attn_inputs(geo, n_kv, seed);
        let mut mask = vec![0f32; n_kv + 1];
        if let Some(win) = window {
            for (j, m) in mask.iter_mut().enumerate().take(n_kv) {
                if j + win < n_kv {
                    *m = -1e30;
                }
            }
        }
        mask[n_kv] = sink;
        let k16 = halves(&k);
        let v16 = halves(&v);
        let want = refops::inkling::attn_decode_f16(
            &k16, &v16, &q, &bias, &mask, geo.nh, geo.hkv, n_kv, SCALE,
        );
        let (kd, vd) = (upload_bits(c, &k16), upload_bits(c, &v16));
        let (qd, bd, md) = (c.upload_f32(&q), c.upload_f32(&bias), c.upload_f32(&mask));
        let out = alloc_out(c, geo);
        inkling::attn_decode_exact(
            &kd,
            &vd,
            &qd,
            &bd,
            &md,
            &out,
            geo.hkv,
            n_kv,
            None,
            None,
            AttnStrides::contiguous(KvFormat::F16, geo.hkv, geo.nh),
            SCALE,
            &c.gpu.streams.compute,
        )
        .expect("launch exact");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(out, geo.nh * HEAD_DIM, &c.gpu.streams.compute);
        report(
            &format!(
                "attn_decode_exact nh={} hkv={} n_kv={n_kv} window={window:?}",
                geo.nh, geo.hkv
            ),
            &want,
            &got,
        );
        assert_parity(
            &want,
            &got,
            &format!(
                "attn_decode_exact nh={} hkv={} n_kv={n_kv}",
                geo.nh, geo.hkv
            ),
        );
    });
}

/// Run one decode case through split-w + reduce.
fn check_split(
    geo: Geo,
    n_kv: usize,
    chunk_len: usize,
    fmt: KvFormat,
    sink: f32,
    seed: u64,
    len_src: Len,
) {
    crate::common::with_ctx(|c: &mut Ctx| {
        // With a device-supplied length the launch is sized for a *capacity*
        // larger than the live length, and rows past the live length hold
        // different data: reading any of them would break parity.
        let cap = if len_src == Len::Device {
            n_kv + 91
        } else {
            n_kv
        };
        let (q, k_cap, v_cap, bias) = attn_inputs(geo, cap, seed);
        let rows = n_kv * geo.hkv * HEAD_DIM;
        let (k, v) = (k_cap[..rows].to_vec(), v_cap[..rows].to_vec());
        let mut mask = vec![0f32; cap + 1];
        mask[n_kv] = sink;
        let (kbits, vbits) = (halves(&k), halves(&v));
        // The reference needs the sink at the live length; the buffer is
        // sized for the capacity because the kernel indexes mask[n_kv].
        let mref = &mask[..=n_kv];
        let (kd, vd, want) = match fmt {
            KvFormat::F16 => {
                let want = refops::inkling::attn_decode_f16(
                    &kbits, &vbits, &q, &bias, mref, geo.nh, geo.hkv, n_kv, SCALE,
                );
                (
                    upload_bits(c, &halves(&k_cap)),
                    upload_bits(c, &halves(&v_cap)),
                    want,
                )
            }
            KvFormat::E4M3 => {
                let enc = |vals: &[f32]| -> Vec<u8> {
                    vals.iter()
                        .map(|&x| refops::inkling::e4m3_encode(x))
                        .collect()
                };
                let want = refops::inkling::attn_decode_e4m3(
                    &enc(&k),
                    &enc(&v),
                    &q,
                    &bias,
                    mref,
                    geo.nh,
                    geo.hkv,
                    n_kv,
                    SCALE,
                );
                (
                    c.upload_bytes(&enc(&k_cap)),
                    c.upload_bytes(&enc(&v_cap)),
                    want,
                )
            }
            KvFormat::K8V4 => unreachable!("K8V4 is covered by attn_decode_split_k8v4_compact_and_wrapped_matches_refops"),
        };
        let (qd, bd, md) = (c.upload_f32(&q), c.upload_f32(&bias), c.upload_f32(&mask));
        let part = alloc_partials(c, geo, cap, chunk_len);
        let out = alloc_out(c, geo);
        // `d_nkv` reads the live length from the device, the shape-invariant
        // graph path.
        let dn = (len_src == Len::Device).then(|| c.upload_bytes(&i32_of(n_kv).to_le_bytes()));
        inkling::attn_decode_split(
            &kd,
            &vd,
            None,
            &qd,
            &bd,
            &md,
            &part,
            &out,
            geo.nh,
            geo.hkv,
            cap,
            dn.as_ref(),
            None,
            AttnStrides::contiguous(fmt, geo.hkv, geo.nh),
            fmt,
            None,
            chunk_len,
            SCALE,
            &c.gpu.streams.compute,
        )
        .expect("launch split");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(out, geo.nh * HEAD_DIM, &c.gpu.streams.compute);
        report(
            &format!(
                "attn_decode_split fmt={fmt:?} nh={} hkv={} n_kv={n_kv} chunk={chunk_len}",
                geo.nh, geo.hkv
            ),
            &want,
            &got,
        );
        let (bad, cos) = worst_head_cosine(&want, &got, geo.nh);
        assert_parity(
            &want,
            &got,
            &format!(
                "attn_decode_split fmt={fmt:?} nh={} hkv={} n_kv={n_kv} chunk={chunk_len} len={len_src:?} head={bad} cos={cos}",
                geo.nh, geo.hkv
            ),
        );
    });
}

#[test]
fn attn_decode_exact_matches_refops() {
    // Real Inkling length, the tail length of the brief, and a sink left at
    // the zero logit so the denominator carries the null attention slot.
    check_exact(REAL, 77, 0.0, None, 21);
    check_exact(REAL, 37, 0.0, None, 22);
    check_exact(TAIL, 37, -1e30, None, 23);
    // A sliding window expressed as an additive mask: everything older than
    // 32 positions is masked out.
    check_exact(REAL, 320, 0.0, Some(32), 25);
    // The exact kernel is structurally GQA3 (`nh == 3 * n_kv_head`); the
    // 4-query-heads-per-KV-head shape is covered on the split path only.
}

#[test]
fn attn_decode_split_matches_refops() {
    // 11 full chunks + a 1-row tail chunk, then a 2-chunk tail shape.
    check_split(REAL, 353, 32, KvFormat::F16, 0.0, 31, Len::Host);
    check_split(REAL, 37, 32, KvFormat::F16, -1e30, 32, Len::Host);
    check_split(TAIL, 37, 32, KvFormat::F16, 0.0, 33, Len::Host);
    check_split(RATIO4, 65, 64, KvFormat::F16, 0.0, 34, Len::Host);
    // One chunk that is shorter than the block's two-warp stride.
    check_split(REAL, 37, 64, KvFormat::F16, 0.0, 35, Len::Host);
}

#[test]
fn attn_decode_exact_rejects_oversized_window() {
    crate::common::with_ctx(|c: &mut Ctx| {
        // The single-block path stages the whole window in shared memory; a
        // longer one is a caller error, not a silently truncated result.
        let geo = REAL;
        let buf = c.arena.alloc(4096).expect("alloc");
        let err = inkling::attn_decode_exact(
            &buf,
            &buf,
            &buf,
            &buf,
            &buf,
            &buf,
            geo.hkv,
            inkling::EXACT_MAX_NKV + 1,
            None,
            None,
            AttnStrides::contiguous(KvFormat::F16, geo.hkv, geo.nh),
            SCALE,
            &c.gpu.streams.compute,
        );
        assert!(err.is_err(), "oversized window must be rejected");
    });
}

#[test]
fn attn_decode_split_matches_path_choice() {
    crate::common::with_ctx(|c: &mut Ctx| {
        // `attn_decode` must pick the exact kernel below the shared-memory
        // limit and the split kernel above it, both matching the reference.
        let geo = REAL;
        for n_kv in [100, 353] {
            let (q, k, v, bias) = attn_inputs(geo, n_kv, 41);
            let mut mask = vec![0f32; n_kv + 1];
            mask[n_kv] = 0.0;
            let k16 = halves(&k);
            let v16 = halves(&v);
            let want = refops::inkling::attn_decode_f16(
                &k16, &v16, &q, &bias, &mask, geo.nh, geo.hkv, n_kv, SCALE,
            );
            let (kd, vd) = (upload_bits(c, &k16), upload_bits(c, &v16));
            let (qd, bd, md) = (c.upload_f32(&q), c.upload_f32(&bias), c.upload_f32(&mask));
            let part = alloc_partials(c, geo, n_kv, 256);
            let out = alloc_out(c, geo);
            inkling::attn_decode(
                &kd,
                &vd,
                None,
                &qd,
                &bd,
                &md,
                &part,
                &out,
                geo.nh,
                geo.hkv,
                n_kv,
                None,
                None,
                AttnStrides::contiguous(KvFormat::F16, geo.hkv, geo.nh),
                KvFormat::F16,
                None,
                256,
                SCALE,
                &c.gpu.streams.compute,
            )
            .expect("launch dispatch");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(out, geo.nh * HEAD_DIM, &c.gpu.streams.compute);
            report(&format!("attn_decode dispatch n_kv={n_kv}"), &want, &got);
            assert_parity(&want, &got, &format!("attn_decode dispatch n_kv={n_kv}"));
        }
    });
}

#[test]
fn attn_decode_e4m3_matches_refops() {
    check_split(REAL, 353, 32, KvFormat::E4M3, 0.0, 51, Len::Host);
    check_split(TAIL, 37, 32, KvFormat::E4M3, -1e30, 52, Len::Host);
    check_split(RATIO4, 37, 32, KvFormat::E4M3, 0.0, 53, Len::Host);
}

#[test]
fn attn_decode_dyn_length_matches_static() {
    // Same data, length supplied on the device instead of the launch: the
    // kernel must read the device scalar and launch the full capacity grid.
    check_split(REAL, 37, 32, KvFormat::F16, 0.0, 61, Len::Device);
    check_split(REAL, 353, 32, KvFormat::F16, 0.0, 62, Len::Device);
    check_split(REAL, 37, 32, KvFormat::E4M3, 0.0, 63, Len::Device);
}

#[test]
fn attn_decode_split_wrapped_ring_d_row0_matches_refops() {
    // Head-major ring `[hkv][kv_cap][HEAD_DIM]` with `row0 + n_kv > kv_cap`:
    // verifies `ink_attn_splitw` wraps physical rows modulo `k_s2 / k_s1`.
    let geo = REAL;
    let kv_cap = 160usize;
    let chunk_len = 32usize;
    let st = AttnStrides {
        k_s1: HEAD_DIM * 2,
        k_s2: kv_cap * HEAD_DIM * 2,
        v_s1: HEAD_DIM * 2,
        v_s2: kv_cap * HEAD_DIM * 2,
        m_s1: 0,
        m_s2: 0,
        q_s2: HEAD_DIM,
        b_s2: geo.nh,
    };
    for (row0, n_kv, len_src, seed) in [
        (100usize, 128usize, Len::Host, 67u64),
        (159usize, 129usize, Len::Device, 68u64),
    ] {
        assert!(row0 + n_kv > kv_cap);
        crate::common::with_ctx(|c: &mut Ctx| {
            let cap_grid = if len_src == Len::Device { kv_cap } else { n_kv };
            let (q, k_log, v_log, bias) = attn_inputs(geo, n_kv, seed);
            let k_log16 = halves(&k_log);
            let v_log16 = halves(&v_log);
            let mut mask = vec![0f32; cap_grid + 1];
            mask[n_kv] = 0.0;
            let want = refops::inkling::attn_decode_f16(
                &k_log16,
                &v_log16,
                &q,
                &bias,
                &mask[..=n_kv],
                geo.nh,
                geo.hkv,
                n_kv,
                SCALE,
            );
            // Poison unread ring slots so an unwrapped/out-of-window read fails loudly.
            let mut k_ring16 = halves(
                &refops::lcg_f32(seed + 10, geo.hkv * kv_cap * HEAD_DIM)
                    .into_iter()
                    .map(|x| x * 50.0)
                    .collect::<Vec<_>>(),
            );
            let mut v_ring16 = halves(
                &refops::lcg_f32(seed + 11, geo.hkv * kv_cap * HEAD_DIM)
                    .into_iter()
                    .map(|x| x * 50.0)
                    .collect::<Vec<_>>(),
            );
            for j in 0..n_kv {
                let r = (row0 + j) % kv_cap;
                for hk in 0..geo.hkv {
                    let src = (j * geo.hkv + hk) * HEAD_DIM;
                    let dst = (hk * kv_cap + r) * HEAD_DIM;
                    k_ring16[dst..dst + HEAD_DIM].copy_from_slice(&k_log16[src..src + HEAD_DIM]);
                    v_ring16[dst..dst + HEAD_DIM].copy_from_slice(&v_log16[src..src + HEAD_DIM]);
                }
            }
            let (kd, vd) = (upload_bits(c, &k_ring16), upload_bits(c, &v_ring16));
            let (qd, bd, md) = (c.upload_f32(&q), c.upload_f32(&bias), c.upload_f32(&mask));
            let part = alloc_partials(c, geo, cap_grid, chunk_len);
            let out = alloc_out(c, geo);
            let dn = (len_src == Len::Device).then(|| c.upload_bytes(&i32_of(n_kv).to_le_bytes()));
            let d_row0 = c.upload_bytes(&i32_of(row0).to_le_bytes());
            inkling::attn_decode_split(
                &kd,
                &vd,
                None,
                &qd,
                &bd,
                &md,
                &part,
                &out,
                geo.nh,
                geo.hkv,
                cap_grid,
                dn.as_ref(),
                Some(&d_row0),
                st,
                KvFormat::F16,
                None,
                chunk_len,
                SCALE,
                &c.gpu.streams.compute,
            )
            .expect("launch wrapped split");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(out, geo.nh * HEAD_DIM, &c.gpu.streams.compute);
            let tag = format!("attn_decode_split wrapped row0={row0} n_kv={n_kv} cap={kv_cap} len={len_src:?}");
            report(&tag, &want, &got);
            let (bad, cos) = worst_head_cosine(&want, &got, geo.nh);
            assert_parity(&want, &got, &format!("{tag} head={bad} cos={cos}"));
        });
    }
}

#[test]
fn attn_decode_split_k8v4_compact_and_wrapped_matches_refops() {
    // Default K8V4 mode: Dual Hadamard H128-K8 + H128-V4.
    let geo = REAL;
    let chunk_len = 32usize;
    let k8v4_opts = inkling::K8v4Quality {
        hk_rot: true,
        hv_rot: true,
        pkv_pat: None,
        pkv_idx: None,
        pkv_npat: None,
    };
    for (row0, n_kv, kv_cap, len_src, seed) in [
        (0usize, 128usize, 128usize, Len::Host, 171u64),
        (100usize, 128usize, 160usize, Len::Device, 172u64),
    ] {
        crate::common::with_ctx(|c: &mut Ctx| {
            let cap_grid = if len_src == Len::Device { kv_cap } else { n_kv };
            let (q, k_log, v_log, bias) = attn_inputs(geo, n_kv, seed);
            let mut mask = vec![0f32; cap_grid + 1];
            mask[n_kv] = 0.0;
            let k_log16 = halves(&k_log);
            let v_log16 = halves(&v_log);
            let want_f16 = refops::inkling::attn_decode_f16(
                &k_log16, &v_log16, &q, &bias, &mask[..=n_kv], geo.nh, geo.hkv, n_kv, SCALE,
            );
            // Poison unread ring slots so an unwrapped read fails loudly.
            let mut k_ring = vec![127i8; geo.hkv * kv_cap * HEAD_DIM];
            let mut v_ring = vec![0xffu8; geo.hkv * kv_cap * 64];
            let mut m_ring = vec![f64_to_f16(10.0); geo.hkv * kv_cap * 6];
            for j in 0..n_kv {
                let r = (row0 + j) % kv_cap;
                for hk in 0..geo.hkv {
                    let src = (j * geo.hkv + hk) * HEAD_DIM;
                    let (kq, km) = refops::inkling::k8v4_quant_k_opts(&k_log[src..src + HEAD_DIM], true);
                    let (vq, vm, _) = refops::inkling::k8v4_quant_v_opts(&v_log[src..src + HEAD_DIM], true, None, 0);
                    let k_dst = (hk * kv_cap + r) * HEAD_DIM;
                    let v_dst = (hk * kv_cap + r) * 64;
                    let m_dst = (hk * kv_cap + r) * 6;
                    k_ring[k_dst..k_dst + HEAD_DIM].copy_from_slice(&kq);
                    v_ring[v_dst..v_dst + 64].copy_from_slice(&vq);
                    m_ring[m_dst..m_dst + 2].copy_from_slice(&km);
                    m_ring[m_dst + 2..m_dst + 6].copy_from_slice(&vm);
                }
            }
            let want_k8v4 = refops::inkling::attn_decode_k8v4_opts(
                &k_ring, &v_ring, &m_ring, &q, &bias, &mask[..=n_kv],
                geo.nh, geo.hkv, n_kv, row0, kv_cap, SCALE,
                true, true, None, None,
            );
            let k_bytes: Vec<u8> = k_ring.iter().map(|&b| b.to_ne_bytes()[0]).collect();
            let kd = c.upload_bytes(&k_bytes);
            let vd = c.upload_bytes(&v_ring);
            let metad = upload_bits(c, &m_ring);
            let (qd, bd, md) = (c.upload_f32(&q), c.upload_f32(&bias), c.upload_f32(&mask));
            let part = alloc_partials(c, geo, cap_grid, chunk_len);
            let out = alloc_out(c, geo);
            let dn = (len_src == Len::Device).then(|| c.upload_bytes(&i32_of(n_kv).to_le_bytes()));
            let d_row0 = (row0 > 0 || kv_cap > n_kv).then(|| c.upload_bytes(&i32_of(row0).to_le_bytes()));
            let st = AttnStrides {
                k_s1: HEAD_DIM,
                k_s2: kv_cap * HEAD_DIM,
                v_s1: 64,
                v_s2: kv_cap * 64,
                m_s1: 12,
                m_s2: kv_cap * 12,
                q_s2: HEAD_DIM,
                b_s2: geo.nh,
            };
            inkling::attn_decode_split(
                &kd, &vd, Some(&metad), &qd, &bd, &md, &part, &out,
                geo.nh, geo.hkv, cap_grid, dn.as_ref(), d_row0.as_ref(),
                st, KvFormat::K8V4, Some(k8v4_opts), chunk_len, SCALE,
                &c.gpu.streams.compute,
            )
            .expect("launch k8v4 dual-hadamard split");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(out, geo.nh * HEAD_DIM, &c.gpu.streams.compute);
            let tag = format!("attn_decode_split K8V4+H128 row0={row0} n_kv={n_kv} cap={kv_cap} len={len_src:?}");
            report(&tag, &want_k8v4, &got);
            assert_parity(&want_k8v4, &got, &tag);
            let (cos_f16, _) = cosine_sqnr(&want_f16, &got);
            eprintln!("[parity] {tag} vs f16: cos={cos_f16:.6}");
            assert!(cos_f16 > 0.996, "{tag}: cosine vs f16 {cos_f16} <= 0.996");
        });
    }
}

#[test]
fn attn_decode_split_k8v4_pkv_compact_and_wrapped_matches_refops() {
    // Opt-in PatternKV-V4 mode (INKWELL_KVQ_PKV=1): H128-K8 + PatternKV-V4.
    let geo = REAL;
    let chunk_len = 32usize;
    for (row0, n_kv, kv_cap, len_src, seed) in [
        (0usize, 128usize, 128usize, Len::Host, 181u64),
        (100usize, 128usize, 160usize, Len::Device, 182u64),
    ] {
        crate::common::with_ctx(|c: &mut Ctx| {
            let cap_grid = if len_src == Len::Device { kv_cap } else { n_kv };
            let (q, k_log, mut v_log, bias) = attn_inputs(geo, n_kv, seed);
            // Build patterned values with strong shared per-channel structure
            // plus occasional outlier tokens to exercise pid == 255 fallback.
            let mut pat_src = vec![[0.0f32; HEAD_DIM]; geo.hkv * 4];
            for hk in 0..geo.hkv {
                for p in 0..4usize {
                    let raw = refops::lcg_f32(seed + 40 + (hk * 4 + p) as u64, HEAD_DIM);
                    for d in 0..HEAD_DIM {
                        pat_src[hk * 4 + p][d] = raw[d] * 8.0;
                    }
                }
            }
            for j in 0..n_kv {
                for hk in 0..geo.hkv {
                    let off = (j * geo.hkv + hk) * HEAD_DIM;
                    if j % 23 == 7 {
                        for d in 0..HEAD_DIM {
                            v_log[off + d] *= 10.0;
                        }
                    } else {
                        let pat = &pat_src[hk * 4 + (j % 4)];
                        for d in 0..HEAD_DIM {
                            v_log[off + d] = pat[d] + v_log[off + d] * 0.15;
                        }
                    }
                }
            }
            let mut pkv_pat_flat = vec![0.0f32; geo.hkv * refops::inkling::PKV_MAX_PAT * HEAD_DIM];
            let mut head_pats = Vec::with_capacity(geo.hkv);
            for hk in 0..geo.hkv {
                let rows: Vec<[f32; HEAD_DIM]> = (0..n_kv)
                    .map(|j| {
                        let off = (j * geo.hkv + hk) * HEAD_DIM;
                        v_log[off..off + HEAD_DIM].try_into().unwrap()
                    })
                    .collect();
                let pats = refops::inkling::pkv_mine_patterns(&rows);
                for (p, pat) in pats.iter().enumerate() {
                    let dst = (hk * refops::inkling::PKV_MAX_PAT + p) * HEAD_DIM;
                    pkv_pat_flat[dst..dst + HEAD_DIM].copy_from_slice(pat);
                }
                head_pats.push(pats);
            }
            let mut mask = vec![0f32; cap_grid + 1];
            mask[n_kv] = 0.0;
            let k_log16 = halves(&k_log);
            let v_log16 = halves(&v_log);
            let want_f16 = refops::inkling::attn_decode_f16(
                &k_log16, &v_log16, &q, &bias, &mask[..=n_kv], geo.nh, geo.hkv, n_kv, SCALE,
            );
            // Poison unread ring slots so an unwrapped read fails loudly.
            let mut k_ring = vec![127i8; geo.hkv * kv_cap * HEAD_DIM];
            let mut v_ring = vec![0xffu8; geo.hkv * kv_cap * 64];
            let mut v_ring_plain = vec![0xffu8; geo.hkv * kv_cap * 64];
            let mut m_ring = vec![f64_to_f16(10.0); geo.hkv * kv_cap * 6];
            let mut m_ring_plain = vec![f64_to_f16(10.0); geo.hkv * kv_cap * 6];
            let mut idx_ring = vec![refops::inkling::PKV_NO_PAT; geo.hkv * kv_cap];
            let mut matched = 0usize;
            let mut fallback = 0usize;
            for j in 0..n_kv {
                let r = (row0 + j) % kv_cap;
                for hk in 0..geo.hkv {
                    let src = (j * geo.hkv + hk) * HEAD_DIM;
                    let (kq, km) = refops::inkling::k8v4_quant_k_opts(&k_log[src..src + HEAD_DIM], true);
                    let (vq, vm, pid) = refops::inkling::k8v4_quant_v_opts(
                        &v_log[src..src + HEAD_DIM], false, Some(&head_pats[hk]), refops::inkling::PKV_MAX_PAT,
                    );
                    let (vq_p, vm_p, _) = refops::inkling::k8v4_quant_v_opts(
                        &v_log[src..src + HEAD_DIM], false, None, 0,
                    );
                    if pid < 16 { matched += 1; } else { fallback += 1; }
                    let k_dst = (hk * kv_cap + r) * HEAD_DIM;
                    let v_dst = (hk * kv_cap + r) * 64;
                    let m_dst = (hk * kv_cap + r) * 6;
                    k_ring[k_dst..k_dst + HEAD_DIM].copy_from_slice(&kq);
                    v_ring[v_dst..v_dst + 64].copy_from_slice(&vq);
                    v_ring_plain[v_dst..v_dst + 64].copy_from_slice(&vq_p);
                    m_ring[m_dst..m_dst + 2].copy_from_slice(&km);
                    m_ring[m_dst + 2..m_dst + 6].copy_from_slice(&vm);
                    m_ring_plain[m_dst..m_dst + 2].copy_from_slice(&km);
                    m_ring_plain[m_dst + 2..m_dst + 6].copy_from_slice(&vm_p);
                    idx_ring[hk * kv_cap + r] = pid;
                }
            }
            assert!(matched > 0 && fallback > 0, "expected both matched ({matched}) and fallback ({fallback}) rows");
            let want_pkv = refops::inkling::attn_decode_k8v4_opts(
                &k_ring, &v_ring, &m_ring, &q, &bias, &mask[..=n_kv],
                geo.nh, geo.hkv, n_kv, row0, kv_cap, SCALE,
                true, false, Some(&pkv_pat_flat), Some(&idx_ring),
            );
            let want_plain = refops::inkling::attn_decode_k8v4_opts(
                &k_ring, &v_ring_plain, &m_ring_plain, &q, &bias, &mask[..=n_kv],
                geo.nh, geo.hkv, n_kv, row0, kv_cap, SCALE,
                true, false, None, None,
            );
            let k_bytes: Vec<u8> = k_ring.iter().map(|&b| b.to_ne_bytes()[0]).collect();
            let kd = c.upload_bytes(&k_bytes);
            let vd = c.upload_bytes(&v_ring);
            let metad = upload_bits(c, &m_ring);
            let pkv_pat_d = c.upload_f32(&pkv_pat_flat);
            let pkv_idx_d = c.upload_bytes(&idx_ring);
            let (qd, bd, md) = (c.upload_f32(&q), c.upload_f32(&bias), c.upload_f32(&mask));
            let part = alloc_partials(c, geo, cap_grid, chunk_len);
            let out = alloc_out(c, geo);
            let dn = (len_src == Len::Device).then(|| c.upload_bytes(&i32_of(n_kv).to_le_bytes()));
            let d_row0 = (row0 > 0 || kv_cap > n_kv).then(|| c.upload_bytes(&i32_of(row0).to_le_bytes()));
            let st = AttnStrides {
                k_s1: HEAD_DIM,
                k_s2: kv_cap * HEAD_DIM,
                v_s1: 64,
                v_s2: kv_cap * 64,
                m_s1: 12,
                m_s2: kv_cap * 12,
                q_s2: HEAD_DIM,
                b_s2: geo.nh,
            };
            let k8v4_opts = inkling::K8v4Quality {
                hk_rot: true,
                hv_rot: false,
                pkv_pat: Some(&pkv_pat_d),
                pkv_idx: Some(&pkv_idx_d),
                pkv_npat: None,
            };
            inkling::attn_decode_split(
                &kd, &vd, Some(&metad), &qd, &bd, &md, &part, &out,
                geo.nh, geo.hkv, cap_grid, dn.as_ref(), d_row0.as_ref(),
                st, KvFormat::K8V4, Some(k8v4_opts), chunk_len, SCALE,
                &c.gpu.streams.compute,
            )
            .expect("launch k8v4 pkv split");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(out, geo.nh * HEAD_DIM, &c.gpu.streams.compute);
            let tag = format!("attn_decode_split K8V4+PKV row0={row0} n_kv={n_kv} cap={kv_cap} len={len_src:?}");
            report(&tag, &want_pkv, &got);
            assert_parity(&want_pkv, &got, &tag);
            let (_, sqnr_pkv) = cosine_sqnr(&want_f16, &got);
            let (_, sqnr_plain) = cosine_sqnr(&want_f16, &want_plain);
            eprintln!("[parity] {tag} vs f16: pkv_sqnr={sqnr_pkv:.2} dB vs plain_sqnr={sqnr_plain:.2} dB (matched={matched}, fallback={fallback})");
            assert!(sqnr_pkv > sqnr_plain + 3.0, "{tag}: PKV SQNR {sqnr_pkv:.2} did not beat plain {sqnr_plain:.2}");
        });
    }
}

#[test]
fn attn_decode_extreme_inputs_match_refops() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let geo = TAIL;
        let n_kv = 37;
        let mut q = refops::lcg_f32(71, geo.nh * HEAD_DIM);
        let mut k = refops::lcg_f32(72, n_kv * geo.hkv * HEAD_DIM);
        let mut v = refops::lcg_f32(73, n_kv * geo.hkv * HEAD_DIM);
        // Large magnitudes in one head, exactly-zero (both signs) in another,
        // and denormal-small values in a third.
        for v in q.iter_mut().take(HEAD_DIM) {
            *v *= 1e2;
        }
        for j in 0..n_kv {
            for d in 0..HEAD_DIM {
                k[(j * geo.hkv) * HEAD_DIM + d] *= 1e2;
                v[(j * geo.hkv) * HEAD_DIM + d] *= 1e2;
                if d % 3 == 0 {
                    q[HEAD_DIM + d] = if d % 2 == 0 { 0.0 } else { -0.0 };
                }
                if d % 3 == 1 {
                    k[(j * geo.hkv + 1) * HEAD_DIM + d] = 1e-32;
                    v[(j * geo.hkv + 1) * HEAD_DIM + d] = -1e-32;
                }
            }
        }
        let bias = refops::lcg_f32(74, n_kv * geo.nh)
            .iter()
            .map(|x| x * 4.0)
            .collect::<Vec<_>>();
        let mut mask = vec![0f32; n_kv + 1];
        mask[n_kv] = 0.0;
        let k16 = halves(&k);
        let v16 = halves(&v);
        let want = refops::inkling::attn_decode_f16(
            &k16, &v16, &q, &bias, &mask, geo.nh, geo.hkv, n_kv, SCALE,
        );
        let (kd, vd) = (upload_bits(c, &k16), upload_bits(c, &v16));
        let (qd, bd, md) = (c.upload_f32(&q), c.upload_f32(&bias), c.upload_f32(&mask));
        let part = alloc_partials(c, geo, n_kv, 32);
        let out = alloc_out(c, geo);
        inkling::attn_decode_split(
            &kd,
            &vd,
            None,
            &qd,
            &bd,
            &md,
            &part,
            &out,
            geo.nh,
            geo.hkv,
            n_kv,
            None,
            None,
            AttnStrides::contiguous(KvFormat::F16, geo.hkv, geo.nh),
            KvFormat::F16,
            None,
            32,
            SCALE,
            &c.gpu.streams.compute,
        )
        .expect("launch extreme");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(out, geo.nh * HEAD_DIM, &c.gpu.streams.compute);
        report("attn_decode extreme", &want, &got);
        assert_parity(&want, &got, "attn_decode extreme inputs");
    });
}

// ---------------------------------------------------------------- prefill

/// Run one prefill case. `kv_cap` rows of fp16 K/V are filled with the tokens
/// the window will read; row `p % swa_win` holds position `p` when windowed.
fn check_prefill(geo: Geo, count: usize, pos0: usize, kv_cap: usize, swa_win: usize, seed: u64) {
    crate::common::with_ctx(|c: &mut Ctx| {
        let q = refops::lcg_f32(seed, count * geo.nh * HEAD_DIM);
        let k16 = halves(&refops::lcg_f32(seed + 1, geo.hkv * kv_cap * HEAD_DIM));
        let v16 = halves(&refops::lcg_f32(seed + 2, geo.hkv * kv_cap * HEAD_DIM));
        let want = refops::inkling::flash_prefill_f16(
            &k16, &v16, &q, count, pos0, geo.nh, geo.hkv, kv_cap, swa_win, SCALE,
        );
        let (kd, vd) = (upload_bits(c, &k16), upload_bits(c, &v16));
        let qd = c.upload_f32(&q);
        let out = c.arena.alloc(count * geo.nh * HEAD_DIM * 4).expect("alloc");
        inkling::flash_prefill_gqa3(
            &kd,
            &vd,
            &qd,
            &out,
            count,
            pos0,
            geo.nh,
            geo.hkv,
            kv_cap,
            swa_win,
            SCALE,
            &c.gpu.streams.compute,
        )
        .expect("launch prefill");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(out, count * geo.nh * HEAD_DIM, &c.gpu.streams.compute);
        report(
            &format!(
                "flash_prefill nh={} hkv={} count={count} pos0={pos0} swa={swa_win}",
                geo.nh, geo.hkv
            ),
            &want,
            &got,
        );
        assert_parity(
            &want,
            &got,
            &format!(
                "flash_prefill nh={} hkv={} count={count} pos0={pos0} cap={kv_cap} swa={swa_win}",
                geo.nh, geo.hkv
            ),
        );
    });
}

#[test]
fn flash_prefill_matches_refops() {
    // 48 queries = one full 32-query block + a 16-query tail block.
    check_prefill(REAL, 48, 0, 64, 0, 81);
    // Non-multiple query count starting mid-context.
    check_prefill(REAL, 17, 20, 64, 0, 82);
    // Windowed ring: the CTA only reads rows the window can reach.
    check_prefill(REAL, 16, 64, 32, 32, 83);
    check_prefill(TAIL, 5, 100, 32, 32, 84);
}

// ---------------------------------------------------------------- KV ring

/// Append `total` tokens into a `cap`-row ring through both write paths and
/// check every row against the token the ring mapping says survived.
fn check_append(fmt: KvFormat, cap: usize, total: usize, ring: KvRing, batch: usize) {
    crate::common::with_ctx(|c: &mut Ctx| {
        let hkv = REAL.hkv;
        let row_elems = hkv * HEAD_DIM;
        // Inputs are pre-rounded to f16-exact values so the store is exact and
        // the comparison is a bit check; the f32 -> f16 rounding contract has
        // its own test below.
        let kvals: Vec<f32> = refops::lcg_f32(91, total * row_elems)
            .iter()
            .map(|&v| refops::inkling::f16_round(v))
            .collect();
        let vvals: Vec<f32> = refops::lcg_f32(92, total * row_elems)
            .iter()
            .map(|&v| refops::inkling::f16_round(v))
            .collect();
        let (kd, vd) = (c.upload_f32(&kvals), c.upload_f32(&vvals));
        let (slot, kbuf, vbuf) = match fmt {
            KvFormat::F16 => {
                let khp = c.arena.alloc(hkv * cap * HEAD_DIM * 2).expect("alloc");
                let vhp = c.arena.alloc(hkv * cap * HEAD_DIM * 2).expect("alloc");
                let slot = InkKvSlot::f16_ring(&khp, &vhp, cap, hkv, ring).expect("slot");
                (slot, khp, vhp)
            }
            KvFormat::E4M3 => {
                let kq = c.arena.alloc(cap * row_elems).expect("alloc");
                let vq = c.arena.alloc(cap * row_elems).expect("alloc");
                let slot = InkKvSlot::e4m3_ring(&kq, &vq, cap, hkv, ring).expect("slot");
                (slot, kq, vq)
            }
            KvFormat::K8V4 => unreachable!("K8V4 uses qkvr_prep/prefill_kv_conv"),
        };

        // Batch-write the first `batch` tokens, then append the rest one at a
        // time: both paths must land rows identically.
        inkling::kv_write_batch(&slot, &kd, &vd, batch, 0, &c.gpu.streams.compute)
            .expect("write batch");
        for t in batch..total {
            let kcur = kd.range(t * row_elems * 4, row_elems * 4);
            let vcur = vd.range(t * row_elems * 4, row_elems * 4);
            let pos = c.upload_bytes(&i32_of(t).to_le_bytes());
            inkling::kv_append(&slot, &kcur, &vcur, &pos, None, &c.gpu.streams.compute)
                .expect("append");
        }
        c.gpu.streams.compute.synchronize().expect("sync");

        // Expected row contents: the last token that maps to each row wins.
        let elem = fmt.elem_bytes();
        let mut want_k = vec![0u8; hkv * cap * HEAD_DIM * elem];
        let mut want_v = want_k.clone();
        for pos in 0..total {
            let row = refops::inkling::kv_ring_row(pos, cap, ring);
            for hk in 0..hkv {
                for d in 0..HEAD_DIM {
                    let src = (pos * hkv + hk) * HEAD_DIM + d;
                    let at = if fmt == KvFormat::F16 {
                        ((hk * cap + row) * HEAD_DIM + d) * 2
                    } else {
                        row * row_elems + hk * HEAD_DIM + d
                    };
                    for (dst, vals) in [(&mut want_k, &kvals), (&mut want_v, &vvals)] {
                        match fmt {
                            KvFormat::F16 => {
                                dst[at..at + 2].copy_from_slice(
                                    &f64_to_f16(f64::from(vals[src])).to_le_bytes(),
                                );
                            }
                            KvFormat::E4M3 => {
                                dst[at] = refops::inkling::e4m3_encode(vals[src]);
                            }
                            KvFormat::K8V4 => unreachable!("K8V4 uses qkvr_prep/prefill_kv_conv"),
                        }
                    }
                }
            }
        }
        let nbytes = hkv * cap * HEAD_DIM * elem;
        let got_k = download_bytes(c, kbuf, nbytes);
        let got_v = download_bytes(c, vbuf, nbytes);
        assert_bytes_eq(
            &got_k,
            &want_k,
            &format!("append fmt={fmt:?} cap={cap} ring={ring:?} keys"),
        );
        assert_bytes_eq(
            &got_v,
            &want_v,
            &format!("append fmt={fmt:?} cap={cap} ring={ring:?} vals"),
        );
    });
}

#[test]
fn kv_append_swa_ring_maps_rows() {
    // 80 tokens through a 32-row window: each row holds the last writer.
    check_append(KvFormat::F16, 32, 80, KvRing::Wrap, 46);
    check_append(KvFormat::E4M3, 32, 80, KvRing::Wrap, 46);
}

#[test]
fn kv_write_batch_compact_maps_rows() {
    check_append(KvFormat::F16, 40, 40, KvRing::Compact, 40);
    check_append(KvFormat::E4M3, 40, 40, KvRing::Compact, 40);
    // Partial window fill: only `total` rows are written.
    check_append(KvFormat::F16, 37, 37, KvRing::Wrap, 9);
}

#[test]
fn kv_quant_e4m3_matches_reference_bits() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let mut x = refops::lcg_f32(101, 4096);
        x[0] = 448.0;
        x[1] = -448.0;
        x[2] = 449.5;
        x[3] = f32::INFINITY;
        x[4] = f32::NEG_INFINITY;
        x[5] = -0.0;
        x[6] = 0.0;
        x[7] = 1e-40;
        x[8] = 0.001_953_125;
        x[9] = 0.000_976_562_5;
        x[10] = 1e30;
        x[11] = 0.013_671_875;
        let want: Vec<u8> = x.iter().map(|&v| refops::inkling::e4m3_encode(v)).collect();
        let xd = c.upload_f32(&x);
        let dst = c.arena.alloc(want.len()).expect("alloc");
        inkling::kv_quant_e4m3(&xd, &dst, x.len(), &c.gpu.streams.compute).expect("launch");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = download_bytes(c, dst, want.len());
        assert_eq!(got, want, "E4M3 quantizer bits");
        // Round-trip: decoded bytes are the values the attention path reads.
        for (i, (&b, &v)) in got.iter().zip(x.iter()).enumerate() {
            let decoded = refops::inkling::e4m3_decode(b);
            assert!(decoded.is_finite() || !v.is_finite(), "decode at {i}");
        }
    });
}

// ---------------------------------------------------------------- glue

#[test]
fn softcap_matches_refops() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let mut x = refops::lcg_f32(111, 2049);
        x[0] = 0.0;
        x[1] = -0.0;
        x[2] = 1e30;
        x[3] = -1e30;
        for (i, v) in x.iter_mut().enumerate().skip(4) {
            *v *= if i % 2 == 0 { 30.0 } else { 1e-3 };
        }
        let want = refops::inkling::softcap(&x, 30.0);
        let xd = c.upload_f32(&x);
        inkling::softcap(&xd, x.len(), 30.0, &c.gpu.streams.compute).expect("launch");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(xd, x.len(), &c.gpu.streams.compute);
        report("softcap", &want, &got);
        assert_parity(&want, &got, "softcap");
        assert!(got[2] <= 30.0 && got[3] >= -30.0, "saturation");
        assert!(
            got[0].is_sign_positive() && got[1].is_sign_negative(),
            "+-0 preserved"
        );
    });
}

#[test]
fn clip_matches_refops() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let (rows, width) = (13usize, 320usize);
        let mut x = refops::lcg_f32(121, rows * width);
        for v in x.iter_mut().take(width) {
            *v *= 50.0; // one row far past the threshold
        }
        for v in x.iter_mut().skip(width).take(width) {
            *v = 0.0;
        }
        for v in x.iter_mut().skip(2 * width).take(width) {
            *v = -0.0;
        }
        let scale = refops::lcg_f32(122, width)
            .iter()
            .map(|v| 0.5 + v)
            .collect::<Vec<_>>();
        for with_scale in [false, true] {
            let want =
                refops::inkling::clip(&x, with_scale.then_some(scale.as_slice()), width, rows, 1.5);
            let xd = c.upload_f32(&x);
            let sd = with_scale.then(|| c.upload_f32(&scale));
            inkling::clip(&xd, sd.as_ref(), width, rows, 1.5, &c.gpu.streams.compute)
                .expect("launch");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(xd, rows * width, &c.gpu.streams.compute);
            report(&format!("clip with_scale={with_scale}"), &want, &got);
            assert_parity(&want, &got, &format!("clip with_scale={with_scale}"));
        }
    });
}

#[test]
fn clip_l2_matches_refops() {
    crate::common::with_ctx(|c: &mut Ctx| {
        for (len, rows) in [(320usize, 7usize), (37, 3)] {
            let mut x = refops::lcg_f32(131, rows * len);
            x[0] = 1e4;
            x[len] = 0.0;
            x[2 * len] = -0.0;
            let wgt = refops::lcg_f32(132, rows * len);
            for with_w in [false, true] {
                let want =
                    refops::inkling::clip_l2(&x, with_w.then_some(wgt.as_slice()), len, rows, 2.0);
                let xd = c.upload_f32(&x);
                let wd = with_w.then(|| c.upload_f32(&wgt));
                let yd = c.arena.alloc(rows * len * 4).expect("alloc");
                inkling::clip_l2(
                    &xd,
                    wd.as_ref(),
                    &yd,
                    len,
                    rows,
                    2.0,
                    &c.gpu.streams.compute,
                )
                .expect("launch");
                c.gpu.streams.compute.synchronize().expect("sync");
                let got = c.download_f32(yd, rows * len, &c.gpu.streams.compute);
                report(&format!("clip_l2 len={len} rows={rows}"), &want, &got);
                assert_parity(
                    &want,
                    &got,
                    &format!("clip_l2 len={len} rows={rows} with_w={with_w}"),
                );
            }
        }
    });
}

#[test]
fn kv_sconv_matches_refops() {
    crate::common::with_ctx(|c: &mut Ctx| {
        for (nrows, ncols2) in [(37usize, 512usize), (5, 37), (1, 1)] {
            // bf16 weights from f32 inputs (top 16 bits).
            let wf = refops::lcg_f32(141, 2 * nrows * 2 * ncols2);
            let wbits: Vec<u16> = wf.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
            let (key_w, val_w) = wbits.split_at(nrows * 2 * ncols2);
            let xk = refops::lcg_f32(142, 2 * ncols2);
            let xv = refops::lcg_f32(143, 2 * ncols2);
            let want_k = refops::inkling::kv_sconv(key_w, &xk, nrows, ncols2);
            let want_v = refops::inkling::kv_sconv(val_w, &xv, nrows, ncols2);
            let wkd = upload_bits(c, key_w);
            let wvd = upload_bits(c, val_w);
            let (xkd, xvd) = (c.upload_f32(&xk), c.upload_f32(&xv));
            let dkd = c.arena.alloc(nrows * 4).expect("alloc");
            let dvd = c.arena.alloc(nrows * 4).expect("alloc");
            inkling::kv_sconv(
                &wkd,
                &wvd,
                &xkd,
                &xvd,
                &dkd,
                &dvd,
                nrows,
                ncols2,
                &c.gpu.streams.compute,
            )
            .expect("launch");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got_k = c.download_f32(dkd, nrows, &c.gpu.streams.compute);
            let got_v = c.download_f32(dvd, nrows, &c.gpu.streams.compute);
            report(
                &format!("kv_sconv K nrows={nrows} ncols2={ncols2}"),
                &want_k,
                &got_k,
            );
            report(
                &format!("kv_sconv V nrows={nrows} ncols2={ncols2}"),
                &want_v,
                &got_v,
            );
            assert_parity(
                &want_k,
                &got_k,
                &format!("kv_sconv K nrows={nrows} ncols2={ncols2}"),
            );
            assert_parity(
                &want_v,
                &got_v,
                &format!("kv_sconv V nrows={nrows} ncols2={ncols2}"),
            );
        }
    });
}
