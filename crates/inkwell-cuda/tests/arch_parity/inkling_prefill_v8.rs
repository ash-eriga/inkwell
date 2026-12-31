//! Parity & microbenchmark suite for the Inkling PascalAttention v8
//! `__dp4a` + `P_lo` residual prefill attention cubin (`ink_attn_v8_cubin.cu`).

use crate::common::{cosine_sqnr, Ctx};
use crate::refops::{self, f16_to_f64, f64_to_f16};
use inkwell_cuda::inkling::{self, HEAD_DIM};
use inkwell_cuda::{sys, CudaEvent, CudaStream};

const NH: usize = 24;
const HKV: usize = 8;
const BIAS_STRIDE: usize = 1025;
const REL_EXTENT: usize = 1024;
const SCALE: f32 = 0.088_388_35; // 1 / sqrt(128)

fn halves(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f64_to_f16(f64::from(x))).collect()
}

fn bits_bytes(bits: &[u16]) -> Vec<u8> {
    bits.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Exact f64 reference matching `pf_attn_wide_kernel`: linear `[hkv][kv_cap][128]`
/// FP16 K/V, `[C][nh][128]` Q/out, `[C][nh][1025]` bias, causal + optional SWA,
/// zero-logit sink (`m = 0.0`, `l = 1.0`).
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn prefill_wide_ref_f64(
    k16: &[u16],
    v16: &[u16],
    q: &[f32],
    bias: Option<&[f32]>,
    count: usize,
    pos0: usize,
    nh: usize,
    hkv: usize,
    kv_cap: usize,
    swa_win: usize,
    scale: f32,
    rows: &[usize],
) -> Vec<f32> {
    assert_eq!(k16.len(), hkv * kv_cap * HEAD_DIM);
    assert_eq!(q.len(), count * nh * HEAD_DIM);
    let mut out = vec![0.0f32; rows.len() * nh * HEAD_DIM];
    for (ri, &gq) in rows.iter().enumerate() {
        let qp = pos0 + gq;
        let k_lo = if swa_win > 0 {
            (qp + 1).saturating_sub(swa_win)
        } else {
            0
        };
        let k_hi = (qp + 1).min(kv_cap);
        for h in 0..nh {
            let hk = h / 3;
            let kbase = hk * kv_cap * HEAD_DIM;
            let qrow = &q[(gq * nh + h) * HEAD_DIM..(gq * nh + h + 1) * HEAD_DIM];
            let mut scores = Vec::with_capacity(k_hi.saturating_sub(k_lo));
            let mut mx = 0.0f64; // zero-logit sink
            for gk in k_lo..k_hi {
                let mut dot = 0.0f64;
                let koff = kbase + gk * HEAD_DIM;
                for d in 0..HEAD_DIM {
                    dot += f64::from(qrow[d]) * f16_to_f64(k16[koff + d]);
                }
                let dist = qp - gk;
                let b = bias.map_or(0.0f64, |bt| {
                    f64::from(bt[(gq * nh + h) * BIAS_STRIDE + dist.min(REL_EXTENT)])
                });
                let sc = dot * f64::from(scale) + b;
                scores.push(sc);
                if sc > mx {
                    mx = sc;
                }
            }
            let mut den = (-mx).exp(); // sink weight
            for s in &mut scores {
                let e = (*s - mx).exp();
                *s = e;
                den += e;
            }
            let inv = 1.0 / den;
            let orow = &mut out[(ri * nh + h) * HEAD_DIM..(ri * nh + h + 1) * HEAD_DIM];
            for d in 0..HEAD_DIM {
                let mut acc = 0.0f64;
                for (i, gk) in (k_lo..k_hi).enumerate() {
                    acc += scores[i] * f16_to_f64(v16[kbase + gk * HEAD_DIM + d]);
                }
                orow[d] = (acc * inv) as f32;
            }
        }
    }
    out
}

fn gather_rows(full: &[f32], nh: usize, rows: &[usize]) -> Vec<f32> {
    let stride = nh * HEAD_DIM;
    let mut out = Vec::with_capacity(rows.len() * stride);
    for &r in rows {
        out.extend_from_slice(&full[r * stride..(r + 1) * stride]);
    }
    out
}

fn stats(want: &[f32], got: &[f32]) -> (f64, f64, f64) {
    let (cos, sqnr) = cosine_sqnr(want, got);
    let max_abs = want
        .iter()
        .zip(got.iter())
        .map(|(&w, &g)| (f64::from(w) - f64::from(g)).abs())
        .fold(0.0f64, f64::max);
    (cos, sqnr, max_abs)
}

#[allow(clippy::too_many_arguments)]
fn run_v8_case(
    name: &str,
    k16: &[u16],
    v16: &[u16],
    q: &[f32],
    bias: Option<&[f32]>,
    count: usize,
    pos0: usize,
    nh: usize,
    hkv: usize,
    kv_cap: usize,
    swa_win: usize,
    check_rows: &[usize],
    min_cos: f64,
    min_sqnr: f64,
) {
    crate::common::with_ctx(|c: &mut Ctx| {
        let kd = c.upload_bytes(&bits_bytes(k16));
        let vd = c.upload_bytes(&bits_bytes(v16));
        let qd = c.upload_f32(q);
        let bd = bias.map(|b| c.upload_f32(b));
        let out_v8 = c.arena.alloc(count * nh * HEAD_DIM * 4).expect("alloc out_v8");
        let out_fp32 = c.arena.alloc(count * nh * HEAD_DIM * 4).expect("alloc out_fp32");

        let launched = inkling::prefill_attn_wide_v8(
            &kd, &vd, &qd, bd.as_ref(), &out_v8, count, pos0, nh, kv_cap, swa_win, SCALE,
            &c.gpu.streams.compute,
        )
        .expect("launch v8");
        assert!(launched, "{name}: ink_attn_v8_cubin must be active");

        inkling::prefill_attn_wide_fp32(
            &kd, &vd, &qd, bd.as_ref(), &out_fp32, count, pos0, nh, kv_cap, swa_win, SCALE,
            &c.gpu.streams.compute,
        )
        .expect("launch fp32");
        c.gpu.streams.compute.synchronize().expect("sync");

        let got_all = c.download_f32(out_v8, count * nh * HEAD_DIM, &c.gpu.streams.compute);
        let fp32_all = c.download_f32(out_fp32, count * nh * HEAD_DIM, &c.gpu.streams.compute);
        for (i, &g) in got_all.iter().enumerate() {
            assert!(g.is_finite(), "{name}: non-finite v8 output at {i}: {g}");
        }

        let got = gather_rows(&got_all, nh, check_rows);
        let want = prefill_wide_ref_f64(
            k16, v16, q, bias, count, pos0, nh, hkv, kv_cap, swa_win, SCALE, check_rows,
        );
        let (cos, sqnr, max_abs) = stats(&want, &got);
        let (cos_w, sqnr_w, max_abs_w) = stats(&fp32_all, &got_all);
        eprintln!(
            "[v8 parity] {name}: vs_fp64 cos={cos:.6} sqnr={sqnr:.1}dB max_abs={max_abs:.5} | \
             vs_fp32 cos={cos_w:.6} sqnr={sqnr_w:.1}dB max_abs={max_abs_w:.5}"
        );
        assert!(
            cos >= min_cos && sqnr >= min_sqnr,
            "{name}: cos={cos:.6} (min {min_cos}) sqnr={sqnr:.1} dB (min {min_sqnr}) max_abs={max_abs:.5}"
        );
    });
}

fn make_bias(seed: u64, count: usize, nh: usize, scale: f32) -> Vec<f32> {
    refops::lcg_f32(seed, count * nh * BIAS_STRIDE)
        .into_iter()
        .map(|x| x * scale)
        .collect()
}

#[test]
fn inkling_prefill_v8_full_and_swa_match_fp64() {
    // Full attention with non-zero rel_bias and pos0=0.
    let (c, cap) = (128, 256);
    let q = refops::lcg_f32(201, c * NH * HEAD_DIM);
    let k16 = halves(&refops::lcg_f32(202, HKV * cap * HEAD_DIM));
    let v16 = halves(&refops::lcg_f32(203, HKV * cap * HEAD_DIM));
    let bias = make_bias(204, c, NH, 0.3);
    let rows: Vec<usize> = (0..c).step_by(8).collect();
    run_v8_case("full C=128 T=128 bias", &k16, &v16, &q, Some(&bias), c, 0, NH, HKV, cap, 0, &rows, 0.999, 32.0);

    // Non-multiple tail C=137 with SWA=1024 and non-zero pos0.
    let (c, pos0, cap) = (137, 1100, 1400);
    let q = refops::lcg_f32(211, c * NH * HEAD_DIM);
    let k16 = halves(&refops::lcg_f32(212, HKV * cap * HEAD_DIM));
    let v16 = halves(&refops::lcg_f32(213, HKV * cap * HEAD_DIM));
    let bias = make_bias(214, c, NH, 0.3);
    let rows = [0, 1, 20, 21, 63, 64, 127, 136];
    run_v8_case("swa=1024 C=137 pos0=1100 tail", &k16, &v16, &q, Some(&bias), c, pos0, NH, HKV, cap, 1024, &rows, 0.999, 32.0);

    // Strongly negative bias so the zero-logit sink (m=0, l=1) dominates.
    let (c, cap) = (64, 128);
    let q = refops::lcg_f32(221, c * NH * HEAD_DIM);
    let k16 = halves(&refops::lcg_f32(222, HKV * cap * HEAD_DIM));
    let v16 = halves(&refops::lcg_f32(223, HKV * cap * HEAD_DIM));
    let bias = vec![-12.0f32; c * NH * BIAS_STRIDE];
    let rows = [0, 15, 31, 63];
    run_v8_case("zero-logit sink dominated", &k16, &v16, &q, Some(&bias), c, 0, NH, HKV, cap, 0, &rows, 0.999, 32.0);
}

#[test]
fn inkling_prefill_v8_far_tile_matches_fp64() {
    // pos0=1280 with swa_win=0 exercises both far (dist >= 1024 saturated bias)
    // and near (per-key bias) tiles inside the same CTA.
    let (c, pos0, cap) = (128, 1280, 1408);
    let q = refops::lcg_f32(231, c * NH * HEAD_DIM);
    let k16 = halves(&refops::lcg_f32(232, HKV * cap * HEAD_DIM));
    let v16 = halves(&refops::lcg_f32(233, HKV * cap * HEAD_DIM));
    let bias = make_bias(234, c, NH, 0.25);
    let rows = [0, 1, 21, 63, 64, 127];
    run_v8_case("far+near C=128 pos0=1280 swa=0", &k16, &v16, &q, Some(&bias), c, pos0, NH, HKV, cap, 0, &rows, 0.999, 32.0);
}

#[test]
fn inkling_prefill_v8_extreme_sinks_match_fp64() {
    // 1) 50x K[0] + 5x V[0]: guarantees mt > kRefHeadroom and tests P_lo residual pass.
    let (c, cap) = (128, 512);
    let mut q = refops::lcg_f32(241, c * NH * HEAD_DIM);
    let mut k = refops::lcg_f32(242, HKV * cap * HEAD_DIM);
    let mut v = refops::lcg_f32(243, HKV * cap * HEAD_DIM);
    for hk in 0..HKV {
        let off = hk * cap * HEAD_DIM;
        for d in 0..HEAD_DIM {
            k[off + d] = (k[off + d].abs() + 0.5) * 50.0;
            v[off + d] *= 5.0;
        }
    }
    // Align queries for head 0..NH with K[0] so logits reach >> +32.0.
    for gq in 0..c {
        for h in 0..NH {
            let qoff = (gq * NH + h) * HEAD_DIM;
            for d in 0..HEAD_DIM {
                q[qoff + d] = if h % 3 == 0 { 0.4 } else { q[qoff + d] };
            }
        }
    }
    let k16 = halves(&k);
    let v16 = halves(&v);
    let bias = make_bias(244, c, NH, 0.2);
    let rows = [0, 7, 32, 64, 127];
    run_v8_case("sink 50x K[0] + 5x V[0] swa=0", &k16, &v16, &q, Some(&bias), c, 0, NH, HKV, cap, 0, &rows, 0.9999, 40.0);
    run_v8_case("sink 50x K[0] + 5x V[0] swa=1024", &k16, &v16, &q, Some(&bias), c, 0, NH, HKV, cap, 1024, &rows, 0.9999, 40.0);

    // 2) 50x K[0] + Const-V=2.0: exposes any P rounding drift between num and den.
    let v_const = vec![2.0f32; HKV * cap * HEAD_DIM];
    let v16_const = halves(&v_const);
    run_v8_case("sink 50x K[0] + Const-V=2.0 swa=0", &k16, &v16_const, &q, Some(&bias), c, 0, NH, HKV, cap, 0, &rows, 0.99999, 55.0);
    run_v8_case("sink 50x K[0] + Const-V=2.0 swa=1024", &k16, &v16_const, &q, Some(&bias), c, 0, NH, HKV, cap, 1024, &rows, 0.99999, 55.0);
}

#[test]
fn inkling_prefill_v8_concurrent_streams_are_isolated() {
    crate::common::with_ctx(|c: &mut Ctx| {
        // Input A needs a smaller packing workspace than input B, so stream B's
        // first launch exercises a workspace resize while stream A is live.
        let (ca, posa, capa) = (96usize, 64usize, 512usize);
        let (cb, posb, capb) = (128usize, 1280usize, 1408usize);
        let qa = refops::lcg_f32(501, ca * NH * HEAD_DIM);
        let ka = halves(&refops::lcg_f32(502, HKV * capa * HEAD_DIM));
        let va = halves(&refops::lcg_f32(503, HKV * capa * HEAD_DIM));
        let ba = make_bias(504, ca, NH, 0.25);
        let qb = refops::lcg_f32(511, cb * NH * HEAD_DIM);
        let kb = halves(&refops::lcg_f32(512, HKV * capb * HEAD_DIM));
        let vb = halves(&refops::lcg_f32(513, HKV * capb * HEAD_DIM));
        let bb = make_bias(514, cb, NH, 0.25);

        let kda = c.upload_bytes(&bits_bytes(&ka));
        let vda = c.upload_bytes(&bits_bytes(&va));
        let qda = c.upload_f32(&qa);
        let bda = c.upload_f32(&ba);
        let kdb = c.upload_bytes(&bits_bytes(&kb));
        let vdb = c.upload_bytes(&bits_bytes(&vb));
        let qdb = c.upload_f32(&qb);
        let bdb = c.upload_f32(&bb);
        c.gpu.streams.compute.synchronize().expect("uploads");

        let outa_s = c.arena.alloc(ca * NH * HEAD_DIM * 4).expect("alloc outa_s");
        let outb_s = c.arena.alloc(cb * NH * HEAD_DIM * 4).expect("alloc outb_s");
        let outa = c.arena.alloc(ca * NH * HEAD_DIM * 4).expect("alloc outa");
        let outb = c.arena.alloc(cb * NH * HEAD_DIM * 4).expect("alloc outb");

        let serial = |out: &inkwell_cuda::DeviceSlice, kd, vd, qd, bd, count, pos0, cap| {
            let ok = inkling::prefill_attn_wide_v8(
                kd, vd, qd, Some(bd), out, count, pos0, NH, cap, 0, SCALE,
                &c.gpu.streams.compute,
            )
            .expect("serial v8 launch");
            assert!(ok, "ink_attn_v8_cubin must be active");
        };
        serial(&outa_s, &kda, &vda, &qda, &bda, ca, posa, capa);
        serial(&outb_s, &kdb, &vdb, &qdb, &bdb, cb, posb, capb);
        c.gpu.streams.compute.synchronize().expect("serial sync");
        let want_a = c.download_f32(outa_s, ca * NH * HEAD_DIM, &c.gpu.streams.compute);
        let want_b = c.download_f32(outb_s, cb * NH * HEAD_DIM, &c.gpu.streams.compute);

        let s0 = CudaStream::new().expect("stream 0");
        let s1 = CudaStream::new().expect("stream 1");
        // Launch both distinct inputs on separate streams without ordering
        // them, repeating so the kernels overlap on the device.
        for _ in 0..4 {
            let ok = inkling::prefill_attn_wide_v8(
                &kda, &vda, &qda, Some(&bda), &outa, ca, posa, NH, capa, 0, SCALE, &s0,
            )
            .expect("concurrent A launch");
            assert!(ok);
            let ok = inkling::prefill_attn_wide_v8(
                &kdb, &vdb, &qdb, Some(&bdb), &outb, cb, posb, NH, capb, 0, SCALE, &s1,
            )
            .expect("concurrent B launch");
            assert!(ok);
        }
        s0.synchronize().expect("sync s0");
        s1.synchronize().expect("sync s1");
        let got_a = c.download_f32(outa, ca * NH * HEAD_DIM, &s0);
        let got_b = c.download_f32(outb, cb * NH * HEAD_DIM, &s1);

        assert_eq!(got_a, want_a, "stream A output diverged from its serial reference");
        assert_eq!(got_b, want_b, "stream B output diverged from its serial reference");
    });
}

#[test]
fn inkling_prefill_v8_stream_churn_reclaims_workspaces() {
    const CHURN: usize = 80; // > kMaxWorkspaces (64)
    crate::common::with_ctx(|c: &mut Ctx| {
        let (rows, pos0, cap) = (1usize, 64usize, 128usize);
        let q = refops::lcg_f32(601, rows * NH * HEAD_DIM);
        let k = halves(&refops::lcg_f32(602, HKV * cap * HEAD_DIM));
        let v = halves(&refops::lcg_f32(603, HKV * cap * HEAD_DIM));
        let b = make_bias(604, rows, NH, 0.25);

        let kd = c.upload_bytes(&bits_bytes(&k));
        let vd = c.upload_bytes(&bits_bytes(&v));
        let qd = c.upload_f32(&q);
        let bd = c.upload_f32(&b);
        c.gpu.streams.compute.synchronize().expect("uploads");

        let out_bytes = rows * NH * HEAD_DIM * 4;
        let out_ref = c.arena.alloc(out_bytes).expect("alloc out_ref");
        let ok = inkling::prefill_attn_wide_v8(
            &kd, &vd, &qd, Some(&bd), &out_ref, rows, pos0, NH, cap, 0, SCALE,
            &c.gpu.streams.compute,
        )
        .expect("ref v8 launch");
        assert!(ok, "ink_attn_v8_cubin must be active");
        c.gpu.streams.compute.synchronize().expect("ref sync");
        let want = c.download_f32(out_ref, rows * NH * HEAD_DIM, &c.gpu.streams.compute);

        // Phase 1: synchronized sequential stream churn beyond table capacity.
        let out_sync = c.arena.alloc(out_bytes).expect("alloc out_sync");
        for i in 0..CHURN {
            let s = CudaStream::new().expect("churn sync stream");
            let ok = inkling::prefill_attn_wide_v8(
                &kd, &vd, &qd, Some(&bd), &out_sync, rows, pos0, NH, cap, 0, SCALE, &s,
            )
            .expect("churn sync v8 launch");
            assert!(ok, "sync stream {i}: v8 must not fall back after table capacity");
            s.synchronize().expect("churn sync");
        }
        let got_sync = c.download_f32(out_sync, rows * NH * HEAD_DIM, &c.gpu.streams.compute);
        assert_eq!(got_sync, want, "synced churn output diverged");

        // Phase 2: drop streams without syncing first to exercise event-based retirement.
        let out_ring = c.arena.alloc(CHURN * out_bytes).expect("alloc out_ring");
        let mut done_events = Vec::with_capacity(CHURN);
        for i in 0..CHURN {
            let s = CudaStream::new().expect("churn retired stream");
            let dst = out_ring.range(i * out_bytes, out_bytes);
            let ok = inkling::prefill_attn_wide_v8(
                &kd, &vd, &qd, Some(&bd), &dst, rows, pos0, NH, cap, 0, SCALE, &s,
            )
            .expect("churn retired v8 launch");
            assert!(ok, "retired stream {i}: v8 must remain active across stream churn");
            let ev = CudaEvent::dependency().expect("done event");
            ev.record(&s).expect("record done event");
            done_events.push(ev);
        }
        for (i, ev) in done_events.iter().enumerate() {
            sys::event_sync(ev.raw()).expect("sync retired event");
            let dst = out_ring.range(i * out_bytes, out_bytes);
            let got = c.download_f32(dst, rows * NH * HEAD_DIM, &c.gpu.streams.compute);
            assert_eq!(got, want, "retired stream {i} output diverged");
        }
    });
}

#[allow(clippy::cast_precision_loss)]
fn attn_flops(c: usize, pos0: usize, swa_win: usize) -> f64 {
    let mut pairs = 0usize;
    for gq in 0..c {
        let len = pos0 + gq + 1;
        pairs += if swa_win > 0 { len.min(swa_win) } else { len };
    }
    4.0 * (NH as f64) * (HEAD_DIM as f64) * (pairs as f64)
}

/// Upload arbitrary-sized bytes through the pinned ring in <= 4 MiB chunks
/// so large benchmark tensors (`C=256, T=4096` bias = 24 MiB) never exceed the
/// test harness's 16 MiB pinned block / 64 MiB cap.
fn upload_bytes_chunked(ctx: &mut Ctx, data: &[u8]) -> inkwell_cuda::DeviceSlice {
    const CHUNK: usize = 4 * 1024 * 1024;
    let dst = ctx.arena.alloc(data.len().max(1)).expect("arena alloc");
    for (i, part) in data.chunks(CHUNK).enumerate() {
        let mut pin = ctx.ring.alloc(part.len()).expect("pinned alloc");
        pin.as_mut_slice()[..part.len()].copy_from_slice(part);
        let sub = dst.range(i * CHUNK, part.len());
        inkwell_cuda::sys::memcpy_async(
            sub.as_ptr().cast(),
            pin.ptr().cast(),
            part.len(),
            inkwell_cuda::sys::MEMCPY_H2D,
            ctx.gpu.streams.compute.raw(),
        )
        .expect("chunked h2d");
        ctx.gpu.streams.compute.synchronize().expect("chunked h2d sync");
        ctx.ring.reset();
    }
    dst
}

fn upload_f32_chunked(ctx: &mut Ctx, data: &[f32]) -> inkwell_cuda::DeviceSlice {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data)) };
    upload_bytes_chunked(ctx, bytes)
}

#[test]
#[ignore = "GPU microbenchmark: run explicitly via gpu-run"]
#[allow(clippy::cast_precision_loss)]
fn bench_inkling_prefill_v8() {
    let shapes = [
        (128usize, 512usize, 1024usize, true),
        (256, 1024, 1024, true),
        (256, 2048, 0, true),
        (256, 4096, 0, true),
        (256, 2048, 0, false),
    ];
    let warmup = 3;
    let iters = 20;
    for (c_tok, t_len, swa, with_bias) in shapes {
        crate::common::with_ctx(|ctx: &mut Ctx| {
            let pos0 = t_len - c_tok;
            let q = refops::lcg_f32(301, c_tok * NH * HEAD_DIM);
            let k16 = halves(&refops::lcg_f32(302, HKV * t_len * HEAD_DIM));
            let v16 = halves(&refops::lcg_f32(303, HKV * t_len * HEAD_DIM));
            let kd = upload_bytes_chunked(ctx, &bits_bytes(&k16));
            let vd = upload_bytes_chunked(ctx, &bits_bytes(&v16));
            let qd = upload_f32_chunked(ctx, &q);
            let bd = with_bias.then(|| upload_f32_chunked(ctx, &make_bias(304, c_tok, NH, 0.25)));
            let out = ctx.arena.alloc(c_tok * NH * HEAD_DIM * 4).expect("alloc out");
            let stream = &ctx.gpu.streams.compute;
            let t0 = CudaEvent::timing().expect("ev0");
            let t1 = CudaEvent::timing().expect("ev1");

            // Warmup & time FP32 baseline (needs non-null bias).
            let fp32_ms = if let Some(b_slice) = bd.as_ref() {
                for _ in 0..warmup {
                    inkling::prefill_attn_wide_fp32(&kd, &vd, &qd, Some(b_slice), &out, c_tok, pos0, NH, t_len, swa, SCALE, stream).expect("fp32");
                }
                stream.synchronize().expect("sync");
                sys::event_record(t0.raw(), stream.raw()).expect("rec0");
                for _ in 0..iters {
                    inkling::prefill_attn_wide_fp32(&kd, &vd, &qd, Some(b_slice), &out, c_tok, pos0, NH, t_len, swa, SCALE, stream).expect("fp32");
                }
                sys::event_record(t1.raw(), stream.raw()).expect("rec1");
                sys::event_sync(t1.raw()).expect("esync");
                Some(f64::from(sys::event_elapsed_ms(t0.raw(), t1.raw()).expect("elapsed")) / f64::from(iters))
            } else {
                None
            };

            // Warmup & time PascalAttention v8 dp4a cubin
            for _ in 0..warmup {
                let ok = inkling::prefill_attn_wide_v8(&kd, &vd, &qd, bd.as_ref(), &out, c_tok, pos0, NH, t_len, swa, SCALE, stream).expect("v8");
                assert!(ok, "ink_attn_v8_cubin unavailable");
            }
            stream.synchronize().expect("sync");
            sys::event_record(t0.raw(), stream.raw()).expect("rec0");
            for _ in 0..iters {
                let ok = inkling::prefill_attn_wide_v8(&kd, &vd, &qd, bd.as_ref(), &out, c_tok, pos0, NH, t_len, swa, SCALE, stream).expect("v8");
                assert!(ok, "ink_attn_v8_cubin unavailable");
            }
            sys::event_record(t1.raw(), stream.raw()).expect("rec1");
            sys::event_sync(t1.raw()).expect("esync");
            let v8_ms = f64::from(sys::event_elapsed_ms(t0.raw(), t1.raw()).expect("elapsed")) / f64::from(iters);

            let flops = attn_flops(c_tok, pos0, swa);
            let v8_tfs = flops / (v8_ms * 1e9);
            if let Some(fp32_ms) = fp32_ms {
                let fp32_tfs = flops / (fp32_ms * 1e9);
                let speedup = fp32_ms / v8_ms;
                eprintln!(
                    "[bench] C={c_tok:3} T={t_len:4} swa={swa:4} bias=1 | fp32={fp32_ms:.3} ms ({fp32_tfs:.3} TF/s) | \
                     v8={v8_ms:.3} ms ({v8_tfs:.3} TF/s) | speedup={speedup:.2}x"
                );
            } else {
                eprintln!(
                    "[bench] C={c_tok:3} T={t_len:4} swa={swa:4} bias=0 | (pure ring ref) | \
                     v8={v8_ms:.3} ms ({v8_tfs:.3} TF/s)"
                );
            }
        });
    }
}
