//! Parity suite for the ported Qwen4 kernels vs f64 refops (DESIGN §6).
//!
//! Every ported kernel runs here on the donor's real geometry plus a
//! non-multiple tail shape and an extreme input, gated by `assert_parity`
//! (cosine >= 0.99999, SQNR >= 60 dB, entry-wise finiteness). Three exactness
//! tests go past that gate:
//!
//! * `deltanet_step_multi` rows 2..4 must return the bits of the same number of
//!   sequential committed steps, state and outputs;
//! * `deltanet_step_pending` + `deltanet_fold` must return the bits of the
//!   committed step (a deferred update and a committed one are the same state);
//! * after `deltanet_step_multi` with rows withheld, folding an accepted prefix
//!   must equal that many serial steps (the reject path).

#![allow(dead_code)]
// Test-side arithmetic mirrors the kernels' own casts and loop names; the
// assertions, not the casts, are the subject here.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::doc_markdown,
    clippy::type_complexity,
    clippy::needless_range_loop,
    clippy::too_many_lines
)]


use crate::common::{assert_parity, cosine_sqnr, with_ctx, Ctx};
use inkwell_cuda::qwen4::{
    self as q, CellList, DeltaRows, NormGate, NormReduce, QkPitches, RouterGate,
};
use crate::refops::qwen4 as rq;
use crate::refops::{f64_to_f16, lcg_f32};
use inkwell_cuda::DeviceSlice;

const N_EMBD: usize = q::N_EMBD;
const HC: usize = q::HC_MULT;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// The DESIGN §6 gate, with the measured margin printed when `QWEN4_MARGINS`
/// is set so the report can quote the worst cosine and SQNR rather than a pass.
#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
fn parity_gate(reference: &[f32], test: &[f32], what: &str) {
    if std::env::var_os("QWEN4_MARGINS").is_some() {
        let (cos, sqnr) = cosine_sqnr(reference, test);
        eprintln!(
            "MARGIN {what}: cos {cos:.9} sqnr {sqnr:.2} dB n {}",
            reference.len()
        );
    }
    assert_parity(reference, test, what);
}

/// Parity gate for single-byte `int8` `__dp4a` attention paths: enforces the
/// strict FP32 gate (`cos >= 0.99999`, `SQNR >= 60 dB`) when
/// `INKWELL_Q4_ATTN_DP4A=0`, and the `dp4a` tolerance (`cos >= 0.9999`,
/// `SQNR >= 42 dB`, entry-wise finiteness) when `dp4a` is active.
#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
fn dp4a_parity_gate(reference: &[f32], test: &[f32], what: &str) {
    if std::env::var_os("INKWELL_Q4_ATTN_DP4A").as_deref() == Some(std::ffi::OsStr::new("0")) {
        parity_gate(reference, test, what);
        return;
    }
    assert_eq!(reference.len(), test.len(), "{what}: length mismatch");
    for (i, (&r, &t)) in reference.iter().zip(test.iter()).enumerate() {
        assert_eq!(r.is_finite(), t.is_finite(), "{what}: finiteness at {i}");
    }
    let (cos, sqnr) = cosine_sqnr(reference, test);
    if std::env::var_os("QWEN4_MARGINS").is_some() {
        eprintln!(
            "MARGIN {what} (dp4a): cos {cos:.9} sqnr {sqnr:.2} dB n {}",
            reference.len()
        );
    }
    assert!(cos >= 0.999_9, "{what}: dp4a cosine {cos} below 0.9999");
    assert!(sqnr >= 42.0, "{what}: dp4a SQNR {sqnr} dB below 42");
}

/// Per-element exactness: every value must agree to `1e-6` absolute, and the
/// comparison reports how many were not bit-equal so a "same bits" claim is
/// visible rather than assumed.
fn assert_close_bits(reference: &[f32], test: &[f32], what: &str) {
    assert_eq!(reference.len(), test.len(), "{what}: length mismatch");
    let mut max_diff = 0f64;
    let mut differing = 0usize;
    let mut first = None;
    for (i, (&r, &t)) in reference.iter().zip(test.iter()).enumerate() {
        let d = (f64::from(r) - f64::from(t)).abs();
        if r.to_bits() != t.to_bits() {
            differing += 1;
            if first.is_none() {
                first = Some((i, r, t));
            }
        }
        if d > max_diff {
            max_diff = d;
        }
    }
    assert!(
        max_diff <= 1e-6,
        "{what}: max |diff| {max_diff:e} over {} values, {differing} not bit-equal, first {first:?}",
        reference.len()
    );
}

fn upload(ctx: &mut Ctx, v: &[f32]) -> DeviceSlice {
    ctx.upload_f32(v)
}

/// f32 -> fp16 bits, round-to-nearest-even (the reference's own conversion).
fn f16_bits(v: f32) -> u16 {
    f64_to_f16(f64::from(v))
}

/// i32 plane as little-endian bytes for `upload_bytes`.
fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

/// A downloaded f32 plane reinterpreted as the i32 bits the kernel wrote.
fn as_i32(values: &[f32]) -> Vec<i32> {
    values
        .iter()
        .map(|v| i32::from_ne_bytes(v.to_ne_bytes()))
        .collect()
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| f16_bits(*v).to_le_bytes())
        .collect()
}

// ---------------------------------------------------------------------------
// DeltaNet: conv ring / chunk, gate, gated norm
// ---------------------------------------------------------------------------

#[test]
fn conv1d_ring_real_tail_and_chunk() {
    with_ctx(|ctx| {
        for (channels, k, pos) in [
            (q::SSM_CONV_CHANNELS, q::SSM_CONV_K, 0u32),
            (q::SSM_CONV_CHANNELS, q::SSM_CONV_K, 1),
            (q::SSM_CONV_CHANNELS, q::SSM_CONV_K, 7),
            (250, 3, 5), // tail: channels not a warp multiple, k-1 = 2 (ring of 2)
        ] {
            let taps = k - 1;
            let state = lcg_f32(11 + pos as u64, taps * channels);
            let x = lcg_f32(23, channels);
            let w = lcg_f32(31, k * channels);
            let sd = upload(ctx, &state);
            let xd = upload(ctx, &x);
            let wd = upload(ctx, &w);
            let od = ctx.arena.alloc(channels * 4).expect("arena");
            q::conv1d_ring(
                &sd,
                &xd,
                &wd,
                &od,
                channels,
                k,
                pos,
                &ctx.gpu.streams.compute,
            )
            .expect("conv1d_ring");
            let out = ctx.download_f32(od, channels, &ctx.gpu.streams.compute);
            let got_state = ctx.download_f32(sd, taps * channels, &ctx.gpu.streams.compute);
            let (ref_out, ref_state) = rq::conv1d_ring(&state, &x, &w, channels, k, pos);
            parity_gate(&ref_out, &out, "conv1d_ring out");
            parity_gate(&ref_state, &got_state, "conv1d_ring state");
        }

        // Chunk form: three rows from a live ring, each equal to its own launch.
        let channels = q::SSM_CONV_CHANNELS;
        let k = q::SSM_CONV_K;
        let taps = k - 1;
        let state = lcg_f32(41, taps * channels);
        let rows = 3;
        let x = lcg_f32(43, rows * channels);
        let w = lcg_f32(47, k * channels);
        let sd = upload(ctx, &state);
        let xd = upload(ctx, &x);
        let wd = upload(ctx, &w);
        let od = ctx.arena.alloc(rows * channels * 4).expect("arena");
        q::conv1d_rows(
            &sd,
            &xd,
            &wd,
            &od,
            channels,
            k,
            9,
            rows,
            channels,
            channels,
            &ctx.gpu.streams.compute,
        )
        .expect("conv1d_rows");
        let out = ctx.download_f32(od, rows * channels, &ctx.gpu.streams.compute);
        let state_d = ctx.download_f32(sd, taps * channels, &ctx.gpu.streams.compute);
        let (ref_out, ref_state) =
            rq::conv1d_rows(&state, &x, &w, channels, k, 9, rows, channels, channels);
        parity_gate(&ref_out, &out, "conv1d_rows out");
        parity_gate(&ref_state, &state_d, "conv1d_rows state");

        // Snapshot / rewind is one device copy.
        let snap = ctx.arena.alloc(taps * channels * 4).expect("arena");
        q::conv_copy(&snap, &sd, taps * channels, &ctx.gpu.streams.compute).expect("conv_copy");
        q::conv_copy(&sd, &snap, taps * channels, &ctx.gpu.streams.compute)
            .expect("conv_copy back");
        let back = ctx.download_f32(sd, taps * channels, &ctx.gpu.streams.compute);
        assert_close_bits(&state_d, &back, "conv snapshot round trip");
    });
}

#[test]
fn deltanet_gate_and_gated_rmsnorm() {
    with_ctx(|ctx| {
        let (n, rows) = (q::SSM_N_V_HEAD, 3);
        let ba = lcg_f32(5, rows * 2 * n);
        let dt_bias = lcg_f32(7, n);
        let a = lcg_f32(9, n);
        let bad = upload(ctx, &ba);
        let dt = upload(ctx, &dt_bias);
        let ad = upload(ctx, &a);
        let beta = ctx.arena.alloc(rows * n * 4).expect("arena");
        let gate = ctx.arena.alloc(rows * n * 4).expect("arena");
        q::deltanet_gate(
            &bad,
            &dt,
            &ad,
            &beta,
            &gate,
            n,
            rows,
            2 * n,
            n,
            &ctx.gpu.streams.compute,
        )
        .expect("deltanet_gate");
        let (ref_beta, ref_gate) = rq::deltanet_gate(&ba, &dt_bias, &a, n, rows, 2 * n);
        parity_gate(
            &ref_beta,
            &ctx.download_f32(beta, rows * n, &ctx.gpu.streams.compute),
            "deltanet beta",
        );
        parity_gate(
            &ref_gate,
            &ctx.download_f32(gate, rows * n, &ctx.gpu.streams.compute),
            "deltanet gate",
        );

        // Gated RMSNorm, both nonlinearities, real head geometry + a tail dim.
        for (dh, n_heads, rows, z_off, kind) in [
            (
                q::SSM_D_STATE,
                q::SSM_N_V_HEAD,
                2usize,
                0usize,
                NormGate::Silu,
            ),
            (
                q::SSM_D_STATE,
                q::SSM_N_V_HEAD,
                1,
                q::SSM_N_V_HEAD * q::SSM_D_STATE,
                NormGate::Sigmoid,
            ),
            (96, 5, 3, 0, NormGate::Sigmoid),
        ] {
            let x = lcg_f32(13, rows * n_heads * dh);
            let z = lcg_f32(17, rows * n_heads * dh + z_off);
            let w = lcg_f32(19, dh);
            let xd = upload(ctx, &x);
            let zd = upload(ctx, &z);
            let wd = upload(ctx, &w);
            let od = ctx.arena.alloc(rows * n_heads * dh * 4).expect("arena");
            let pitch = [n_heads * dh, n_heads * dh + z_off, n_heads * dh];
            q::gated_rmsnorm(
                &xd,
                &zd,
                &wd,
                &od,
                n_heads,
                dh,
                rows,
                1e-6,
                z_off,
                kind,
                pitch,
                &ctx.gpu.streams.compute,
            )
            .expect("gated_rmsnorm");
            let out = ctx.download_f32(od, rows * n_heads * dh, &ctx.gpu.streams.compute);
            let reference =
                rq::gated_rmsnorm(&x, &z, &w, n_heads, dh, rows, 1e-6, z_off, kind, pitch);
            parity_gate(&reference, &out, "gated_rmsnorm");
        }
    });
}

// ---------------------------------------------------------------------------
// DeltaNet: the delta rule, the batched verify rows, and the rollback path
// ---------------------------------------------------------------------------

const NKH: usize = q::SSM_N_K_HEAD;
const NVH: usize = q::SSM_N_V_HEAD;
const DK: usize = q::SSM_D_STATE;
const L2_EPS: f32 = 1e-6;

/// A delta-rule batch: `rows` tokens of `(q, k, v, gate, beta)` at one head split.
struct DnHost {
    nk: usize,
    nv: usize,
    rows: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)>,
}

impl DnHost {
    fn new(seed: u64, m: usize, scale: f32, nk: usize, nv: usize) -> Self {
        let rows = (0..m)
            .map(|r| {
                let s = seed + r as u64 * 101;
                (
                    lcg_f32(s, nk * DK).iter().map(|v| v * scale).collect(),
                    lcg_f32(s + 1, nk * DK).iter().map(|v| v * scale).collect(),
                    lcg_f32(s + 2, nv * DK).iter().map(|v| v * scale).collect(),
                    // decay pre-activations around -0.5: a per-token ring-down
                    lcg_f32(s + 3, nv).iter().map(|v| v - 0.5).collect(),
                    lcg_f32(s + 4, nv).iter().map(|v| 0.5 * (v + 1.0)).collect(),
                )
            })
            .collect();
        Self { nk, nv, rows }
    }

    fn refs(&self) -> Vec<(&[f32], &[f32], &[f32], &[f32], &[f32])> {
        self.rows
            .iter()
            .map(|(q, k, v, g, b)| {
                (
                    q.as_slice(),
                    k.as_slice(),
                    v.as_slice(),
                    g.as_slice(),
                    b.as_slice(),
                )
            })
            .collect()
    }

    /// One row's reference step.
    fn step(&self, r: usize) -> rq::DnStep<'_> {
        let row = &self.rows[r];
        rq::DnStep {
            q: &row.0,
            k: &row.1,
            v: &row.2,
            gate: &row.3,
            beta: &row.4,
        }
    }

    fn state(&self, seed: u64) -> Vec<f32> {
        lcg_f32(seed, self.nv * DK * DK)
    }
}

fn dn_upload(
    ctx: &mut Ctx,
    host: &DnHost,
) -> (
    Vec<DeviceSlice>,
    Vec<DeviceSlice>,
    Vec<DeviceSlice>,
    Vec<DeviceSlice>,
    Vec<DeviceSlice>,
) {
    let qs = host.rows.iter().map(|r| upload(ctx, &r.0)).collect();
    let ks = host.rows.iter().map(|r| upload(ctx, &r.1)).collect();
    let vs = host.rows.iter().map(|r| upload(ctx, &r.2)).collect();
    let gs = host.rows.iter().map(|r| upload(ctx, &r.3)).collect();
    let bs = host.rows.iter().map(|r| upload(ctx, &r.4)).collect();
    (qs, ks, vs, gs, bs)
}

#[test]
fn deltanet_step_matches_refop() {
    // One context per input scale: the f64 reference's state and the device state
    // are 2 MiB each at the real geometry, and the pinned download ring is 16 MiB.
    for (seed, scale) in [(101u64, 1.0f32), (202, 1e10), (303, 1e-10)] {
        with_ctx(|ctx| {
            let host = DnHost::new(seed, 1, scale, NKH, NVH);
            let (q, k, v, g, b) = dn_upload(ctx, &host);
            let init = host.state(seed);
            let sd = upload(ctx, &init);
            let od = ctx.arena.alloc(NVH * DK * 4).expect("arena");
            q::deltanet_step(
                &sd,
                &q[0],
                &k[0],
                &v[0],
                &g[0],
                &b[0],
                &od,
                NKH,
                NVH,
                L2_EPS,
                &ctx.gpu.streams.compute,
            )
            .expect("deltanet_step");
            let out = ctx.download_f32(od, NVH * DK, &ctx.gpu.streams.compute);
            let state = ctx.download_f32(sd, NVH * DK * DK, &ctx.gpu.streams.compute);
            let mut ref_state = init.clone();
            let ref_out =
                rq::deltanet_step(&mut ref_state, &host.step(0), NKH, NVH, DK, DK, L2_EPS);
            parity_gate(&ref_out, &out, "deltanet_step out");
            parity_gate(&ref_state, &state, "deltanet_step state");
        });
    }
}

#[test]
fn deltanet_pending_fold_equals_commit() {
    with_ctx(|ctx| {
        let host = DnHost::new(77, 1, 1.0, NKH, NVH);
        let (q, k, v, g, b) = dn_upload(ctx, &host);
        let init = host.state(78);

        let commit = upload(ctx, &init);
        let out_commit = ctx.arena.alloc(NVH * DK * 4).expect("arena");
        q::deltanet_step(
            &commit,
            &q[0],
            &k[0],
            &v[0],
            &g[0],
            &b[0],
            &out_commit,
            NKH,
            NVH,
            L2_EPS,
            &ctx.gpu.streams.compute,
        )
        .expect("deltanet_step");
        let committed_state = ctx.download_f32(commit, NVH * DK * DK, &ctx.gpu.streams.compute);
        let committed_out = ctx.download_f32(out_commit, NVH * DK, &ctx.gpu.streams.compute);

        let deferred = upload(ctx, &init);
        let out_pending = ctx.arena.alloc(NVH * DK * 4).expect("arena");
        let pending = ctx.arena.alloc(q::DELTANET_PENDING * 4).expect("arena");
        q::deltanet_step_pending(
            &deferred,
            &q[0],
            &k[0],
            &v[0],
            &g[0],
            &b[0],
            &out_pending,
            &pending,
            NKH,
            NVH,
            L2_EPS,
            &ctx.gpu.streams.compute,
        )
        .expect("deltanet_step_pending");
        let pending_out = ctx.download_f32(out_pending, NVH * DK, &ctx.gpu.streams.compute);
        let untouched = ctx.download_f32(deferred, NVH * DK * DK, &ctx.gpu.streams.compute);
        assert_close_bits(&init, &untouched, "pending leaves the state untouched");
        assert_close_bits(&committed_out, &pending_out, "pending out");

        q::deltanet_fold(&deferred, &pending, NKH, NVH, &ctx.gpu.streams.compute)
            .expect("deltanet_fold");
        let folded = ctx.download_f32(deferred, NVH * DK * DK, &ctx.gpu.streams.compute);
        assert_close_bits(&committed_state, &folded, "folded state");
    });
}

/// `M` verify rows against `M` serial commits at the real head split (16 key /
/// 32 value heads): outputs row by row, the committed first row's state, and the
/// rollback of each accepted prefix.
#[test]
fn deltanet_step_multi_real_geometry_matches_serial() {
    // M = 2 at the real split keeps the two 2 MiB states plus the folded one
    // inside the pinned download ring; M = 3 and 4 run in the narrow test.
    let m = 2usize;
    with_ctx(|ctx| {
        let host = DnHost::new(500, m, 1.0, NKH, NVH);
        let (q, k, v, g, b) = dn_upload(ctx, &host);
        let init = host.state(900);
        let stride = q::DELTANET_PENDING;

        // The same rows through m sequential committed launches.
        let serial = upload(ctx, &init);
        let mut serial_outs = Vec::new();
        let mut serial_states = Vec::new();
        for r in 0..m {
            let od = ctx.arena.alloc(NVH * DK * 4).expect("arena");
            q::deltanet_step(
                &serial,
                &q[r],
                &k[r],
                &v[r],
                &g[r],
                &b[r],
                &od,
                NKH,
                NVH,
                L2_EPS,
                &ctx.gpu.streams.compute,
            )
            .expect("deltanet_step");
            serial_outs.push(ctx.download_f32(od, NVH * DK, &ctx.gpu.streams.compute));
            serial_states.push(ctx.download_f32(serial, NVH * DK * DK, &ctx.gpu.streams.compute));
        }

        // m rows in one pass over the state.
        let batched = upload(ctx, &init);
        let outs: Vec<DeviceSlice> = (0..m)
            .map(|_| ctx.arena.alloc(NVH * DK * 4).expect("arena"))
            .collect();
        let pending = ctx.arena.alloc(stride * m * 4).expect("arena");
        let rows = DeltaRows {
            q: &q[..m],
            k: &k[..m],
            v: &v[..m],
            gate: &g[..m],
            beta: &b[..m],
            out: &outs,
        };
        q::deltanet_step_multi(
            &batched,
            &rows,
            &pending,
            stride,
            NKH,
            NVH,
            L2_EPS,
            &ctx.gpu.streams.compute,
        )
        .expect("deltanet_step_multi");

        // Row 0 commits; the rest are withheld, so the state is one step in.
        let after = ctx.download_f32(batched, NVH * DK * DK, &ctx.gpu.streams.compute);
        assert_close_bits(
            &serial_states[0],
            &after,
            &format!("multi<{m}> state after row 0"),
        );

        // Rollback: folding slots 0..k-1 gives k+1 serial commits.
        for k in 1..m {
            let state = upload(ctx, &after);
            for j in 0..k {
                let slot = pending.range(j * stride * 4, stride * 4);
                q::deltanet_fold(&state, &slot, NKH, NVH, &ctx.gpu.streams.compute)
                    .expect("fold slot");
            }
            let folded = ctx.download_f32(state, NVH * DK * DK, &ctx.gpu.streams.compute);
            assert_close_bits(
                &serial_states[k],
                &folded,
                &format!("multi<{m}> prefix {k}"),
            );
        }
        for r in 0..m {
            let got = ctx.download_f32(outs[r], NVH * DK, &ctx.gpu.streams.compute);
            assert_close_bits(&serial_outs[r], &got, &format!("multi<{m}> out row {r}"));
        }
    });
}

/// The same exactness for `M = 2, 3, 4, 5` at a narrow head split, so every prefix
/// case and the whole fold chain fit the pinned download ring in one context.
/// The kernel's per-row, per-head code is the same at any head count; the real
/// split is covered by the test above and by `deltanet_pending_fold_equals_commit`.
#[test]
fn deltanet_step_multi_prefix_cases_narrow() {
    let (nk, nv) = (2usize, 4usize);
    let thin = nv * DK * DK;
    with_ctx(|ctx| {
        for m in [2usize, 3, 4, 5] {
            let host = DnHost::new(500 + m as u64, m, 1.0, nk, nv);
            let (q, k, v, g, b) = dn_upload(ctx, &host);
            let init = host.state(900 + m as u64);
            let stride = q::DELTANET_PENDING;

            let serial = upload(ctx, &init);
            let mut serial_outs = Vec::new();
            let mut serial_states = Vec::new();
            for r in 0..m {
                let od = ctx.arena.alloc(nv * DK * 4).expect("arena");
                q::deltanet_step(
                    &serial,
                    &q[r],
                    &k[r],
                    &v[r],
                    &g[r],
                    &b[r],
                    &od,
                    nk,
                    nv,
                    L2_EPS,
                    &ctx.gpu.streams.compute,
                )
                .expect("deltanet_step");
                serial_outs.push(ctx.download_f32(od, nv * DK, &ctx.gpu.streams.compute));
                serial_states.push(ctx.download_f32(serial, thin, &ctx.gpu.streams.compute));
            }

            let batched = upload(ctx, &init);
            let outs: Vec<DeviceSlice> = (0..m)
                .map(|_| ctx.arena.alloc(nv * DK * 4).expect("arena"))
                .collect();
            let pending = ctx.arena.alloc(stride * m * 4).expect("arena");
            let rows = DeltaRows {
                q: &q[..m],
                k: &k[..m],
                v: &v[..m],
                gate: &g[..m],
                beta: &b[..m],
                out: &outs,
            };
            q::deltanet_step_multi(
                &batched,
                &rows,
                &pending,
                stride,
                nk,
                nv,
                L2_EPS,
                &ctx.gpu.streams.compute,
            )
            .expect("deltanet_step_multi");
            let after = ctx.download_f32(batched, thin, &ctx.gpu.streams.compute);
            assert_close_bits(
                &serial_states[0],
                &after,
                &format!("narrow multi<{m}> state after row 0"),
            );

            // A rejected prefix keeps row 0 and the accepted rows, so folding
            // slots 0..k-1 must reproduce k+1 serial commits.
            for k in 1..m {
                let state = upload(ctx, &after);
                for j in 0..k {
                    let slot = pending.range(j * stride * 4, stride * 4);
                    q::deltanet_fold(&state, &slot, nk, nv, &ctx.gpu.streams.compute)
                        .expect("fold slot");
                }
                let folded = ctx.download_f32(state, thin, &ctx.gpu.streams.compute);
                assert_close_bits(
                    &serial_states[k],
                    &folded,
                    &format!("narrow multi<{m}> prefix {k}"),
                );
            }
            let folded = ctx.download_f32(batched, thin, &ctx.gpu.streams.compute);
            let _ = folded;
            for r in 0..m {
                let got = ctx.download_f32(outs[r], nv * DK, &ctx.gpu.streams.compute);
                assert_close_bits(
                    &serial_outs[r],
                    &got,
                    &format!("narrow multi<{m}> out row {r}"),
                );
            }

            // The accept-all path: M-1 folds on one state must equal M commits.
            let state = upload(ctx, &after);
            for j in 0..m - 1 {
                let slot = pending.range(j * stride * 4, stride * 4);
                q::deltanet_fold(&state, &slot, nk, nv, &ctx.gpu.streams.compute)
                    .expect("fold slot");
            }
            let chain = ctx.download_f32(state, thin, &ctx.gpu.streams.compute);
            assert_close_bits(
                &serial_states[m - 1],
                &chain,
                &format!("narrow multi<{m}> fold chain"),
            );

            let mut ref_state = init.clone();
            let steps: Vec<rq::DnStep<'_>> = (0..m).map(|r| host.step(r)).collect();
            let _ = rq::deltanet_steps(&mut ref_state, &steps, nk, nv, DK, DK, L2_EPS);
            parity_gate(&ref_state, &chain, &format!("narrow multi<{m}> refop"));
        }
    });
}

/// Transition from a 5-row verify with accepted pending updates into a shorter
/// group (`1..=4` rows): `deltanet_step_multi_folded` must match an explicit
/// fold of the accepted slots followed by the ordinary step on state, outputs,
/// and every newly withheld update.
#[test]
fn deltanet_step_multi_folded_after_five_row_verify() {
    let (nk, nv) = (2usize, 4usize);
    let thin = nv * DK * DK;
    let stride = q::DELTANET_PENDING;
    with_ctx(|ctx| {
        let prev_host = DnHost::new(611, 5, 1.0, nk, nv);
        let (pq, pk, pv, pg, pb) = dn_upload(ctx, &prev_host);
        let init = prev_host.state(612);
        let prev_state = upload(ctx, &init);
        let prev_outs: Vec<DeviceSlice> = (0..5)
            .map(|_| ctx.arena.alloc(nv * DK * 4).expect("arena"))
            .collect();
        let prev_pending = ctx.arena.alloc(stride * 4 * 4).expect("arena");
        let prev_rows = DeltaRows {
            q: &pq, k: &pk, v: &pv, gate: &pg, beta: &pb, out: &prev_outs,
        };
        q::deltanet_step_multi(
            &prev_state, &prev_rows, &prev_pending, stride, nk, nv, L2_EPS,
            &ctx.gpu.streams.compute,
        )
        .expect("5-row verify");
        let after_prev = ctx.download_f32(prev_state, thin, &ctx.gpu.streams.compute);

        for prev_slots in [1usize, 2, 4] {
            for m in 1usize..=4 {
                let next_host = DnHost::new(700 + (prev_slots * 10 + m) as u64, m, 1.0, nk, nv);
                let (nq, nk_d, nv_d, ng, nb) = dn_upload(ctx, &next_host);

                // Reference: explicit fold of prev_slots, then ordinary step.
                let ref_state = upload(ctx, &after_prev);
                for j in 0..prev_slots {
                    let slot = prev_pending.range(j * stride * 4, stride * 4);
                    q::deltanet_fold(&ref_state, &slot, nk, nv, &ctx.gpu.streams.compute)
                        .expect("ref fold");
                }
                let ref_outs: Vec<DeviceSlice> = (0..m)
                    .map(|_| ctx.arena.alloc(nv * DK * 4).expect("arena"))
                    .collect();
                let ref_pending = ctx.arena.alloc(stride * 4 * 4).expect("arena");
                if m == 1 {
                    q::deltanet_step(
                        &ref_state, &nq[0], &nk_d[0], &nv_d[0], &ng[0], &nb[0], &ref_outs[0],
                        nk, nv, L2_EPS, &ctx.gpu.streams.compute,
                    )
                    .expect("ref step");
                } else {
                    let ref_rows = DeltaRows {
                        q: &nq, k: &nk_d, v: &nv_d, gate: &ng, beta: &nb, out: &ref_outs,
                    };
                    q::deltanet_step_multi(
                        &ref_state, &ref_rows, &ref_pending, stride, nk, nv, L2_EPS,
                        &ctx.gpu.streams.compute,
                    )
                    .expect("ref multi");
                }
                let want_state = ctx.download_f32(ref_state, thin, &ctx.gpu.streams.compute);
                let want_outs: Vec<Vec<f32>> = ref_outs
                    .iter()
                    .map(|&o| ctx.download_f32(o, nv * DK, &ctx.gpu.streams.compute))
                    .collect();

                // Fused: deltanet_step_multi_folded consumes prev_pending once.
                let got_state_dev = upload(ctx, &after_prev);
                let got_outs: Vec<DeviceSlice> = (0..m)
                    .map(|_| ctx.arena.alloc(nv * DK * 4).expect("arena"))
                    .collect();
                let got_pending = ctx.arena.alloc(stride * 4 * 4).expect("arena");
                let got_rows = DeltaRows {
                    q: &nq, k: &nk_d, v: &nv_d, gate: &ng, beta: &nb, out: &got_outs,
                };
                q::deltanet_step_multi_folded(
                    &got_state_dev, &got_rows, &got_pending, &prev_pending, prev_slots,
                    nk, nv, L2_EPS, &ctx.gpu.streams.compute,
                )
                .expect("deltanet_step_multi_folded");

                let got_state = ctx.download_f32(got_state_dev, thin, &ctx.gpu.streams.compute);
                assert_close_bits(
                    &want_state, &got_state,
                    &format!("folded(prev={prev_slots}, m={m}) state"),
                );
                for r in 0..m {
                    let got_o = ctx.download_f32(got_outs[r], nv * DK, &ctx.gpu.streams.compute);
                    assert_close_bits(
                        &want_outs[r], &got_o,
                        &format!("folded(prev={prev_slots}, m={m}) out[{r}]"),
                    );
                }
                // Newly withheld updates must fold identically to reference.
                if m > 1 {
                    for j in 0..(m - 1) {
                        let ref_slot = ref_pending.range(j * stride * 4, stride * 4);
                        let got_slot = got_pending.range(j * stride * 4, stride * 4);
                        q::deltanet_fold(&ref_state, &ref_slot, nk, nv, &ctx.gpu.streams.compute)
                            .expect("ref fold new");
                        q::deltanet_fold(&got_state_dev, &got_slot, nk, nv, &ctx.gpu.streams.compute)
                            .expect("got fold new");
                    }
                    let want_final = ctx.download_f32(ref_state, thin, &ctx.gpu.streams.compute);
                    let got_final = ctx.download_f32(got_state_dev, thin, &ctx.gpu.streams.compute);
                    assert_close_bits(
                        &want_final, &got_final,
                        &format!("folded(prev={prev_slots}, m={m}) withheld updates"),
                    );
                }
            }
        }
    });
}

#[test]
fn deltanet_batched_fold_matches_sequential_prefixes() {
    let stride = q::DELTANET_PENDING;
    let state_len = NVH * DK * DK;
    let states = [vec![0.125; state_len], vec![-0.25; state_len]];
    let pending = [0.125_f32, -0.25].map(|v| {
        (0..4).flat_map(|slot| {
            let factor = [0.5, 0.25, 0.75, 0.875][slot];
            std::iter::repeat_n(factor, NVH)
                .chain(std::iter::repeat_n(v * factor, stride - NVH))
        }).collect::<Vec<_>>()
    });
    for accepted in 0..=4 {
        with_ctx(|ctx| {
            let blocks = pending.each_ref().map(|p| upload(ctx, p));
            let serial = states.each_ref().map(|s| upload(ctx, s));
            let batched = states.each_ref().map(|s| upload(ctx, s));
            let stream = &ctx.gpu.streams.compute;
            if accepted == 0 {
                assert!(q::deltanet_fold_layers(&[(&batched[0], &blocks[0]); 2], 1, stream).is_err());
                assert!(q::deltanet_fold_layers(&[(&blocks[0], &blocks[1])], 1, stream).is_err());
            }
            for layer in 0..2 {
                for slot in 0..accepted {
                    let update = blocks[layer].range(slot * stride * 4, stride * 4);
                    q::deltanet_fold(&serial[layer], &update, NKH, NVH, stream)
                        .expect("sequential fold");
                }
            }
            let layers = [(&batched[0], &blocks[0]), (&batched[1], &blocks[1])];
            q::deltanet_fold_layers(&layers, accepted, stream).expect("batched fold");
            for layer in 0..2 {
                let expected = ctx.download_f32(serial[layer], state_len, &ctx.gpu.streams.compute);
                let actual = ctx.download_f32(batched[layer], state_len, &ctx.gpu.streams.compute);
                assert_close_bits(&expected, &actual, &format!("layer {layer}, accepted {accepted}"));
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Full attention
// ---------------------------------------------------------------------------

const NQH: usize = q::N_HEAD;
const NKVH: usize = q::N_HEAD_KV;
const DH: usize = q::HEAD_DIM;

fn attn_inputs(
    seed: u64,
    cells: usize,
    page_tokens: usize,
    n_kv: usize,
) -> (Vec<f32>, Vec<i32>, Vec<i32>) {
    let q = lcg_f32(seed, NQH * DH);
    let ids: Vec<i32> = (0..cells).map(|i| ((i * 3 + 1) % n_kv) as i32).collect();
    let pages = n_kv.div_ceil(page_tokens) + 2;
    // With page_tokens == 1 the kernel folds the table away, which the engine may
    // only do because the table is the identity there; any other page size keeps
    // the generic addressing, so the table is free to be permuted.
    let block_table: Vec<i32> = if page_tokens == 1 {
        (0..pages).map(|i| i as i32).collect()
    } else {
        (0..pages).map(|i| ((i * 5 + 3) % pages) as i32).collect()
    };
    (q, ids, block_table)
}

#[test]
fn attn_decode_fp16_and_q8() {
    with_ctx(|ctx| {
        for (cells, page_tokens) in [(40usize, 1usize), (17, 1), (33, 4)] {
            let n_kv = 48;
            let (q, ids, block_table) = attn_inputs(31 + cells as u64, cells, page_tokens, n_kv);
            let gate = lcg_f32(37, NQH * DH);
            let n_pages = n_kv.div_ceil(page_tokens) + 2;
            let btd = ctx.upload_bytes(&i32_bytes(&block_table));
            let idd = ctx.upload_bytes(&i32_bytes(&ids));
            let qd = upload(ctx, &q);
            let gd = upload(ctx, &gate);
            let n_splits = cells.div_ceil(32).max(1);
            let scratch = ctx
                .arena
                .alloc(NQH * n_splits * (DH + 2) * 4)
                .expect("arena");
            let od = ctx.arena.alloc(NQH * DH * 4).expect("arena");

            // fp16 cells: K then V for every kv head, page-major.
            let per_cell = 2 * NKVH * DH;
            let mut f16_vals = vec![0f32; n_pages * page_tokens * per_cell];
            for (i, v) in f16_vals.iter_mut().enumerate() {
                *v = lcg_f32(4000 + i as u64, 1)[0];
            }
            let kv16 = ctx.upload_bytes(&f16_bytes(&f16_vals));
            q::attn_fp16(
                &kv16,
                &btd,
                page_tokens,
                &idd,
                cells,
                n_kv,
                &qd,
                &gd,
                &od,
                NQH,
                NKVH,
                DH,
                q::ATTN_SCALE,
                &scratch,
                &ctx.gpu.streams.compute,
            )
            .expect("attn_fp16");
            let got = ctx.download_f32(od, NQH * DH, &ctx.gpu.streams.compute);
            let kv = rq::KvCache {
                bytes: &f16_bytes(&f16_vals),
                dtype: rq::KvDtype::F16,
                page_tokens,
                n_kvh: NKVH,
                dh: DH,
            };
            let reference = rq::attn_decode(
                kv,
                &block_table,
                &ids,
                n_kv,
                &q,
                &gate,
                NQH,
                NKVH,
                q::ATTN_SCALE,
            );
            parity_gate(
                &reference,
                &got,
                &format!("attn_fp16 cells={cells} page={page_tokens}"),
            );

            // Q8_0 cells: 34-byte blocks per 32 values.
            let nb = NKVH * (DH / 32);
            let mut q8 = Vec::new();
            for c in 0..(n_pages * page_tokens) {
                for b in 0..(2 * nb) {
                    let scale = lcg_f32(9000 + (c * 2 * nb + b) as u64, 1)[0] * 0.05;
                    q8.extend_from_slice(&f16_bits(scale).to_le_bytes());
                    for j in 0..32 {
                        let v = lcg_f32(77_000 + (c * 2 * nb + b) as u64 * 32 + j as u64, 1)[0];
                        q8.push((v * 120.0) as i8 as u8);
                    }
                }
            }
            let kvq = ctx.upload_bytes(&q8);
            q::attn_paged_q8(
                &kvq,
                &btd,
                page_tokens,
                &idd,
                cells,
                n_kv,
                &qd,
                &gd,
                &od,
                NQH,
                NKVH,
                DH,
                q::ATTN_SCALE,
                &scratch,
                &ctx.gpu.streams.compute,
            )
            .expect("attn_paged_q8");
            let got_q8 = ctx.download_f32(od, NQH * DH, &ctx.gpu.streams.compute);
            let kvq_ref = rq::KvCache {
                bytes: &q8,
                dtype: rq::KvDtype::Q8,
                page_tokens,
                n_kvh: NKVH,
                dh: DH,
            };
            let reference_q8 = rq::attn_decode(
                kvq_ref,
                &block_table,
                &ids,
                n_kv,
                &q,
                &gate,
                NQH,
                NKVH,
                q::ATTN_SCALE,
            );
            dp4a_parity_gate(&reference_q8, &got_q8, "attn_paged_q8");
        }
    });
}

#[test]
fn attn_qk_prep_real_and_chunk() {
    with_ctx(|ctx| {
        let n_rot = q::N_ROT;
        let freq: Vec<f64> = (0..n_rot / 2)
            .map(|i| 10_000f64.powf(-2.0 * i as f64 / n_rot as f64))
            .collect();
        let freqd = ctx.upload_bytes(unsafe {
            std::slice::from_raw_parts(freq.as_ptr().cast::<u8>(), freq.len() * 8)
        });
        let qn = lcg_f32(51, DH);
        let kn = lcg_f32(53, DH);
        let (rows, pos0) = (2usize, 5usize);
        let qfull: Vec<f32> = lcg_f32(55, rows * NQH * 2 * DH);
        let kraw: Vec<f32> = lcg_f32(57, rows * NKVH * DH);
        let qfd = upload(ctx, &qfull);
        let krd = upload(ctx, &kraw);
        let qnd = upload(ctx, &qn);
        let knd = upload(ctx, &kn);
        let qo = ctx.arena.alloc(rows * NQH * DH * 4).expect("arena");
        let ko = ctx.arena.alloc(rows * NKVH * DH * 4).expect("arena");
        let go = ctx.arena.alloc(rows * NQH * DH * 4).expect("arena");
        let pitches = QkPitches {
            q_full: NQH * 2 * DH,
            k_raw: NKVH * DH,
            q: NQH * DH,
            k: NKVH * DH,
            gate_sig: NQH * DH,
        };
        q::attn_qk_prep_rows(
            &qfd,
            &qnd,
            &krd,
            &knd,
            &qo,
            &ko,
            &go,
            &freqd,
            pos0,
            rows,
            NQH,
            NKVH,
            DH,
            n_rot,
            1e-6,
            pitches,
            &ctx.gpu.streams.compute,
        )
        .expect("attn_qk_prep_rows");
        let planes = rq::QkPlanes {
            q_full: pitches.q_full,
            k_raw: pitches.k_raw,
            q: pitches.q,
            k: pitches.k,
            gate_sig: pitches.gate_sig,
        };
        let (rq_, rk_, rg_) = rq::qk_prep(
            &qfull, &qn, &kraw, &kn, &freq, pos0, rows, NQH, NKVH, DH, n_rot, 1e-6, planes,
        );
        parity_gate(
            &rq_,
            &ctx.download_f32(qo, rows * NQH * DH, &ctx.gpu.streams.compute),
            "qk_prep q",
        );
        parity_gate(
            &rk_,
            &ctx.download_f32(ko, rows * NKVH * DH, &ctx.gpu.streams.compute),
            "qk_prep k",
        );
        parity_gate(
            &rg_,
            &ctx.download_f32(go, rows * NQH * DH, &ctx.gpu.streams.compute),
            "qk_prep gate",
        );

        // The single-token form is the same kernel with one row.
        let q1 = ctx.arena.alloc(NQH * DH * 4).expect("arena");
        let k1 = ctx.arena.alloc(NKVH * DH * 4).expect("arena");
        let g1 = ctx.arena.alloc(NQH * DH * 4).expect("arena");
        q::attn_qk_prep(
            &qfd,
            &qnd,
            &krd,
            &knd,
            &q1,
            &k1,
            &g1,
            &freqd,
            pos0,
            NQH,
            NKVH,
            DH,
            n_rot,
            1e-6,
            &ctx.gpu.streams.compute,
        )
        .expect("attn_qk_prep");
        parity_gate(
            &rq_[..NQH * DH],
            &ctx.download_f32(q1, NQH * DH, &ctx.gpu.streams.compute),
            "qk_prep single row q",
        );
    });
}

#[test]
fn attn_prefill_online_rows_dense_and_selected() {
    with_ctx(|ctx| {
        let (rows, pos0, n_kv, n_kh) = (3usize, 5usize, 20usize, NKVH);
        let kv_len = n_kv * n_kh * DH;
        let q = lcg_f32(61, rows * NQH * DH);
        let kc = lcg_f32(63, kv_len);
        let vc = lcg_f32(67, kv_len);
        let gate = lcg_f32(69, rows * NQH * DH)
            .iter()
            .map(|v| 0.5 * (v + 1.0))
            .collect::<Vec<_>>();
        let qd = upload(ctx, &q);
        let kd = upload(ctx, &kc);
        let vd = upload(ctx, &vc);
        let gd = upload(ctx, &gate);
        let od = ctx.arena.alloc(rows * NQH * DH * 4).expect("arena");
        let pitch = [NQH * DH, n_kh * DH, NQH * DH, NQH * DH];

        q::attn_online_rows(
            &qd,
            &kd,
            &vd,
            &gd,
            &od,
            None,
            rows,
            pos0,
            n_kv,
            n_kh,
            NQH,
            q::ATTN_SCALE,
            pitch,
            &ctx.gpu.streams.compute,
        )
        .expect("attn_online_rows dense");
        let dense = ctx.download_f32(od, rows * NQH * DH, &ctx.gpu.streams.compute);
        let reference = rq::attn_online_rows(
            &q,
            &kc,
            &vc,
            &gate,
            None,
            rows,
            pos0,
            n_kv,
            NQH,
            n_kh,
            DH,
            q::ATTN_SCALE,
            pitch,
        );
        parity_gate(&reference, &dense, "prefill dense");

        // Selected mode: a per-row list, including an out-of-range cell the kernel
        // and the reference both drop.
        let stride = 7;
        let counts = [3i32, 7, 5];
        let mut ids = vec![0i32; rows * stride];
        for r in 0..rows {
            for j in 0..stride {
                ids[r * stride + j] = if (r + j) % 6 == 0 {
                    -1
                } else {
                    ((r * 3 + j * 2) % n_kv) as i32
                };
            }
        }
        let idd = ctx.upload_bytes(&i32_bytes(&ids));
        let cd = ctx.upload_bytes(&i32_bytes(&counts));
        let cells = CellList {
            ids: &idd,
            stride,
            n_ids_per_row: &cd,
        };
        q::attn_online_rows(
            &qd,
            &kd,
            &vd,
            &gd,
            &od,
            Some(cells),
            rows,
            pos0,
            n_kv,
            n_kh,
            NQH,
            q::ATTN_SCALE,
            pitch,
            &ctx.gpu.streams.compute,
        )
        .expect("attn_online_rows selected");
        let selected = ctx.download_f32(od, rows * NQH * DH, &ctx.gpu.streams.compute);
        let reference = rq::attn_online_rows(
            &q,
            &kc,
            &vc,
            &gate,
            Some(rq::RowCells {
                ids: &ids,
                counts: &counts,
                stride,
            }),
            rows,
            pos0,
            n_kv,
            NQH,
            n_kh,
            DH,
            q::ATTN_SCALE,
            pitch,
        );
        parity_gate(&reference, &selected, "prefill selected");
    });
}

// ---------------------------------------------------------------------------
// QSA indexer
// ---------------------------------------------------------------------------

#[test]
fn qsa_score_topk_and_scatter() {
    with_ctx(|ctx| {
        let nh = q::IDX_N_HEAD;
        let dh = q::IDX_DIM;
        for (n_pool, n_top) in [(2048usize, 512usize), (520, 128), (37, 5)] {
            let q = lcg_f32(71, nh * dh);
            let nb = dh / 32;
            let mut idx = Vec::new();
            for p in 0..n_pool {
                for b in 0..nb {
                    let scale = lcg_f32(700 + (p * nb + b) as u64, 1)[0] * 0.05;
                    idx.extend_from_slice(&f16_bits(scale).to_le_bytes());
                    for j in 0..32 {
                        idx.push((lcg_f32(p as u64 * 97 + j as u64, 1)[0] * 100.0) as i8 as u8);
                    }
                }
            }
            let qd = upload(ctx, &q);
            let idxd = ctx.upload_bytes(&idx);
            let sd = ctx.arena.alloc(n_pool * 4).expect("arena");
            q::qsa_score_q8(
                &idxd,
                &qd,
                &sd,
                n_pool,
                q::IDX_SCORE_SCALE,
                &ctx.gpu.streams.compute,
            )
            .expect("qsa_score");
            let scores = ctx.download_f32(sd, n_pool, &ctx.gpu.streams.compute);
            let reference = rq::qsa_score_q8(&idx, &q, n_pool, nh, dh, q::IDX_SCORE_SCALE);
            parity_gate(&reference, &scores, "qsa_score_q8");

            let td = ctx.arena.alloc(n_top * 4).expect("arena");
            q::qsa_topk(&sd, n_pool, n_top, &td, &ctx.gpu.streams.compute).expect("qsa_topk");
            let got: Vec<usize> = as_i32(&ctx.download_f32(td, n_top, &ctx.gpu.streams.compute))
                .iter()
                .map(|v| *v as usize)
                .collect();
            let mut want = rq::qsa_topk(&scores, n_top);
            // The device emits the selection in index order (atomic slot fill), so
            // the invariant is the set, not the order.
            let mut got_sorted = got.clone();
            got_sorted.sort_unstable();
            want.sort_unstable();
            assert_eq!(
                got_sorted, want,
                "qsa_topk set (n_pool={n_pool} n_top={n_top})"
            );
            assert_eq!(got.len(), n_top);
            assert!(got.iter().all(|i| *i < n_pool), "qsa_topk ids in range");
        }

        // Ties: duplicate scores and non-finite entries must rank exactly as the
        // reference does (non-finite last, ties to the lower index).
        let n_pool = 64;
        let mut scores = vec![0f32; n_pool];
        for i in 0..n_pool {
            scores[i] = match i % 8 {
                0 => 3.0,
                1 => 2.0,
                2 => 1.0,
                3 => f32::NAN,
                4 => f32::INFINITY,
                _ => -1.0,
            };
        }
        let sd = upload(ctx, &scores);
        let n_top = 10;
        let td = ctx.arena.alloc(n_top * 4).expect("arena");
        q::qsa_topk(&sd, n_pool, n_top, &td, &ctx.gpu.streams.compute).expect("qsa_topk ties");
        let mut got: Vec<usize> = as_i32(&ctx.download_f32(td, n_top, &ctx.gpu.streams.compute))
            .iter()
            .map(|v| *v as usize)
            .collect();
        got.sort_unstable();
        let mut want = rq::qsa_topk(&scores, n_top);
        want.sort_unstable();
        assert_eq!(got, want, "qsa_topk tie order");

        // Scatter puts whole cells down at the given slots.
        let cell_bytes = 1088;
        let n = 3;
        let src: Vec<u8> = (0..n * cell_bytes).map(|i| (i % 251) as u8).collect();
        let slots = [2i32, 0, 1];
        let dst = ctx.arena.alloc(4 * cell_bytes).expect("arena");
        let srcd = ctx.upload_bytes(&src);
        let slotsd = ctx.upload_bytes(&i32_bytes(&slots));
        q::qsa_scatter(
            &dst,
            &srcd,
            &slotsd,
            n,
            cell_bytes,
            &ctx.gpu.streams.compute,
        )
        .expect("qsa_scatter");
        let got = ctx.download_f32(dst, 4 * cell_bytes / 4, &ctx.gpu.streams.compute);
        let got: Vec<u8> = got.iter().flat_map(|v| v.to_ne_bytes()).collect();
        for i in 0..n {
            let s = slots[i] as usize;
            assert_eq!(
                &got[s * cell_bytes..(s + 1) * cell_bytes],
                &src[i * cell_bytes..(i + 1) * cell_bytes],
                "qsa_scatter cell {i}"
            );
        }
    });
}

// ---------------------------------------------------------------------------
// hyper-connections
// ---------------------------------------------------------------------------

#[test]
fn hc_up_pre_fused_matches_separate_m1_to_m5() {
    with_ctx(|ctx| {
        let width = HC * N_EMBD;
        let rank = 256;
        let w = ctx.upload_bytes(&f16_bytes(&lcg_f32(181, width * rank)));
        for rows in 1..=5 {
            let lo = ctx.upload_f32(&lcg_f32(183, rows * rank));
            let xn = ctx.upload_f32(&lcg_f32(185, rows * width));
            let gate = ctx.arena.alloc(rows * width * 4).expect("gate");
            let expected = ctx.arena.alloc(rows * N_EMBD * 4).expect("expected");
            let actual = ctx.arena.alloc(rows * N_EMBD * 4).expect("actual");
            let stream = &ctx.gpu.streams.compute;
            inkwell_cuda::kernels::gemv_f16(&w, &lo, &gate, rows, width, rank, stream)
                .expect("unfused up");
            q::hc_pre(&xn, &gate, &expected, rows, N_EMBD, HC, 0.25, stream)
                .expect("unfused pre");
            assert!(q::hc_up_pre_fused(&w, &lo, &xn, &actual, rows, stream)
                .expect("fused up/pre"));
            let want = ctx.download_f32(expected, rows * N_EMBD, stream);
            let got = ctx.download_f32(actual, rows * N_EMBD, stream);
            for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "M={rows}, output {i}");
            }
        }
    });
}

#[test]
fn hc_pre_post_and_norms() {
    with_ctx(|ctx| {
        let inv_hc = 0.25f32;

        // The two mixed-row paths and both post adds, on 4 rows of 4 streams.
        let rows = 4;
        let xn = lcg_f32(81, rows * HC * N_EMBD);
        let g = lcg_f32(83, rows * HC * N_EMBD);
        let block = lcg_f32(85, rows * N_EMBD);
        let inject = lcg_f32(87, rows * HC);
        let xnd = upload(ctx, &xn);
        let gd = upload(ctx, &g);
        let md = ctx.arena.alloc(rows * N_EMBD * 4).expect("arena");
        q::hc_pre(
            &xnd,
            &gd,
            &md,
            rows,
            N_EMBD,
            HC,
            inv_hc,
            &ctx.gpu.streams.compute,
        )
        .expect("hc_pre");
        let mixed = ctx.download_f32(md, rows * N_EMBD, &ctx.gpu.streams.compute);
        parity_gate(
            &rq::hc_pre(&xn, &g, rows, N_EMBD, HC, inv_hc),
            &mixed,
            "hc_pre",
        );

        let res = lcg_f32(89, rows * HC * N_EMBD);
        let rd = upload(ctx, &res);
        let bd = upload(ctx, &block);
        let injd = upload(ctx, &inject);
        q::hc_post(
            &rd,
            &bd,
            &injd,
            rows,
            N_EMBD,
            HC,
            inv_hc,
            &ctx.gpu.streams.compute,
        )
        .expect("hc_post");
        let posted = ctx.download_f32(rd, rows * HC * N_EMBD, &ctx.gpu.streams.compute);
        let mut reference = res.clone();
        rq::hc_post(&mut reference, &block, &inject, rows, N_EMBD, HC, inv_hc);
        parity_gate(&reference, &posted, "hc_post");

        let w: Vec<f32> = inject
            .iter()
            .map(|v| (2.0 / (1.0 + (-f64::from(*v) * 0.25).exp())) as f32)
            .collect();
        let rd = upload(ctx, &res);
        let wd = upload(ctx, &w);
        q::hc_post_w(&rd, &bd, &wd, rows, N_EMBD, HC, &ctx.gpu.streams.compute).expect("hc_post_w");
        let posted_w = ctx.download_f32(rd, rows * HC * N_EMBD, &ctx.gpu.streams.compute);
        let mut reference = res.clone();
        rq::hc_post_w(&mut reference, &block, &w, rows, N_EMBD, HC);
        parity_gate(&reference, &posted_w, "hc_post_w");

        // The low-rank silu over a 260-wide inject GEMV output.
        let stride = 260;
        let x = lcg_f32(91, stride);
        let xd = upload(ctx, &x);
        q::hc_pre_act(&xd, 1, stride, q::HC_RANK, inv_hc, &ctx.gpu.streams.compute)
            .expect("hc_pre_act");
        let acted = ctx.download_f32(xd, stride, &ctx.gpu.streams.compute);
        let mut reference = x.clone();
        rq::hc_pre_act(&mut reference, 1, stride, q::HC_RANK, inv_hc);
        // The untouched inject rows keep their value.
        assert_eq!(&acted[q::HC_RANK..], &x[q::HC_RANK..]);
        parity_gate(&reference, &acted, "hc_pre_act");

        // Grouped norm: the serial arm is the exact chain, the parallel arm inside
        // the gate; both on 4 streams of the model width, plus an extreme row set.
        for (rows, extreme) in [(HC, 0f32), (HC, 1e19), (HC, 1e-19)] {
            let x: Vec<f32> = lcg_f32(93, rows * N_EMBD)
                .iter()
                .map(|v| v + extreme)
                .collect();
            let w = lcg_f32(95, HC * N_EMBD);
            let xd = upload(ctx, &x);
            let wd = upload(ctx, &w);
            let yd = ctx.arena.alloc(rows * N_EMBD * 4).expect("arena");
            let reference = rq::grouped_norm(&x, &w, rows, HC, N_EMBD, 1e-5);
            for reduce in [NormReduce::Serial, NormReduce::Parallel] {
                q::grouped_norm(
                    &xd,
                    &wd,
                    &yd,
                    rows,
                    HC,
                    N_EMBD,
                    1e-5,
                    reduce,
                    &ctx.gpu.streams.compute,
                )
                .expect("grouped_norm");
                let got = ctx.download_f32(yd, rows * N_EMBD, &ctx.gpu.streams.compute);
                parity_gate(&reference, &got, "grouped_norm");
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Engram / PLE
// ---------------------------------------------------------------------------

#[test]
fn ple_finish_on_device() {
    with_ctx(|ctx| {
        let rows = 2;
        let n = N_EMBD;
        let hc = HC;
        let res = lcg_f32(101, rows * hc * n);
        let key = lcg_f32(103, rows * hc * n);
        let val = lcg_f32(105, rows * n);
        let gk = lcg_f32(107, hc * n);
        let gq = lcg_f32(109, hc * n);
        let rd = upload(ctx, &res);
        let kd = upload(ctx, &key);
        let vd = upload(ctx, &val);
        let gkd = upload(ctx, &gk);
        let gqd = upload(ctx, &gq);
        let gatedd = ctx.arena.alloc(rows * hc * n * 4).expect("arena");
        let qnormd = ctx.arena.alloc(rows * hc * n * 4).expect("arena");
        q::ple_norm_gate(
            &rd,
            &kd,
            &vd,
            &gkd,
            &gqd,
            &gatedd,
            &qnormd,
            1e-6,
            0.07,
            rows,
            n,
            hc,
            &ctx.gpu.streams.compute,
        )
        .expect("ple_norm_gate");
        let (ref_gated, ref_qnorm) =
            rq::ple_norm_gate(&res, &key, &val, &gk, &gq, 1e-6, 0.07, rows, n, hc);
        let gated = ctx.download_f32(gatedd, rows * hc * n, &ctx.gpu.streams.compute);
        parity_gate(&ref_gated, &gated, "ple gated");
        parity_gate(
            &ref_qnorm,
            &ctx.download_f32(qnormd, rows * hc * n, &ctx.gpu.streams.compute),
            "ple qnorm",
        );

        let normedd = ctx.arena.alloc(rows * hc * n * 4).expect("arena");
        q::ple_normed(
            &gatedd,
            &gqd,
            &normedd,
            1e-6,
            rows,
            n,
            hc,
            &ctx.gpu.streams.compute,
        )
        .expect("ple_normed");
        let normed = ctx.download_f32(normedd, rows * hc * n, &ctx.gpu.streams.compute);
        parity_gate(
            &rq::ple_normed(&gated, &gq, 1e-6, rows, n, hc),
            &normed,
            "ple normed",
        );

        let channels = hc * n;
        let convw = lcg_f32(111, 4 * channels);
        let hist = lcg_f32(113, 9 * channels);
        let cd = upload(ctx, &convw);
        let hd = upload(ctx, &hist);
        let cod = ctx.arena.alloc(rows * channels * 4).expect("arena");
        let hod = ctx.arena.alloc(9 * channels * 4).expect("arena");
        q::ple_conv(
            &normedd,
            &cd,
            &hd,
            &cod,
            &hod,
            rows,
            channels,
            &ctx.gpu.streams.compute,
        )
        .expect("ple_conv");
        let conv_out = ctx.download_f32(cod, rows * channels, &ctx.gpu.streams.compute);
        let hist_out = ctx.download_f32(hod, 9 * channels, &ctx.gpu.streams.compute);
        let (ref_conv, ref_hist) = rq::ple_conv(&normed, &convw, &hist, rows, channels);
        parity_gate(&ref_conv, &conv_out, "ple conv out");
        parity_gate(&ref_hist, &hist_out, "ple conv hist");

        let rd = upload(ctx, &res);
        let total = rows * hc * n;
        q::ple_res_add(&gatedd, &cod, &rd, total, &ctx.gpu.streams.compute).expect("ple_res_add");
        let added = ctx.download_f32(rd, total, &ctx.gpu.streams.compute);
        let mut reference = res.clone();
        rq::ple_res_add(&mut reference, &gated, &conv_out, total);
        parity_gate(&reference, &added, "ple res add");
    });
}

// ---------------------------------------------------------------------------
// MoE
// ---------------------------------------------------------------------------

#[test]
fn moe_route_gather_and_combine() {
    with_ctx(|ctx| {
        let (n_experts, n_use, rows) = (q::N_EXPERT, q::N_EXPERT_USE, 3usize);
        for gate_kind in [RouterGate::Softmax, RouterGate::Sigmoid] {
            let logits = lcg_f32(
                121 + u64::from(gate_kind == RouterGate::Sigmoid),
                rows * n_experts,
            )
            .iter()
            .map(|v| v * 6.0)
            .collect::<Vec<_>>();
            let ld = upload(ctx, &logits);
            let idd = ctx.arena.alloc(rows * n_use * 4).expect("arena");
            let wd = ctx.arena.alloc(rows * n_use * 4).expect("arena");
            let pd = ctx.arena.alloc(rows * n_experts * 4).expect("arena");
            q::moe_route(
                &ld,
                &idd,
                &wd,
                n_experts,
                n_use,
                rows,
                gate_kind,
                Some(&pd),
                &ctx.gpu.streams.compute,
            )
            .expect("moe_route");
            let (ref_ids, ref_w, ref_p) = rq::moe_route(&logits, n_experts, n_use, rows, gate_kind);
            let got_ids = as_i32(&ctx.download_f32(idd, rows * n_use, &ctx.gpu.streams.compute));
            assert_eq!(got_ids, ref_ids, "moe_route ids");
            parity_gate(
                &ref_w,
                &ctx.download_f32(wd, rows * n_use, &ctx.gpu.streams.compute),
                "moe_route weights",
            );
            parity_gate(
                &ref_p,
                &ctx.download_f32(pd, rows * n_experts, &ctx.gpu.streams.compute),
                "moe_route probs",
            );
            for r in 0..rows {
                let sum: f32 = ref_w[r * n_use..(r + 1) * n_use].iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-5,
                    "weights renormalised for {gate_kind:?}"
                );
            }
        }

        // Ties resolve to the lower expert id in both.
        let mut logits = vec![-5f32; n_experts];
        logits[200] = 9.0;
        logits[17] = 9.0;
        let ld = upload(ctx, &logits);
        let idd = ctx.arena.alloc(n_use * 4).expect("arena");
        let wd = ctx.arena.alloc(n_use * 4).expect("arena");
        q::moe_route(
            &ld,
            &idd,
            &wd,
            n_experts,
            n_use,
            1,
            RouterGate::Softmax,
            None,
            &ctx.gpu.streams.compute,
        )
        .expect("moe_route tie");
        let got = as_i32(&ctx.download_f32(idd, n_use, &ctx.gpu.streams.compute));
        let (ref_ids, _, _) = rq::moe_route(&logits, n_experts, n_use, 1, RouterGate::Softmax);
        assert_eq!(got, ref_ids, "route tie to the lower id");
        assert_eq!(got[0], 17);

        // Gather the 8 expert rows into slot order, then combine with a shared expert.
        let ncols = 128;
        let table: Vec<f32> = lcg_f32(127, n_experts * ncols);
        let td = upload(ctx, &table);
        let dst = ctx.arena.alloc(n_use * ncols * 4).expect("arena");
        let ids: Vec<i32> = (0..n_use).map(|i| (i * 31 % n_experts) as i32).collect();
        let idsd = ctx.upload_bytes(&i32_bytes(&ids));
        q::moe_gather(&dst, &td, &idsd, n_use, ncols, &ctx.gpu.streams.compute)
            .expect("moe_gather");
        let gathered = ctx.download_f32(dst, n_use * ncols, &ctx.gpu.streams.compute);
        let mut reference = vec![0f32; n_use * ncols];
        rq::moe_gather(&mut reference, &table, &ids, n_use, ncols);
        parity_gate(&reference, &gathered, "moe_gather");

        let w = lcg_f32(129, n_use);
        let shared = lcg_f32(131, ncols);
        let out = ctx.arena.alloc(ncols * 4).expect("arena");
        let wd = upload(ctx, &w);
        let shd = upload(ctx, &shared);
        let gd = ctx.upload_f32(&gathered);
        q::moe_combine(
            &gd,
            &wd,
            Some(&shd),
            &out,
            ncols,
            n_use,
            1,
            &ctx.gpu.streams.compute,
        )
        .expect("moe_combine");
        let combined = ctx.download_f32(out, ncols, &ctx.gpu.streams.compute);
        parity_gate(
            &rq::moe_combine(&gathered, &w, Some(&shared), ncols, n_use),
            &combined,
            "moe_combine with shared",
        );
        q::moe_combine(&gd, &wd, None, &out, ncols, n_use, 1, &ctx.gpu.streams.compute)
            .expect("moe_combine");
        let combined = ctx.download_f32(out, ncols, &ctx.gpu.streams.compute);
        parity_gate(
            &rq::moe_combine(&gathered, &w, None, ncols, n_use),
            &combined,
            "moe_combine routed only",
        );
    });
}

fn nv_scale(b: u8) -> f32 {
    let (e, m) = (i32::from(b >> 3), f32::from(b & 7));
    if b > 126 { 0.0 } else if e == 0 { m / 512.0 } else { (1.0 + m / 8.0) * 2.0f32.powi(e - 7) }
}

fn nv_golden(k: &[f32], v: &[f32]) -> Vec<u8> {
    const MAG: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    let mut cell = vec![0; 576];
    for (plane, x) in [k, v].into_iter().enumerate() {
        for (b, group) in x.as_chunks::<16>().0.iter().enumerate() {
            let max = group.iter().copied().filter(|x| x.is_finite()).map(f32::abs).fold(0., f32::max);
            let s = if max == 0. { 0 } else if max / 6. >= 448. { 126 } else {
                (1..=126u8).min_by(|a,b| {
                    let da = (f64::from(max / 6.) - f64::from(nv_scale(*a))).abs();
                    let db = (f64::from(max / 6.) - f64::from(nv_scale(*b))).abs();
                    da.total_cmp(&db).then((a & 1).cmp(&(b & 1)))
                }).expect("nonempty NVFP4 scale code range")
            };
            cell[512 + plane * 32 + b] = s;
            for (i, &x) in group.iter().enumerate() {
                let v = if s == 0 || !x.is_finite() { 0. } else { x.abs() / nv_scale(s) };
                let m = if v >= 6. { 7 } else {
                    (0..8).min_by(|a,b| {
                        (v - MAG[*a]).abs().total_cmp(&(v - MAG[*b]).abs()).then((a & 1).cmp(&(b & 1)))
                    }).expect("nonempty NVFP4 magnitude code range")
                };
                let code = if m > 0 && x.is_sign_negative() { m | 8 } else { m };
                cell[plane * 256 + b * 8 + i / 2] |= (code as u8) << (4 * (i & 1));
            }
        }
    }
    cell
}

fn nv_i32(x: &[i32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn nvfp4_pack_scatter_golden() {
    with_ctx(|c| {
        let mut x = vec![0.; 8 * 512];
        for (b, g) in x.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let s = nv_scale((b % 127) as u8);
            for (i, v) in g.iter_mut().enumerate() {
                *v = s * [0., -0.25, 0.75, -1.25, 1.75, -2.5, 3.5, -5., 6., -6., 1., -4., 2., 3., 0., -0.][i];
            }
            if b == 127 { g[0] = f32::NAN; g[1] = f32::INFINITY; g[2] = f32::MIN_POSITIVE; }
            if b == 128 { g[0] = f32::MAX; }
            if b == 129 { g[0] = 6. * (nv_scale(24) + nv_scale(25)) / 2.; }
        }
        let golden: Vec<_> = x.as_chunks::<512>().0.iter().flat_map(|g| nv_golden(g, g)).collect();
        let d = c.upload_f32(&x);
        let dst = c.arena.alloc(golden.len()).unwrap();
        let slots = c.upload_bytes(&nv_i32(&[7, 6, 5, 4, 3, 2, 1, -1]));
        let slab = c.upload_bytes(&vec![0; golden.len()]);
        let st = &c.gpu.streams.compute;
        q::kv_pack_nvfp4(&d, &d, &dst, 8, st).unwrap();
        q::kv_scatter_nvfp4(&dst, &slots, &slab, 8, st).unwrap();
        let read = |d| c.download_f32(d, golden.len() / 4, st).into_iter()
            .flat_map(|x| x.to_bits().to_le_bytes()).collect::<Vec<_>>();
        assert_eq!(read(dst), golden);
        let want = std::iter::repeat_n(0, 576).chain(golden.as_chunks::<576>().0.iter().take(7).rev().flatten().copied()).collect::<Vec<_>>();
        assert_eq!(read(slab), want);
    });
}

#[test]
fn nvfp4_attention_matches_decoded_reference() {
    with_ctx(|c| {
        const G: usize = 4096;
        const N: usize = 64;
        let x: Vec<f32> = (0..N * 512).map(|i| ((i * 17 % 251) as f32 - 125.) / 83.).collect();
        let packed: Vec<_> = x.as_chunks::<512>().0.iter().rev().zip(x.as_chunks::<512>().0.iter())
            .flat_map(|(k,v)| nv_golden(k, v)).collect();
        let slab = c.upload_bytes(&packed);
        let query: Vec<_> = (0..N * G).map(|i| ((i * 7 % 211) as f32 - 105.) / 83.).collect();
        let gate = vec![0.75; N * G];
        let dq = c.upload_f32(&query);
        let dg = c.upload_f32(&gate);
        let mut ids = vec![-1; N * 2056];
        for row in 0..N { for i in 4..44 { ids[row * 2056 + i] = ((i * 13 + row) % N) as i32; } }
        let counts = c.upload_bytes(&nv_i32(&vec![44; N]));
        let di = c.upload_bytes(&nv_i32(&ids));
        let out = c.arena.alloc(N * G * 4).unwrap();
        let scratch = c.arena.alloc(5 * 16 * 32 * 258 * 4).unwrap();
        let st = &c.gpu.streams.compute;
        let decode = |slot: usize, plane: usize, ch: usize| {
            let cell = &packed[slot * 576..];
            let q = (cell[plane * 256 + ch / 2] >> (4 * (ch & 1))) & 15;
            let m = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(q & 7) as usize];
            f64::from(nv_scale(cell[512 + plane * 32 + ch / 16])) * if q & 8 == 0 { m } else { -m }
        };
        let reference: Vec<f32> = (0..N * G).step_by(256).flat_map(|offset| {
            let row = offset / G;
            let ch = (offset % G) / 2048 * 256;
            let mut logits = Vec::new();
            for &slot in &ids[row * 2056 + 4..row * 2056 + 44] {
                let slot = slot as usize;
                let s = (0..256).map(|d| f64::from(query[offset+d]) * decode(slot, 0, ch+d)).sum::<f64>();
                logits.push((slot, s * 0.0625));
            }
            let m = logits.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
            let z = logits.iter().map(|p| (p.1-m).exp()).sum::<f64>();
            (0..256).map(move |d| (0.75 * logits.iter().map(|&(slot,s)| (s-m).exp()*decode(slot, 1, ch+d)).sum::<f64>() / z) as f32)
        }).collect();
        for rows in [1, 4, 5] {
            q::attn_nvfp4_rows(&slab, &di, &counts, &dq, &dg, &out, &scratch, rows, 32, st).unwrap();
            let got = c.download_f32(out, rows * G, st);
            dp4a_parity_gate(&reference[..rows * G], &got, "NVFP4 split");
        }
        for rows in [1, 16, 64] {
            q::attn_online_nvfp4_rows(&slab, &di, &counts, &dq, &dg, &out, rows, st).unwrap();
            let got = c.download_f32(out, rows * G, st);
            dp4a_parity_gate(&reference[..rows * G], &got, "NVFP4 online");
        }
    });
}
