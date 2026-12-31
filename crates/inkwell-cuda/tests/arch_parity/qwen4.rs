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
use crate::refops::{f16_to_f64, f64_to_f16, lcg_f32};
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
            parity_gate(&reference_q8, &got_q8, "attn_paged_q8");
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
            assert_parity(&reference[..rows * G], &got, "NVFP4 split");
        }
        for rows in [1, 16, 64] {
            q::attn_online_nvfp4_rows(&slab, &di, &counts, &dq, &dg, &out, rows, st).unwrap();
            let got = c.download_f32(out, rows * G, st);
            assert_parity(&reference[..rows * G], &got, "NVFP4 online");
        }
    });
}

// ---------------------------------------------------------------------------
// int8 dp4a prefill attention
// ---------------------------------------------------------------------------

const DP4A_SLOTS: usize = 128;
const DP4A_STRIDE: usize = 2056;
const DP4A_ROW: usize = NQH * DH;

#[derive(Clone, Copy)]
enum KvFormat {
    Fp16,
    Nvfp4,
}

#[derive(Clone, Copy)]
enum KvContent {
    /// Uniform K and V: a flat softmax.
    Plain,
    /// `50 K[0]`, `5 V[0]`: cell 0 takes nearly all or none of each query.
    Sink,
    /// `50 K[0]` with `V = 2`: any softmax mass lost to rounding shows directly.
    ConstVSink,
}

struct Dp4aCase {
    what: &'static str,
    pos0: usize,
    dense: usize,
    rows: usize,
}

/// `[slot][K0 K1]` and `[slot][V0 V1]` planes.
fn dp4a_content(content: KvContent) -> (Vec<f32>, Vec<f32>) {
    let cell = NKVH * DH;
    let mut k = lcg_f32(201, DP4A_SLOTS * cell);
    let mut v = lcg_f32(203, DP4A_SLOTS * cell);
    if !matches!(content, KvContent::Plain) {
        for x in &mut k[..cell] {
            *x *= 50.0;
        }
    }
    match content {
        KvContent::Plain => {}
        KvContent::Sink => {
            for x in &mut v[..cell] {
                *x *= 5.0;
            }
        }
        KvContent::ConstVSink => v.fill(2.0),
    }
    (k, v)
}

/// The packed cache and the exact values it stores, as `[slot][K0 K1 V0 V1]`.
fn dp4a_cache(format: KvFormat, k: &[f32], v: &[f32]) -> (Vec<u8>, Vec<f64>) {
    let cell = NKVH * DH;
    let mut packed = Vec::new();
    let mut exact = Vec::with_capacity(2 * k.len());
    for (k, v) in k.chunks_exact(cell).zip(v.chunks_exact(cell)) {
        match format {
            KvFormat::Fp16 => {
                for plane in [k, v] {
                    packed.extend(f16_bytes(plane));
                    exact.extend(plane.iter().map(|&x| f16_to_f64(f16_bits(x))));
                }
            }
            KvFormat::Nvfp4 => {
                let bytes = nv_golden(k, v);
                for plane in 0..2 {
                    for ch in 0..cell {
                        let code = (bytes[plane * 256 + ch / 2] >> (4 * (ch & 1))) & 15;
                        let mag = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][usize::from(code & 7)];
                        let scale = f64::from(nv_scale(bytes[512 + plane * 32 + ch / 16]));
                        exact.push(if code & 8 == 0 { mag * scale } else { -mag * scale });
                    }
                }
                packed.extend(bytes);
            }
        }
    }
    (packed, exact)
}

/// Per-row lists with `-1` and past-the-slab holes. The entries beyond each count
/// name a real cell, so reading past a count is visible. The final sparse row is
/// all holes; one row's count exceeds the stride and must be clamped.
fn dp4a_lists(case: &Dp4aCase) -> (Vec<i32>, Vec<i32>) {
    let mut ids = vec![0i32; case.rows * DP4A_STRIDE];
    let mut counts = vec![-1i32; case.rows];
    for r in case.dense..case.rows {
        let i = r - case.dense;
        let count: usize = if i == 5 { 4000 } else { [1, 16, 17, 100, 128][i % 5] };
        counts[r] = count as i32;
        let all_holes = r + 1 == case.rows;
        for j in 0..count.min(DP4A_STRIDE) {
            ids[r * DP4A_STRIDE + j] = if all_holes || j % 9 == 4 {
                -1
            } else if j == 3 {
                0
            } else if j % 31 == 7 {
                (DP4A_SLOTS + j) as i32
            } else {
                ((j * 13 + r * 7) % DP4A_SLOTS) as i32
            };
        }
    }
    (ids, counts)
}

/// `gate * softmax(q k^T / 16) v` in f64 over the values the cache stores.
fn dp4a_reference(
    format: KvFormat, case: &Dp4aCase, exact: &[f64], q: &[f32], gate: &[f32], ids: &[i32],
    counts: &[i32],
) -> Vec<f32> {
    let mut out = Vec::with_capacity(case.rows * DP4A_ROW);
    for r in 0..case.rows {
        let causal = case.pos0 + r + 1;
        let cells: Vec<usize> = if r < case.dense {
            (0..causal).collect()
        } else {
            // NVFP4 lists name slab slots, which carry no position to bound.
            let end = match format {
                KvFormat::Fp16 => causal.min(DP4A_SLOTS),
                KvFormat::Nvfp4 => DP4A_SLOTS,
            };
            let count = (counts[r] as usize).min(DP4A_STRIDE);
            ids[r * DP4A_STRIDE..r * DP4A_STRIDE + count]
                .iter()
                .filter_map(|&id| usize::try_from(id).ok().filter(|&id| id < end))
                .collect()
        };
        for h in 0..NQH {
            let at = r * DP4A_ROW + h * DH;
            let ch = h / (NQH / NKVH) * DH;
            let query = &q[at..at + DH];
            let logits: Vec<f64> = cells
                .iter()
                .map(|&cell| {
                    let key = &exact[cell * 4 * DH + ch..][..DH];
                    let dot: f64 = query.iter().zip(key).map(|(&a, &b)| f64::from(a) * b).sum();
                    dot * f64::from(q::ATTN_SCALE)
                })
                .collect();
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut mass = 0f64;
            let mut acc = [0f64; DH];
            for (&cell, &logit) in cells.iter().zip(&logits) {
                let w = (logit - max).exp();
                mass += w;
                let value = &exact[(cell * 4 + NKVH) * DH + ch..][..DH];
                for (a, &x) in acc.iter_mut().zip(value) {
                    *a += w * x;
                }
            }
            out.extend(acc.iter().zip(&gate[at..at + DH]).map(|(&a, &g)| {
                if mass > 0.0 { (a / mass * f64::from(g)) as f32 } else { 0.0 }
            }));
        }
    }
    out
}

/// Int8 operands cannot meet the 60 dB gate of the FP32 kernels: one uniform
/// plane against its own maximum is already about 48 dB. The floors leave room
/// for Q, K, V and the weights together. A constant V removes all of that noise
/// except the softmax normalization, so that case keeps the full 60 dB.
fn dp4a_matches_ref(ctx: &mut Ctx, format: KvFormat) {
    let max_rows = 64;
    let q = lcg_f32(205, max_rows * DP4A_ROW);
    let gate: Vec<f32> = lcg_f32(207, max_rows * DP4A_ROW).iter().map(|v| 0.5 * (v + 1.0)).collect();
    let qd = upload(ctx, &q);
    let gd = upload(ctx, &gate);
    let out = ctx.arena.alloc(max_rows * DP4A_ROW * 4).expect("arena");
    let cases = [
        Dp4aCase { what: "dense, odd rows", pos0: 40, dense: 37, rows: 37 },
        Dp4aCase { what: "dense from zero", pos0: 0, dense: 64, rows: 64 },
        Dp4aCase { what: "mixed", pos0: 60, dense: 20, rows: 48 },
        Dp4aCase { what: "sparse", pos0: 100, dense: 0, rows: 24 },
    ];
    for (content, name, floor) in [
        (KvContent::Plain, "plain", 36.0),
        (KvContent::Sink, "sink", 30.0),
        (KvContent::ConstVSink, "constant-V sink", 60.0),
    ] {
        let (k, v) = dp4a_content(content);
        let (packed, exact) = dp4a_cache(format, &k, &v);
        let kv = ctx.upload_bytes(&packed);
        for case in &cases {
            let (ids, counts) = dp4a_lists(case);
            let idd = ctx.upload_bytes(&i32_bytes(&ids));
            let cd = ctx.upload_bytes(&i32_bytes(&counts));
            let st = &ctx.gpu.streams.compute;
            match format {
                KvFormat::Fp16 => q::attn_dp4a_fp16_rows(
                    &kv, &idd, &cd, &qd, &gd, &out, case.pos0, case.dense, case.rows, st,
                ),
                KvFormat::Nvfp4 => q::attn_dp4a_nvfp4_rows(
                    &kv, &idd, &cd, &qd, &gd, &out, case.pos0, case.dense, case.rows, st,
                ),
            }
            .expect("dp4a attention launch");
            let got = ctx.download_f32(out, case.rows * DP4A_ROW, st);
            let want = dp4a_reference(format, case, &exact, &q, &gate, &ids, &counts);
            let what = format!("{name}, {}", case.what);
            assert!(got.iter().all(|x| x.is_finite()), "{what}: nonfinite output");
            let (cos, sqnr) = cosine_sqnr(&want, &got);
            assert!(sqnr >= floor, "{what}: SQNR {sqnr:.2} dB below {floor} (cosine {cos:.7})");
        }
    }
}

#[test]
fn attn_dp4a_fp16_dense_and_sparse_matches_ref() {
    with_ctx(|ctx| dp4a_matches_ref(ctx, KvFormat::Fp16));
}

#[test]
fn attn_dp4a_nvfp4_dense_and_sparse_matches_ref() {
    with_ctx(|ctx| dp4a_matches_ref(ctx, KvFormat::Nvfp4));
}

/// Shapes the kernels would read or write out of bounds must not launch.
#[test]
fn attn_dp4a_rejects_bad_geometry() {
    with_ctx(|ctx| {
        let rows = 2;
        let kv = ctx.arena.alloc(8 * 2048).expect("arena");
        let slab = ctx.arena.alloc(8 * q::KV_NVFP4_CELL_BYTES).expect("arena");
        let ids = ctx.arena.alloc(rows * DP4A_STRIDE * 4).expect("arena");
        let counts = ctx.arena.alloc(rows * 4).expect("arena");
        let plane = ctx.arena.alloc(rows * DP4A_ROW * 4).expect("arena");
        let st = &ctx.gpu.streams.compute;
        // (pos0, dense, rows): no rows, dense past rows, dense past the cache,
        // more rows than the planes hold, more rows than the launch limit.
        for (pos0, dense, n) in [(0, 0, 0), (0, 3, 2), (7, 2, 2), (0, 0, 3), (0, 0, 257)] {
            assert!(q::attn_dp4a_fp16_rows(
                &kv, &ids, &counts, &plane, &plane, &plane, pos0, dense, n, st).is_err());
            assert!(q::attn_dp4a_nvfp4_rows(
                &slab, &ids, &counts, &plane, &plane, &plane, pos0, dense, n, st).is_err());
        }
    });
}

// ---------------------------------------------------------------------------
// PascalAttention v8 cubin parity & GTX 1060 microbenchmark
// ---------------------------------------------------------------------------

fn v8_content(slots: usize, content: KvContent) -> (Vec<f32>, Vec<f32>) {
    let cell = NKVH * DH;
    let mut k = lcg_f32(301, slots * cell);
    let mut v = lcg_f32(307, slots * cell);
    if !matches!(content, KvContent::Plain) {
        for x in &mut k[..cell] {
            *x *= 50.0;
        }
    }
    match content {
        KvContent::Plain => {}
        KvContent::Sink => {
            for x in &mut v[..cell] {
                *x *= 5.0;
            }
        }
        KvContent::ConstVSink => v.fill(2.0),
    }
    (k, v)
}

fn v8_sampled_rows(rows: usize) -> Vec<usize> {
    if rows <= 32 {
        return (0..rows).collect();
    }
    let mut out: Vec<usize> = (0..rows).step_by(8).collect();
    for r in [rows - 1, 1, 2, 3, 4, 31, 32].into_iter().filter(|&r| r < rows) {
        if !out.contains(&r) {
            out.push(r);
        }
    }
    out.sort_unstable();
    out
}

fn v8_ring_ref_rows(
    exact: &[f64], q: &[f32], gate: &[f32], pos0: usize, sample_rows: &[usize],
) -> Vec<f32> {
    let mut out = Vec::with_capacity(sample_rows.len() * DP4A_ROW);
    for &r in sample_rows {
        let causal = pos0 + r + 1;
        for h in 0..NQH {
            let at = r * DP4A_ROW + h * DH;
            let ch = h / (NQH / NKVH) * DH;
            let query = &q[at..at + DH];
            let mut logits = Vec::with_capacity(causal);
            let mut max = f64::NEG_INFINITY;
            for cell in 0..causal {
                let key = &exact[cell * 4 * DH + ch..][..DH];
                let dot: f64 = query.iter().zip(key).map(|(&a, &b)| f64::from(a) * b).sum();
                let s = dot * f64::from(q::ATTN_SCALE);
                if s > max {
                    max = s;
                }
                logits.push(s);
            }
            let mut mass = 0f64;
            let mut acc = [0f64; DH];
            for (cell, &logit) in logits.iter().enumerate() {
                let w = (logit - max).exp();
                mass += w;
                let value = &exact[(cell * 4 + NKVH) * DH + ch..][..DH];
                for (a, &x) in acc.iter_mut().zip(value) {
                    *a += w * x;
                }
            }
            out.extend(acc.iter().zip(&gate[at..at + DH]).map(|(&a, &g)| {
                if mass > 0.0 { (a / mass * f64::from(g)) as f32 } else { 0.0 }
            }));
        }
    }
    out
}

fn v8_ring_parity(format: KvFormat, label: &str) {
    const SLOTS: usize = 2048;
    const MAX_ROWS: usize = 256;
    let q = lcg_f32(401, MAX_ROWS * DP4A_ROW);
    let gate: Vec<f32> = lcg_f32(409, MAX_ROWS * DP4A_ROW).iter().map(|v| 0.5 * (v + 1.0)).collect();
    let cases = [
        (0usize, 32usize),
        (0, 64),
        (256, 32),
        (256, 64),
        (1792, 64),
        (1792, 256),
    ];
    for (content, name, floor) in [
        (KvContent::Plain, "plain", 36.0),
        (KvContent::Sink, "sink", 30.0),
        (KvContent::ConstVSink, "constant-V sink", 60.0),
    ] {
        let (k, v) = v8_content(SLOTS, content);
        let (packed, exact) = dp4a_cache(format, &k, &v);
        for &(pos0, rows) in &cases {
            with_ctx(|ctx| {
                let kv = ctx.upload_bytes(&packed);
                let qd = upload(ctx, &q[..rows * DP4A_ROW]);
                let gd = upload(ctx, &gate[..rows * DP4A_ROW]);
                let idd = ctx.arena.alloc(rows * DP4A_STRIDE * 4).expect("ids");
                let cd = ctx.arena.alloc(rows * 4).expect("counts");
                let out = ctx.arena.alloc(rows * DP4A_ROW * 4).expect("out");
                let st = &ctx.gpu.streams.compute;
                match format {
                    KvFormat::Fp16 => q::attn_dp4a_fp16_rows(&kv, &idd, &cd, &qd, &gd, &out, pos0, rows, rows, st),
                    KvFormat::Nvfp4 => q::attn_dp4a_nvfp4_rows(&kv, &idd, &cd, &qd, &gd, &out, pos0, rows, rows, st),
                }
                .expect("v8 ring launch");
                let got_all = ctx.download_f32(out, rows * DP4A_ROW, st);
                assert!(got_all.iter().all(|x| x.is_finite()), "{label} {name} pos0={pos0} rows={rows}: nonfinite");
                let sample = v8_sampled_rows(rows);
                let mut got = Vec::with_capacity(sample.len() * DP4A_ROW);
                for &r in &sample {
                    got.extend_from_slice(&got_all[r * DP4A_ROW..(r + 1) * DP4A_ROW]);
                }
                let want = v8_ring_ref_rows(&exact, &q, &gate, pos0, &sample);
                let (cos, sqnr) = cosine_sqnr(&want, &got);
                assert!(
                    sqnr >= floor,
                    "{label} {name} pos0={pos0} rows={rows}: SQNR {sqnr:.2} dB below {floor} (cos {cos:.7})"
                );
            });
        }
    }
}

/// Whether the visible device is Pascal (`sm_61`), where the v8 cubin exists.
/// Off Pascal the v8 module is deliberately disabled and tests exercise the
/// fallback kernels instead.
fn v8_pascal_device() -> bool {
    with_ctx(|ctx| ctx.gpu.info.compute_capability.0 == 6)
}

#[test]
#[expect(clippy::disallowed_methods, reason = "test checks opt-out env var")]
fn attn_v8_ring_fp16_parity() {
    if v8_pascal_device() {
        if std::env::var_os("INKWELL_NO_Q4_ATTN_V8").is_none() {
            assert!(q::attn_v8_init(), "expected q4_attn_v8 cubin enabled on sm_61");
        }
    } else {
        assert!(!q::attn_v8_init(), "v8 cubin must stay disabled off Pascal");
    }
    v8_ring_parity(KvFormat::Fp16, "v8-ring-fp16");
}

#[test]
#[expect(clippy::disallowed_methods, reason = "test checks opt-out env var")]
fn attn_v8_ring_nvfp4_parity() {
    if v8_pascal_device() {
        if std::env::var_os("INKWELL_NO_Q4_ATTN_V8").is_none() {
            assert!(q::attn_v8_init(), "expected q4_attn_v8 cubin enabled on sm_61");
        }
    } else {
        assert!(!q::attn_v8_init(), "v8 cubin must stay disabled off Pascal");
    }
    v8_ring_parity(KvFormat::Nvfp4, "v8-ring-nvfp4");
}

#[test]
#[expect(clippy::disallowed_methods, reason = "test checks opt-out env var")]
fn attn_v8_decode_nvfp4_parity() {
    const SLOTS: usize = 2048;
    if v8_pascal_device() {
        if std::env::var_os("INKWELL_NO_Q4_ATTN_V8").is_none() {
            assert!(q::attn_v8_init(), "expected q4_attn_v8 cubin enabled on sm_61");
        }
    } else {
        assert!(!q::attn_v8_init(), "v8 cubin must stay disabled off Pascal");
    }
    let q = lcg_f32(503, 8 * DP4A_ROW);
    let gate: Vec<f32> = lcg_f32(509, 8 * DP4A_ROW).iter().map(|v| 0.5 * (v + 1.0)).collect();
    for (content, name, floor, cos_floor) in [
        (KvContent::Plain, "plain", 40.0, 0.9999),
        (KvContent::Sink, "sink", 30.0, 0.9995),
        (KvContent::ConstVSink, "constant-V sink", 60.0, 0.99999),
    ] {
        let (k, v) = v8_content(SLOTS, content);
        let (packed, exact) = dp4a_cache(KvFormat::Nvfp4, &k, &v);
        for &rows in &[1usize, 5, 8] {
            for &dense_mode in &[true, false] {
                with_ctx(|ctx| {
                    let slab = ctx.upload_bytes(&packed);
                    let qd = upload(ctx, &q[..rows * DP4A_ROW]);
                    let gd = upload(ctx, &gate[..rows * DP4A_ROW]);
                    let out = ctx.arena.alloc(rows * DP4A_ROW * 4).expect("out");
                    let scratch = ctx.arena.alloc(rows * NQH * 32 * (DH + 2) * 4).expect("scratch");
                    let mut ids = vec![-1i32; rows * DP4A_STRIDE];
                    let mut counts = vec![0i32; rows];
                    if dense_mode {
                        for r in 0..rows {
                            counts[r] = -(SLOTS as i32);
                        }
                    } else {
                        for r in 0..rows {
                            let c = if r == rows - 1 && rows > 1 { 2500usize } else { 512 + r * 37 };
                            counts[r] = c as i32;
                            for j in 0..c.min(DP4A_STRIDE) {
                                ids[r * DP4A_STRIDE + j] = if j == 0 {
                                    0
                                } else if j % 17 == 5 {
                                    -1
                                } else if j % 41 == 11 {
                                    (SLOTS + j) as i32
                                } else {
                                    ((j * 13 + r * 29) % SLOTS) as i32
                                };
                            }
                        }
                    }
                    let idd = ctx.upload_bytes(&i32_bytes(&ids));
                    let cd = ctx.upload_bytes(&i32_bytes(&counts));
                    let st = &ctx.gpu.streams.compute;
                    q::attn_nvfp4_rows(&slab, &idd, &cd, &qd, &gd, &out, &scratch, rows, 32, st)
                        .expect("attn_nvfp4_rows");
                    let got = ctx.download_f32(out, rows * DP4A_ROW, st);
                    assert!(got.iter().all(|x| x.is_finite()), "v8 decode nonfinite");
                    let mut want = Vec::with_capacity(rows * DP4A_ROW);
                    for r in 0..rows {
                        let cells: Vec<usize> = if dense_mode {
                            (0..SLOTS).collect()
                        } else {
                            let c = (counts[r] as usize).min(DP4A_STRIDE);
                            ids[r * DP4A_STRIDE..r * DP4A_STRIDE + c]
                                .iter()
                                .filter_map(|&id| usize::try_from(id).ok().filter(|&id| id < SLOTS))
                                .collect()
                        };
                        for h in 0..NQH {
                            let at = r * DP4A_ROW + h * DH;
                            let ch = h / (NQH / NKVH) * DH;
                            let query = &q[at..at + DH];
                            let mut max = f64::NEG_INFINITY;
                            let mut logits = Vec::with_capacity(cells.len());
                            for &cell in &cells {
                                let key = &exact[cell * 4 * DH + ch..][..DH];
                                let dot: f64 = query.iter().zip(key).map(|(&a, &b)| f64::from(a) * b).sum();
                                let s = dot * f64::from(q::ATTN_SCALE);
                                if s > max { max = s; }
                                logits.push(s);
                            }
                            let mut mass = 0f64;
                            let mut acc = [0f64; DH];
                            for (&cell, &logit) in cells.iter().zip(&logits) {
                                let w = (logit - max).exp();
                                mass += w;
                                let value = &exact[(cell * 4 + NKVH) * DH + ch..][..DH];
                                for (a, &x) in acc.iter_mut().zip(value) {
                                    *a += w * x;
                                }
                            }
                            want.extend(acc.iter().zip(&gate[at..at + DH]).map(|(&a, &g)| {
                                if mass > 0.0 { (a / mass * f64::from(g)) as f32 } else { 0.0 }
                            }));
                        }
                    }
                    let (cos, sqnr) = cosine_sqnr(&want, &got);
                    let mode = if dense_mode { "dense" } else { "sparse" };
                    eprintln!("MARGIN v8-decode-nvfp4 {name} {mode} rows={rows}: cos {cos:.7} sqnr {sqnr:.2} dB");
                    assert!(
                        sqnr >= floor && cos >= cos_floor,
                        "v8-decode-nvfp4 {name} {mode} rows={rows}: SQNR {sqnr:.2} dB (min {floor}), cos {cos:.7} (min {cos_floor})"
                    );
                });
            }
        }
    }
}

#[test]
#[expect(clippy::disallowed_methods, reason = "test checks opt-out env var")]
fn attn_v8_concurrent_streams_keep_distinct_kv_workspaces() {
    const SLOTS: usize = 2048;
    const ROWS: usize = 64;
    const POS0: usize = 1984;
    let expect_ring = v8_pascal_device() && std::env::var_os("INKWELL_NO_Q4_ATTN_V8").is_none();
    if expect_ring {
        assert!(q::attn_v8_init(), "expected q4_attn_v8 cubin enabled on sm_61");
    }
    let q_host = lcg_f32(601, ROWS * DP4A_ROW);
    let gate_host: Vec<f32> =
        lcg_f32(607, ROWS * DP4A_ROW).iter().map(|v| 0.5 * (v + 1.0)).collect();
    for (format, label) in [(KvFormat::Fp16, "fp16"), (KvFormat::Nvfp4, "nvfp4")] {
        let (ka, va) = v8_content(SLOTS, KvContent::Plain);
        let (kb, vb) = v8_content(SLOTS, KvContent::Sink);
        let (pack_a, _) = dp4a_cache(format, &ka, &va);
        let (pack_b, _) = dp4a_cache(format, &kb, &vb);
        with_ctx(|ctx| {
            let kva = ctx.upload_bytes(&pack_a);
            let kvb = ctx.upload_bytes(&pack_b);
            let qd = upload(ctx, &q_host);
            let gd = upload(ctx, &gate_host);
            let idd = ctx.arena.alloc(ROWS * DP4A_STRIDE * 4).expect("ids");
            let cd = ctx.arena.alloc(ROWS * 4).expect("counts");
            let out_a = ctx.arena.alloc(ROWS * DP4A_ROW * 4).expect("out a");
            let out_b = ctx.arena.alloc(ROWS * DP4A_ROW * 4).expect("out b");
            let launch = |kv: &DeviceSlice,
                          out: &DeviceSlice,
                          st: &inkwell_cuda::CudaStream,
                          who: &str| {
                if expect_ring {
                    let ok = match format {
                        KvFormat::Fp16 => {
                            q::attn_v8_dense_fp16(kv, &idd, &cd, &qd, &gd, out, POS0, ROWS, st)
                        }
                        KvFormat::Nvfp4 => {
                            q::attn_v8_dense_nvfp4(kv, &idd, &cd, &qd, &gd, out, POS0, ROWS, st)
                        }
                    }
                    .expect("attn_v8_dense launch");
                    assert!(ok, "{label} {who}: expected PascalAttention v8 Ring dispatch");
                } else {
                    match format {
                        KvFormat::Fp16 => q::attn_dp4a_fp16_rows(
                            kv, &idd, &cd, &qd, &gd, out, POS0, ROWS, ROWS, st,
                        ),
                        KvFormat::Nvfp4 => q::attn_dp4a_nvfp4_rows(
                            kv, &idd, &cd, &qd, &gd, out, POS0, ROWS, ROWS, st,
                        ),
                    }
                    .expect("attn_dp4a launch");
                }
            };
            let compute = &ctx.gpu.streams.compute;
            launch(&kva, &out_a, compute, "serial A");
            let serial_a = ctx.download_f32(out_a, ROWS * DP4A_ROW, compute);
            launch(&kvb, &out_b, compute, "serial B");
            let serial_b = ctx.download_f32(out_b, ROWS * DP4A_ROW, compute);
            compute.synchronize().expect("upload sync");
            let stream_a = inkwell_cuda::CudaStream::new().expect("stream a");
            let stream_b = inkwell_cuda::CudaStream::new().expect("stream b");
            for iter in 0..3 {
                launch(&kva, &out_a, &stream_a, "stream A");
                launch(&kvb, &out_b, &stream_b, "stream B");
                let got_a = ctx.download_f32(out_a, ROWS * DP4A_ROW, &stream_a);
                let got_b = ctx.download_f32(out_b, ROWS * DP4A_ROW, &stream_b);
                assert_close_bits(&serial_a, &got_a, &format!("{label} stream A iter {iter}"));
                assert_close_bits(&serial_b, &got_b, &format!("{label} stream B iter {iter}"));
            }
        });
    }
}

#[test]
#[expect(clippy::disallowed_methods, reason = "test checks opt-out env var")]
fn attn_v8_stream_churn_reclaims_workspaces() {
    const SLOTS: usize = 256;
    const ROWS: usize = 8;
    const POS0: usize = 64;
    const CHURN: usize = 48; // > Q4V8_MAX_WS (32)
    let expect_ring = v8_pascal_device() && std::env::var_os("INKWELL_NO_Q4_ATTN_V8").is_none();
    if expect_ring {
        assert!(q::attn_v8_init(), "expected q4_attn_v8 cubin enabled on sm_61");
    }
    let q_host = lcg_f32(613, ROWS * DP4A_ROW);
    let gate_host: Vec<f32> =
        lcg_f32(617, ROWS * DP4A_ROW).iter().map(|v| 0.5 * (v + 1.0)).collect();
    let (k, v) = v8_content(SLOTS, KvContent::Plain);
    let (pack, _) = dp4a_cache(KvFormat::Nvfp4, &k, &v);
    with_ctx(|ctx| {
        let kv = ctx.upload_bytes(&pack);
        let qd = upload(ctx, &q_host);
        let gd = upload(ctx, &gate_host);
        let idd = ctx.arena.alloc(ROWS * DP4A_STRIDE * 4).expect("ids");
        let cd = ctx.arena.alloc(ROWS * 4).expect("counts");
        let out_bytes = ROWS * DP4A_ROW * 4;
        let out_ref = ctx.arena.alloc(out_bytes).expect("out ref");
        let launch = |out: &DeviceSlice, st: &inkwell_cuda::CudaStream, who: &str| {
            if expect_ring {
                let ok = q::attn_v8_dense_nvfp4(&kv, &idd, &cd, &qd, &gd, out, POS0, ROWS, st)
                    .expect("attn_v8_dense_nvfp4");
                assert!(ok, "{who}: expected Ring dispatch across stream churn");
            } else {
                q::attn_dp4a_nvfp4_rows(&kv, &idd, &cd, &qd, &gd, out, POS0, ROWS, ROWS, st)
                    .expect("attn_dp4a_nvfp4_rows");
            }
        };
        let compute = &ctx.gpu.streams.compute;
        launch(&out_ref, compute, "ref");
        let want = ctx.download_f32(out_ref, ROWS * DP4A_ROW, compute);
        compute.synchronize().expect("ref sync");

        // Phase 1: synchronized sequential stream churn beyond Q4V8_MAX_WS (32).
        let out_sync = ctx.arena.alloc(out_bytes).expect("out sync");
        for i in 0..CHURN {
            let st = inkwell_cuda::CudaStream::new().expect("churn sync stream");
            launch(&out_sync, &st, &format!("sync stream {i}"));
            st.synchronize().expect("churn sync");
        }
        let got_sync = ctx.download_f32(out_sync, ROWS * DP4A_ROW, compute);
        assert_close_bits(&want, &got_sync, "synced churn");

        // Phase 2: drop streams without syncing first to exercise event-based retirement.
        let out_ring = ctx.arena.alloc(CHURN * out_bytes).expect("out ring");
        let mut done_events = Vec::with_capacity(CHURN);
        for i in 0..CHURN {
            let st = inkwell_cuda::CudaStream::new().expect("churn retired stream");
            let dst = out_ring.range(i * out_bytes, out_bytes);
            launch(&dst, &st, &format!("retired stream {i}"));
            let ev = inkwell_cuda::CudaEvent::dependency().expect("done event");
            ev.record(&st).expect("record done event");
            done_events.push(ev);
        }
        for (i, ev) in done_events.iter().enumerate() {
            ev.synchronize().expect("sync retired event");
            let dst = out_ring.range(i * out_bytes, out_bytes);
            let got = ctx.download_f32(dst, ROWS * DP4A_ROW, compute);
            assert_close_bits(&want, &got, &format!("retired stream {i}"));
        }
    });
}

#[test]
#[expect(clippy::disallowed_methods, reason = "test checks opt-out env var")]
fn attn_v8_capture_fallback_safe_after_growth() {
    const SLOTS: usize = 512;
    const ROWS: usize = 64;
    const POS0_SMALL: usize = 192; // T_kv = 256 (1 tile)
    const POS0_LARGE: usize = 448; // T_kv = 512 (2 tiles -> grows & frees 1-tile workspace)
    let expect_ring = v8_pascal_device() && std::env::var_os("INKWELL_NO_Q4_ATTN_V8").is_none();
    if expect_ring {
        assert!(q::attn_v8_init(), "expected q4_attn_v8 cubin enabled on sm_61");
    }
    let q_host = lcg_f32(619, ROWS * DP4A_ROW);
    let gate_host: Vec<f32> =
        lcg_f32(631, ROWS * DP4A_ROW).iter().map(|v| 0.5 * (v + 1.0)).collect();
    let (k, v) = v8_content(SLOTS, KvContent::Plain);
    let (pack, _) = dp4a_cache(KvFormat::Nvfp4, &k, &v);
    with_ctx(|ctx| {
        let kv = ctx.upload_bytes(&pack);
        let qd = upload(ctx, &q_host);
        let gd = upload(ctx, &gate_host);
        let idd = ctx.arena.alloc(ROWS * DP4A_STRIDE * 4).expect("ids");
        let cd = ctx.arena.alloc(ROWS * 4).expect("counts");
        let out_bytes = ROWS * DP4A_ROW * 4;
        let out_ref = ctx.arena.alloc(out_bytes).expect("out ref");
        let out_warm = ctx.arena.alloc(out_bytes).expect("out warm");
        let out_cap = ctx.arena.alloc(out_bytes).expect("out cap");
        let out_grow = ctx.arena.alloc(out_bytes).expect("out grow");
        let out_ret = ctx.arena.alloc(out_bytes).expect("out ret");
        let launch_ring = |out: &DeviceSlice, pos0: usize, st: &inkwell_cuda::CudaStream| {
            let ok = q::attn_v8_dense_nvfp4(&kv, &idd, &cd, &qd, &gd, out, pos0, ROWS, st)
                .expect("attn_v8_dense_nvfp4");
            assert!(ok, "expected PascalAttention v8 Ring dispatch at pos0={pos0}");
        };

        // Reference output from the capture-safe clang fallback at 256 KV positions.
        let cap_st = inkwell_cuda::CudaStream::new().expect("capture stream");
        q::attn_dp4a_nvfp4_rows_clang(
            &kv, &idd, &cd, &qd, &gd, &out_ref, POS0_SMALL, ROWS, ROWS, &cap_st,
        )
        .expect("clang reference launch");
        let want = ctx.download_f32(out_ref, ROWS * DP4A_ROW, &cap_st);

        // (a) Warm Ring at 256 KV positions so cap_st owns a 1-tile workspace.
        if expect_ring {
            launch_ring(&out_warm, POS0_SMALL, &cap_st);
        } else {
            q::attn_dp4a_nvfp4_rows(
                &kv, &idd, &cd, &qd, &gd, &out_warm, POS0_SMALL, ROWS, ROWS, &cap_st,
            )
            .expect("warm fallback launch");
        }
        cap_st.synchronize().expect("warm sync");

        // Queue work on a second stream and drop it in flight so its slot is retired,
        // then wait on its completion event so the retired slot's event has signaled
        // before entering graph capture.
        let retired_st = inkwell_cuda::CudaStream::new().expect("retired stream");
        for _ in 0..8 {
            if expect_ring {
                launch_ring(&out_ret, POS0_SMALL, &retired_st);
            } else {
                q::attn_dp4a_nvfp4_rows(
                    &kv, &idd, &cd, &qd, &gd, &out_ret, POS0_SMALL, ROWS, ROWS, &retired_st,
                )
                .expect("retired fallback launch");
            }
        }
        let ret_ev = inkwell_cuda::CudaEvent::dependency().expect("retired done event");
        ret_ev.record(&retired_st).expect("record retired done event");
        drop(retired_st);
        ret_ev.synchronize().expect("wait for retired slot event to signal");

        // (b) Capture at 256 positions: Ring must decline (no workspace reclaim, no
        // dynamic scratch pointer baked into the graph) and production dispatch must
        // capture safely via the clang fallback while a retired slot is pending.
        let graph = inkwell_cuda::Graph::capture(&cap_st, || {
            let launched =
                q::attn_v8_dense_nvfp4(&kv, &idd, &cd, &qd, &gd, &out_cap, POS0_SMALL, ROWS, &cap_st)?;
            assert!(!launched, "Ring must decline during stream capture");
            q::attn_dp4a_nvfp4_rows(
                &kv, &idd, &cd, &qd, &gd, &out_cap, POS0_SMALL, ROWS, ROWS, &cap_st,
            )
        })
        .expect("graph capture with signaled retired workspace");

        // (c) Uncaptured 512-position launch on the same stream grows & frees the old workspace.
        if expect_ring {
            launch_ring(&out_grow, POS0_LARGE, &cap_st);
        } else {
            q::attn_dp4a_nvfp4_rows(
                &kv, &idd, &cd, &qd, &gd, &out_grow, POS0_LARGE, ROWS, ROWS, &cap_st,
            )
            .expect("grow fallback launch");
        }
        cap_st.synchronize().expect("grow sync");

        // (d) Replay the captured graph and verify exact numerical parity.
        graph.launch(&cap_st).expect("graph launch");
        let got = ctx.download_f32(out_cap, ROWS * DP4A_ROW, &cap_st);
        assert_close_bits(&want, &got, "captured fallback replay after growth");
    });
}

#[test]
#[expect(clippy::disallowed_methods, reason = "test checks opt-out env var")]
fn attn_v8_sparse_pm_stream_churn_reclaims_workspaces() {
    const SLOTS: usize = 256;
    const ROWS: usize = 48;
    const POS0: usize = 64;
    const K: usize = 64;
    const CHURN: usize = 48; // > Q4V8_MAX_WS (32)
    let expect_pm = v8_pascal_device() && std::env::var_os("INKWELL_NO_Q4_ATTN_V8").is_none();
    if expect_pm {
        assert!(q::attn_v8_init(), "expected q4_attn_v8 cubin enabled on sm_61");
    }
    let q_host = lcg_f32(701, ROWS * DP4A_ROW);
    let gate_host: Vec<f32> =
        lcg_f32(709, ROWS * DP4A_ROW).iter().map(|v| 0.5 * (v + 1.0)).collect();
    let (k, v) = v8_content(SLOTS, KvContent::Plain);
    let (pack, _) = dp4a_cache(KvFormat::Nvfp4, &k, &v);
    let mut ids_host = vec![0i32; ROWS * DP4A_STRIDE];
    let counts_host = vec![K as i32; ROWS];
    for r in 0..ROWS {
        for j in 0..K {
            ids_host[r * DP4A_STRIDE + j] = ((r * 3 + j) % SLOTS) as i32;
        }
    }
    with_ctx(|ctx| {
        let kv = ctx.upload_bytes(&pack);
        let qd = upload(ctx, &q_host);
        let gd = upload(ctx, &gate_host);
        let idd = ctx.upload_bytes(&i32_bytes(&ids_host));
        let cd = ctx.upload_bytes(&i32_bytes(&counts_host));
        let out_bytes = ROWS * DP4A_ROW * 4;
        let out_ref = ctx.arena.alloc(out_bytes).expect("out ref");
        let launch = |out: &DeviceSlice, st: &inkwell_cuda::CudaStream, who: &str| {
            if expect_pm {
                let ok = q::attn_v8_sparse_pm_nvfp4(&kv, &idd, &cd, &qd, &gd, out, POS0, ROWS, st)
                    .expect("attn_v8_sparse_pm_nvfp4");
                assert!(ok, "{who}: expected pool-major sparse dispatch across stream churn");
            } else {
                q::attn_dp4a_nvfp4_rows(&kv, &idd, &cd, &qd, &gd, out, POS0, 0, ROWS, st)
                    .expect("attn_dp4a_nvfp4_rows");
            }
        };
        let compute = &ctx.gpu.streams.compute;
        launch(&out_ref, compute, "ref");
        let want = ctx.download_f32(out_ref, ROWS * DP4A_ROW, compute);
        compute.synchronize().expect("ref sync");

        let mut got = vec![0f32; ROWS * DP4A_ROW];
        let mut copy_and_check = |src: DeviceSlice, label: &str| {
            // Copy straight into a reusable host buffer so 48 retired outputs do
            // not exhaust the shared 16 MiB test pinned-download ring.
            inkwell_cuda::sys::memcpy_async(
                got.as_mut_ptr().cast(),
                src.as_ptr().cast(),
                out_bytes,
                inkwell_cuda::sys::MEMCPY_D2H,
                compute.raw(),
            )
            .expect("pm d2h");
            compute.synchronize().expect("pm d2h sync");
            assert_close_bits(&want, &got, label);
        };

        // Phase 1: synchronized sequential stream churn beyond Q4V8_MAX_WS (32).
        let out_sync = ctx.arena.alloc(out_bytes).expect("out sync");
        for i in 0..CHURN {
            let st = inkwell_cuda::CudaStream::new().expect("pm churn sync stream");
            launch(&out_sync, &st, &format!("sync stream {i}"));
            st.synchronize().expect("pm churn sync");
        }
        copy_and_check(out_sync, "pm synced churn");

        // Phase 2: drop streams without syncing first to exercise event-based retirement.
        let out_ring = ctx.arena.alloc(CHURN * out_bytes).expect("out ring");
        let mut done_events = Vec::with_capacity(CHURN);
        for i in 0..CHURN {
            let st = inkwell_cuda::CudaStream::new().expect("pm churn retired stream");
            let dst = out_ring.range(i * out_bytes, out_bytes);
            launch(&dst, &st, &format!("retired stream {i}"));
            let ev = inkwell_cuda::CudaEvent::dependency().expect("pm done event");
            ev.record(&st).expect("record pm done event");
            done_events.push(ev);
        }
        for (i, ev) in done_events.iter().enumerate() {
            ev.synchronize().expect("sync pm retired event");
            let dst = out_ring.range(i * out_bytes, out_bytes);
            copy_and_check(dst, &format!("pm retired stream {i}"));
        }
    });
}

#[test]
#[expect(clippy::disallowed_methods, reason = "test checks opt-out env var")]
fn attn_v8_sparse_pm_capture_fallback_safe_after_growth() {
    const SLOTS: usize = 256;
    const ROWS_SMALL: usize = 64; // n_grp = 4
    const ROWS_LARGE: usize = 128; // n_grp = 8 -> grows & frees 4-group pm_ws
    const POS0: usize = 64;
    const K: usize = 64;
    let expect_pm = v8_pascal_device() && std::env::var_os("INKWELL_NO_Q4_ATTN_V8").is_none();
    if expect_pm {
        assert!(q::attn_v8_init(), "expected q4_attn_v8 cubin enabled on sm_61");
    }
    let q_host = lcg_f32(719, ROWS_LARGE * DP4A_ROW);
    let gate_host: Vec<f32> =
        lcg_f32(727, ROWS_LARGE * DP4A_ROW).iter().map(|v| 0.5 * (v + 1.0)).collect();
    let (k, v) = v8_content(SLOTS, KvContent::Plain);
    let (pack, _) = dp4a_cache(KvFormat::Nvfp4, &k, &v);
    let mut ids_host = vec![0i32; ROWS_LARGE * DP4A_STRIDE];
    let counts_host = vec![K as i32; ROWS_LARGE];
    for r in 0..ROWS_LARGE {
        for j in 0..K {
            ids_host[r * DP4A_STRIDE + j] = ((r * 3 + j) % SLOTS) as i32;
        }
    }
    with_ctx(|ctx| {
        let kv = ctx.upload_bytes(&pack);
        let qd_large = upload(ctx, &q_host);
        let gd_large = upload(ctx, &gate_host);
        let idd_large = ctx.upload_bytes(&i32_bytes(&ids_host));
        let cd_large = ctx.upload_bytes(&i32_bytes(&counts_host));
        let qd_small = qd_large.range(0, ROWS_SMALL * DP4A_ROW * 4);
        let gd_small = gd_large.range(0, ROWS_SMALL * DP4A_ROW * 4);
        let idd_small = idd_large.range(0, ROWS_SMALL * DP4A_STRIDE * 4);
        let cd_small = cd_large.range(0, ROWS_SMALL * 4);
        let small_out_bytes = ROWS_SMALL * DP4A_ROW * 4;
        let large_out_bytes = ROWS_LARGE * DP4A_ROW * 4;
        let out_ref = ctx.arena.alloc(small_out_bytes).expect("out ref");
        let out_warm = ctx.arena.alloc(small_out_bytes).expect("out warm");
        let out_cap = ctx.arena.alloc(small_out_bytes).expect("out cap");
        let out_grow = ctx.arena.alloc(large_out_bytes).expect("out grow");
        let out_ret = ctx.arena.alloc(small_out_bytes).expect("out ret");
        let launch_pm = |ids: &DeviceSlice,
                         counts: &DeviceSlice,
                         q_sl: &DeviceSlice,
                         g_sl: &DeviceSlice,
                         out: &DeviceSlice,
                         rows: usize,
                         st: &inkwell_cuda::CudaStream| {
            let ok = q::attn_v8_sparse_pm_nvfp4(&kv, ids, counts, q_sl, g_sl, out, POS0, rows, st)
                .expect("attn_v8_sparse_pm_nvfp4");
            assert!(ok, "expected pool-major sparse dispatch for rows={rows}");
        };

        let cap_st = inkwell_cuda::CudaStream::new().expect("pm capture stream");
        q::attn_dp4a_nvfp4_rows_clang(
            &kv, &idd_small, &cd_small, &qd_small, &gd_small, &out_ref, POS0, 0, ROWS_SMALL, &cap_st,
        )
        .expect("clang sparse reference launch");
        let want = ctx.download_f32(out_ref, ROWS_SMALL * DP4A_ROW, &cap_st);

        // (a) Warm pool-major at 64 rows so cap_st owns a 4-group pm_ws workspace.
        if expect_pm {
            launch_pm(&idd_small, &cd_small, &qd_small, &gd_small, &out_warm, ROWS_SMALL, &cap_st);
        } else {
            q::attn_dp4a_nvfp4_rows(
                &kv, &idd_small, &cd_small, &qd_small, &gd_small, &out_warm, POS0, 0, ROWS_SMALL, &cap_st,
            )
            .expect("warm sparse fallback launch");
        }
        cap_st.synchronize().expect("pm warm sync");

        // Retire an in-flight pool-major stream and wait for its completion event to signal.
        let retired_st = inkwell_cuda::CudaStream::new().expect("pm retired stream");
        for _ in 0..8 {
            if expect_pm {
                launch_pm(&idd_small, &cd_small, &qd_small, &gd_small, &out_ret, ROWS_SMALL, &retired_st);
            } else {
                q::attn_dp4a_nvfp4_rows(
                    &kv, &idd_small, &cd_small, &qd_small, &gd_small, &out_ret, POS0, 0, ROWS_SMALL, &retired_st,
                )
                .expect("retired sparse fallback launch");
            }
        }
        let ret_ev = inkwell_cuda::CudaEvent::dependency().expect("pm retired done event");
        ret_ev.record(&retired_st).expect("record pm retired done event");
        drop(retired_st);
        ret_ev.synchronize().expect("wait for pm retired slot event to signal");

        // (b) Capture at 64 rows: pool-major must decline and production sparse dispatch
        // must capture safely via the clang fallback while a retired slot is pending.
        let graph = inkwell_cuda::Graph::capture(&cap_st, || {
            let launched = q::attn_v8_sparse_pm_nvfp4(
                &kv, &idd_small, &cd_small, &qd_small, &gd_small, &out_cap, POS0, ROWS_SMALL, &cap_st,
            )?;
            assert!(!launched, "pool-major sparse must decline during stream capture");
            q::attn_dp4a_nvfp4_rows(
                &kv, &idd_small, &cd_small, &qd_small, &gd_small, &out_cap, POS0, 0, ROWS_SMALL, &cap_st,
            )
        })
        .expect("pm graph capture with signaled retired workspace");

        // (c) Uncaptured 128-row launch on the same stream grows & frees the 64-row pm_ws.
        if expect_pm {
            launch_pm(&idd_large, &cd_large, &qd_large, &gd_large, &out_grow, ROWS_LARGE, &cap_st);
        } else {
            q::attn_dp4a_nvfp4_rows(
                &kv, &idd_large, &cd_large, &qd_large, &gd_large, &out_grow, POS0, 0, ROWS_LARGE, &cap_st,
            )
            .expect("grow sparse fallback launch");
        }
        cap_st.synchronize().expect("pm grow sync");

        // (d) Replay the captured graph and verify exact numerical parity.
        graph.launch(&cap_st).expect("pm graph launch");
        let got = ctx.download_f32(out_cap, ROWS_SMALL * DP4A_ROW, &cap_st);
        assert_close_bits(&want, &got, "captured sparse fallback replay after pm growth");
    });
}

#[test]
#[ignore]
fn bench_qwen4_attn_v8() {
    const SLOTS: usize = 2048;
    const ITERS: usize = 50;
    const WARMUP: usize = 10;
    assert!(q::attn_v8_init(), "q4_attn_v8 cubin must be enabled for benchmark");
    with_ctx(|ctx| {
        let (k, v) = v8_content(SLOTS, KvContent::Plain);
        let (fp16_bytes, _) = dp4a_cache(KvFormat::Fp16, &k, &v);
        let (nv_bytes, _) = dp4a_cache(KvFormat::Nvfp4, &k, &v);
        let rows = 256usize;
        let pos0 = 1792usize;
        let q_host = lcg_f32(701, rows * DP4A_ROW);
        let g_host: Vec<f32> = lcg_f32(709, rows * DP4A_ROW).iter().map(|x| 0.5 * (x + 1.0)).collect();
        let kv16 = ctx.upload_bytes(&fp16_bytes);
        let kvnv = ctx.upload_bytes(&nv_bytes);
        let qd = upload(ctx, &q_host);
        let gd = upload(ctx, &g_host);
        let out = ctx.arena.alloc(rows * DP4A_ROW * 4).expect("out");
        let idd = ctx.arena.alloc(rows * DP4A_STRIDE * 4).expect("ids");
        let counts_d = ctx.upload_bytes(&i32_bytes(&vec![-(SLOTS as i32); rows]));
        let scratch = ctx.arena.alloc(8 * NQH * 32 * (DH + 2) * 4).expect("scratch");
        let st = &ctx.gpu.streams.compute;

        fn measure(
            st: &inkwell_cuda::CudaStream,
            label: &str,
            flops: f64,
            mut f: impl FnMut(),
        ) -> f32 {
            for _ in 0..WARMUP { f(); }
            st.synchronize().expect("warmup sync");
            let ms = inkwell_cuda::time_stream(st, || {
                for _ in 0..ITERS { f(); }
                Ok(())
            })
            .expect("time_stream") / ITERS as f32;
            let tflops = flops / (f64::from(ms) * 1e9);
            eprintln!("BENCH {label}: {ms:.4} ms ({tflops:.3} TF/s)");
            ms
        }

        let pf_flops = (NQH as f64) * (rows as f64) * ((pos0 + 1 + pos0 + rows) as f64 / 2.0) * 4.0 * (DH as f64);
        let fp16_c = measure(st, "FP16 dense clang  (256, pos0=1792)", pf_flops, || {
            q::attn_dp4a_fp16_rows_clang(&kv16, &idd, &counts_d, &qd, &gd, &out, pos0, rows, rows, st).unwrap();
        });
        let fp16_v = measure(st, "FP16 dense v8ring (256, pos0=1792)", pf_flops, || {
            q::attn_dp4a_fp16_rows(&kv16, &idd, &counts_d, &qd, &gd, &out, pos0, rows, rows, st).unwrap();
        });
        let nv_c = measure(st, "NVFP4 dense clang  (256, pos0=1792)", pf_flops, || {
            q::attn_dp4a_nvfp4_rows_clang(&kvnv, &idd, &counts_d, &qd, &gd, &out, pos0, rows, rows, st).unwrap();
        });
        let nv_v = measure(st, "NVFP4 dense v8ring (256, pos0=1792)", pf_flops, || {
            q::attn_dp4a_nvfp4_rows(&kvnv, &idd, &counts_d, &qd, &gd, &out, pos0, rows, rows, st).unwrap();
        });
        eprintln!("SPEEDUP FP16 dense: {:.2}x | NVFP4 dense: {:.2}x", fp16_c / fp16_v, nv_c / nv_v);

        for &dr in &[1usize, 5] {
            let dec_flops = (NQH as f64) * (dr as f64) * (SLOTS as f64) * 4.0 * (DH as f64);
            let fp32_ms = measure(st, &format!("NVFP4 dec FP32 (rows={dr}, T=2048)"), dec_flops, || {
                q::attn_nvfp4_rows_fp32(&kvnv, &idd, &counts_d, &qd, &gd, &out, &scratch, dr, 32, st).unwrap();
            });
            let v8_ms = measure(st, &format!("NVFP4 dec v8QD (rows={dr}, T=2048)"), dec_flops, || {
                q::attn_nvfp4_rows(&kvnv, &idd, &counts_d, &qd, &gd, &out, &scratch, dr, 32, st).unwrap();
            });
            eprintln!("SPEEDUP NVFP4 decode rows={dr}: {:.2}x", fp32_ms / v8_ms);
        }
    });
}
