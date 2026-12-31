//! Targeted regressions for the P0/P1 kernel correctness and portability
//! fixes: OOB GEMV tail writes, Inkling pager resolution, non-pairable MoE
//! GEMV dispatch, small-expert MoE routing, the 40-draw device pager, and
//! K=6 dense fused GEMV dispatch.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::type_complexity,
    reason = "test-shape arithmetic is bounded by the test inputs"
)]

mod common;
#[allow(dead_code)]
#[path = "../src/refops.rs"]
mod refops;

use common::{Ctx, assert_parity};
use inkwell_cuda::exl3::{self, DenseGemvBatchArgs, DenseGemvProj, Rate};
use inkwell_cuda::qwen4::{self as q, RouterGate};
use inkwell_cuda::sys::cudaStream_t;

unsafe extern "C" {
    fn inkwell_inkling_moe_gemv_s(
        trel_rows: *const u8,
        xh: *const f32,
        t: *mut f32,
        tk: i32,
        tn: i32,
        rates: *const u8,
        nky: i32,
        n_rows: i32,
        stream: cudaStream_t,
    );
    fn inkwell_inkling_moe_gemv(
        trel_rows: *const u8,
        xh: *const f32,
        t: *mut f32,
        tk: i32,
        tn: i32,
        rates: *const u8,
        nky: i32,
        n_rows: i32,
        np: i32,
        stream: cudaStream_t,
    );
    fn inkwell_exl3_dp_resolve(
        ids: *const u8,
        tag: *mut u8,
        cnt: *mut u8,
        map: *mut u8,
        miss: *mut u8,
        nslots: i32,
        slot_base: i32,
        key_base: i32,
        ring: i32,
        pctl: *mut u8,
        hm: *mut u8,
        stream: cudaStream_t,
    );
    fn inkwell_prefill_router_logits(
        w: *const u8,
        x: *const f32,
        logits: *mut f32,
        c: i32,
        nrows: i32,
        ncols2: i32,
        stream: cudaStream_t,
    );
}

fn xorshift_u16(seed: u64, n: usize) -> Vec<u16> {
    let mut st = seed | 1;
    (0..n)
        .map(|_| {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st as u16
        })
        .collect()
}

fn scales(seed: u64, n: usize) -> Vec<u16> {
    (0..n)
        .map(|i| refops::f64_to_f16(0.5 + ((seed as usize + i) % 13) as f64 * 0.03))
        .collect()
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn maxdiff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "maxdiff length mismatch: {} vs {}", a.len(), b.len());
    let mut best = 0.0f64;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let xf = f64::from(x);
        let yf = f64::from(y);
        assert!(
            xf.is_finite() && yf.is_finite(),
            "non-finite value at index {i}: {x} vs {y}"
        );
        let diff = (xf - yf).abs();
        if diff > best {
            best = diff;
        }
    }
    best
}

#[test]
fn maxdiff_returns_largest_finite_difference() {
    assert_eq!(maxdiff(&[], &[]), 0.0);
    assert!((maxdiff(&[1.0, -2.5, 3.0], &[1.25, -2.0, 2.0]) - 1.0).abs() < 1.0e-12);
}

#[test]
#[should_panic(expected = "non-finite value")]
fn maxdiff_rejects_nan_output() {
    let _ = maxdiff(&[1.0, 2.0], &[f32::NAN, f32::NAN]);
}

#[test]
#[should_panic(expected = "non-finite value")]
fn maxdiff_rejects_infinite_output() {
    let _ = maxdiff(&[1.0], &[f32::INFINITY]);
}

#[test]
#[should_panic(expected = "length mismatch")]
fn maxdiff_rejects_length_mismatch() {
    let _ = maxdiff(&[1.0], &[1.0, 2.0]);
}

fn download_i32(c: &Ctx, d: inkwell_cuda::DeviceSlice, n: usize) -> Vec<i32> {
    c.download_f32(d, n, &c.gpu.streams.compute)
        .into_iter()
        .map(|v| v.to_bits() as i32)
        .collect()
}

fn download_u64(c: &Ctx, d: inkwell_cuda::DeviceSlice, n: usize) -> Vec<u64> {
    let w: Vec<u32> = c
        .download_f32(d, n * 2, &c.gpu.streams.compute)
        .into_iter()
        .map(f32::to_bits)
        .collect();
    (0..n)
        .map(|i| u64::from(w[2 * i]) | (u64::from(w[2 * i + 1]) << 32))
        .collect()
}

fn pointer_row(c: &mut Ctx, d_trel: &inkwell_cuda::DeviceSlice) -> inkwell_cuda::DeviceSlice {
    let p = d_trel.as_const_ptr() as u64;
    c.upload_bytes(&p.to_le_bytes())
}

#[test]
fn exl3_gemv_tail_does_not_write_past_n() {
    common::with_ctx(|c: &mut Ctx| {
        let rate = Rate { ka: 2, halfk: false };
        let (tk, tn) = (8usize, 36usize);
        let (k, n) = (tk * 16, tn * 16);
        let trel = xorshift_u16(0xC1, tk * tn * rate.words() * 2);
        let d_trel = c.upload_bytes(&u16_bytes(&trel));

        let x = refops::lcg_f32(17, k);
        let d_x = c.upload_f32(&x);
        let xh64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let want: Vec<f32> = refops::exl3_gemv_ref(&trel, tk, tn, 2, false, &xh64, true)
            .iter().map(|&v| v as f32).collect();

        // M=1: gemv_s_body<1> launches ceil(tn/8) warps of tile columns; the
        // trailing inactive warps used to write the koff*sx epilogue past n.
        let sentinel = 12345.25f32;
        let d_t = c.upload_f32(&vec![sentinel; n + 64]);
        exl3::gemv_m1(
            &d_trel, &d_x, &d_t, k, n, rate, 1, &c.gpu.streams.compute,
        )
        .expect("gemv_m1");
        let got = c.download_f32(d_t, n + 64, &c.gpu.streams.compute);
        assert!(
            got[n..].iter().all(|&v| v == sentinel),
            "M=1 wrote past n={n}: {:?}",
            &got[n..]
        );
        let md = maxdiff(&want, &got[..n]);
        assert!(md <= 5.0e-4, "M=1 tail maxdiff {md:.3e}");
        assert_parity(&want, &got[..n], "exl3 gemv M=1 tail");

        // M=4: gemv_s_body<4> has the same unguarded epilogue branch.
        let rows = 4usize;
        let mut x4 = vec![0f32; rows * k];
        let mut wants = Vec::with_capacity(rows);
        for r in 0..rows {
            let xr = refops::lcg_f32(100 + r as u64, k);
            x4[r * k..(r + 1) * k].copy_from_slice(&xr);
            let xr64: Vec<f64> = xr.iter().map(|&v| f64::from(v)).collect();
            wants.push(refops::exl3_gemv_ref(&trel, tk, tn, 2, false, &xr64, true)
                .iter().map(|&v| v as f32).collect::<Vec<f32>>());
        }
        let d_x4 = c.upload_f32(&x4);
        let sentinel4 = 54321.5f32;
        let d_t4 = c.upload_f32(&vec![sentinel4; rows * n + 64]);
        exl3::gemv_batched(
            &d_trel, &d_x4, &d_t4, rows, k, n, rate, 1, &c.gpu.streams.compute,
        )
        .expect("gemv_batched");
        let got4 = c.download_f32(d_t4, rows * n + 64, &c.gpu.streams.compute);
        assert!(
            got4[rows * n..].iter().all(|&v| v == sentinel4),
            "M=4 wrote past {rows}*n: {:?}",
            &got4[rows * n..]
        );
        for (r, want_r) in wants.iter().enumerate() {
            let row = &got4[r * n..(r + 1) * n];
            let md = maxdiff(want_r, row);
            assert!(md <= 5.0e-4, "M=4 row {r} maxdiff {md:.3e}");
            assert_parity(want_r, row, &format!("exl3 gemv M=4 tail row {r}"));
        }
    });
}

#[test]
fn inkling_moe_gemv_s_tail_does_not_write_past_n() {
    common::with_ctx(|c: &mut Ctx| {
        let rate = Rate { ka: 2, halfk: false };
        let (tk, tn) = (8usize, 5usize);
        let (k, n) = (tk * 16, tn * 16);
        let trel = xorshift_u16(0xC11, tk * tn * rate.words() * 2);
        let d_trel = c.upload_bytes(&u16_bytes(&trel));
        let d_rows = pointer_row(c, &d_trel);
        let x = refops::lcg_f32(21, k);
        let d_x = c.upload_f32(&x);
        let d_rates = c.upload_bytes(&[2u8, 0u8]);
        let sentinel = 777.125f32;
        let d_t = c.upload_f32(&vec![sentinel; n + 64]);
        unsafe {
            inkwell_inkling_moe_gemv_s(
                d_rows.as_const_ptr(),
                d_x.as_f32(),
                d_t.as_f32(),
                tk as i32,
                tn as i32,
                d_rates.as_const_ptr(),
                1,
                1,
                c.gpu.streams.compute.raw(),
            );
        }
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(d_t, n + 64, &c.gpu.streams.compute);
        assert!(
            got[n..].iter().all(|&v| v == sentinel),
            "inkling moe gemv_s wrote past n={n}: {:?}",
            &got[n..]
        );
        let xh64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let want: Vec<f32> = refops::exl3_gemv_ref(&trel, tk, tn, 2, false, &xh64, true)
            .iter().map(|&v| v as f32).collect();
        let md = maxdiff(&want, &got[..n]);
        assert!(md <= 5.0e-4, "inkling moe gemv_s tail maxdiff {md:.3e}");
        assert_parity(&want, &got[..n], "inkling moe gemv_s tail");
    });
}

#[test]
fn inkling_moe_gemv_non_pairable_rate_uses_pair_path() {
    common::with_ctx(|c: &mut Ctx| {
        // K=6 is non-pairable; the old else branch launched moe_gemv_kernel<true>
        // (single-extraction decode), producing wrong windows.
        let rate = Rate { ka: 6, halfk: false };
        let (tk, tn) = (8usize, 8usize);
        let (k, n) = (tk * 16, tn * 16);
        let trel = xorshift_u16(0xC41, tk * tn * rate.words() * 2);
        let d_trel = c.upload_bytes(&u16_bytes(&trel));
        let d_rows = pointer_row(c, &d_trel);
        let xh = refops::lcg_f32(31, k);
        let d_xh = c.upload_f32(&xh);
        let d_rates = c.upload_bytes(&[6u8, 0u8]);
        let d_t = c.upload_f32(&vec![0f32; n]);
        unsafe {
            inkwell_inkling_moe_gemv(
                d_rows.as_const_ptr(),
                d_xh.as_f32(),
                d_t.as_f32(),
                tk as i32,
                tn as i32,
                d_rates.as_const_ptr(),
                1,
                1,
                1,
                c.gpu.streams.compute.raw(),
            );
        }
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(d_t, n, &c.gpu.streams.compute);
        let xh64: Vec<f64> = xh.iter().map(|&v| f64::from(v)).collect();
        let want: Vec<f32> = refops::exl3_gemv_ref(&trel, tk, tn, 6, false, &xh64, true)
            .iter().map(|&v| v as f32).collect();
        let md = maxdiff(&want, &got);
        assert!(md <= 5.0e-4, "K=6 inkling moe gemv maxdiff {md:.3e}");
        assert_parity(&want, &got, "inkling moe gemv K=6");

        // Pairable K=2 with np=2 still takes the paired decode path and matches.
        let rate2 = Rate { ka: 2, halfk: false };
        let trel2 = xorshift_u16(0xC42, tk * tn * rate2.words() * 2);
        let d_trel2 = c.upload_bytes(&u16_bytes(&trel2));
        let d_rows2 = pointer_row(c, &d_trel2);
        let xh2 = refops::lcg_f32(33, k);
        let d_xh2 = c.upload_f32(&xh2);
        let d_rates2 = c.upload_bytes(&[2u8, 0u8]);
        let d_t2 = c.upload_f32(&vec![0f32; n]);
        unsafe {
            inkwell_inkling_moe_gemv(
                d_rows2.as_const_ptr(),
                d_xh2.as_f32(),
                d_t2.as_f32(),
                tk as i32,
                tn as i32,
                d_rates2.as_const_ptr(),
                1,
                1,
                2,
                c.gpu.streams.compute.raw(),
            );
        }
        c.gpu.streams.compute.synchronize().expect("sync");
        let got2 = c.download_f32(d_t2, n, &c.gpu.streams.compute);
        let xh264: Vec<f64> = xh2.iter().map(|&v| f64::from(v)).collect();
        let want2: Vec<f32> = refops::exl3_gemv_ref(&trel2, tk, tn, 2, false, &xh264, true)
            .iter().map(|&v| v as f32).collect();
        let md2 = maxdiff(&want2, &got2);
        assert!(md2 <= 5.0e-4, "K=2 pair inkling moe gemv maxdiff {md2:.3e}");
        assert_parity(&want2, &got2, "inkling moe gemv K=2 paired");
    });
}

#[test]
fn inkling_dp_resolve_pending_reuse_and_hit_paths() {
    common::with_ctx(|c: &mut Ctx| {
        let ids = [5i32, 9, 5, 9, 2, 7, 2, 8];
        let nslots = 16i32;
        let mut tag0 = vec![-1i32; nslots as usize];
        tag0[6] = 9; // existing valid resident
        let cnt0 = vec![0i32; 16];
        let d_ids = c.upload_bytes(&i32_bytes(&ids));
        let d_tag = c.upload_bytes(&i32_bytes(&tag0));
        let d_cnt = c.upload_bytes(&i32_bytes(&cnt0));
        let d_map = c.upload_bytes(&i32_bytes(&vec![0i32; 16]));
        let d_miss = c.upload_bytes(&i32_bytes(&vec![0i32; 8]));
        let d_pctl = c.upload_bytes(&i32_bytes(&vec![9i32; nslots as usize]));
        let d_hm = c.upload_bytes(&[0u8; 16]);

        unsafe {
            inkwell_exl3_dp_resolve(
                d_ids.as_const_ptr(),
                d_tag.as_ptr(),
                d_cnt.as_ptr(),
                d_map.as_ptr(),
                d_miss.as_ptr(),
                nslots,
                0,
                0,
                0,
                d_pctl.as_ptr(),
                d_hm.as_ptr(),
                c.gpu.streams.compute.raw(),
            );
        }
        c.gpu.streams.compute.synchronize().expect("sync");
        let map_out = download_i32(c, d_map, 16);
        let map = &map_out[..8];
        let miss = &map_out[8..16];
        assert_eq!(map, &[0, 6, -1, 6, 1, 2, -1, 3], "cold map/pending reuse");
        assert_eq!(miss, &[1, 0, 1, 0, 1, 1, 1, 1], "cold miss flags");
        let tag = download_i32(c, d_tag, nslots as usize);
        let mut tag_want = vec![-1i32; nslots as usize];
        tag_want[0] = -7;
        tag_want[1] = -4;
        tag_want[2] = -9;
        tag_want[3] = -10;
        tag_want[6] = 9;
        assert_eq!(tag, tag_want, "tags");
        let cnt = download_i32(c, d_cnt, 16);
        let mut cnt_want = vec![0i32; 16];
        for &e in &ids {
            cnt_want[e as usize] += 1;
        }
        assert_eq!(cnt, cnt_want, "LFU counts");
        let pctl = download_i32(c, d_pctl, nslots as usize);
        let mut pctl_want = vec![9i32; nslots as usize];
        for s in 0..4 {
            pctl_want[s] = 0;
        }
        assert_eq!(pctl, pctl_want, "pending pctl reset");
        let hm = download_u64(c, d_hm, 2);
        assert_eq!(hm, vec![2, 6], "hit/miss counters");

        // Second visit: pending tags for the misses must not allocate new slots;
        // valid hits stay hits, and LFU counts bump once per draw.
        let d_pctl2 = c.upload_bytes(&i32_bytes(&vec![9i32; nslots as usize]));
        let d_map2 = c.upload_bytes(&i32_bytes(&vec![0i32; 16]));
        let d_miss2 = c.upload_bytes(&i32_bytes(&vec![0i32; 8]));
        let d_hm2 = c.upload_bytes(&[0u8; 16]);
        unsafe {
            inkwell_exl3_dp_resolve(
                d_ids.as_const_ptr(),
                d_tag.as_ptr(),
                d_cnt.as_ptr(),
                d_map2.as_ptr(),
                d_miss2.as_ptr(),
                nslots,
                0,
                0,
                0,
                d_pctl2.as_ptr(),
                d_hm2.as_ptr(),
                c.gpu.streams.compute.raw(),
            );
        }
        c.gpu.streams.compute.synchronize().expect("sync");
        let map2 = download_i32(c, d_map2, 16);
        assert_eq!(
            &map2[..8],
            &[-1, 6, -1, 6, -1, -1, -1, -1],
            "pending tags reuse/no duplication"
        );
        assert_eq!(&map2[8..16], &[1, 0, 1, 0, 1, 1, 1, 1], "second miss flags");
        assert_eq!(download_i32(c, d_tag, nslots as usize), tag_want, "tags unchanged");
        let cnt2 = download_i32(c, d_cnt, 16);
        let cnt_want2: Vec<i32> = cnt_want.iter().map(|&v| v * 2).collect();
        assert_eq!(cnt2, cnt_want2, "LFU counts doubled");
        let pctl2 = download_i32(c, d_pctl2, nslots as usize);
        assert_eq!(pctl2, vec![9i32; nslots as usize], "no new pending slot");
        assert_eq!(download_u64(c, d_hm2, 2), vec![2, 6], "second hit/miss counters");
    });
}

#[test]
fn qwen4_moe_route_small_expert_count() {
    common::with_ctx(|c: &mut Ctx| {
        let (n_experts, n_use, rows) = (64usize, 8usize, 3usize);
        for gate_kind in [RouterGate::Softmax, RouterGate::Sigmoid] {
            let logits: Vec<f32> = refops::lcg_f32(0x64 + u64::from(gate_kind == RouterGate::Sigmoid), rows * n_experts)
                .iter()
                .map(|v| v * 6.0)
                .collect();
            let d_logits = c.upload_f32(&logits);
            let d_ids = c.arena.alloc(rows * n_use * 4).expect("ids");
            let d_w = c.arena.alloc(rows * n_use * 4).expect("weights");
            let d_p = c.arena.alloc(rows * n_experts * 4).expect("probs");
            q::moe_route(
                &d_logits,
                &d_ids,
                &d_w,
                n_experts,
                n_use,
                rows,
                gate_kind,
                Some(&d_p),
                &c.gpu.streams.compute,
            )
            .expect("moe_route small");
            let (ref_ids, ref_w, ref_p) =
                refops::qwen4::moe_route(&logits, n_experts, n_use, rows, gate_kind);
            let got_ids = download_i32(c, d_ids, rows * n_use);
            assert_eq!(got_ids, ref_ids, "small-expert route ids for {gate_kind:?}");
            let got_w = c.download_f32(d_w, rows * n_use, &c.gpu.streams.compute);
            assert_parity(&ref_w, &got_w, &format!("small-expert route weights {gate_kind:?}"));
            let got_p = c.download_f32(d_p, rows * n_experts, &c.gpu.streams.compute);
            assert_parity(&ref_p, &got_p, &format!("small-expert route probs {gate_kind:?}"));
        }
    });
}

#[test]
fn qwen4_dp_route_handles_40_draws_and_pending_reuse() {
    common::with_ctx(|c: &mut Ctx| {
        let d = 40usize;
        let nslots = 48usize;
        let n_use = 8usize;
        let mut ids = Vec::with_capacity(d);
        ids.extend([7i32; 8]); // splits into two np=4 items
        ids.extend([3i32; 3]); // np=3
        ids.extend([5i32; 2]); // np=2
        ids.extend([9i32, 10, 11]); // np=1
        ids.extend(20..34); // np=1
        ids.extend(40..50); // np=1, including draws 32..39 beyond the old cap

        // Expected items: dedup in draw order, max 4 pairs per item.
        let mut items: Vec<(i32, Vec<i32>)> = Vec::new();
        for (draw, &e) in ids.iter().enumerate() {
            if let Some((_, pairs)) = items.iter_mut().find(|(ie, p)| *ie == e && p.len() < 4) {
                pairs.push(draw as i32);
            } else {
                items.push((e, vec![draw as i32]));
            }
        }
        let mut positions: Vec<(i32, Vec<i32>)> = Vec::new();
        let mut seg_want = [0i32; 8];
        let mut at = 0usize;
        for np in 1..=4usize {
            let base = at;
            let mut count = 0i32;
            for (e, pairs) in &items {
                if pairs.len() == np {
                    positions.push((*e, pairs.clone()));
                    at += 1;
                    count += 1;
                }
            }
            seg_want[2 * (np - 1)] = base as i32;
            seg_want[2 * (np - 1) + 1] = count;
        }
        assert_eq!(positions.len(), items.len());
        assert!(positions.len() <= nslots);

        let d_ids = c.upload_bytes(&i32_bytes(&ids));
        let d_tag = c.upload_bytes(&i32_bytes(&vec![-1i32; nslots]));
        let d_cnt = c.upload_bytes(&i32_bytes(&vec![0i32; 64]));

        let mut first_slots: Vec<i32> = Vec::new();
        for pass in 0..2 {
            let d_pctl = c.upload_bytes(&i32_bytes(&vec![0i32; nslots]));
            let d_islot = c.upload_bytes(&i32_bytes(&vec![0i32; d]));
            let d_ipairs = c.upload_bytes(&i32_bytes(&vec![0i32; d * 5]));
            let d_inp = c.upload_bytes(&i32_bytes(&vec![0i32; d]));
            let d_iexp = c.upload_bytes(&i32_bytes(&vec![0i32; d]));
            let d_imiss = c.upload_bytes(&i32_bytes(&vec![0i32; d]));
            let d_seg = c.upload_bytes(&i32_bytes(&vec![0i32; 8]));
            q::dp_route(
                &d_ids,
                &d_tag,
                &d_cnt,
                &d_pctl,
                &d_islot,
                &d_ipairs,
                &d_inp,
                &d_iexp,
                &d_imiss,
                &d_seg,
                d,
                n_use,
                nslots,
                0,
                0,
                &c.gpu.streams.compute,
            )
            .expect("dp_route");
            c.gpu.streams.compute.synchronize().expect("sync");

            let seg = download_i32(c, d_seg, 8);
            assert_eq!(seg, seg_want, "seg pass {pass}");
            let inp = download_i32(c, d_inp, d);
            let iexp = download_i32(c, d_iexp, d);
            let imiss = download_i32(c, d_imiss, d);
            let islot = download_i32(c, d_islot, d);
            let ipairs = download_i32(c, d_ipairs, d * 5);

            let mut seen: Vec<i32> = Vec::new();
            let mut expert_slot: std::collections::HashMap<i32, i32> =
                std::collections::HashMap::new();
            let mut slot_expert: std::collections::HashMap<i32, i32> =
                std::collections::HashMap::new();
            for p in 0..positions.len() {
                let (e, pairs) = &positions[p];
                assert_eq!(iexp[p], *e, "iexp pass {pass} pos {p}");
                assert_eq!(inp[p], pairs.len() as i32, "inp pass {pass} pos {p}");
                for j in 0..5usize {
                    let want_pair = pairs.get(j).copied().unwrap_or(-1);
                    assert_eq!(
                        ipairs[p * 5 + j],
                        want_pair,
                        "ipairs pass {pass} pos {p} slot {j}"
                    );
                }
                let first = !seen.contains(e);
                if first {
                    seen.push(*e);
                }
                let want_miss = if pass == 0 && first { 1 } else { 0 };
                assert_eq!(imiss[p], want_miss, "imiss pass {pass} pos {p} expert {e}");
                let slot = islot[p];
                if let Some(&prev) = expert_slot.get(e) {
                    assert_eq!(slot, prev, "same expert reuses one slot pass {pass} e {e}");
                } else {
                    expert_slot.insert(*e, slot);
                    assert!(
                        !slot_expert.contains_key(&slot),
                        "distinct experts share slot {slot} pass {pass}"
                    );
                    slot_expert.insert(slot, *e);
                }
                assert!((0..nslots as i32).contains(&slot), "slot in range");
            }
            if pass == 0 {
                first_slots = islot;
                let tag = download_i32(c, d_tag, nslots);
                for (slot, e) in &slot_expert {
                    assert_eq!(tag[*slot as usize], -e - 2, "pending tag for expert {e}");
                }
                assert_eq!(
                    tag.iter().filter(|&&t| t != -1).count(),
                    slot_expert.len(),
                    "only claimed slots carry pending tags"
                );
            } else {
                assert_eq!(islot, first_slots, "second visit reuses resolved slots");
                let tag = download_i32(c, d_tag, nslots);
                for (slot, e) in &slot_expert {
                    assert_eq!(tag[*slot as usize], -e - 2, "pending tag preserved for expert {e}");
                }
            }
            let cnt = download_i32(c, d_cnt, 64);
            let mut cnt_want = vec![0i32; 64];
            for &e in &ids {
                cnt_want[e as usize] += 1;
            }
            let mult = (pass + 1) as i32;
            for v in &mut cnt_want {
                *v *= mult;
            }
            assert_eq!(cnt, cnt_want, "LFU counts pass {pass}");
        }

        // Wrapper validation rejects the shared-array bounds before launch.
        let d_islot = c.upload_bytes(&i32_bytes(&vec![0i32; d]));
        let d_ipairs = c.upload_bytes(&i32_bytes(&vec![0i32; d * 5]));
        let d_inp = c.upload_bytes(&i32_bytes(&vec![0i32; d]));
        let d_iexp = c.upload_bytes(&i32_bytes(&vec![0i32; d]));
        let d_imiss = c.upload_bytes(&i32_bytes(&vec![0i32; d]));
        let d_seg = c.upload_bytes(&i32_bytes(&vec![0i32; 8]));
        let d_pctl = c.upload_bytes(&i32_bytes(&vec![0i32; nslots]));
        let bad = |d: usize, nslots: usize| {
            q::dp_route(
                &d_ids, &d_tag, &d_cnt, &d_pctl, &d_islot, &d_ipairs, &d_inp, &d_iexp,
                &d_imiss, &d_seg, d, n_use, nslots, 0, 0, &c.gpu.streams.compute,
            )
        };
        assert!(bad(0, nslots).is_err());
        assert!(bad(65, nslots).is_err());
        assert!(bad(d, 0).is_err());
        assert!(bad(d, 2049).is_err());
    });
}

#[test]
fn inkling_prefill_router_logits_tail_and_stride() {
    common::with_ctx(|c: &mut Ctx| {
        let (c_rows, nrows, ncols2) = (2usize, 5usize, 6usize);
        let mut w_bytes = Vec::new();
        let mut w_pairs = Vec::new();
        for r in 0..nrows {
            for col in 0..ncols2 {
                let i = r * ncols2 + col;
                let lo = ((i % 7) as f32 - 2.5) * 0.5;
                let hi = (((i * 3) % 5) as f32 - 1.5) * 0.25;
                let lb = refops::bf16_trunc(lo);
                let hb = refops::bf16_trunc(hi);
                w_pairs.push((lb, hb));
                let u = u32::from(lb) | (u32::from(hb) << 16);
                w_bytes.extend_from_slice(&u.to_le_bytes());
            }
        }
        let x: Vec<f32> = (0..c_rows * ncols2 * 2)
            .map(|i| ((i * 7 % 9) as f32 - 4.0) * 0.25)
            .collect();
        let d_w = c.upload_bytes(&w_bytes);
        let d_x = c.upload_f32(&x);
        let d_logits = c.upload_f32(&vec![-999.0; c_rows * nrows]);
        unsafe {
            inkwell_prefill_router_logits(
                d_w.as_const_ptr(),
                d_x.as_f32(),
                d_logits.as_f32(),
                c_rows as i32,
                nrows as i32,
                ncols2 as i32,
                c.gpu.streams.compute.raw(),
            );
        }
        c.gpu.streams.compute.synchronize().expect("sync");
        let got = c.download_f32(d_logits, c_rows * nrows, &c.gpu.streams.compute);
        for t in 0..c_rows {
            for r in 0..nrows {
                let mut want = 0.0f64;
                for col in 0..ncols2 {
                    let (lb, hb) = w_pairs[r * ncols2 + col];
                    let lo = f64::from(f32::from_bits(u32::from(lb) << 16));
                    let hi = f64::from(f32::from_bits(u32::from(hb) << 16));
                    let xoff = (t * ncols2 + col) * 2;
                    want += lo * f64::from(x[xoff]) + hi * f64::from(x[xoff + 1]);
                }
                let gotv = f64::from(got[t * nrows + r]);
                assert!(
                    (want - gotv).abs() <= 1.0e-4,
                    "router logits t={t} r={r}: got {gotv} want {want}"
                );
            }
        }
    });
}

#[test]
fn exl3_dense_gemv_k6_rate() {
    common::with_ctx(|c: &mut Ctx| {
        let rate = Rate { ka: 6, halfk: false };
        let (tk, tn) = (8usize, 8usize);
        let (k, n) = (tk * 16, tn * 16);
        let trel = xorshift_u16(0x666, tk * tn * rate.words() * 2);
        let suh = scales(11, k);
        let svh = scales(13, n);
        let x = refops::lcg_f32(67, k);
        let d_trel = c.upload_bytes(&u16_bytes(&trel));
        let d_suh = c.upload_bytes(&u16_bytes(&suh));
        let d_svh = c.upload_bytes(&u16_bytes(&svh));
        let d_x = c.upload_f32(&x);
        let d_xh = c.arena.alloc(k * 4).expect("xh");
        exl3::had_in_b(&d_x, &d_suh, &d_xh, k, 1, &c.gpu.streams.compute).expect("had_in_b");

        let d_y = c.arena.alloc(n * 4).expect("y");
        let d_t = c.arena.alloc(n * 4).expect("t");
        let d_ctr = c.upload_bytes(&i32_bytes(&vec![0i32; 16]));
        exl3::dense_gemv_sf_ch2(
            &d_trel, &d_xh, &d_svh, &d_y, &d_t, &d_ctr, k, n, rate, 1, &c.gpu.streams.compute,
        )
        .expect("dense_gemv_sf_ch2 K6");
        let got = c.download_f32(d_y, n, &c.gpu.streams.compute);
        let want = refops::exl3_mul1_reference(&trel, tk, tn, 6, false, &x, &suh, &svh, true);
        let md = maxdiff(&want, &got);
        assert!(md <= 5.0e-4, "dense K=6 maxdiff {md:.3e}");
        assert_parity(&want, &got, "dense_gemv_sf_ch2 K=6");

        // Multi-projection batchf path (module nvcc kernel or its fallback).
        let d_yb = c.arena.alloc(n * 4).expect("yb");
        let d_tb = c.arena.alloc(n * 4).expect("tb");
        let d_ctrb = c.upload_bytes(&i32_bytes(&vec![0i32; 16]));
        let proj = DenseGemvProj {
            trel: d_trel.as_const_ptr().cast::<u32>(),
            xh: d_xh.as_f32(),
            svh: d_svh.as_const_ptr().cast::<u16>(),
            y: d_yb.as_f32(),
            t: d_tb.as_f32(),
            ctr: d_ctrb.as_ptr().cast::<i32>(),
            tk: tk as i32,
            tn: tn as i32,
            ka: 6,
            halfk: 0,
            nky: 1,
            nb: 1,
        };
        let args = DenseGemvBatchArgs::build(&[proj]).expect("batch args");
        exl3::dense_gemv_batchf(&args, &c.gpu.streams.compute).expect("dense_gemv_batchf K6");
        let gotb = c.download_f32(d_yb, n, &c.gpu.streams.compute);
        let mdb = maxdiff(&got, &gotb);
        assert!(mdb <= 1.0e-6, "batchf vs single K=6 maxdiff {mdb:.3e}");
        assert_parity(&want, &gotb, "dense_gemv_batchf K=6");
    });
}
