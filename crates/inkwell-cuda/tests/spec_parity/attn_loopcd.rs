//! Bit-exact parity tests for causal batched attention and LoopCD kernels.

use inkwell_cuda::inkling::{self, spec as sk, AttnStrides, KvFormat, SinkGather, HEAD_DIM};

use crate::common::Ctx;
use crate::helpers::{
    alloc_zero_f32, assert_bits_eq, assert_u16_bits_eq, download_u16, halves, upload_bits,
    upload_i32, SCALE,
};
use crate::refops;

#[test]
fn spec_attn_qkvr_prep_causal_b_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let (hd, nh, hkv, nrel, nmax) = (128usize, 24usize, 8usize, 16usize, 3072usize);
        let ch = hd * hkv;
        let kvcap = 64usize;
        let ystride = 64usize;
        let out_bstride = 5504 + nh * ystride;
        let rel_extent = 32usize;
        let kw = c.upload_f32(&refops::lcg_f32(8001, 4 * ch));
        let vw = c.upload_f32(&refops::lcg_f32(8002, 4 * ch));
        let qw = c.upload_f32(&refops::lcg_f32(8003, nh * hd));
        let rw = c.upload_f32(&refops::lcg_f32(8004, nh * nrel));
        let sink_w = upload_bits(c, &refops::lcg_f32(8005, nh * 2 * 1152).iter().map(|&v| (v.to_bits() >> 16) as u16).collect::<Vec<_>>());
        let rel_bias = upload_bits(c, &refops::lcg_f32(8006, (rel_extent + 1) * 16).iter().map(|&v| (v.to_bits() >> 16) as u16).collect::<Vec<_>>());
        let st0 = refops::lcg_f32(8007, 6 * ch);

        for (is_swa, pos0, swa) in [(false, 12usize, 0usize), (true, 14usize, 16usize)] {
            let bsz = 4usize;
            let proj_d = c.upload_f32(&refops::lcg_f32(8100 + u64::from(is_swa), bsz * 5 * nmax));
            let inp_d = c.upload_f32(&refops::lcg_f32(8200 + u64::from(is_swa), bsz * 2304));
            let dynkv_d = (!is_swa).then(|| c.upload_f32(&refops::lcg_f32(8300, bsz * 64)));
            let taus: Vec<f32> = (0..bsz).map(|b| 1.0 + 0.05 * b as f32).collect();
            let tau_d = (!is_swa).then(|| c.upload_f32(&taus));
            let pos0_d = upload_i32(c, &[pos0 as i32]);
            let nkv0 = if is_swa { (pos0 + 1).min(swa) } else { pos0 + 1 };
            let nkv0_d = upload_i32(c, &[nkv0 as i32]);

            let st_b = c.upload_f32(&st0);
            let st_1 = c.upload_f32(&st0);
            let snap_d = c.arena.alloc((bsz - 1) * 6 * ch * 4).expect("snap");
            let out_b = alloc_zero_f32(c, bsz * out_bstride);
            let out_1 = alloc_zero_f32(c, out_bstride);
            let k_b = c.arena.alloc(hkv * kvcap * hd * 2).expect("k_b");
            let v_b = c.arena.alloc(hkv * kvcap * hd * 2).expect("v_b");
            let k_1 = c.arena.alloc(hkv * kvcap * hd * 2).expect("k_1");
            let v_1 = c.arena.alloc(hkv * kvcap * hd * 2).expect("v_1");
            let kv_scale = if is_swa { 1.0 / 5.0f32.sqrt() } else { 1.0 / 3.0 };
            let sink_b = sk::SinkGatherB {
                w: &sink_w, inp: &inp_d, inp_bstride: 2304, rel_bias: &rel_bias,
                pos0: &pos0_d, nkv0: Some(&nkv0_d), bias_off: 5504, ystride,
                nkv_static: nkv0, ncols2: 1152, mode: if is_swa { 2 } else { 0 },
                swa: swa as i32, rel_extent,
            };
            sk::attn_qkvr_prep_causal_b(
                &proj_d, 5 * nmax, nmax, dynkv_d.as_ref(), 64,
                &kw, &vw, Some(&qw), Some(&rw), tau_d.as_ref(),
                &st_b, Some(&snap_d), 0, ch, &out_b, out_bstride, &pos0_d,
                Some(&k_b), Some(&v_b), kvcap, hd, nh, hkv, nrel,
                kv_scale, 2.0, 2.0, Some(sink_b), bsz, &c.gpu.streams.compute,
            ).expect("attn_qkvr_prep_causal_b");
            c.gpu.streams.compute.synchronize().expect("sync");

            let got_out = c.download_f32(out_b, bsz * out_bstride, &c.gpu.streams.compute);
            let got_snap = c.download_f32(snap_d, (bsz - 1) * 6 * ch, &c.gpu.streams.compute);
            let got_st = c.download_f32(st_b, 6 * ch, &c.gpu.streams.compute);
            let got_k = download_u16(c, k_b, hkv * kvcap * hd);
            let got_v = download_u16(c, v_b, hkv * kvcap * hd);

            for b in 0..bsz {
                let pos_b = pos0 + b;
                let nkv_b = if is_swa { (pos_b + 1).min(swa) } else { pos_b + 1 };
                let pb_d = upload_i32(c, &[pos_b as i32]);
                let nb_d = upload_i32(c, &[nkv_b as i32]);
                let dyn_1 = dynkv_d.as_ref().map(|d| d.range(b * 64 * 4, 64 * 4));
                let tau_1 = tau_d.as_ref().map(|d| d.range(b * 4, 4));
                let inp_1 = inp_d.range(b * 2304 * 4, 2304 * 4);
                let proj_1 = proj_d.range(b * 5 * nmax * 4, 5 * nmax * 4);
                let sink_1 = SinkGather {
                    w: Some(&sink_w), inp: Some(&inp_1), rel_bias: Some(&rel_bias),
                    pos: Some(&pb_d), dnkv: Some(&nb_d), bias_off: 5504, ystride,
                    nkv_static: nkv_b, ncols2: 1152, mode: if is_swa { 2 } else { 0 },
                    swa: swa as i32, rel_extent,
                };
                inkling::attn_qkvr_prep(
                    &proj_1, nmax, dyn_1.as_ref(), Some(&kw), Some(&vw), Some(&qw), Some(&rw), tau_1.as_ref(),
                    &st_1, 0, ch, &out_1, &pb_d, Some(&k_1), Some(&v_1), None, kvcap, hd, nh, hkv, nrel,
                    kv_scale, 2.0, 2.0, Some(sink_1), None, &c.gpu.streams.compute,
                ).expect("attn_qkvr_prep");
                c.gpu.streams.compute.synchronize().expect("sync");
                let want_out = c.download_f32(out_1, out_bstride, &c.gpu.streams.compute);
                let want_st = c.download_f32(st_1, 6 * ch, &c.gpu.streams.compute);
                // Compare Q+K+V+R prefix (0..5504) and live bias entries (j < nkv_b) per head.
                assert_bits_eq(
                    &got_out[b * out_bstride..b * out_bstride + 5504],
                    &want_out[..5504],
                    &format!("qkvr_prep swa={is_swa} b={b} qkvr"),
                );
                for h in 0..nh {
                    let off_b = b * out_bstride + 5504 + h * ystride;
                    let off_1 = 5504 + h * ystride;
                    assert_bits_eq(
                        &got_out[off_b..off_b + nkv_b],
                        &want_out[off_1..off_1 + nkv_b],
                        &format!("qkvr_prep swa={is_swa} b={b} bias h={h}"),
                    );
                }
                if b < bsz - 1 {
                    assert_bits_eq(&got_snap[b * 6 * ch..(b + 1) * 6 * ch], &want_st, &format!("qkvr_prep snap swa={is_swa} b={b}"));
                } else {
                    assert_bits_eq(&got_st, &want_st, &format!("qkvr_prep final state swa={is_swa}"));
                }
            }
            let want_k = download_u16(c, k_1, hkv * kvcap * hd);
            let want_v = download_u16(c, v_1, hkv * kvcap * hd);
            for h in 0..hkv {
                let row = (h * kvcap + pos0) * hd;
                assert_u16_bits_eq(&got_k[row..row + bsz * hd], &want_k[row..row + bsz * hd], &format!("qkvr_prep K swa={is_swa} h={h}"));
                assert_u16_bits_eq(&got_v[row..row + bsz * hd], &want_v[row..row + bsz * hd], &format!("qkvr_prep V swa={is_swa} h={h}"));
            }
        }
    });
}

#[test]
fn spec_attn_decode_exact_and_split_causal_b_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let (nh, hkv, cap) = (24usize, 8usize, 64usize);
        let k16 = halves(&refops::lcg_f32(9001, hkv * cap * HEAD_DIM));
        let v16 = halves(&refops::lcg_f32(9002, hkv * cap * HEAD_DIM));
        let kd = upload_bits(c, &k16);
        let vd = upload_bits(c, &v16);
        let mask_d = alloc_zero_f32(c, cap + 8);
        let st = AttnStrides {
            k_s1: 256, k_s2: cap * 256, v_s1: 256, v_s2: cap * 256,
            m_s1: 0, m_s2: 0, q_s2: 128, b_s2: cap,
        };
        for (is_swa, pos0, swa) in [(false, 35usize, 0usize), (true, 14usize, 16usize)] {
            for bsz in [2usize, 3, 4] {
                let nkv0 = if is_swa { (pos0 + 1).min(swa) } else { pos0 + 1 };
                let nkv_max = if is_swa { (pos0 + bsz).min(swa) } else { pos0 + bsz };
                let qd = c.upload_f32(&refops::lcg_f32(9100 + bsz as u64, bsz * nh * HEAD_DIM));
                let bd = c.upload_f32(&refops::lcg_f32(9200 + bsz as u64, bsz * nh * cap));
                let ob_e = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_e");
                let ob_s = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_s");
                let o1 = c.arena.alloc(nh * HEAD_DIM * 4).expect("o1");
                let nchunks = nkv_max.div_ceil(16).max(1);
                let part_b = c.arena.alloc(bsz * inkling::split_partials_len(nh, nchunks) * 4).expect("part_b");
                let part_1 = c.arena.alloc(inkling::split_partials_len(nh, nchunks) * 4).expect("part_1");
                let nkv0_d = upload_i32(c, &[nkv0 as i32]);
                let swa0_d = is_swa.then(|| upload_i32(c, &[pos0 as i32]));
                sk::attn_decode_exact_causal_b(
                    &kd, &vd, &qd, nh * HEAD_DIM, &bd, nh * cap, &mask_d, &ob_e, nh * HEAD_DIM,
                    hkv, nkv0, Some(&nkv0_d), swa0_d.as_ref(), swa, st, SCALE, nkv_max, bsz, &c.gpu.streams.compute,
                ).expect("exact_causal_b");
                sk::attn_decode_split_causal_b(
                    &kd, &vd, &qd, nh * HEAD_DIM, &bd, nh * cap, &mask_d, &part_b, &ob_s, nh * HEAD_DIM,
                    nh, hkv, nkv_max, Some(&nkv0_d), swa0_d.as_ref(), swa, st, 16, SCALE, bsz, &c.gpu.streams.compute,
                ).expect("split_causal_b");
                c.gpu.streams.compute.synchronize().expect("sync");
                let got_e = c.download_f32(ob_e, bsz * nh * HEAD_DIM, &c.gpu.streams.compute);
                let got_s = c.download_f32(ob_s, bsz * nh * HEAD_DIM, &c.gpu.streams.compute);
                for b in 0..bsz {
                    let pos_b = pos0 + b;
                    let nkv_b = if is_swa { (pos_b + 1).min(swa) } else { pos_b + 1 };
                    let row0 = if is_swa { pos_b + 1 - nkv_b } else { 0 };
                    let kv_off = row0 * 256;
                    let kv = kd.range(kv_off, kd.len() - kv_off);
                    let vv = vd.range(kv_off, vd.len() - kv_off);
                    let qb = qd.range(b * nh * HEAD_DIM * 4, nh * HEAD_DIM * 4);
                    let bb = bd.range(b * nh * cap * 4, nh * cap * 4);
                    inkling::attn_decode_exact(&kv, &vv, &qb, &bb, &mask_d, &o1, hkv, nkv_b, None, None, st, SCALE, &c.gpu.streams.compute)
                        .expect("exact");
                    c.gpu.streams.compute.synchronize().expect("sync");
                    let want_e = c.download_f32(o1, nh * HEAD_DIM, &c.gpu.streams.compute);
                    assert_bits_eq(&got_e[b * nh * HEAD_DIM..(b + 1) * nh * HEAD_DIM], &want_e, &format!("exact swa={is_swa} bsz={bsz} b={b}"));
                    inkling::attn_decode_split(&kv, &vv, None, &qb, &bb, &mask_d, &part_1, &o1, nh, hkv, nkv_b, None, None, st, KvFormat::F16, None, 16, SCALE, &c.gpu.streams.compute)
                        .expect("split");
                    c.gpu.streams.compute.synchronize().expect("sync");
                    let want_s = c.download_f32(o1, nh * HEAD_DIM, &c.gpu.streams.compute);
                    assert_bits_eq(&got_s[b * nh * HEAD_DIM..(b + 1) * nh * HEAD_DIM], &want_s, &format!("split swa={is_swa} bsz={bsz} b={b}"));
                }
            }
        }
    });
}

#[test]
fn spec_attn_decode_exact_and_split_causal_b2_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let (nh, hkv, cap) = (24usize, 8usize, 80usize);
        let k16 = halves(&refops::lcg_f32(9301, hkv * cap * HEAD_DIM));
        let v16 = halves(&refops::lcg_f32(9302, hkv * cap * HEAD_DIM));
        let kd = upload_bits(c, &k16);
        let vd = upload_bits(c, &v16);
        let mut mask_h = vec![0.0f32; cap + 8];
        mask_h[3] = -1e30f32;
        mask_h[17] = -1e30f32;
        mask_h[cap] = 0.0f32;
        let mask_d = c.upload_f32(&mask_h);
        let st = AttnStrides {
            k_s1: 256, k_s2: cap * 256, v_s1: 256, v_s2: cap * 256,
            m_s1: 0, m_s2: 0, q_s2: 128, b_s2: cap,
        };
        // Cover: full-attn, SWA pre-saturation, SWA exact transition (pos=14,15,16 for swa=16),
        // SWA post-saturation wraparound, and exact chunk boundary (n_kv=16,32 with chunk=16).
        let cases = [
            (false, 15usize, 0usize, 16usize),
            (false, 31usize, 0usize, 16usize),
            (false, 35usize, 0usize, 16usize),
            (true, 10usize, 16usize, 16usize),
            (true, 14usize, 16usize, 16usize),
            (true, 15usize, 16usize, 16usize),
            (true, 16usize, 16usize, 16usize),
            (true, 37usize, 16usize, 16usize),
            (true, 37usize, 16usize, 7usize),
        ];
        for (is_swa, pos0, swa, chunk_len) in cases {
            for bsz in [2usize, 3, 4] {
                let nkv0 = if is_swa { (pos0 + 1).min(swa) } else { pos0 + 1 };
                let nkv_max = if is_swa { (pos0 + bsz).min(swa) } else { pos0 + bsz };
                let seed = (pos0 as u64) * 100 + bsz as u64 + u64::from(is_swa) * 10_000 + chunk_len as u64;
                let qd = c.upload_f32(&refops::lcg_f32(9400 + seed, bsz * nh * HEAD_DIM));
                let bd = c.upload_f32(&refops::lcg_f32(9500 + seed, bsz * nh * cap));
                let ob_e2 = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_e2");
                let ob_s2 = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_s2");
                let ob_e1 = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_e1");
                let ob_s1 = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_s1");
                let nchunks = nkv_max.div_ceil(chunk_len).max(1);
                let part_2 = c.arena.alloc(bsz * inkling::split_partials_len(nh, nchunks) * 4).expect("part_2");
                let part_1 = c.arena.alloc(bsz * inkling::split_partials_len(nh, nchunks) * 4).expect("part_1");
                let nkv0_d = upload_i32(c, &[nkv0 as i32]);
                let swa0_d = is_swa.then(|| upload_i32(c, &[pos0 as i32]));

                sk::attn_decode_exact_causal_b(
                    &kd, &vd, &qd, nh * HEAD_DIM, &bd, nh * cap, &mask_d, &ob_e1, nh * HEAD_DIM,
                    hkv, nkv0, Some(&nkv0_d), swa0_d.as_ref(), swa, st, SCALE, nkv_max, bsz, &c.gpu.streams.compute,
                ).expect("exact_causal_b");
                sk::attn_decode_exact_causal_b2(
                    &kd, &vd, &qd, nh * HEAD_DIM, &bd, nh * cap, &mask_d, &ob_e2, nh * HEAD_DIM,
                    hkv, nkv0, Some(&nkv0_d), swa0_d.as_ref(), swa, st, SCALE, nkv_max, bsz, &c.gpu.streams.compute,
                ).expect("exact_causal_b2");
                sk::attn_decode_split_causal_b(
                    &kd, &vd, &qd, nh * HEAD_DIM, &bd, nh * cap, &mask_d, &part_1, &ob_s1, nh * HEAD_DIM,
                    nh, hkv, nkv_max, Some(&nkv0_d), swa0_d.as_ref(), swa, st, chunk_len, SCALE, bsz, &c.gpu.streams.compute,
                ).expect("split_causal_b");
                sk::attn_decode_split_causal_b2(
                    &kd, &vd, &qd, nh * HEAD_DIM, &bd, nh * cap, &mask_d, &part_2, &ob_s2, nh * HEAD_DIM,
                    nh, hkv, nkv_max, Some(&nkv0_d), swa0_d.as_ref(), swa, st, chunk_len, SCALE, bsz, &c.gpu.streams.compute,
                ).expect("split_causal_b2");
                c.gpu.streams.compute.synchronize().expect("sync");

                let want_e = c.download_f32(ob_e1, bsz * nh * HEAD_DIM, &c.gpu.streams.compute);
                let got_e = c.download_f32(ob_e2, bsz * nh * HEAD_DIM, &c.gpu.streams.compute);
                let want_s = c.download_f32(ob_s1, bsz * nh * HEAD_DIM, &c.gpu.streams.compute);
                let got_s = c.download_f32(ob_s2, bsz * nh * HEAD_DIM, &c.gpu.streams.compute);
                assert_bits_eq(&got_e, &want_e, &format!("exact_b2 swa={is_swa} pos0={pos0} bsz={bsz} cl={chunk_len}"));
                assert_bits_eq(&got_s, &want_s, &format!("split_b2 swa={is_swa} pos0={pos0} bsz={bsz} cl={chunk_len}"));
            }
        }
        // Also test full Inkling SWA width (1024) at pos0 = 1022, 1023, 1024, 1100 with chunk_len=128
        // and non-zero mask on real window boundary.
        let swa = 1024usize;
        let big_cap = 1120usize;
        let k_big = upload_bits(c, &halves(&refops::lcg_f32(9601, hkv * big_cap * HEAD_DIM)));
        let v_big = upload_bits(c, &halves(&refops::lcg_f32(9602, hkv * big_cap * HEAD_DIM)));
        let mask_big = alloc_zero_f32(c, big_cap + 8);
        let st_big = AttnStrides {
            k_s1: 256, k_s2: big_cap * 256, v_s1: 256, v_s2: big_cap * 256,
            m_s1: 0, m_s2: 0, q_s2: 128, b_s2: big_cap,
        };
        for pos0 in [1022usize, 1023, 1024, 1100] {
            for bsz in [2usize, 3, 4] {
                let nkv0 = (pos0 + 1).min(swa);
                let nkv_max = (pos0 + bsz).min(swa);
                let qd = c.upload_f32(&refops::lcg_f32(9700 + pos0 as u64 + bsz as u64, bsz * nh * HEAD_DIM));
                let bd = c.upload_f32(&refops::lcg_f32(9800 + pos0 as u64 + bsz as u64, bsz * nh * big_cap));
                let ob_e2 = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_e2");
                let ob_e1 = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_e1");
                let ob_s2 = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_s2");
                let ob_s1 = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_s1");
                let nchunks = nkv_max.div_ceil(128).max(1);
                let part_2 = c.arena.alloc(bsz * inkling::split_partials_len(nh, nchunks) * 4).expect("part_2");
                let part_1 = c.arena.alloc(bsz * inkling::split_partials_len(nh, nchunks) * 4).expect("part_1");
                let nkv0_d = upload_i32(c, &[nkv0 as i32]);
                let swa0_d = upload_i32(c, &[pos0 as i32]);
                sk::attn_decode_exact_causal_b(
                    &k_big, &v_big, &qd, nh * HEAD_DIM, &bd, nh * big_cap, &mask_big, &ob_e1, nh * HEAD_DIM,
                    hkv, nkv0, Some(&nkv0_d), Some(&swa0_d), swa, st_big, SCALE, nkv_max, bsz, &c.gpu.streams.compute,
                ).expect("exact_1024_b");
                sk::attn_decode_exact_causal_b2(
                    &k_big, &v_big, &qd, nh * HEAD_DIM, &bd, nh * big_cap, &mask_big, &ob_e2, nh * HEAD_DIM,
                    hkv, nkv0, Some(&nkv0_d), Some(&swa0_d), swa, st_big, SCALE, nkv_max, bsz, &c.gpu.streams.compute,
                ).expect("exact_1024_b2");
                sk::attn_decode_split_causal_b(
                    &k_big, &v_big, &qd, nh * HEAD_DIM, &bd, nh * big_cap, &mask_big, &part_1, &ob_s1, nh * HEAD_DIM,
                    nh, hkv, nkv_max, Some(&nkv0_d), Some(&swa0_d), swa, st_big, 128, SCALE, bsz, &c.gpu.streams.compute,
                ).expect("split_1024_b");
                sk::attn_decode_split_causal_b2(
                    &k_big, &v_big, &qd, nh * HEAD_DIM, &bd, nh * big_cap, &mask_big, &part_2, &ob_s2, nh * HEAD_DIM,
                    nh, hkv, nkv_max, Some(&nkv0_d), Some(&swa0_d), swa, st_big, 128, SCALE, bsz, &c.gpu.streams.compute,
                ).expect("split_1024_b2");
                c.gpu.streams.compute.synchronize().expect("sync");
                assert_bits_eq(
                    &c.download_f32(ob_e2, bsz * nh * HEAD_DIM, &c.gpu.streams.compute),
                    &c.download_f32(ob_e1, bsz * nh * HEAD_DIM, &c.gpu.streams.compute),
                    &format!("exact_b2_1024 pos0={pos0} bsz={bsz}"),
                );
                assert_bits_eq(
                    &c.download_f32(ob_s2, bsz * nh * HEAD_DIM, &c.gpu.streams.compute),
                    &c.download_f32(ob_s1, bsz * nh * HEAD_DIM, &c.gpu.streams.compute),
                    &format!("split_b2_1024 pos0={pos0} bsz={bsz}"),
                );
            }
        }
    });
}

#[test]
fn spec_loopcd_b_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let (n, bstride) = (1024usize, 1152usize);
        let mut mask = vec![0u32; n.div_ceil(32)];
        mask[0] = 0x0003_0005;
        mask[7] = 0x8000_0001;
        let mask_bytes: Vec<u8> = mask.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mask_d = c.upload_bytes(&mask_bytes);
        for (hidden, adaptive) in [(true, false), (false, false), (false, true)] {
            for bsz in [2usize, 3, 4] {
                let z_h = refops::lcg_f32(10_000 + bsz as u64, bsz * bstride);
                let r_h = refops::lcg_f32(10_100 + bsz as u64, bsz * bstride);
                let z_b = c.upload_f32(&z_h);
                let z_1 = c.upload_f32(&z_h);
                let r_d = c.upload_f32(&r_h);
                let w_b = adaptive.then(|| alloc_zero_f32(c, bsz));
                let w_1 = adaptive.then(|| alloc_zero_f32(c, 1));
                let m_opt = (!hidden).then_some(&mask_d);
                sk::loopcd_b(&z_b, &r_d, m_opt, w_b.as_ref(), n, bstride, 0.35, hidden, bsz, &c.gpu.streams.compute)
                    .expect("loopcd_b");
                c.gpu.streams.compute.synchronize().expect("sync");
                let got_z = c.download_f32(z_b, bsz * bstride, &c.gpu.streams.compute);
                let got_w = w_b.map(|wb| c.download_f32(wb, bsz, &c.gpu.streams.compute));
                for b in 0..bsz {
                    let zb = z_1.range(b * bstride * 4, n * 4);
                    let rb = r_d.range(b * bstride * 4, n * 4);
                    inkling::loopcd(&zb, &rb, m_opt, w_1.as_ref(), n, 0.35, hidden, &c.gpu.streams.compute)
                        .expect("loopcd");
                    c.gpu.streams.compute.synchronize().expect("sync");
                    let want_z = c.download_f32(zb, n, &c.gpu.streams.compute);
                    assert_bits_eq(&got_z[b * bstride..b * bstride + n], &want_z, &format!("loopcd_b hid={hidden} ad={adaptive} bsz={bsz} b={b}"));
                    if let (Some(gw), Some(w1)) = (&got_w, &w_1) {
                        let want_w = c.download_f32(*w1, 1, &c.gpu.streams.compute);
                        assert_bits_eq(&gw[b..b + 1], &want_w, &format!("loopcd_b weight bsz={bsz} b={b}"));
                    }
                }
            }
        }
    });
}
