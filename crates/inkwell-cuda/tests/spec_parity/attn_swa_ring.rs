//! Bit-exact parity for speculative attention once the sliding-window KV ring
//! wraps (logical position >= k_s2 / k_s1). Regression for Inkling 8K/16K.

use inkwell_cuda::inkling::{self, spec as sk, AttnStrides, KvFormat, SinkGather, HEAD_DIM};

use crate::common::Ctx;
use crate::helpers::{
    alloc_zero_f32, assert_bits_eq, download_u16, halves, upload_bits, upload_i32, SCALE,
};
use crate::refops;

#[test]
fn spec_attn_decode_wrapped_swa_ring_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let (nh, hkv, cap, swa) = (24usize, 8usize, 80usize, 48usize);
        let (pos0, bsz, chunk_len) = (205usize, 4usize, 16usize);
        let k16 = halves(&refops::lcg_f32(12_001, hkv * cap * HEAD_DIM));
        let v16 = halves(&refops::lcg_f32(12_002, hkv * cap * HEAD_DIM));
        let kd = upload_bits(c, &k16);
        let vd = upload_bits(c, &v16);
        let mask_d = alloc_zero_f32(c, cap + 8);
        let st = AttnStrides {
            k_s1: 256, k_s2: cap * 256, v_s1: 256, v_s2: cap * 256,
            m_s1: 0, m_s2: 0, q_s2: 128, b_s2: cap,
        };
        let qd = c.upload_f32(&refops::lcg_f32(12_003, bsz * nh * HEAD_DIM));
        let bd = c.upload_f32(&refops::lcg_f32(12_004, bsz * nh * cap));
        let ob_e2 = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_e2");
        let ob_e1 = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_e1");
        let ob_s2 = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_s2");
        let ob_s1 = c.arena.alloc(bsz * nh * HEAD_DIM * 4).expect("ob_s1");
        let nkv0 = (pos0 + 1).min(swa);
        let nkv_max = (pos0 + bsz).min(swa);
        let nchunks = nkv_max.div_ceil(chunk_len).max(1);
        let part_2 = c.arena.alloc(bsz * inkling::split_partials_len(nh, nchunks) * 4).expect("part_2");
        let part_1 = c.arena.alloc(bsz * inkling::split_partials_len(nh, nchunks) * 4).expect("part_1");
        let nkv0_d = upload_i32(c, &[nkv0 as i32]);
        let swa0_d = upload_i32(c, &[pos0 as i32]);
        sk::attn_decode_exact_causal_b(
            &kd, &vd, &qd, nh * HEAD_DIM, &bd, nh * cap, &mask_d, &ob_e1, nh * HEAD_DIM,
            hkv, nkv0, Some(&nkv0_d), Some(&swa0_d), swa, st, SCALE, nkv_max, bsz, &c.gpu.streams.compute,
        ).expect("exact_causal_b");
        sk::attn_decode_exact_causal_b2(
            &kd, &vd, &qd, nh * HEAD_DIM, &bd, nh * cap, &mask_d, &ob_e2, nh * HEAD_DIM,
            hkv, nkv0, Some(&nkv0_d), Some(&swa0_d), swa, st, SCALE, nkv_max, bsz, &c.gpu.streams.compute,
        ).expect("exact_causal_b2");
        sk::attn_decode_split_causal_b(
            &kd, &vd, &qd, nh * HEAD_DIM, &bd, nh * cap, &mask_d, &part_1, &ob_s1, nh * HEAD_DIM,
            nh, hkv, nkv_max, Some(&nkv0_d), Some(&swa0_d), swa, st, chunk_len, SCALE, bsz, &c.gpu.streams.compute,
        ).expect("split_causal_b");
        sk::attn_decode_split_causal_b2(
            &kd, &vd, &qd, nh * HEAD_DIM, &bd, nh * cap, &mask_d, &part_2, &ob_s2, nh * HEAD_DIM,
            nh, hkv, nkv_max, Some(&nkv0_d), Some(&swa0_d), swa, st, chunk_len, SCALE, bsz, &c.gpu.streams.compute,
        ).expect("split_causal_b2");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got_e = c.download_f32(ob_e2, bsz * nh * HEAD_DIM, &c.gpu.streams.compute);
        let got_s = c.download_f32(ob_s2, bsz * nh * HEAD_DIM, &c.gpu.streams.compute);
        let want_e = c.download_f32(ob_e1, bsz * nh * HEAD_DIM, &c.gpu.streams.compute);
        let want_s = c.download_f32(ob_s1, bsz * nh * HEAD_DIM, &c.gpu.streams.compute);
        assert_bits_eq(&got_e, &want_e, "wrapped exact_b2 vs exact_b");
        assert_bits_eq(&got_s, &want_s, "wrapped split_b2 vs split_b");

        for b in 0..bsz {
            let pos_b = pos0 + b;
            let nkv_b = (pos_b + 1).min(swa);
            let row0 = pos_b + 1 - nkv_b;
            let mut kcompact = vec![0u16; hkv * nkv_b * HEAD_DIM];
            let mut vcompact = vec![0u16; hkv * nkv_b * HEAD_DIM];
            for h in 0..hkv {
                for j in 0..nkv_b {
                    let prow = (row0 + j) % cap;
                    let src = (h * cap + prow) * HEAD_DIM;
                    let dst = (h * nkv_b + j) * HEAD_DIM;
                    kcompact[dst..dst + HEAD_DIM].copy_from_slice(&k16[src..src + HEAD_DIM]);
                    vcompact[dst..dst + HEAD_DIM].copy_from_slice(&v16[src..src + HEAD_DIM]);
                }
            }
            let kc = upload_bits(c, &kcompact);
            let vc = upload_bits(c, &vcompact);
            let stc = AttnStrides {
                k_s1: 256, k_s2: nkv_b * 256, v_s1: 256, v_s2: nkv_b * 256,
                m_s1: 0, m_s2: 0, q_s2: 128, b_s2: cap,
            };
            let qb = qd.range(b * nh * HEAD_DIM * 4, nh * HEAD_DIM * 4);
            let bb = bd.range(b * nh * cap * 4, nh * cap * 4);
            let o1 = c.arena.alloc(nh * HEAD_DIM * 4).expect("o1");
            inkling::attn_decode_exact(
                &kc, &vc, &qb, &bb, &mask_d, &o1, hkv, nkv_b, None, None, stc, SCALE, &c.gpu.streams.compute,
            ).expect("compact exact");
            c.gpu.streams.compute.synchronize().expect("sync");
            let want = c.download_f32(o1, nh * HEAD_DIM, &c.gpu.streams.compute);
            assert_bits_eq(
                &got_e[b * nh * HEAD_DIM..(b + 1) * nh * HEAD_DIM],
                &want,
                &format!("wrapped exact_b2 vs compact b={b} pos={pos_b}"),
            );
            let part = c.arena.alloc(inkling::split_partials_len(nh, nchunks) * 4).expect("part");
            inkling::attn_decode_split(
                &kc, &vc, None, &qb, &bb, &mask_d, &part, &o1, nh, hkv, nkv_b, None, None, stc,
                KvFormat::F16, None, chunk_len, SCALE, &c.gpu.streams.compute,
            ).expect("compact split");
            c.gpu.streams.compute.synchronize().expect("sync");
            let want_s = c.download_f32(o1, nh * HEAD_DIM, &c.gpu.streams.compute);
            let got_b = &got_s[b * nh * HEAD_DIM..(b + 1) * nh * HEAD_DIM];
            let max_diff = got_b.iter().zip(&want_s)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= 1e-5,
                "wrapped split_b2 vs compact b={b} pos={pos_b}: max abs diff {max_diff}",
            );
        }
    });
}

#[test]
fn spec_attn_qkvr_prep_wrapped_swa_ring_writes_modulo_cap() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let (hd, nh, hkv, nrel, nmax) = (128usize, 24usize, 8usize, 16usize, 3072usize);
        let (kvcap, swa, bsz, pos0, rel_extent) = (80usize, 48usize, 4usize, 238usize, 32usize);
        let ch = hd * hkv;
        let ystride = 64usize;
        let out_bstride = 5504 + nh * ystride;
        let kw = c.upload_f32(&refops::lcg_f32(13_001, 4 * ch));
        let vw = c.upload_f32(&refops::lcg_f32(13_002, 4 * ch));
        let qw = c.upload_f32(&refops::lcg_f32(13_003, nh * hd));
        let rw = c.upload_f32(&refops::lcg_f32(13_004, nh * nrel));
        let sink_w = upload_bits(c, &refops::lcg_f32(13_005, nh * 2 * 1152).iter().map(|&v| (v.to_bits() >> 16) as u16).collect::<Vec<_>>());
        let rel_bias = upload_bits(c, &refops::lcg_f32(13_006, (rel_extent + 1) * 16).iter().map(|&v| (v.to_bits() >> 16) as u16).collect::<Vec<_>>());
        let st0 = refops::lcg_f32(13_007, 6 * ch);
        let proj_d = c.upload_f32(&refops::lcg_f32(13_100, bsz * 5 * nmax));
        let inp_d = c.upload_f32(&refops::lcg_f32(13_200, bsz * 2304));
        let pos0_d = upload_i32(c, &[pos0 as i32]);
        let nkv0 = (pos0 + 1).min(swa);
        let nkv0_d = upload_i32(c, &[nkv0 as i32]);
        let st_b = c.upload_f32(&st0);
        let snap_d = c.arena.alloc((bsz - 1) * 6 * ch * 4).expect("snap");
        let out_b = alloc_zero_f32(c, bsz * out_bstride);
        let k_b = c.arena.alloc(hkv * kvcap * hd * 2).expect("k_b");
        let v_b = c.arena.alloc(hkv * kvcap * hd * 2).expect("v_b");
        let kv_scale = 1.0 / 5.0f32.sqrt();
        let sink_b = sk::SinkGatherB {
            w: &sink_w, inp: &inp_d, inp_bstride: 2304, rel_bias: &rel_bias,
            pos0: &pos0_d, nkv0: Some(&nkv0_d), bias_off: 5504, ystride,
            nkv_static: nkv0, ncols2: 1152, mode: 2, swa: swa as i32, rel_extent,
        };
        sk::attn_qkvr_prep_causal_b(
            &proj_d, 5 * nmax, nmax, None, 64,
            &kw, &vw, Some(&qw), Some(&rw), None,
            &st_b, Some(&snap_d), 0, ch, &out_b, out_bstride, &pos0_d,
            Some(&k_b), Some(&v_b), kvcap, hd, nh, hkv, nrel,
            kv_scale, 2.0, 2.0, Some(sink_b), bsz, &c.gpu.streams.compute,
        ).expect("attn_qkvr_prep_causal_b");
        c.gpu.streams.compute.synchronize().expect("sync");
        let got_out = c.download_f32(out_b, bsz * out_bstride, &c.gpu.streams.compute);
        let got_snap = c.download_f32(snap_d, (bsz - 1) * 6 * ch, &c.gpu.streams.compute);
        let got_k = download_u16(c, k_b, hkv * kvcap * hd);
        let got_v = download_u16(c, v_b, hkv * kvcap * hd);
        for b in 0..bsz {
            let pos_b = pos0 + b;
            let nkv_b = (pos_b + 1).min(swa);
            let pb_d = upload_i32(c, &[pos_b as i32]);
            let nb_d = upload_i32(c, &[nkv_b as i32]);
            let inp_1 = inp_d.range(b * 2304 * 4, 2304 * 4);
            let proj_1 = proj_d.range(b * 5 * nmax * 4, 5 * nmax * 4);
            let st_1 = if b == 0 {
                c.upload_f32(&st0)
            } else {
                c.upload_f32(&got_snap[(b - 1) * 6 * ch..b * 6 * ch])
            };
            let out_1 = alloc_zero_f32(c, out_bstride);
            let k_1 = c.arena.alloc(hkv * kvcap * hd * 2).expect("k_1");
            let v_1 = c.arena.alloc(hkv * kvcap * hd * 2).expect("v_1");
            let sink_1 = SinkGather {
                w: Some(&sink_w), inp: Some(&inp_1), rel_bias: Some(&rel_bias),
                pos: Some(&pb_d), dnkv: Some(&nb_d), bias_off: 5504, ystride,
                nkv_static: nkv_b, ncols2: 1152, mode: 2, swa: swa as i32, rel_extent,
            };
            inkling::attn_qkvr_prep(
                &proj_1, nmax, None, Some(&kw), Some(&vw), Some(&qw), Some(&rw), None,
                &st_1, 0, ch, &out_1, &pb_d, Some(&k_1), Some(&v_1), None, kvcap, hd, nh, hkv, nrel,
                kv_scale, 2.0, 2.0, Some(sink_1), None, &c.gpu.streams.compute,
            ).expect("attn_qkvr_prep");
            c.gpu.streams.compute.synchronize().expect("sync");
            let want_out = c.download_f32(out_1, out_bstride, &c.gpu.streams.compute);
            let want_k = download_u16(c, k_1, hkv * kvcap * hd);
            let want_v = download_u16(c, v_1, hkv * kvcap * hd);
            let row = pos_b % kvcap;
            for h in 0..hkv {
                let off = (h * kvcap + row) * hd;
                assert_eq!(
                    &got_k[off..off + hd], &want_k[off..off + hd],
                    "prep wrapped K b={b} pos={pos_b} row={row} h={h}",
                );
                assert_eq!(
                    &got_v[off..off + hd], &want_v[off..off + hd],
                    "prep wrapped V b={b} pos={pos_b} row={row} h={h}",
                );
                let off_b = b * out_bstride + 5504 + h * ystride;
                let off_1 = 5504 + h * ystride;
                assert_bits_eq(
                    &got_out[off_b..off_b + nkv_b],
                    &want_out[off_1..off_1 + nkv_b],
                    &format!("prep wrapped bias b={b} pos={pos_b} h={h}"),
                );
            }
        }
    });
}
