//! Bit-exact parity tests for batched mix, rmsnorm, controller, sconv, router, and conv_post.

use inkwell_cuda::inkling::{self, spec as sk, CtrlTriadIo};
use inkwell_cuda::DeviceSlice;

use crate::common::Ctx;
use crate::helpers::{
    alloc_zero_f32, assert_bits_eq, inkwell_aux_init, inkwell_conv_post, upload_bits,
};
use crate::refops;

#[test]
fn spec_mix_ptrs_b_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let aux_ok = unsafe { inkwell_aux_init() };
        assert_eq!(aux_ok, 1, "exl3_aux_cubin must initialize for NVCC mix_ptrs_b");
        let embd = 2304usize;
        let nrows = 5usize;
        let scale = 1.0f32 / (embd as f32).sqrt();
        for bsz in [2usize, 3, 4] {
            for qcols in [1usize, 4] {
                // Slot-major [nrows][bsz][embd]
                let bank_host = refops::lcg_f32(1000 + bsz as u64 * 17 + qcols as u64, nrows * bsz * embd);
                let q_host = refops::lcg_f32(2000 + bsz as u64 * 31 + qcols as u64, qcols * embd);
                let bank_d = c.upload_f32(&bank_host);
                let q_d = c.upload_f32(&q_host);
                let out_b = c.arena.alloc(bsz * qcols * embd * 4).expect("out_b");
                let out_1 = c.arena.alloc(qcols * embd * 4).expect("out_1");
                let rowptrs_b: Vec<*const f32> = (0..nrows)
                    .map(|r| unsafe { bank_d.as_f32().add(r * bsz * embd).cast_const() })
                    .collect();
                sk::mix_ptrs_b(&rowptrs_b, &q_d, &out_b, embd, nrows, qcols, bsz, scale, &c.gpu.streams.compute)
                    .expect("mix_ptrs_b");
                c.gpu.streams.compute.synchronize().expect("sync");
                let got_all = c.download_f32(out_b, bsz * qcols * embd, &c.gpu.streams.compute);
                for b in 0..bsz {
                    let rowptrs_1: Vec<*const f32> = (0..nrows)
                        .map(|r| unsafe { bank_d.as_f32().add((r * bsz + b) * embd).cast_const() })
                        .collect();
                    inkling::mix_ptrs(&rowptrs_1, &q_d, &out_1, embd, nrows, qcols, scale, &c.gpu.streams.compute)
                        .expect("mix_ptrs");
                    c.gpu.streams.compute.synchronize().expect("sync");
                    let want = c.download_f32(out_1, qcols * embd, &c.gpu.streams.compute);
                    let got = &got_all[b * qcols * embd..(b + 1) * qcols * embd];
                    assert_bits_eq(got, &want, &format!("mix_ptrs_b bsz={bsz} qcols={qcols} b={b}"));
                }
            }
        }
    });
}

#[test]
fn spec_rmsnorm_mul_b_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let aux_ok = unsafe { inkwell_aux_init() };
        assert_eq!(aux_ok, 1, "exl3_aux_cubin must initialize for NVCC rmsnorm_mul_b");
        let n = 2304usize;
        for bsz in [2usize, 3, 4] {
            for rpt in [1usize, 3] {
                let xs_d: Vec<DeviceSlice> = (0..rpt)
                    .map(|r| c.upload_f32(&refops::lcg_f32(3000 + r as u64 * 13 + bsz as u64, bsz * n)))
                    .collect();
                let ws_d: Vec<DeviceSlice> = (0..rpt)
                    .map(|r| c.upload_f32(&refops::lcg_f32(3100 + r as u64 * 19, n)))
                    .collect();
                let outs_b: Vec<DeviceSlice> = (0..rpt)
                    .map(|_| c.arena.alloc(bsz * n * 4).expect("out_b"))
                    .collect();
                let xs_ref: Vec<&DeviceSlice> = xs_d.iter().collect();
                let ws_ref: Vec<&DeviceSlice> = ws_d.iter().collect();
                let os_ref: Vec<&DeviceSlice> = outs_b.iter().collect();
                sk::rmsnorm_mul_b(&xs_ref, &ws_ref, &os_ref, n, n, n, bsz, &c.gpu.streams.compute)
                    .expect("rmsnorm_mul_b");
                c.gpu.streams.compute.synchronize().expect("sync");
                for r in 0..rpt {
                    let got_r = c.download_f32(outs_b[r], bsz * n, &c.gpu.streams.compute);
                    for b in 0..bsz {
                        let xb = xs_d[r].range(b * n * 4, n * 4);
                        let ob = c.arena.alloc(n * 4).expect("ob");
                        inkling::rmsnorm_mul1(&xb, &ws_d[r], &ob, n, &c.gpu.streams.compute)
                            .expect("rmsnorm_mul1");
                        c.gpu.streams.compute.synchronize().expect("sync");
                        let want = c.download_f32(ob, n, &c.gpu.streams.compute);
                        assert_bits_eq(
                            &got_r[b * n..(b + 1) * n],
                            &want,
                            &format!("rmsnorm_mul_b bsz={bsz} rpt={rpt} r={r} b={b}"),
                        );
                    }
                }
            }
        }
    });
}

#[test]
fn spec_ctrl_triad_and_one_b_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let n = 2304usize;
        let msg_bs = 4 * n;
        let gate_bs = 256usize;
        let down_bf16 = |seed: u64| -> Vec<u16> {
            refops::lcg_f32(seed, 64 * 2 * n)
                .iter()
                .map(|&v| (v.to_bits() >> 16) as u16)
                .collect()
        };
        let gf_bf16 = |seed: u64| -> Vec<u16> {
            refops::lcg_f32(seed, n * 64)
                .iter()
                .map(|&v| (v.to_bits() >> 16) as u16)
                .collect()
        };
        for bsz in [2usize, 3, 4] {
            let msgs_h = refops::lcg_f32(4000 + bsz as u64, bsz * msg_bs);
            let msgs_d = c.upload_f32(&msgs_h);
            let gate_b = alloc_zero_f32(c, bsz * gate_bs);
            let gate_1 = alloc_zero_f32(c, gate_bs);
            let downs: Vec<DeviceSlice> = (0..4).map(|i| upload_bits(c, &down_bf16(4100 + i))).collect();
            let gains: Vec<DeviceSlice> = (0..4).map(|i| upload_bits(c, &gf_bf16(4200 + i))).collect();
            let forgets: Vec<DeviceSlice> = (0..4).map(|i| upload_bits(c, &gf_bf16(4300 + i))).collect();
            let cur_h: Vec<Vec<f32>> = (0..4)
                .map(|i| refops::lcg_f32(4400 + i * 29 + bsz as u64, bsz * n))
                .collect();
            let cur_b: Vec<DeviceSlice> = cur_h.iter().map(|h| c.upload_f32(h)).collect();
            let cur_1: Vec<DeviceSlice> = cur_h.iter().map(|h| c.upload_f32(h)).collect();

            // Triad (q/k/v)
            let m0 = msgs_d.range(0, bsz * msg_bs * 4);
            let m1 = msgs_d.range(n * 4, (bsz * msg_bs - n) * 4);
            let m2 = msgs_d.range(2 * n * 4, (bsz * msg_bs - 2 * n) * 4);
            let gq = gate_b.range(0, bsz * gate_bs * 4);
            let gk = gate_b.range(64 * 4, (bsz * gate_bs - 64) * 4);
            let gv = gate_b.range(128 * 4, (bsz * gate_bs - 128) * 4);
            let ios_b = [
                CtrlTriadIo { cur: &cur_b[0], msg: &m0, down: &downs[0], gate: &gq, gain: &gains[0], forget: &forgets[0], dst: &cur_b[0] },
                CtrlTriadIo { cur: &cur_b[1], msg: &m1, down: &downs[1], gate: &gk, gain: &gains[1], forget: &forgets[1], dst: &cur_b[1] },
                CtrlTriadIo { cur: &cur_b[2], msg: &m2, down: &downs[2], gate: &gv, gain: &gains[2], forget: &forgets[2], dst: &cur_b[2] },
            ];
            sk::ctrl_triad_b(&ios_b, n, n, msg_bs, gate_bs, bsz, &c.gpu.streams.compute)
                .expect("ctrl_triad_b");
            // Single FFN controller
            let m3 = msgs_d.range(3 * n * 4, (bsz * msg_bs - 3 * n) * 4);
            let g3 = gate_b.range(192 * 4, (bsz * gate_bs - 192) * 4);
            sk::ctrl_one_b(&cur_b[3], &m3, &downs[3], &g3, &gains[3], &forgets[3], &cur_b[3], n, n, msg_bs, gate_bs, bsz, &c.gpu.streams.compute)
                .expect("ctrl_one_b");
            c.gpu.streams.compute.synchronize().expect("sync");

            for b in 0..bsz {
                let c0 = cur_1[0].range(b * n * 4, n * 4);
                let c1 = cur_1[1].range(b * n * 4, n * 4);
                let c2 = cur_1[2].range(b * n * 4, n * 4);
                let c3 = cur_1[3].range(b * n * 4, n * 4);
                let bm0 = msgs_d.range((b * msg_bs) * 4, n * 4);
                let bm1 = msgs_d.range((b * msg_bs + n) * 4, n * 4);
                let bm2 = msgs_d.range((b * msg_bs + 2 * n) * 4, n * 4);
                let bm3 = msgs_d.range((b * msg_bs + 3 * n) * 4, n * 4);
                let bg0 = gate_1.range(0, 64 * 4);
                let bg1 = gate_1.range(64 * 4, 64 * 4);
                let bg2 = gate_1.range(128 * 4, 64 * 4);
                let bg3 = gate_1.range(192 * 4, 64 * 4);
                let ios_1 = [
                    CtrlTriadIo { cur: &c0, msg: &bm0, down: &downs[0], gate: &bg0, gain: &gains[0], forget: &forgets[0], dst: &c0 },
                    CtrlTriadIo { cur: &c1, msg: &bm1, down: &downs[1], gate: &bg1, gain: &gains[1], forget: &forgets[1], dst: &c1 },
                    CtrlTriadIo { cur: &c2, msg: &bm2, down: &downs[2], gate: &bg2, gain: &gains[2], forget: &forgets[2], dst: &c2 },
                ];
                inkling::ctrl_triad(&ios_1, n, &c.gpu.streams.compute).expect("ctrl_triad");
                inkling::ctrl_one(&c3, &bm3, &downs[3], &bg3, &gains[3], &forgets[3], &c3, n, &c.gpu.streams.compute)
                    .expect("ctrl_one");
                c.gpu.streams.compute.synchronize().expect("sync");
                for idx in 0..4 {
                    let got = c.download_f32(cur_b[idx].range(b * n * 4, n * 4), n, &c.gpu.streams.compute);
                    let want = c.download_f32(cur_1[idx].range(b * n * 4, n * 4), n, &c.gpu.streams.compute);
                    assert_bits_eq(&got, &want, &format!("ctrl[{idx}] bsz={bsz} b={b}"));
                }
            }
        }
    });
}

#[test]
fn spec_kv_sconv_b_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let nrows = 32usize;
        let ncols2 = 1152usize;
        let wf = refops::lcg_f32(5001, 2 * nrows * 2 * ncols2);
        let wb: Vec<u16> = wf.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
        let (wk, wv) = wb.split_at(nrows * 2 * ncols2);
        let wkd = upload_bits(c, wk);
        let wvd = upload_bits(c, wv);
        for bsz in [2usize, 3, 4] {
            let xk = c.upload_f32(&refops::lcg_f32(5100 + bsz as u64, bsz * 2 * ncols2));
            let xv = c.upload_f32(&refops::lcg_f32(5200 + bsz as u64, bsz * 2 * ncols2));
            let out_b = c.arena.alloc(bsz * 64 * 4).expect("out_b");
            let dv_b = out_b.range(32 * 4, (bsz * 64 - 32) * 4);
            sk::kv_sconv_b(&wkd, &wvd, &xk, 2 * ncols2, &xv, 2 * ncols2, &out_b, 64, &dv_b, 64, nrows, ncols2, bsz, &c.gpu.streams.compute)
                .expect("kv_sconv_b");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got_all = c.download_f32(out_b, bsz * 64, &c.gpu.streams.compute);
            let dk1 = c.arena.alloc(nrows * 4).expect("dk1");
            let dv1 = c.arena.alloc(nrows * 4).expect("dv1");
            for b in 0..bsz {
                let xkb = xk.range(b * 2 * ncols2 * 4, 2 * ncols2 * 4);
                let xvb = xv.range(b * 2 * ncols2 * 4, 2 * ncols2 * 4);
                inkling::kv_sconv(&wkd, &wvd, &xkb, &xvb, &dk1, &dv1, nrows, ncols2, &c.gpu.streams.compute)
                    .expect("kv_sconv");
                c.gpu.streams.compute.synchronize().expect("sync");
                let wk_want = c.download_f32(dk1, nrows, &c.gpu.streams.compute);
                let wv_want = c.download_f32(dv1, nrows, &c.gpu.streams.compute);
                assert_bits_eq(&got_all[b * 64..b * 64 + 32], &wk_want, &format!("kv_sconv_b K bsz={bsz} b={b}"));
                assert_bits_eq(&got_all[b * 64 + 32..b * 64 + 64], &wv_want, &format!("kv_sconv_b V bsz={bsz} b={b}"));
            }
        }
    });
}

#[test]
fn spec_gate_router_fused_b_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let nrows = 128usize;
        let ncols2 = 1152usize;
        let k = 8usize;
        let w_f32 = refops::lcg_f32(6001, nrows * 2 * ncols2);
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
        let mut bias = refops::lcg_f32(6002, nrows);
        // Force exact and near ties among top candidates.
        bias[3] = 2.0;
        bias[17] = 2.0;
        bias[64] = 1.999_999;
        bias[127] = 2.0;
        let wd = upload_bits(c, &w_bf16);
        let bd = c.upload_f32(&bias);
        for bsz in [2usize, 3, 4] {
            let xh = refops::lcg_f32(6100 + bsz as u64, bsz * 2 * ncols2);
            let xd = c.upload_f32(&xh);
            let ob = c.arena.alloc(bsz * 16 * 4).expect("ob");
            let o1 = c.arena.alloc(16 * 4).expect("o1");
            sk::gate_router_fused_b(&wd, &xd, 2 * ncols2, &bd, &ob, 16, nrows, ncols2, k, 2.5, 6.103_515_6e-5, bsz, &c.gpu.streams.compute)
                .expect("gate_router_fused_b");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got_all = c.download_f32(ob, bsz * 16, &c.gpu.streams.compute);
            for b in 0..bsz {
                let xb = xd.range(b * 2 * ncols2 * 4, 2 * ncols2 * 4);
                inkling::gate_router_fused(&wd, &xb, &bd, &o1, nrows, ncols2, k, 2.5, 6.103_515_6e-5, &c.gpu.streams.compute)
                    .expect("gate_router_fused");
                c.gpu.streams.compute.synchronize().expect("sync");
                let want = c.download_f32(o1, 16, &c.gpu.streams.compute);
                assert_bits_eq(&got_all[b * 16..(b + 1) * 16], &want, &format!("gate_router_fused_b bsz={bsz} b={b}"));
            }
        }
    });
}

#[test]
fn spec_conv_post_b_bit_exact_and_rollback() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let n = 2304usize;
        let scale = 1.0f32 / 5.0f32.sqrt();
        let w_h = refops::lcg_f32(7001, n * 4);
        let st0 = refops::lcg_f32(7002, 3 * n);
        let wd = c.upload_f32(&w_h);
        for bsz in [2usize, 3, 4] {
            let x_h = refops::lcg_f32(7100 + bsz as u64, bsz * n);
            let r_h = refops::lcg_f32(7200 + bsz as u64, bsz * n);
            let xd = c.upload_f32(&x_h);
            let rd = c.upload_f32(&r_h);
            let st_b = c.upload_f32(&st0);
            let st_1 = c.upload_f32(&st0);
            let snap = c.arena.alloc((bsz - 1) * 3 * n * 4).expect("snap");
            let out_b = c.arena.alloc(bsz * n * 4).expect("out_b");
            let out_1 = c.arena.alloc(n * 4).expect("out_1");
            sk::conv_post_b(&xd, &st_b, Some(&snap), &wd, Some(&rd), scale, &out_b, n, bsz, &c.gpu.streams.compute)
                .expect("conv_post_b");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got_out = c.download_f32(out_b, bsz * n, &c.gpu.streams.compute);
            let got_snap = c.download_f32(snap, (bsz - 1) * 3 * n, &c.gpu.streams.compute);
            let got_st = c.download_f32(st_b, 3 * n, &c.gpu.streams.compute);
            for b in 0..bsz {
                unsafe {
                    inkwell_conv_post(
                        xd.as_f32().add(b * n),
                        st_1.as_f32(),
                        wd.as_f32(),
                        rd.as_f32().add(b * n),
                        scale,
                        out_1.as_f32(),
                        i32::try_from(n).expect("n fits i32"),
                        c.gpu.streams.compute.raw(),
                    );
                }
                c.gpu.streams.compute.synchronize().expect("sync");
                let want_o = c.download_f32(out_1, n, &c.gpu.streams.compute);
                let want_st = c.download_f32(st_1, 3 * n, &c.gpu.streams.compute);
                assert_bits_eq(&got_out[b * n..(b + 1) * n], &want_o, &format!("conv_post_b out bsz={bsz} b={b}"));
                if b < bsz - 1 {
                    assert_bits_eq(
                        &got_snap[b * 3 * n..(b + 1) * 3 * n],
                        &want_st,
                        &format!("conv_post_b snap bsz={bsz} b={b}"),
                    );
                } else {
                    assert_bits_eq(&got_st, &want_st, &format!("conv_post_b final state bsz={bsz}"));
                }
            }
        }
    });
}
