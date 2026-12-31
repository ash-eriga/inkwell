//! Bit-exact parity tests for batched dense EXL3 and ragged MoE EXL3 kernels.

use inkwell_cuda::exl3::{self, DenseGemvBatchArgs, DenseGemvProj, Rate};
use inkwell_cuda::inkling::spec as sk;
use inkwell_cuda::DeviceSlice;

use crate::common::Ctx;
use crate::helpers::{
    alloc_zero_f32, assert_bits_eq, halves, inkwell_inkling_moe_epilogue_gu_had_in,
    inkwell_inkling_moe_gemv_ch2_dn, inkwell_inkling_moe_gemv_ch2_gu, inkwell_inkling_moe_had_in,
    inkwell_inkling_moe_had_out_wsum, inkwell_moe_ch2_init, make_trellis_bytes, upload_bits,
    upload_i32, upload_u64,
};
use crate::refops;

#[test]
fn spec_dense_gemv_sf_ch2_b_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let ch2_ok = unsafe { inkwell_moe_ch2_init() };
        assert_eq!(ch2_ok, 1, "ch2nopless must initialize for live NVCC parity");
        assert!(sk::spec_cubin_init(), "exl3_spec_cubin must initialize");
        let (k, n) = (256usize, 256usize);
        let rates = [
            Rate { ka: 3, halfk: false },
            Rate { ka: 3, halfk: true },
            Rate { ka: 4, halfk: false },
        ];
        for &rate in &rates {
            let trel = c.upload_bytes(&make_trellis_bytes(k, n, rate, 11_000 + u64::from(rate.ka) * 7 + u64::from(rate.halfk)));
            let svh = upload_bits(c, &halves(&refops::lcg_f32(11_100, n)));
            for nky in [1usize, 2, 4] {
                for bsz in [2usize, 3, 4] {
                    let xh = c.upload_f32(&refops::lcg_f32(11_200 + bsz as u64, bsz * k));
                    let yb = c.arena.alloc(bsz * n * 4).expect("yb");
                    let y1 = c.arena.alloc(n * 4).expect("y1");
                    let tb = alloc_zero_f32(c, bsz * nky * n);
                    let t1 = alloc_zero_f32(c, nky * n);
                    let cb = alloc_zero_f32(c, 512);
                    let c1 = alloc_zero_f32(c, 512);
                    sk::dense_gemv_sf_ch2_b(&trel, &xh, &svh, &yb, &tb, &cb, k, n, rate, nky, bsz, &c.gpu.streams.compute)
                        .expect("dense_gemv_sf_ch2_b");
                    c.gpu.streams.compute.synchronize().expect("sync");
                    let got = c.download_f32(yb, bsz * n, &c.gpu.streams.compute);
                    for b in 0..bsz {
                        let xb = xh.range(b * k * 4, k * 4);
                        exl3::dense_gemv_sf_ch2(&trel, &xb, &svh, &y1, &t1, &c1, k, n, rate, nky, &c.gpu.streams.compute)
                            .expect("dense_gemv_sf_ch2");
                        c.gpu.streams.compute.synchronize().expect("sync");
                        let want = c.download_f32(y1, n, &c.gpu.streams.compute);
                        assert_bits_eq(&got[b * n..(b + 1) * n], &want, &format!("dense_sf_ch2 ka={} hk={} nky={nky} bsz={bsz} b={b}", rate.ka, rate.halfk));
                    }
                }
            }
        }
    });
}

#[test]
fn spec_dense_gemv_batchf_b_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let ch2_ok = unsafe { inkwell_moe_ch2_init() };
        assert_eq!(ch2_ok, 1, "ch2nopless must initialize for live NVCC parity");
        assert!(sk::spec_cubin_init(), "exl3_spec_cubin must initialize");
        let k = 256usize;
        let specs = [
            (256usize, Rate { ka: 3, halfk: false }, 1i32),
            (128usize, Rate { ka: 3, halfk: true }, 2i32),
            (256usize, Rate { ka: 4, halfk: false }, 4i32),
        ];
        let trels: Vec<DeviceSlice> = specs.iter().enumerate().map(|(i, &(n, r, _))| c.upload_bytes(&make_trellis_bytes(k, n, r, 12_000 + i as u64))).collect();
        let svhs: Vec<DeviceSlice> = specs.iter().enumerate().map(|(i, &(n, _, _))| upload_bits(c, &halves(&refops::lcg_f32(12_100 + i as u64, n)))).collect();
        for bsz in [2usize, 3, 4] {
            let xhs: Vec<DeviceSlice> = specs.iter().enumerate().map(|(i, _)| c.upload_f32(&refops::lcg_f32(12_200 + i as u64 * 11 + bsz as u64, bsz * k))).collect();
            let ybs: Vec<DeviceSlice> = specs.iter().map(|&(n, _, _)| c.arena.alloc(bsz * n * 4).expect("yb")).collect();
            let tbs: Vec<DeviceSlice> = specs.iter().map(|&(n, _, nky)| alloc_zero_f32(c, bsz * nky as usize * n)).collect();
            let cbs: Vec<DeviceSlice> = specs.iter().map(|_| alloc_zero_f32(c, 512)).collect();
            let mut projs = Vec::with_capacity(specs.len());
            for (i, &(n, r, nky)) in specs.iter().enumerate() {
                let (tk, tn) = exl3::proj_shape(k, n).expect("shape");
                projs.push(DenseGemvProj {
                    trel: trels[i].as_const_ptr().cast(),
                    xh: xhs[i].as_f32(),
                    svh: svhs[i].as_const_ptr().cast(),
                    y: ybs[i].as_f32(),
                    t: tbs[i].as_f32(),
                    ctr: cbs[i].as_ptr().cast(),
                    tk, tn, ka: i32::from(r.ka), halfk: i32::from(r.halfk),
                    nky, nb: (tn + 7) / 8,
                });
            }
            let args = DenseGemvBatchArgs::build(&projs).expect("batch args");
            sk::dense_gemv_batchf_b(&args, bsz, &c.gpu.streams.compute).expect("batchf_b");
            c.gpu.streams.compute.synchronize().expect("sync");
            for (i, &(n, r, nky)) in specs.iter().enumerate() {
                let got = c.download_f32(ybs[i], bsz * n, &c.gpu.streams.compute);
                let y1 = c.arena.alloc(n * 4).expect("y1");
                let t1 = alloc_zero_f32(c, nky as usize * n);
                let c1 = alloc_zero_f32(c, 512);
                for b in 0..bsz {
                    let xb = xhs[i].range(b * k * 4, k * 4);
                    exl3::dense_gemv_sf_ch2(&trels[i], &xb, &svhs[i], &y1, &t1, &c1, k, n, r, nky as usize, &c.gpu.streams.compute)
                        .expect("ref");
                    c.gpu.streams.compute.synchronize().expect("sync");
                    let want = c.download_f32(y1, n, &c.gpu.streams.compute);
                    assert_bits_eq(&got[b * n..(b + 1) * n], &want, &format!("batchf_b p={i} bsz={bsz} b={b}"));
                }
            }
        }
    });
}

#[test]
fn spec_dense_gemv_sf_ch2_dual_ka4_b_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        assert!(sk::spec_cubin_init(), "exl3_spec_cubin must initialize");
        let (k, n) = (256usize, 256usize);
        let rate = Rate { ka: 4, halfk: false };
        let trel = c.upload_bytes(&make_trellis_bytes(k, n, rate, 13_001));
        let svh = upload_bits(c, &halves(&refops::lcg_f32(13_002, n)));
        for bsz in [2usize, 3, 4] {
            let xhf = c.upload_f32(&refops::lcg_f32(13_100 + bsz as u64, bsz * k));
            let xhr = c.upload_f32(&refops::lcg_f32(13_200 + bsz as u64, bsz * k));
            let yf_b = c.arena.alloc(bsz * n * 4).expect("yf_b");
            let yr_b = c.arena.alloc(bsz * n * 4).expect("yr_b");
            let yf_1 = c.arena.alloc(n * 4).expect("yf_1");
            let yr_1 = c.arena.alloc(n * 4).expect("yr_1");
            sk::dense_gemv_sf_ch2_dual_ka4_b(&trel, &xhf, &xhr, &svh, &yf_b, &yr_b, k, n, rate, bsz, &c.gpu.streams.compute)
                .expect("dual_ka4_b");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got_f = c.download_f32(yf_b, bsz * n, &c.gpu.streams.compute);
            let got_r = c.download_f32(yr_b, bsz * n, &c.gpu.streams.compute);
            for b in 0..bsz {
                let xf1 = xhf.range(b * k * 4, k * 4);
                let xr1 = xhr.range(b * k * 4, k * 4);
                exl3::dense_gemv_sf_ch2_dual_ka4(&trel, &xf1, &xr1, &svh, &yf_1, &yr_1, k, n, rate, &c.gpu.streams.compute)
                    .expect("dual_ka4");
                c.gpu.streams.compute.synchronize().expect("sync");
                let wf = c.download_f32(yf_1, n, &c.gpu.streams.compute);
                let wr = c.download_f32(yr_1, n, &c.gpu.streams.compute);
                assert_bits_eq(&got_f[b * n..(b + 1) * n], &wf, &format!("dual_ka4_b fin bsz={bsz} b={b}"));
                assert_bits_eq(&got_r[b * n..(b + 1) * n], &wr, &format!("dual_ka4_b ref bsz={bsz} b={b}"));
            }
        }
    });
}

#[test]
fn spec_moe_ragged_b_bit_exact() {
    crate::common::with_ctx(|c: &mut Ctx| {
        let ch2_ok = unsafe { inkwell_moe_ch2_init() };
        assert_eq!(ch2_ok, 1, "ch2nopless must initialize for live NVCC parity");
        assert!(sk::spec_cubin_init(), "exl3_spec_cubin must initialize");
        let (k, n) = (2304usize, 1152usize);
        let n_exp = 10usize;
        let rates_cycle = [
            Rate { ka: 1, halfk: true },  // kk=3 (K1.5)
            Rate { ka: 2, halfk: false }, // kk=4 (K2.0)
            Rate { ka: 2, halfk: true },  // kk=5 (K2.5)
            Rate { ka: 3, halfk: false }, // kk=6 (K3.0)
            Rate { ka: 3, halfk: true },  // kk=7 (K3.5)
            Rate { ka: 4, halfk: false }, // kk=8 (K4.0)
        ];
        let mut rtab_h = vec![0u64; 128 * 9];
        let mut ttab_h = vec![0u8; 128 * 8];
        let mut keep = Vec::new();
        for e in 0..n_exp {
            let r = rates_cycle[e % rates_cycle.len()];
            let tg = c.upload_bytes(&make_trellis_bytes(k, n, r, 14_000 + e as u64 * 11));
            let sg = upload_bits(c, &halves(&refops::lcg_f32(14_100 + e as u64, k)));
            let vg = upload_bits(c, &halves(&refops::lcg_f32(14_200 + e as u64, n)));
            let tu = c.upload_bytes(&make_trellis_bytes(k, n, r, 14_300 + e as u64 * 13));
            let su = upload_bits(c, &halves(&refops::lcg_f32(14_400 + e as u64, k)));
            let vu = upload_bits(c, &halves(&refops::lcg_f32(14_500 + e as u64, n)));
            let td = c.upload_bytes(&make_trellis_bytes(n, k, r, 14_600 + e as u64 * 17));
            let sd = upload_bits(c, &halves(&refops::lcg_f32(14_700 + e as u64, n)));
            let vd = upload_bits(c, &halves(&refops::lcg_f32(14_800 + e as u64, k)));
            let ptrs = [
                tg.as_const_ptr() as u64, sg.as_const_ptr() as u64, vg.as_const_ptr() as u64,
                tu.as_const_ptr() as u64, su.as_const_ptr() as u64, vu.as_const_ptr() as u64,
                td.as_const_ptr() as u64, sd.as_const_ptr() as u64, vd.as_const_ptr() as u64,
            ];
            rtab_h[e * 9..(e + 1) * 9].copy_from_slice(&ptrs);
            ttab_h[e * 8..e * 8 + 6].copy_from_slice(&[r.ka, u8::from(r.halfk), r.ka, u8::from(r.halfk), r.ka, u8::from(r.halfk)]);
            keep.extend_from_slice(&[tg, sg, vg, tu, su, vu, td, sd, vd]);
        }
        let _keep = keep;
        let rtab_d = upload_u64(c, &rtab_h);
        let ttab_d = c.upload_bytes(&ttab_h);

        // Token routes intentionally exercise multiplicities 1, 2, 3, and 4.
        let routes_clean: [[i32; 8]; 4] = [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 2, 4, 6, 8, 9, 1, 3],
            [0, 1, 2, 5, 8, 7, 3, 9],
            [0, 1, 2, 4, 5, 8, 6, 9],
        ];

        for bsz in [2usize, 3, 4] {
            let max_u = 8 * bsz;
            let mut ids_h = Vec::with_capacity(max_u);
            let mut route_out_h = Vec::with_capacity(bsz * 16);
            for b in 0..bsz {
                ids_h.extend_from_slice(&routes_clean[b]);
                let w: Vec<f32> = (0..8).map(|s| 0.05 + 0.03 * (s as f32) + 0.01 * (b as f32)).collect();
                route_out_h.extend_from_slice(&w);
                route_out_h.extend(routes_clean[b].iter().map(|&id| f32::from_bits(id as u32)));
            }
            let ids_d = upload_i32(c, &ids_h);
            let route_out_d = c.upload_f32(&route_out_h);
            let fcur_d = c.upload_f32(&refops::lcg_f32(15_000 + bsz as u64, bsz * k));

            let alloc_meta = |c: &mut Ctx| {
                (
                    c.arena.alloc(4).expect("d_n_union"),
                    c.arena.alloc(max_u * 4).expect("u_ids"),
                    c.arena.alloc((max_u + 1) * 4).expect("u_off"),
                    c.arena.alloc(max_u * 4).expect("u_tok"),
                    c.arena.alloc(max_u * 4).expect("u_slot"),
                    c.arena.alloc(max_u * 4).expect("u_of_c"),
                    c.arena.alloc(max_u * 4).expect("bs_to_c"),
                    c.arena.alloc(max_u * 4).expect("bs_to_u"),
                    c.arena.alloc(max_u * 9 * 8).expect("u_rows"),
                    c.arena.alloc(max_u * 6).expect("u_rates"),
                )
            };
            let run_pipeline = |c: &mut Ctx, ids: &DeviceSlice, fcur: &DeviceSlice, route_out: &DeviceSlice, b: usize| -> Vec<f32> {
                let (nu, uids, uoff, utok, uslot, uofc, btc, btu, urows, urates) = alloc_meta(c);
                let meta = sk::MoeRaggedMeta {
                    d_n_union: &nu, u_ids: &uids, u_off: &uoff, u_tok: &utok,
                    u_slot: &uslot, u_of_c: &uofc, bs_to_c: &btc, bs_to_u: &btu,
                    u_rows: &urows, u_rates: &urates,
                };
                let xh_g = c.arena.alloc(max_u * k * 4).expect("xh_g");
                let xh_u = c.arena.alloc(max_u * k * 4).expect("xh_u");
                let t_g = c.arena.alloc(max_u * n * 4).expect("t_g");
                let t_u = c.arena.alloc(max_u * n * 4).expect("t_u");
                let xh_d = c.arena.alloc(max_u * n * 4).expect("xh_d");
                let t_d = c.arena.alloc(max_u * k * 4).expect("t_d");
                let out = c.arena.alloc(b * k * 4).expect("out");
                let s = &c.gpu.streams.compute;
                sk::moe_ragged_build(ids, b, max_u, &rtab_d, &ttab_d, meta, None, None, s).expect("build");
                sk::moe_ragged_had_in(fcur, meta, &xh_g, &xh_u, k, b, s).expect("had_in");
                sk::moe_ragged_gemv_s(meta, &xh_g, Some(&xh_u), &t_g, Some(&t_u), 144, 72, true, max_u, b, s).expect("gemv_gu");
                sk::moe_ragged_epilogue_gu_had_in(&t_g, &t_u, meta, &xh_d, n, b, 2.0, 4.0, s).expect("epi");
                sk::moe_ragged_gemv_s(meta, &xh_d, None, &t_d, None, 72, 144, false, max_u, b, s).expect("gemv_dn");
                sk::moe_ragged_had_out_wsum(&t_d, meta, route_out, &out, k, b, s).expect("wsum");
                s.synchronize().expect("sync");
                c.download_f32(out, b * k, s)
            };

            let got = run_pipeline(c, &ids_d, &fcur_d, &route_out_d, bsz);
            for b in 0..bsz {
                let ids_1 = ids_d.range(b * 8 * 4, 8 * 4);
                let fcur_1 = fcur_d.range(b * k * 4, k * 4);
                let ro_1 = route_out_d.range(b * 16 * 4, 16 * 4);
                let want = run_pipeline(c, &ids_1, &fcur_1, &ro_1, 1);
                assert_bits_eq(&got[b * k..(b + 1) * k], &want, &format!("moe_ragged bsz={bsz} b={b}"));
            }

            // Cross-check had_in / epilogue / wsum against shipped B=1 inkwell_inkling_moe_* kernels.
            let mut suhg_1 = [0u64; 8];
            let mut svhg_1 = [0u64; 8];
            let mut svhu_1 = [0u64; 8];
            let mut suhd_1 = [0u64; 8];
            let mut svhd_1 = [0u64; 8];
            for (sl, &e) in routes_clean[0].iter().enumerate() {
                let eu = e as usize;
                suhg_1[sl] = rtab_h[eu * 9 + 1];
                svhg_1[sl] = rtab_h[eu * 9 + 2];
                svhu_1[sl] = rtab_h[eu * 9 + 5];
                suhd_1[sl] = rtab_h[eu * 9 + 7];
                svhd_1[sl] = rtab_h[eu * 9 + 8];
            }
            let suhg_d = upload_u64(c, &suhg_1);
            let svhg_d = upload_u64(c, &svhg_1);
            let svhu_d = upload_u64(c, &svhu_1);
            let suhd_d = upload_u64(c, &suhd_1);
            let svhd_d = upload_u64(c, &svhd_1);
            let (nu, uids, uoff, utok, uslot, uofc, btc, btu, urows, urates) = alloc_meta(c);
            let meta1 = sk::MoeRaggedMeta {
                d_n_union: &nu, u_ids: &uids, u_off: &uoff, u_tok: &utok,
                u_slot: &uslot, u_of_c: &uofc, bs_to_c: &btc, bs_to_u: &btu,
                u_rows: &urows, u_rates: &urates,
            };
            let ids_0 = ids_d.range(0, 8 * 4);
            let fcur_0 = fcur_d.range(0, k * 4);
            let ro_0 = route_out_d.range(0, 16 * 4);
            let xh_g_r = c.arena.alloc(8 * k * 4).expect("xh_g_r");
            let xh_u_r = c.arena.alloc(8 * k * 4).expect("xh_u_r");
            let xh_g_1 = c.arena.alloc(8 * k * 4).expect("xh_g_1");
            let t_gu_1 = c.upload_f32(&refops::lcg_f32(16_001, 16 * n));
            let t_g_r = t_gu_1.range(0, 8 * n * 4);
            let t_u_r = t_gu_1.range(8 * n * 4, 8 * n * 4);
            let xh_d_r = c.arena.alloc(8 * n * 4).expect("xh_d_r");
            let xh_d_1 = c.arena.alloc(8 * n * 4).expect("xh_d_1");
            let t_dn_1 = c.upload_f32(&refops::lcg_f32(16_002, 8 * k));
            let out_r = c.arena.alloc(k * 4).expect("out_r");
            let out_1 = c.arena.alloc(k * 4).expect("out_1");
            let s = &c.gpu.streams.compute;
            sk::moe_ragged_build(&ids_0, 1, 8, &rtab_d, &ttab_d, meta1, None, None, s).expect("b1");
            sk::moe_ragged_had_in(&fcur_0, meta1, &xh_g_r, &xh_u_r, k, 1, s).expect("hi_r");
            sk::moe_ragged_epilogue_gu_had_in(&t_g_r, &t_u_r, meta1, &xh_d_r, n, 1, 2.0, 4.0, s).expect("ep_r");
            sk::moe_ragged_had_out_wsum(&t_dn_1, meta1, &ro_0, &out_r, k, 1, s).expect("ws_r");
            unsafe {
                inkwell_inkling_moe_had_in(fcur_0.as_f32(), 0, suhg_d.as_const_ptr().cast(), xh_g_1.as_f32(), k as i32, 8, s.raw());
                inkwell_inkling_moe_epilogue_gu_had_in(t_gu_1.as_f32(), svhg_d.as_const_ptr().cast(), svhu_d.as_const_ptr().cast(), suhd_d.as_const_ptr().cast(), xh_d_1.as_f32(), n as i32, 1, 16, 8, 2.0, 4.0, s.raw());
                inkwell_inkling_moe_had_out_wsum(t_dn_1.as_f32(), svhd_d.as_const_ptr().cast(), ro_0.as_f32(), out_1.as_f32(), k as i32, 1, s.raw());
            }
            s.synchronize().expect("sync");
            assert_bits_eq(&c.download_f32(xh_g_r, 8 * k, s), &c.download_f32(xh_g_1, 8 * k, s), "moe_had_in vs B=1");
            assert_bits_eq(&c.download_f32(xh_d_r, 8 * n, s), &c.download_f32(xh_d_1, 8 * n, s), "moe_epilogue vs B=1");
            assert_bits_eq(&c.download_f32(out_r, k, s), &c.download_f32(out_1, k, s), "moe_wsum vs B=1");

            // Cross-check ragged GEMV (all 6 rates kk=3..=8) against live NVCC ch2nopless gu/dn.
            let mut mdescs_h = vec![0u64; 3 * 128 * 4];
            for &e in &routes_clean[0] {
                let eu = e as usize;
                let base = &rtab_h[eu * 9..(eu + 1) * 9];
                let rt = &ttab_h[eu * 8..eu * 8 + 6];
                let og = eu * 4;
                mdescs_h[og..og + 3].copy_from_slice(&base[0..3]);
                mdescs_h[og + 3] = u64::from(rt[0]) | (u64::from(rt[1]) << 8);
                let ou = 128 * 4 + eu * 4;
                mdescs_h[ou..ou + 3].copy_from_slice(&base[3..6]);
                mdescs_h[ou + 3] = u64::from(rt[2]) | (u64::from(rt[3]) << 8);
                let od = 2 * 128 * 4 + eu * 4;
                mdescs_h[od..od + 3].copy_from_slice(&base[6..9]);
                mdescs_h[od + 3] = u64::from(rt[4]) | (u64::from(rt[5]) << 8);
            }
            let mdescs_d = upload_u64(c, &mdescs_h);
            let xh_gu_packed = c.arena.alloc(16 * k * 4).expect("xh_gu_packed");
            let xh_gu_r0 = xh_gu_packed.range(0, 8 * k * 4);
            let xh_gu_r1 = xh_gu_packed.range(8 * k * 4, 8 * k * 4);
            let t_gu_r0 = c.arena.alloc(8 * n * 4).expect("t_gu_r0");
            let t_gu_r1 = c.arena.alloc(8 * n * 4).expect("t_gu_r1");
            let t_gu_ch2 = c.arena.alloc(16 * n * 4).expect("t_gu_ch2");
            let t_dn_r = c.arena.alloc(8 * k * 4).expect("t_dn_r");
            let t_dn_ch2 = c.arena.alloc(8 * k * 4).expect("t_dn_ch2");
            let s = &c.gpu.streams.compute;
            sk::moe_ragged_had_in(&fcur_0, meta1, &xh_gu_r0, &xh_gu_r1, k, 1, s).expect("hi_ch2");
            sk::moe_ragged_gemv_s(meta1, &xh_gu_r0, Some(&xh_gu_r1), &t_gu_r0, Some(&t_gu_r1), 144, 72, true, 8, 1, s).expect("gu_r");
            sk::moe_ragged_gemv_s(meta1, &xh_d_r, None, &t_dn_r, None, 72, 144, false, 8, 1, s).expect("dn_r");
            let gu_ok = unsafe {
                inkwell_inkling_moe_gemv_ch2_gu(mdescs_d.as_const_ptr().cast(), ids_0.as_const_ptr().cast(), xh_gu_packed.as_f32(), t_gu_ch2.as_f32(), s.raw())
            };
            let dn_ok = unsafe {
                inkwell_inkling_moe_gemv_ch2_dn(mdescs_d.as_const_ptr().cast(), ids_0.as_const_ptr().cast(), xh_d_r.as_f32(), t_dn_ch2.as_f32(), s.raw())
            };
            assert_eq!(gu_ok, 1, "ch2nopless gu must launch");
            assert_eq!(dn_ok, 1, "ch2nopless dn must launch");
            s.synchronize().expect("sync");
            let ch2_gu = c.download_f32(t_gu_ch2, 16 * n, s);
            assert_bits_eq(&c.download_f32(t_gu_r0, 8 * n, s), &ch2_gu[..8 * n], "moe_gemv_gate vs ch2nopless (kk=3..=8)");
            assert_bits_eq(&c.download_f32(t_gu_r1, 8 * n, s), &ch2_gu[8 * n..16 * n], "moe_gemv_up vs ch2nopless (kk=3..=8)");
            assert_bits_eq(&c.download_f32(t_dn_r, 8 * k, s), &c.download_f32(t_dn_ch2, 8 * k, s), "moe_gemv_dn vs ch2nopless (kk=3..=8)");
        }
    });
}
