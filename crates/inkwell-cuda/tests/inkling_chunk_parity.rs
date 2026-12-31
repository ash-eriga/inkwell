//! Kernel-level parity for the chunked Inkling prefill kernels: causal FIR
//! conv, batched Hadamard, grouped NC=4 GEMV, fused gate/up/SiTU epilogue,
//! down scatter, and SWA-wrap attention with sink + relative bias.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "test arithmetic and kernel launch ABI"
)]

mod common;
#[allow(dead_code)]
#[path = "../src/refops.rs"]
mod refops;

use common::Ctx;
use inkwell_cuda::exl3::{self, Rate};
use inkwell_cuda::sys::cudaStream_t;

unsafe extern "C" {
    fn inkwell_conv_post(
        x_in: *const f32, state: *mut f32, w: *const f32, res: *const f32,
        scale: f32, out: *mut f32, n: i32, stream: cudaStream_t,
    );
    fn inkwell_prefill_conv_post(
        x_in: *const f32, state: *mut f32, w: *const f32, res: *const f32,
        scale: f32, out: *mut f32, c: i32, n: i32, stream: cudaStream_t,
    );
    fn inkwell_prefill_had_in_rows(
        x: *const f32, xh: *mut f32, suh_rows: *const u64, rows: i32, k: i32,
        stream: cudaStream_t,
    );
    fn inkwell_prefill_group_gemv(
        groups: *const u8, n_groups: i32, tk: i32, tn: i32, nc: i32, kk: i32,
        stream: cudaStream_t,
    );
    fn inkwell_prefill_epilogue_gu(
        tg: *const f32, tu: *const f32, hid: *mut f32, svhg_rows: *const u64,
        svhu_rows: *const u64, rows: i32, n: i32, beta: f32, lin_beta: f32,
        stream: cudaStream_t,
    );
    fn inkwell_prefill_had_out_scatter_rows(
        t: *const f32, svh_rows: *const u64, pair_map: *const i32, y: *mut f32,
        rows: i32, n: i32, stream: cudaStream_t,
    );
    fn inkwell_pf_k8v4_pkv_mine(
        vproj: *const f32, dynkv: *const f32, vw: *const f32, state: *const f32,
        pkv_pat: *mut f32, pkv_npat: *mut i32,
        c: i32, conv_scale: f32, hd: i32, hkv: i32, stream: cudaStream_t,
    );
    fn inkwell_prefill_kv_conv(
        kproj: *const f32, vproj: *const f32, dynkv: *const f32,
        kw: *const f32, vw: *const f32, state: *mut f32,
        kdst: *mut u8, vdst: *mut u8, mdst: *mut std::ffi::c_void,
        cap: i32, pos0: i32, c: i32, wrap: i32,
        conv_scale: f32, qk_thr: f32, hd: i32, hkv: i32,
        hk_rot: i32, hv_rot: i32, pkv_pat: *const f32,
        pkv_idx: *mut u8, pkv_npat: *const i32,
        stream: cudaStream_t,
    );
    fn inkwell_prefill_attn(
        k: *const u8, v: *const u8, meta: *const std::ffi::c_void,
        q: *const f32, bias: *const f32, out: *mut f32,
        c: i32, pos0: i32, nh: i32, n_kv_head: i32, kv_cap: i32, swa_win: i32,
        scale: f32, hk_rot: i32, hv_rot: i32,
        pkv_pat: *const f32, pkv_idx: *const u8, stream: cudaStream_t,
    );
}

fn lcg(seed: u64, n: usize) -> Vec<f32> {
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n).map(|_| {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((st >> 40) & 0xffffff) as f32 / 16777216.0;
        v * 2.0 - 1.0
    }).collect()
}

fn f16_bits(vals: impl Iterator<Item = f64>) -> Vec<u16> {
    vals.map(refops::f64_to_f16).collect()
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn chunk_fir_conv_matches_serial_steps() {
    common::with_ctx(|c: &mut Ctx| {
        c.reset();
        let (n, ck) = (2304usize, 7usize);
        let x = lcg(1, ck * n);
        let w = lcg(2, n * 4);
        let res = lcg(3, ck * n);
        let st0 = lcg(4, 3 * n);
        let dx = c.upload_f32(&x);
        let dw = c.upload_f32(&w);
        let dr = c.upload_f32(&res);
        let dst_b = c.upload_f32(&st0);
        let dst_s = c.upload_f32(&st0);
        let out_b = c.arena.alloc(ck * n * 4).expect("out_b");
        let out_s = c.arena.alloc(ck * n * 4).expect("out_s");
        let stream = &c.gpu.streams.compute;
        let scale = 0.447_213_6;
        unsafe {
            inkwell_prefill_conv_post(
                dx.as_f32(), dst_b.as_f32(), dw.as_f32(), dr.as_f32(), scale,
                out_b.as_f32(), ck as i32, n as i32, stream.raw(),
            );
            for t in 0..ck {
                inkwell_conv_post(
                    dx.as_f32().add(t * n), dst_s.as_f32(), dw.as_f32(),
                    dr.as_f32().add(t * n), scale, out_s.as_f32().add(t * n),
                    n as i32, stream.raw(),
                );
            }
        }
        stream.synchronize().expect("sync");
        let ob = c.download_f32(out_b, ck * n, stream);
        let os = c.download_f32(out_s, ck * n, stream);
        assert!(maxdiff(&ob, &os) <= 1.0e-6, "conv output diff {}", maxdiff(&ob, &os));
        let sb = c.download_f32(dst_b, 3 * n, stream);
        let ss = c.download_f32(dst_s, 3 * n, stream);
        assert!(maxdiff(&sb, &ss) <= 1.0e-6, "conv state diff {}", maxdiff(&sb, &ss));
    });
}

#[test]
fn chunk_had_in_rows_matches_batched_had() {
    common::with_ctx(|c: &mut Ctx| {
        c.reset();
        let (k, rows) = (256usize, 6usize);
        let x = lcg(10, rows * k);
        let suh: Vec<u16> = f16_bits((0..k).map(|i| 0.5 + (i % 7) as f64 * 0.1));
        let dx = c.upload_f32(&x);
        let ds = c.upload_bytes(&u16_bytes(&suh));
        let xh_ref = c.arena.alloc(rows * k * 4).expect("xh_ref");
        let xh = c.arena.alloc(rows * k * 4).expect("xh");
        let ptrs = vec![ds.as_ptr() as u64; rows];
        let dptrs = c.upload_bytes(&ptrs.iter().flat_map(|p| p.to_le_bytes()).collect::<Vec<_>>());
        let stream = &c.gpu.streams.compute;
        exl3::had_in_b(&dx, &ds, &xh_ref, k, rows, stream).expect("had_in_b");
        unsafe {
            inkwell_prefill_had_in_rows(dx.as_f32(), xh.as_f32(), dptrs.as_const_ptr().cast(), rows as i32, k as i32, stream.raw());
        }
        stream.synchronize().expect("sync");
        let a = c.download_f32(xh_ref, rows * k, stream);
        let b = c.download_f32(xh, rows * k, stream);
        assert!(maxdiff(&a, &b) <= 1.0e-6, "had_in diff {}", maxdiff(&a, &b));
    });
}

#[test]
fn chunk_group_gemv4_matches_gemv_batched_all_rates() {
    common::with_ctx(|c: &mut Ctx| {
        c.reset();
        let (tk, tn) = (16usize, 8usize);
        let (k, n) = (tk * 16, tn * 16);
        let rates = [
            Rate { ka: 1, halfk: true },
            Rate { ka: 2, halfk: false },
            Rate { ka: 2, halfk: true },
            Rate { ka: 3, halfk: false },
            Rate { ka: 3, halfk: true },
            Rate { ka: 4, halfk: false },
        ];
        let xh = lcg(77, 4 * k);
        let dxh = c.upload_f32(&xh);
        for (ri, &rate) in rates.iter().enumerate() {
            let words = rate.words();
            let mut st = 0x1234u64 + ri as u64;
            let trel: Vec<u16> = (0..tk * tn * words * 2).map(|_| {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17; st as u16
            }).collect();
            let dtrel = c.upload_bytes(&u16_bytes(&trel));
            let out_g = c.arena.alloc(4 * n * 4).expect("out_g");
            let out_b = c.arena.alloc(4 * n * 4).expect("out_b");
            let mut desc = Vec::new();
            desc.extend_from_slice(&(dtrel.as_ptr() as u64).to_le_bytes());
            desc.extend_from_slice(&(dxh.as_ptr() as u64).to_le_bytes());
            desc.extend_from_slice(&(out_g.as_ptr() as u64).to_le_bytes());
            desc.extend_from_slice(&u32::from(rate.ka).to_le_bytes());
            desc.extend_from_slice(&u32::from(rate.halfk).to_le_bytes());
            let ddesc = c.upload_bytes(&desc);
            let stream = &c.gpu.streams.compute;
            unsafe {
                inkwell_prefill_group_gemv(ddesc.as_const_ptr(), 1, tk as i32, tn as i32, 4, 2 * i32::from(rate.ka) + i32::from(rate.halfk), stream.raw());
            }
            exl3::gemv_batched(&dtrel, &dxh, &out_b, 4, k, n, rate, 1, stream).expect("gemv_batched");
            stream.synchronize().expect("sync");
            let a = c.download_f32(out_b, 4 * n, stream);
            let b = c.download_f32(out_g, 4 * n, stream);
            let d = maxdiff(&a, &b);
            assert!(d <= 2.0e-4, "rate K{} m4 diff {d}", rate.ka);
            c.arena.reset();
        }
    });
}

#[test]
fn chunk_epilogue_gu_and_scatter_match_reference() {
    common::with_ctx(|c: &mut Ctx| {
        c.reset();
        let (rows, n) = (4usize, 128usize);
        let tg = lcg(21, rows * n);
        let tu = lcg(22, rows * n);
        let td = lcg(23, rows * n);
        let svhg: Vec<u16> = f16_bits((0..n).map(|i| 0.5 + (i % 9) as f64 * 0.1));
        let svhu: Vec<u16> = f16_bits((0..n).map(|i| 0.4 + (i % 11) as f64 * 0.1));
        let svhd: Vec<u16> = f16_bits((0..n).map(|i| 0.6 + (i % 5) as f64 * 0.1));
        let dtg = c.upload_f32(&tg);
        let dtu = c.upload_f32(&tu);
        let dtd = c.upload_f32(&td);
        let dsg = c.upload_bytes(&u16_bytes(&svhg));
        let dsu = c.upload_bytes(&u16_bytes(&svhu));
        let dsd = c.upload_bytes(&u16_bytes(&svhd));
        let dhid = c.arena.alloc(rows * n * 4).expect("hid");
        let dy = c.arena.alloc(rows * n * 4).expect("y");
        let ptrg = vec![dsg.as_ptr() as u64; rows];
        let ptru = vec![dsu.as_ptr() as u64; rows];
        let ptrd = vec![dsd.as_ptr() as u64; rows];
        let dpg = c.upload_bytes(&ptrg.iter().flat_map(|p| p.to_le_bytes()).collect::<Vec<_>>());
        let dpu = c.upload_bytes(&ptru.iter().flat_map(|p| p.to_le_bytes()).collect::<Vec<_>>());
        let dpd = c.upload_bytes(&ptrd.iter().flat_map(|p| p.to_le_bytes()).collect::<Vec<_>>());
        let pair_map: [i32; 4] = [2, 0, 3, 1];
        let dpm = c.upload_bytes(&pair_map.iter().flat_map(|p| p.to_le_bytes()).collect::<Vec<_>>());
        let bg = c.arena.alloc(rows * n * 4).expect("bg");
        let bu = c.arena.alloc(rows * n * 4).expect("bu");
        let bd = c.arena.alloc(rows * n * 4).expect("bd");
        let stream = &c.gpu.streams.compute;
        unsafe {
            inkwell_prefill_epilogue_gu(
                dtg.as_f32(), dtu.as_f32(), dhid.as_f32(), dpg.as_const_ptr().cast(),
                dpu.as_const_ptr().cast(), rows as i32, n as i32, 4.0, 25.0, stream.raw(),
            );
            inkwell_prefill_had_out_scatter_rows(
                dtd.as_f32(), dpd.as_const_ptr().cast(), dpm.as_const_ptr().cast(),
                dy.as_f32(), rows as i32, n as i32, stream.raw(),
            );
        }
        // Reference via had_out_b + CPU SiTU.
        exl3::had_out_b(&dtg, &dsg, &bg, n, 1, rows * n, rows, stream).expect("had_out g");
        exl3::had_out_b(&dtu, &dsu, &bu, n, 1, rows * n, rows, stream).expect("had_out u");
        exl3::had_out_b(&dtd, &dsd, &bd, n, 1, rows * n, rows, stream).expect("had_out d");
        stream.synchronize().expect("sync");
        let gv = c.download_f32(bg, rows * n, stream);
        let uv = c.download_f32(bu, rows * n, stream);
        let mut hid_ref = vec![0f32; rows * n];
        for i in 0..rows * n {
            let a = (4.0f32 * (gv[i] / 4.0).tanh()) / (1.0 + (-gv[i]).exp());
            let b = 25.0f32 * (uv[i] / 25.0).tanh();
            hid_ref[i] = a * b;
        }
        let hid = c.download_f32(dhid, rows * n, stream);
        assert!(maxdiff(&hid_ref, &hid) <= 2.0e-5, "epilogue diff {}", maxdiff(&hid_ref, &hid));
        let dv = c.download_f32(bd, rows * n, stream);
        let mut y_ref = vec![0f32; rows * n];
        for r in 0..rows {
            let pair = pair_map[r] as usize;
            y_ref[pair * n..(pair + 1) * n].copy_from_slice(&dv[r * n..(r + 1) * n]);
        }
        let y = c.download_f32(dy, rows * n, stream);
        assert!(maxdiff(&y_ref, &y) <= 1.0e-6, "scatter diff {}", maxdiff(&y_ref, &y));
    });
}

#[test]
fn chunk_attn_matches_reference_across_swa_wrap() {
    common::with_ctx(|c: &mut Ctx| {
        c.reset();
        let (nh, hkv, hd) = (24usize, 8usize, 128usize);
        let (pos0, ck, swa, cap) = (1020usize, 8usize, 1024usize, 1100usize);
        let scale = 0.088_388_35f32;
        // K/V half caches [hkv][cap][hd]; fill only rows up to max qpos.
        let max_row = pos0 + ck;
        let mut kbits = vec![0u16; hkv * cap * hd];
        let mut vbits = vec![0u16; hkv * cap * hd];
        for h in 0..hkv {
            for r in 0..max_row {
                for d in 0..hd {
                    let kv = (((h * 7 + r * 3 + d * 5) % 19) as i32 - 9) as f64 * 0.0625;
                    let vv = (((h * 5 + r * 11 + d * 13) % 17) as i32 - 8) as f64 * 0.0625;
                    kbits[(h * cap + r) * hd + d] = refops::f64_to_f16(kv);
                    vbits[(h * cap + r) * hd + d] = refops::f64_to_f16(vv);
                }
            }
        }
        let q = lcg(31, ck * nh * hd);
        let mut bias = vec![0f32; ck * nh * 1025];
        let braw = lcg(32, ck * nh * 1025);
        for i in 0..bias.len() {
            bias[i] = braw[i] * 0.5;
        }
        let dk = c.upload_bytes(&u16_bytes(&kbits));
        let dv = c.upload_bytes(&u16_bytes(&vbits));
        let dq = c.upload_f32(&q);
        let db = c.upload_f32(&bias);
        let dout = c.arena.alloc(ck * nh * hd * 4).expect("out");
        let stream = &c.gpu.streams.compute;
        unsafe {
            inkwell_prefill_attn(
                dk.as_const_ptr(), dv.as_const_ptr(), std::ptr::null(),
                dq.as_f32(), db.as_f32(),
                dout.as_f32(), ck as i32, pos0 as i32, nh as i32, hkv as i32,
                cap as i32, swa as i32, scale, 0, 0, std::ptr::null(), std::ptr::null(), stream.raw(),
            );
        }
        stream.synchronize().expect("sync");
        let out = c.download_f32(dout, ck * nh * hd, stream);
        // f64 reference.
        let kf: Vec<f32> = kbits.iter().map(|&b| refops::f16_to_f64(b) as f32).collect();
        let vf: Vec<f32> = vbits.iter().map(|&b| refops::f16_to_f64(b) as f32).collect();
        let mut worst = 0f64;
        for t in 0..ck {
            let qp = pos0 + t;
            let kstart = (qp + 1).saturating_sub(swa);
            for h in 0..nh {
                let hk = h / 3;
                let mut scores = Vec::new();
                for kj in kstart..=qp {
                    let mut dot = 0f64;
                    for d in 0..hd {
                        let qv = f64::from(q[((t * nh + h) * hd) + d]);
                        dot += qv * f64::from(kf[(hk * cap + kj) * hd + d]);
                    }
                    let dist = (qp - kj).min(1024);
                    let s = dot * f64::from(scale) + f64::from(bias[((t * nh + h) * 1025) + dist]);
                    scores.push((s, kj));
                }
                let mx = scores.iter().map(|x| x.0).fold(0f64, f64::max);
                let mut den = (-mx).exp();
                for &(s, _) in &scores {
                    den += (s - mx).exp();
                }
                for d in 0..hd {
                    let mut acc = 0f64;
                    for &(s, kj) in &scores {
                        acc += (s - mx).exp() * f64::from(vf[(hk * cap + kj) * hd + d]);
                    }
                    let got = f64::from(out[((t * nh + h) * hd) + d]);
                    worst = worst.max((got - acc / den).abs());
                }
            }
        }
        assert!(worst <= 5.0e-4, "attention max abs diff {worst:.3e}");
    });
}

#[test]
fn chunk_attn_matches_reference_with_wrapped_swa_ring() {
    common::with_ctx(|c: &mut Ctx| {
        c.reset();
        let (nh, hkv, hd) = (24usize, 8usize, 128usize);
        let (swa, ck) = (64usize, 40usize);
        let cap = swa + ck;
        let pos0 = 150usize; // pos0 > cap forces wrapped ring indexing modulo cap
        let scale = 0.088_388_35f32;
        let mut kbits = vec![0u16; hkv * cap * hd];
        let mut vbits = vec![0u16; hkv * cap * hd];
        for h in 0..hkv {
            for r in 0..cap {
                for d in 0..hd {
                    let kv = (((h * 7 + r * 3 + d * 5) % 19) as i32 - 9) as f64 * 0.0625;
                    let vv = (((h * 5 + r * 11 + d * 13) % 17) as i32 - 8) as f64 * 0.0625;
                    kbits[(h * cap + r) * hd + d] = refops::f64_to_f16(kv);
                    vbits[(h * cap + r) * hd + d] = refops::f64_to_f16(vv);
                }
            }
        }
        let q = lcg(131, ck * nh * hd);
        let bias: Vec<f32> = lcg(132, ck * nh * 1025).into_iter().map(|x| x * 0.5).collect();
        let dk = c.upload_bytes(&u16_bytes(&kbits));
        let dv = c.upload_bytes(&u16_bytes(&vbits));
        let dq = c.upload_f32(&q);
        let db = c.upload_f32(&bias);
        let dout = c.arena.alloc(ck * nh * hd * 4).expect("out");
        let stream = &c.gpu.streams.compute;
        unsafe {
            inkwell_prefill_attn(
                dk.as_const_ptr(), dv.as_const_ptr(), std::ptr::null(),
                dq.as_f32(), db.as_f32(),
                dout.as_f32(), ck as i32, pos0 as i32, nh as i32, hkv as i32,
                cap as i32, swa as i32, scale, 0, 0, std::ptr::null(), std::ptr::null(), stream.raw(),
            );
        }
        stream.synchronize().expect("sync");
        let out = c.download_f32(dout, ck * nh * hd, stream);
        let kf: Vec<f32> = kbits.iter().map(|&b| refops::f16_to_f64(b) as f32).collect();
        let vf: Vec<f32> = vbits.iter().map(|&b| refops::f16_to_f64(b) as f32).collect();
        let mut worst = 0f64;
        for t in 0..ck {
            let qp = pos0 + t;
            let kstart = (qp + 1).saturating_sub(swa);
            for h in 0..nh {
                let hk = h / 3;
                let mut scores = Vec::with_capacity(swa);
                for kj in kstart..=qp {
                    let slot = kj % cap;
                    let mut dot = 0f64;
                    for d in 0..hd {
                        let qv = f64::from(q[((t * nh + h) * hd) + d]);
                        dot += qv * f64::from(kf[(hk * cap + slot) * hd + d]);
                    }
                    let dist = (qp - kj).min(1024);
                    let s = dot * f64::from(scale) + f64::from(bias[((t * nh + h) * 1025) + dist]);
                    scores.push((s, slot));
                }
                let mx = scores.iter().map(|x| x.0).fold(0f64, f64::max);
                let mut den = (-mx).exp();
                for &(s, _) in &scores {
                    den += (s - mx).exp();
                }
                for d in 0..hd {
                    let mut acc = 0f64;
                    for &(s, slot) in &scores {
                        acc += (s - mx).exp() * f64::from(vf[(hk * cap + slot) * hd + d]);
                    }
                    let got = f64::from(out[((t * nh + h) * hd) + d]);
                    worst = worst.max((got - acc / den).abs());
                }
            }
        }
        assert!(worst <= 5.0e-4, "wrapped SWA attention max abs diff {worst:.3e}");
    });
}

#[test]
fn chunk_attn_k8v4_compact_and_wrapped_matches_refops() {
    // Default K8V4 mode: Dual Hadamard H128-K8 + H128-V4.
    let (nh, hkv, hd) = (24usize, 8usize, 128usize);
    let ch = hkv * hd;
    let scale = 0.088_388_35f32;
    for (pos0, swa, cap, ck, seed) in [
        (0usize, 0usize, 64usize, 40usize, 231u64),
        (150usize, 64usize, 104usize, 40usize, 232u64),
    ] {
        common::with_ctx(|c: &mut Ctx| {
            c.reset();
            let (fill_pos0, fill_len) = if swa > 0 { (pos0 + ck - cap, cap) } else { (0, pos0 + ck) };
            let kproj: Vec<f32> = lcg(seed, fill_len * ch).into_iter().map(|x| x * 0.5).collect();
            let vproj: Vec<f32> = lcg(seed + 1, fill_len * ch).into_iter().map(|x| x * 0.5).collect();
            let kw = lcg(seed + 2, ch * 4);
            let vw = lcg(seed + 3, ch * 4);
            let st0: Vec<f32> = lcg(seed + 4, 6 * ch).into_iter().map(|x| x * 0.25).collect();
            let q = lcg(seed + 5, ck * nh * hd);
            let bias: Vec<f32> = lcg(seed + 6, ck * nh * 1025).into_iter().map(|x| x * 0.5).collect();

            let d_kp = c.upload_f32(&kproj);
            let d_vp = c.upload_f32(&vproj);
            let d_kw = c.upload_f32(&kw);
            let d_vw = c.upload_f32(&vw);
            let d_st_f16 = c.upload_f32(&st0);
            let d_st_k8 = c.upload_f32(&st0);
            let d_fk = c.arena.alloc(hkv * cap * hd * 2).expect("fk");
            let d_fv = c.arena.alloc(hkv * cap * hd * 2).expect("fv");
            let d_kk = c.arena.alloc(hkv * cap * hd).expect("kk");
            let d_kv = c.arena.alloc(hkv * cap * 64).expect("kv");
            let d_km = c.arena.alloc(hkv * cap * 12).expect("km");
            let d_q = c.upload_f32(&q);
            let d_b = c.upload_f32(&bias);
            let d_out_f16 = c.arena.alloc(ck * nh * hd * 4).expect("out_f16");
            let d_out_k8 = c.arena.alloc(ck * nh * hd * 4).expect("out_k8");
            let stream = &c.gpu.streams.compute;
            let wrap = i32::from(swa > 0);
            unsafe {
                inkwell_prefill_kv_conv(
                    d_kp.as_f32(), d_vp.as_f32(), std::ptr::null(), d_kw.as_f32(), d_vw.as_f32(),
                    d_st_f16.as_f32(), d_fk.as_ptr(), d_fv.as_ptr(), std::ptr::null_mut(),
                    cap as i32, fill_pos0 as i32, fill_len as i32, wrap,
                    0.447_213_6, 22.627_417, hd as i32, hkv as i32,
                    0, 0, std::ptr::null(), std::ptr::null_mut(), std::ptr::null(),
                    stream.raw(),
                );
                inkwell_prefill_kv_conv(
                    d_kp.as_f32(), d_vp.as_f32(), std::ptr::null(), d_kw.as_f32(), d_vw.as_f32(),
                    d_st_k8.as_f32(), d_kk.as_ptr(), d_kv.as_ptr(), d_km.as_ptr().cast(),
                    cap as i32, fill_pos0 as i32, fill_len as i32, wrap,
                    0.447_213_6, 22.627_417, hd as i32, hkv as i32,
                    1, 1, std::ptr::null(), std::ptr::null_mut(), std::ptr::null(),
                    stream.raw(),
                );
                inkwell_prefill_attn(
                    d_fk.as_const_ptr(), d_fv.as_const_ptr(), std::ptr::null(),
                    d_q.as_f32(), d_b.as_f32(), d_out_f16.as_f32(),
                    ck as i32, pos0 as i32, nh as i32, hkv as i32,
                    cap as i32, swa as i32, scale,
                    0, 0, std::ptr::null(), std::ptr::null(), stream.raw(),
                );
                inkwell_prefill_attn(
                    d_kk.as_const_ptr(), d_kv.as_const_ptr(), d_km.as_const_ptr().cast(),
                    d_q.as_f32(), d_b.as_f32(), d_out_k8.as_f32(),
                    ck as i32, pos0 as i32, nh as i32, hkv as i32,
                    cap as i32, swa as i32, scale,
                    1, 1, std::ptr::null(), std::ptr::null(), stream.raw(),
                );
            }
            stream.synchronize().expect("sync");
            let out_f16 = c.download_f32(d_out_f16, ck * nh * hd, stream);
            let out_k8 = c.download_f32(d_out_k8, ck * nh * hd, stream);
            let kk16 = c.download_u16(d_kk, hkv * cap * hd / 2, stream);
            let kv16 = c.download_u16(d_kv, hkv * cap * 64 / 2, stream);
            let km16 = c.download_u16(d_km, hkv * cap * 6, stream);

            // FP64 reference over the exact H128-K8 / H128-V4 rows stored by pf_kv_conv_kernel.
            let mut want_k8 = vec![0f32; ck * nh * hd];
            for t in 0..ck {
                let qp = pos0 + t;
                let kstart = if swa > 0 { (qp + 1).saturating_sub(swa) } else { 0 };
                for h in 0..nh {
                    let hk = h / 3;
                    let q64: Vec<f64> = q[(t * nh + h) * hd..(t * nh + h + 1) * hd]
                        .iter().map(|&x| f64::from(x)).collect();
                    let qh = refops::inkling::had128(&q64);
                    let mut scores = Vec::with_capacity(qp + 1 - kstart);
                    for kj in kstart..=qp {
                        let slot = if swa > 0 { kj % cap } else { kj };
                        let m_off = (hk * cap + slot) * 6;
                        let k_off = (hk * cap + slot) * (hd / 2);
                        let mut dot = 0f64;
                        for g in 0..2usize {
                            let ksc = refops::f16_to_f64(km16[m_off + g]);
                            for i in 0..32usize {
                                let w = kk16[k_off + g * 32 + i];
                                let d0 = g * 64 + 2 * i;
                                dot += qh[d0] * f64::from((w & 0xff) as u8 as i8) * ksc;
                                dot += qh[d0 + 1] * f64::from((w >> 8) as u8 as i8) * ksc;
                            }
                        }
                        let dist = (qp - kj).min(1024);
                        let s = dot * f64::from(scale) + f64::from(bias[(t * nh + h) * 1025 + dist]);
                        scores.push((s, slot));
                    }
                    let mx = scores.iter().map(|x| x.0).fold(0f64, f64::max);
                    let mut den = (-mx).exp();
                    for &(s, _) in &scores {
                        den += (s - mx).exp();
                    }
                    let mut acc = vec![0f64; hd];
                    for &(s, slot) in &scores {
                        let p = (s - mx).exp();
                        let m_off = (hk * cap + slot) * 6;
                        let v_off = (hk * cap + slot) * 32;
                        for g in 0..2usize {
                            let vsc = refops::f16_to_f64(km16[m_off + 2 + 2 * g]);
                            let vmn = refops::f16_to_f64(km16[m_off + 3 + 2 * g]);
                            for i in 0..16usize {
                                let w = kv16[v_off + g * 16 + i];
                                let d0 = g * 64 + 4 * i;
                                acc[d0]     += p * (f64::from(w & 0xf) * vsc + vmn);
                                acc[d0 + 1] += p * (f64::from((w >> 4) & 0xf) * vsc + vmn);
                                acc[d0 + 2] += p * (f64::from((w >> 8) & 0xf) * vsc + vmn);
                                acc[d0 + 3] += p * (f64::from((w >> 12) & 0xf) * vsc + vmn);
                            }
                        }
                    }
                    for v in &mut acc {
                        *v /= den;
                    }
                    let rot = refops::inkling::had128(&acc);
                    for d in 0..hd {
                        want_k8[(t * nh + h) * hd + d] = rot[d] as f32;
                    }
                }
            }
            let (cos_ref, sqnr_ref) = common::cosine_sqnr(&want_k8, &out_k8);
            assert!(
                cos_ref >= 0.999_9 && sqnr_ref >= 35.0,
                "k8v4 H128 prefill pos0={pos0} swa={swa} vs refops: cos={cos_ref:.9} sqnr={sqnr_ref:.1} dB"
            );
            let (cos_f16, _) = common::cosine_sqnr(&out_f16, &out_k8);
            assert!(
                cos_f16 > 0.995,
                "k8v4 H128 prefill pos0={pos0} swa={swa} vs f16: cos={cos_f16:.6}"
            );
        });
    }
}

#[test]
fn chunk_attn_k8v4_pkv_compact_and_wrapped_matches_refops() {
    // Opt-in PatternKV-V4 mode (INKWELL_KVQ_PKV=1): H128-K8 + online PatternKV-V4 mining/attention.
    let (nh, hkv, hd) = (24usize, 8usize, 128usize);
    let ch = hkv * hd;
    let scale = 0.088_388_35f32;
    let conv_scale = 0.447_213_6f32;
    for (pos0, swa, cap, ck, seed) in [
        (0usize, 0usize, 64usize, 40usize, 331u64),
        (150usize, 64usize, 104usize, 40usize, 332u64),
    ] {
        common::with_ctx(|c: &mut Ctx| {
            c.reset();
            let (fill_pos0, fill_len) = if swa > 0 { (pos0 + ck - cap, cap) } else { (0, pos0 + ck) };
            let kproj: Vec<f32> = lcg(seed, fill_len * ch).into_iter().map(|x| x * 0.5).collect();
            let mut vproj: Vec<f32> = lcg(seed + 1, fill_len * ch).into_iter().map(|x| x * 0.08).collect();
            // Inject shared per-head value channel patterns (with occasional outliers)
            // so online K-means mining finds strong centroids and beats plain K8V4.
            let mut proto = vec![0.0f32; hkv * 4 * hd];
            for hk in 0..hkv {
                for p in 0..4usize {
                    let raw = lcg(seed + 50 + (hk * 4 + p) as u64, hd);
                    for d in 0..hd {
                        proto[(hk * 4 + p) * hd + d] = raw[d] * 3.0;
                    }
                }
            }
            for t in 0..fill_len {
                for hk in 0..hkv {
                    let off = t * ch + hk * hd;
                    if t % 19 == 5 {
                        for d in 0..hd {
                            vproj[off + d] *= 25.0;
                        }
                    } else {
                        let p = t % 4;
                        for d in 0..hd {
                            vproj[off + d] += proto[(hk * 4 + p) * hd + d];
                        }
                    }
                }
            }
            // Near-identity static conv taps preserve channel patterns post-conv.
            let kw = vec![0.0f32; ch * 4];
            let vw = vec![0.0f32; ch * 4];
            let st0 = vec![0.0f32; 6 * ch];
            let q = lcg(seed + 5, ck * nh * hd);
            let bias: Vec<f32> = lcg(seed + 6, ck * nh * 1025).into_iter().map(|x| x * 0.5).collect();

            // CPU FP64 reference post-conv RMS-normed V rows + K-means mining.
            let mut want_pats = vec![0.0f32; hkv * refops::inkling::PKV_MAX_PAT * hd];
            for hk in 0..hkv {
                let mut v_norm = vec![[0.0f32; 128]; fill_len];
                for t in 0..fill_len {
                    let mut tmp = [0.0f64; 128];
                    let mut ss = 0.0f64;
                    for d in 0..hd {
                        let ch_idx = hk * hd + d;
                        let x3 = f64::from(vproj[t * ch + ch_idx]);
                        let v = x3 * f64::from(conv_scale);
                        tmp[d] = v;
                        ss += v * v;
                    }
                    let inv = (ss / (hd as f64) + 1e-6).sqrt().recip();
                    for d in 0..hd {
                        v_norm[t][d] = (tmp[d] * inv) as f32;
                    }
                }
                let mined = refops::inkling::pkv_mine_patterns(&v_norm);
                for (p, pat) in mined.iter().enumerate() {
                    let dst = (hk * refops::inkling::PKV_MAX_PAT + p) * hd;
                    want_pats[dst..dst + hd].copy_from_slice(pat);
                }
            }

            let d_kp = c.upload_f32(&kproj);
            let d_vp = c.upload_f32(&vproj);
            let d_kw = c.upload_f32(&kw);
            let d_vw = c.upload_f32(&vw);
            let d_st_f16 = c.upload_f32(&st0);
            let d_st_pkv = c.upload_f32(&st0);
            let d_st_plain = c.upload_f32(&st0);
            let d_fk = c.arena.alloc(hkv * cap * hd * 2).expect("fk");
            let d_fv = c.arena.alloc(hkv * cap * hd * 2).expect("fv");
            let d_pk = c.arena.alloc(hkv * cap * hd).expect("pk");
            let d_pv = c.arena.alloc(hkv * cap * 64).expect("pv");
            let d_pm = c.arena.alloc(hkv * cap * 12).expect("pm");
            let d_rk = c.arena.alloc(hkv * cap * hd).expect("rk");
            let d_rv = c.arena.alloc(hkv * cap * 64).expect("rv");
            let d_rm = c.arena.alloc(hkv * cap * 12).expect("rm");
            let d_pat = c.arena.alloc(hkv * refops::inkling::PKV_MAX_PAT * hd * 4).expect("pat");
            let d_idx = c.upload_bytes(&vec![255u8; hkv * cap]);
            let d_npat = c.upload_bytes(&vec![0u8; 256]);
            let d_q = c.upload_f32(&q);
            let d_b = c.upload_f32(&bias);
            let d_out_f16 = c.arena.alloc(ck * nh * hd * 4).expect("out_f16");
            let d_out_pkv = c.arena.alloc(ck * nh * hd * 4).expect("out_pkv");
            let d_out_plain = c.arena.alloc(ck * nh * hd * 4).expect("out_plain");
            let stream = &c.gpu.streams.compute;
            let wrap = i32::from(swa > 0);
            unsafe {
                inkwell_prefill_kv_conv(
                    d_kp.as_f32(), d_vp.as_f32(), std::ptr::null(), d_kw.as_f32(), d_vw.as_f32(),
                    d_st_f16.as_f32(), d_fk.as_ptr(), d_fv.as_ptr(), std::ptr::null_mut(),
                    cap as i32, fill_pos0 as i32, fill_len as i32, wrap,
                    conv_scale, 22.627_417, hd as i32, hkv as i32,
                    0, 0, std::ptr::null(), std::ptr::null_mut(), std::ptr::null(), stream.raw(),
                );
                inkwell_pf_k8v4_pkv_mine(
                    d_vp.as_f32(), std::ptr::null(), d_vw.as_f32(), d_st_pkv.as_f32(),
                    d_pat.as_f32(), d_npat.as_f32().cast::<i32>(),
                    fill_len as i32, conv_scale, hd as i32, hkv as i32, stream.raw(),
                );
                inkwell_prefill_kv_conv(
                    d_kp.as_f32(), d_vp.as_f32(), std::ptr::null(), d_kw.as_f32(), d_vw.as_f32(),
                    d_st_pkv.as_f32(), d_pk.as_ptr(), d_pv.as_ptr(), d_pm.as_ptr().cast(),
                    cap as i32, fill_pos0 as i32, fill_len as i32, wrap,
                    conv_scale, 22.627_417, hd as i32, hkv as i32,
                    1, 0, d_pat.as_f32().cast_const(), d_idx.as_ptr(),
                    d_npat.as_f32().cast::<i32>().cast_const(), stream.raw(),
                );
                inkwell_prefill_kv_conv(
                    d_kp.as_f32(), d_vp.as_f32(), std::ptr::null(), d_kw.as_f32(), d_vw.as_f32(),
                    d_st_plain.as_f32(), d_rk.as_ptr(), d_rv.as_ptr(), d_rm.as_ptr().cast(),
                    cap as i32, fill_pos0 as i32, fill_len as i32, wrap,
                    conv_scale, 22.627_417, hd as i32, hkv as i32,
                    1, 0, std::ptr::null(), std::ptr::null_mut(), std::ptr::null(), stream.raw(),
                );
                inkwell_prefill_attn(
                    d_fk.as_const_ptr(), d_fv.as_const_ptr(), std::ptr::null(),
                    d_q.as_f32(), d_b.as_f32(), d_out_f16.as_f32(),
                    ck as i32, pos0 as i32, nh as i32, hkv as i32,
                    cap as i32, swa as i32, scale,
                    0, 0, std::ptr::null(), std::ptr::null(), stream.raw(),
                );
                inkwell_prefill_attn(
                    d_pk.as_const_ptr(), d_pv.as_const_ptr(), d_pm.as_const_ptr().cast(),
                    d_q.as_f32(), d_b.as_f32(), d_out_pkv.as_f32(),
                    ck as i32, pos0 as i32, nh as i32, hkv as i32,
                    cap as i32, swa as i32, scale,
                    1, 0, d_pat.as_f32().cast_const(), d_idx.as_const_ptr(), stream.raw(),
                );
                inkwell_prefill_attn(
                    d_rk.as_const_ptr(), d_rv.as_const_ptr(), d_rm.as_const_ptr().cast(),
                    d_q.as_f32(), d_b.as_f32(), d_out_plain.as_f32(),
                    ck as i32, pos0 as i32, nh as i32, hkv as i32,
                    cap as i32, swa as i32, scale,
                    1, 0, std::ptr::null(), std::ptr::null(), stream.raw(),
                );
            }
            stream.synchronize().expect("sync");
            let out_f16 = c.download_f32(d_out_f16, ck * nh * hd, stream);
            let out_pkv = c.download_f32(d_out_pkv, ck * nh * hd, stream);
            let out_plain = c.download_f32(d_out_plain, ck * nh * hd, stream);
            let got_pats = c.download_f32(d_pat, hkv * refops::inkling::PKV_MAX_PAT * hd, stream);
            let got_idx: Vec<u8> = c.download_u16(d_idx, hkv * cap / 2, stream)
                .into_iter().flat_map(u16::to_le_bytes).collect();
            let got_npat_u16 = c.download_u16(d_npat, hkv * 2, stream);
            for hk in 0..hkv {
                let np = i32::from_le_bytes([
                    got_npat_u16[2 * hk] as u8, (got_npat_u16[2 * hk] >> 8) as u8,
                    got_npat_u16[2 * hk + 1] as u8, (got_npat_u16[2 * hk + 1] >> 8) as u8,
                ]);
                assert_eq!(np, refops::inkling::PKV_MAX_PAT as i32, "pkv_npat[{hk}]");
            }
            // Match each mined GPU centroid to its closest CPU centroid (avoids
            // false failures if f32 vs f64 splits a duplicate prototype cluster).
            let pat_elems = refops::inkling::PKV_MAX_PAT * hd;
            for hk in 0..hkv {
                for p in 0..refops::inkling::PKV_MAX_PAT {
                    let g_off = (hk * refops::inkling::PKV_MAX_PAT + p) * hd;
                    let gp = &got_pats[g_off..g_off + hd];
                    let best_cos = (0..refops::inkling::PKV_MAX_PAT)
                        .map(|wp| {
                            let w_off = (hk * refops::inkling::PKV_MAX_PAT + wp) * hd;
                            common::cosine_sqnr(&want_pats[w_off..w_off + hd], gp).0
                        })
                        .fold(-1.0f64, f64::max);
                    assert!(
                        best_cos >= 0.999_9,
                        "mined pattern hk={hk} p={p} best_cos={best_cos:.9} (elems={pat_elems})"
                    );
                }
            }
            let matched = got_idx.iter().filter(|&&id| id < 16).count();
            assert!(matched > 0, "expected PatternKV to match rows, got 0");

            let pk16 = c.download_u16(d_pk, hkv * cap * hd / 2, stream);
            let pv16 = c.download_u16(d_pv, hkv * cap * 64 / 2, stream);
            let pm16 = c.download_u16(d_pm, hkv * cap * 6, stream);
            let mut want_pkv = vec![0f32; ck * nh * hd];
            for t in 0..ck {
                let qp = pos0 + t;
                let kstart = if swa > 0 { (qp + 1).saturating_sub(swa) } else { 0 };
                for h in 0..nh {
                    let hk = h / 3;
                    let q64: Vec<f64> = q[(t * nh + h) * hd..(t * nh + h + 1) * hd]
                        .iter().map(|&x| f64::from(x)).collect();
                    let qh = refops::inkling::had128(&q64);
                    let mut scores = Vec::with_capacity(qp + 1 - kstart);
                    for kj in kstart..=qp {
                        let slot = if swa > 0 { kj % cap } else { kj };
                        let m_off = (hk * cap + slot) * 6;
                        let k_off = (hk * cap + slot) * (hd / 2);
                        let mut dot = 0f64;
                        for g in 0..2usize {
                            let ksc = refops::f16_to_f64(pm16[m_off + g]);
                            for i in 0..32usize {
                                let w = pk16[k_off + g * 32 + i];
                                let d0 = g * 64 + 2 * i;
                                dot += qh[d0] * f64::from((w & 0xff) as u8 as i8) * ksc;
                                dot += qh[d0 + 1] * f64::from((w >> 8) as u8 as i8) * ksc;
                            }
                        }
                        let dist = (qp - kj).min(1024);
                        let s = dot * f64::from(scale) + f64::from(bias[(t * nh + h) * 1025 + dist]);
                        scores.push((s, slot));
                    }
                    let mx = scores.iter().map(|x| x.0).fold(0f64, f64::max);
                    let mut den = (-mx).exp();
                    for &(s, _) in &scores {
                        den += (s - mx).exp();
                    }
                    let mut acc = vec![0f64; hd];
                    for &(s, slot) in &scores {
                        let p = (s - mx).exp();
                        let m_off = (hk * cap + slot) * 6;
                        let v_off = (hk * cap + slot) * 32;
                        let pid = usize::from(got_idx[hk * cap + slot]);
                        for g in 0..2usize {
                            let vsc = refops::f16_to_f64(pm16[m_off + 2 + 2 * g]);
                            let vmn = refops::f16_to_f64(pm16[m_off + 3 + 2 * g]);
                            for i in 0..16usize {
                                let w = pv16[v_off + g * 16 + i];
                                let d0 = g * 64 + 4 * i;
                                let mut v0 = f64::from(w & 0xf) * vsc + vmn;
                                let mut v1 = f64::from((w >> 4) & 0xf) * vsc + vmn;
                                let mut v2 = f64::from((w >> 8) & 0xf) * vsc + vmn;
                                let mut v3 = f64::from((w >> 12) & 0xf) * vsc + vmn;
                                if pid < refops::inkling::PKV_MAX_PAT {
                                    let po = (hk * refops::inkling::PKV_MAX_PAT + pid) * hd + d0;
                                    v0 += f64::from(got_pats[po]);
                                    v1 += f64::from(got_pats[po + 1]);
                                    v2 += f64::from(got_pats[po + 2]);
                                    v3 += f64::from(got_pats[po + 3]);
                                }
                                acc[d0]     += p * v0;
                                acc[d0 + 1] += p * v1;
                                acc[d0 + 2] += p * v2;
                                acc[d0 + 3] += p * v3;
                            }
                        }
                    }
                    for d in 0..hd {
                        want_pkv[(t * nh + h) * hd + d] = (acc[d] / den) as f32;
                    }
                }
            }
            let (cos_ref, sqnr_ref) = common::cosine_sqnr(&want_pkv, &out_pkv);
            assert!(
                cos_ref >= 0.999_9 && sqnr_ref >= 35.0,
                "k8v4 PKV prefill pos0={pos0} swa={swa} vs refops: cos={cos_ref:.9} sqnr={sqnr_ref:.1} dB"
            );
            let (_, sqnr_pkv) = common::cosine_sqnr(&out_f16, &out_pkv);
            let (_, sqnr_plain) = common::cosine_sqnr(&out_f16, &out_plain);
            assert!(
                sqnr_pkv > sqnr_plain + 3.0,
                "k8v4 PKV prefill pos0={pos0} swa={swa}: pkv_sqnr={sqnr_pkv:.2} did not beat plain_sqnr={sqnr_plain:.2} (matched={matched})"
            );
        });
    }
}

#[test]
fn chunk_group_gemv_nc2_nc8_match_serial_rows() {
    common::with_ctx(|c: &mut Ctx| {
        c.reset();
        let tk = 72usize;
        let k = tk * 16;
        let rates = [
            Rate { ka: 1, halfk: true },
            Rate { ka: 2, halfk: false },
            Rate { ka: 2, halfk: true },
            Rate { ka: 3, halfk: false },
            Rate { ka: 3, halfk: true },
            Rate { ka: 4, halfk: false },
        ];
        for (ri, &rate) in rates.iter().enumerate() {
            let words = rate.words();
            let mut st = 0x55aa1234u64 + ri as u64;
            let max_tn = 144usize;
            let trel: Vec<u16> = (0..tk * max_tn * words * 2).map(|_| {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17; st as u16
            }).collect();
            let dtrel_all = c.upload_bytes(&u16_bytes(&trel));
            for &tn in &[72usize, 144usize] {
                let n = tn * 16;
                let trel_bytes = tk * tn * words * 4;
                let dtrel = dtrel_all.range(0, trel_bytes);
                for &nc in &[2usize, 8usize] {
                    let rows = 2 * nc;
                    let xh = lcg(91 + nc as u64 + tn as u64 + ri as u64, rows * k);
                    let dxh = c.upload_f32(&xh);
                    let out = c.arena.alloc(rows * n * 4).expect("out");
                    let mut desc = Vec::new();
                    for g in 0..2usize {
                        desc.extend_from_slice(&(dtrel.as_ptr() as u64).to_le_bytes());
                        desc.extend_from_slice(&(unsafe { dxh.as_ptr().add(g * nc * k * 4) } as u64).to_le_bytes());
                        desc.extend_from_slice(&(unsafe { out.as_ptr().add(g * nc * n * 4) } as u64).to_le_bytes());
                        desc.extend_from_slice(&u32::from(rate.ka).to_le_bytes());
                        desc.extend_from_slice(&u32::from(rate.halfk).to_le_bytes());
                    }
                    let ddesc = c.upload_bytes(&desc);
                    let stream = &c.gpu.streams.compute;
                    let kk = 2 * i32::from(rate.ka) + i32::from(rate.halfk);
                    unsafe {
                        inkwell_prefill_group_gemv(
                            ddesc.as_const_ptr(), 2, tk as i32, tn as i32, nc as i32, kk,
                            stream.raw(),
                        );
                    }
                    let got = c.download_f32(out, rows * n, stream);
                    for r in 0..rows {
                        let xr = c.arena.alloc(n * 4).expect("row t");
                        let xh_r = dxh.range(r * k * 4, k * 4);
                        exl3::gemv_m1(&dtrel, &xh_r, &xr, k, n, rate, 1, stream).expect("gemv_m1");
                        let want = c.download_f32(xr, n, stream);
                        let d = maxdiff(&want, &got[r * n..(r + 1) * n]);
                        assert!(d <= 2.0e-4, "rate K{} tn{tn} nc{nc} row {r} diff {d}", rate.ka);
                    }
                }
            }
        }
    });
}

#[test]
fn chunk_attn_k8v4_flash_edge_cases_match_refops() {
    // Covers non-multiple C (1, 17, 128), pos0 > kRelExtent (1024) exercising
    // both the cached bias_far fast path and the dist=1024 transition tile,
    // Dual H128 (hk=1, hv=1), PatternKV-V4 (hk=1, hv=0, pkv), naive K8V4
    // (hk=0, hv=0), wrapped SWA ring, and an all-zero Q row.
    let (nh, hkv, hd) = (24usize, 8usize, 128usize);
    let ch = hkv * hd;
    let scale = 0.088_388_35f32;
    let conv_scale = 0.447_213_6f32;
    let cases = [
        // (pos0, swa, cap, ck, hk_rot, hv_rot, use_pkv, seed)
        (1100usize, 0usize, 1104usize, 1usize, 1i32, 1i32, false, 401u64),
        (1100usize, 0usize, 1120usize, 17usize, 1i32, 1i32, false, 402u64),
        (0usize, 0usize, 128usize, 128usize, 1i32, 1i32, false, 403u64),
        (1100usize, 0usize, 1120usize, 17usize, 0i32, 0i32, false, 404u64),
        (1100usize, 0usize, 1120usize, 17usize, 1i32, 0i32, true, 405u64),
        (200usize, 64usize, 81usize, 17usize, 0i32, 0i32, false, 406u64),
    ];
    for (pos0, swa, cap, ck, hk_rot, hv_rot, use_pkv, seed) in cases {
        common::with_ctx(|ctx: &mut Ctx| {
            ctx.reset();
            let (fill_pos0, fill_len) = if swa > 0 {
                (pos0 + ck - cap, cap)
            } else {
                (0, pos0 + ck)
            };
            let kproj: Vec<f32> = lcg(seed, fill_len * ch).into_iter().map(|val| val * 0.5).collect();
            let mut vproj: Vec<f32> = lcg(seed + 1, fill_len * ch)
                .into_iter()
                .map(|val| val * if use_pkv { 0.08 } else { 0.5 })
                .collect();
            if use_pkv {
                let mut proto = vec![0.0f32; hkv * 4 * hd];
                for hk in 0..hkv {
                    for pat in 0..4usize {
                        let raw = lcg(seed + 50 + (hk * 4 + pat) as u64, hd);
                        let dst = (hk * 4 + pat) * hd;
                        for dim in 0..hd {
                            proto[dst + dim] = raw[dim] * 3.0;
                        }
                    }
                }
                for tok in 0..fill_len {
                    for hk in 0..hkv {
                        let off = tok * ch + hk * hd;
                        let pat = tok % 4;
                        let src = (hk * 4 + pat) * hd;
                        for dim in 0..hd {
                            vproj[off + dim] += proto[src + dim];
                        }
                    }
                }
            }
            let kw = if use_pkv {
                vec![0.0f32; ch * 4]
            } else {
                lcg(seed + 2, ch * 4)
            };
            let vw = if use_pkv {
                vec![0.0f32; ch * 4]
            } else {
                lcg(seed + 3, ch * 4)
            };
            let st0: Vec<f32> = if use_pkv {
                vec![0.0f32; 6 * ch]
            } else {
                lcg(seed + 4, 6 * ch).into_iter().map(|val| val * 0.25).collect()
            };
            let mut q = lcg(seed + 5, ck * nh * hd);
            if ck == 17 && !use_pkv && hk_rot == 0 {
                // Exercise the qmax == 0 guard on one query row.
                for val in &mut q[..hd] {
                    *val = 0.0;
                }
            }
            let bias: Vec<f32> = lcg(seed + 6, ck * nh * 1025)
                .into_iter()
                .map(|val| val * 0.5)
                .collect();

            let d_kp = ctx.upload_f32(&kproj);
            let d_vp = ctx.upload_f32(&vproj);
            let d_kw = ctx.upload_f32(&kw);
            let d_vw = ctx.upload_f32(&vw);
            let d_st = ctx.upload_f32(&st0);
            let d_kk = ctx.arena.alloc(hkv * cap * hd).expect("kk");
            let d_kv = ctx.arena.alloc(hkv * cap * 64).expect("kv");
            let d_km = ctx.arena.alloc(hkv * cap * 12).expect("km");
            let d_pat = if use_pkv {
                Some(ctx.arena.alloc(hkv * refops::inkling::PKV_MAX_PAT * hd * 4).expect("pat"))
            } else {
                None
            };
            let d_idx = if use_pkv {
                Some(ctx.upload_bytes(&vec![255u8; hkv * cap]))
            } else {
                None
            };
            let d_npat = if use_pkv {
                Some(ctx.upload_bytes(&vec![0u8; 256]))
            } else {
                None
            };
            let d_q = ctx.upload_f32(&q);
            let d_b = ctx.upload_f32(&bias);
            let d_out = ctx.arena.alloc(ck * nh * hd * 4).expect("out");
            let stream = &ctx.gpu.streams.compute;
            let wrap = i32::from(swa > 0);
            unsafe {
                if let (Some(pat), Some(npat)) = (&d_pat, &d_npat) {
                    inkwell_pf_k8v4_pkv_mine(
                        d_vp.as_f32(), std::ptr::null(), d_vw.as_f32(), d_st.as_f32(),
                        pat.as_f32(), npat.as_f32().cast::<i32>(),
                        fill_len as i32, conv_scale, hd as i32, hkv as i32, stream.raw(),
                    );
                }
                let pat_ptr = d_pat.as_ref().map_or(std::ptr::null(), |buf| buf.as_f32().cast_const());
                let idx_mut = d_idx.as_ref().map_or(std::ptr::null_mut(), inkwell_cuda::DeviceSlice::as_ptr);
                let idx_ptr = d_idx.as_ref().map_or(std::ptr::null(), inkwell_cuda::DeviceSlice::as_const_ptr);
                let npat_ptr = d_npat.as_ref().map_or(std::ptr::null(), |buf| buf.as_f32().cast::<i32>().cast_const());
                inkwell_prefill_kv_conv(
                    d_kp.as_f32(), d_vp.as_f32(), std::ptr::null(), d_kw.as_f32(), d_vw.as_f32(),
                    d_st.as_f32(), d_kk.as_ptr(), d_kv.as_ptr(), d_km.as_ptr().cast(),
                    cap as i32, fill_pos0 as i32, fill_len as i32, wrap,
                    conv_scale, 22.627_417, hd as i32, hkv as i32,
                    hk_rot, hv_rot, pat_ptr, idx_mut, npat_ptr, stream.raw(),
                );
                inkwell_prefill_attn(
                    d_kk.as_const_ptr(), d_kv.as_const_ptr(), d_km.as_const_ptr().cast(),
                    d_q.as_f32(), d_b.as_f32(), d_out.as_f32(),
                    ck as i32, pos0 as i32, nh as i32, hkv as i32,
                    cap as i32, swa as i32, scale,
                    hk_rot, hv_rot, pat_ptr, idx_ptr, stream.raw(),
                );
            }
            stream.synchronize().expect("sync");
            let out = ctx.download_f32(d_out, ck * nh * hd, stream);
            let kk16 = ctx.download_u16(d_kk, hkv * cap * hd / 2, stream);
            let kv16 = ctx.download_u16(d_kv, hkv * cap * 64 / 2, stream);
            let km16 = ctx.download_u16(d_km, hkv * cap * 6, stream);
            let got_pats = d_pat.map(|buf| {
                ctx.download_f32(buf, hkv * refops::inkling::PKV_MAX_PAT * hd, stream)
            });
            let got_idx = d_idx.map(|buf| {
                ctx.download_u16(buf, hkv * cap / 2, stream)
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<u8>>()
            });

            let mut want = vec![0f32; ck * nh * hd];
            for tok in 0..ck {
                let qp = pos0 + tok;
                let kstart = if swa > 0 { (qp + 1).saturating_sub(swa) } else { 0 };
                for head in 0..nh {
                    let hk = head / 3;
                    let q64: Vec<f64> = q[(tok * nh + head) * hd..(tok * nh + head + 1) * hd]
                        .iter()
                        .map(|&val| f64::from(val))
                        .collect();
                    let qrot = if hk_rot != 0 {
                        refops::inkling::had128(&q64)
                    } else {
                        q64
                    };
                    let mut scores = Vec::with_capacity(qp + 1 - kstart);
                    for kj in kstart..=qp {
                        let slot = if swa > 0 { kj % cap } else { kj };
                        let m_off = (hk * cap + slot) * 6;
                        let k_off = (hk * cap + slot) * (hd / 2);
                        let mut dot = 0f64;
                        for grp in 0..2usize {
                            let ksc = refops::f16_to_f64(km16[m_off + grp]);
                            for idx in 0..32usize {
                                let word = kk16[k_off + grp * 32 + idx];
                                let dim0 = grp * 64 + 2 * idx;
                                dot += qrot[dim0] * f64::from((word & 0xff) as u8 as i8) * ksc;
                                dot += qrot[dim0 + 1] * f64::from((word >> 8) as u8 as i8) * ksc;
                            }
                        }
                        let dist = (qp - kj).min(1024);
                        let logit = dot * f64::from(scale)
                            + f64::from(bias[(tok * nh + head) * 1025 + dist]);
                        scores.push((logit, slot));
                    }
                    let mx = scores.iter().map(|entry| entry.0).fold(0f64, f64::max);
                    let mut den = (-mx).exp();
                    for &(logit, _) in &scores {
                        den += (logit - mx).exp();
                    }
                    let mut acc = vec![0f64; hd];
                    for &(logit, slot) in &scores {
                        let prob = (logit - mx).exp();
                        let m_off = (hk * cap + slot) * 6;
                        let v_off = (hk * cap + slot) * 32;
                        let pid = got_idx
                            .as_ref()
                            .map_or(255usize, |arr| usize::from(arr[hk * cap + slot]));
                        for grp in 0..2usize {
                            let vsc = refops::f16_to_f64(km16[m_off + 2 + 2 * grp]);
                            let vmn = refops::f16_to_f64(km16[m_off + 3 + 2 * grp]);
                            for idx in 0..16usize {
                                let word = kv16[v_off + grp * 16 + idx];
                                let dim0 = grp * 64 + 4 * idx;
                                let mut v0 = f64::from(word & 0xf) * vsc + vmn;
                                let mut v1 = f64::from((word >> 4) & 0xf) * vsc + vmn;
                                let mut v2 = f64::from((word >> 8) & 0xf) * vsc + vmn;
                                let mut v3 = f64::from((word >> 12) & 0xf) * vsc + vmn;
                                if pid < refops::inkling::PKV_MAX_PAT {
                                    if let Some(pats) = &got_pats {
                                        let po = (hk * refops::inkling::PKV_MAX_PAT + pid) * hd + dim0;
                                        v0 += f64::from(pats[po]);
                                        v1 += f64::from(pats[po + 1]);
                                        v2 += f64::from(pats[po + 2]);
                                        v3 += f64::from(pats[po + 3]);
                                    }
                                }
                                acc[dim0] += prob * v0;
                                acc[dim0 + 1] += prob * v1;
                                acc[dim0 + 2] += prob * v2;
                                acc[dim0 + 3] += prob * v3;
                            }
                        }
                    }
                    for val in &mut acc {
                        *val /= den;
                    }
                    let final_row = if hv_rot != 0 {
                        refops::inkling::had128(&acc)
                    } else {
                        acc
                    };
                    for dim in 0..hd {
                        want[(tok * nh + head) * hd + dim] = final_row[dim] as f32;
                    }
                }
            }
            for (idx, (&want_v, &got_v)) in want.iter().zip(&out).enumerate() {
                assert!(
                    want_v.is_finite() && got_v.is_finite(),
                    "non-finite at idx={idx} (pos0={pos0} swa={swa} ck={ck} hk={hk_rot} hv={hv_rot} pkv={use_pkv})"
                );
            }
            let (cos_ref, sqnr_ref) = common::cosine_sqnr(&want, &out);
            assert!(
                cos_ref >= 0.999_9 && sqnr_ref >= 35.0,
                "k8v4 flash pos0={pos0} swa={swa} ck={ck} hk={hk_rot} hv={hv_rot} pkv={use_pkv}: cos={cos_ref:.9} sqnr={sqnr_ref:.1} dB"
            );
        });
    }
}

#[test]
fn chunk_attn_k8v4_extreme_sinks_match_fp64() {
    // Stresses the conditional cold 16-bit P_lo residual fix directly on decoded
    // K8V4 inputs (bypassing pf_kv_conv RMSNorm so 50x K[0] and 5x V[0] stay
    // unnormalized). Tests both 50x K[0] + 5x V[0] and 50x K[0] + Const-V=2.0,
    // plain K8V4 and PatternKV-V4, swa_win=0 and swa_win=1024, across two KV
    // tiles (pos0=128, ck=64 => tile 0 holds the sink, tile 1 is normal).
    let (nh, hkv, hd) = (6usize, 2usize, 128usize);
    let (pos0, ck) = (128usize, 64usize);
    let scale = 0.088_388_35f32;
    let modes = [
        ("50xK+5xV", 50.0f64, 5.0f64, false, 41.0f64, 0.999_96f64),
        ("50xK+ConstV2", 50.0f64, 0.0f64, true, 41.0f64, 0.999_96f64),
        ("10xK+20xV", 10.0f64, 20.0f64, false, 40.0f64, 0.999_95f64),
        ("1xK+1000xV", 1.0f64, 1000.0f64, false, 45.0f64, 0.999_98f64),
    ];
    let mut failures = Vec::new();
    for (label, k_mult, v_mult, const_v, min_sqnr, min_cos) in modes {
        for use_pkv in [false, true] {
            for swa in [0usize, 1024usize] {
                let cap = if swa > 0 { 1024usize } else { pos0 + ck };
                let seed = 701u64
                    + (k_mult as u64) * 3
                    + u64::from(const_v) * 10
                    + u64::from(use_pkv) * 100
                    + u64::from(swa > 0) * 1000;
                common::with_ctx(|ctx: &mut Ctx| {
                    ctx.reset();
                    let k_raw = lcg(seed, hkv * cap * hd);
                    let v_raw = lcg(seed + 1, hkv * cap * hd);
                    let q = lcg(seed + 2, ck * nh * hd);
                    let bias: Vec<f32> = lcg(seed + 3, ck * nh * 1025)
                        .into_iter()
                        .map(|val| val * 0.25)
                        .collect();

                    let mut kk = vec![0u8; hkv * cap * hd];
                    let mut kv = vec![0u8; hkv * cap * 64];
                    let mut km = vec![0u16; hkv * cap * 6];
                    let mut pkv_idx = vec![255u8; hkv * cap];
                    let mut pkv_pat = vec![0.0f32; hkv * refops::inkling::PKV_MAX_PAT * hd];
                    if use_pkv {
                        let pat_raw = lcg(seed + 4, hkv * 4 * hd);
                        for hk in 0..hkv {
                            for pat in 0..4usize {
                                let off = (hk * refops::inkling::PKV_MAX_PAT + pat) * hd;
                                let src = (hk * 4 + pat) * hd;
                                for dim in 0..hd {
                                    pkv_pat[off + dim] = pat_raw[src + dim] * 0.25;
                                }
                            }
                        }
                    }

                    let base_ksc = 0.003f64;
                    let base_vsc = 0.05f64;
                    for hk in 0..hkv {
                        for slot in 0..(pos0 + ck) {
                            let is_sink = slot == 0;
                            let ksc = refops::f64_to_f16(if is_sink { k_mult * base_ksc } else { base_ksc });
                            let (vsc, vmn) = if is_sink && const_v {
                                (refops::f64_to_f16(0.0), refops::f64_to_f16(2.0))
                            } else if is_sink {
                                let sc = v_mult * base_vsc;
                                (refops::f64_to_f16(sc), refops::f64_to_f16(-7.5 * sc))
                            } else {
                                (refops::f64_to_f16(base_vsc), refops::f64_to_f16(-7.5 * base_vsc))
                            };
                            let m_off = (hk * cap + slot) * 6;
                            km[m_off] = ksc;
                            km[m_off + 1] = ksc;
                            km[m_off + 2] = vsc;
                            km[m_off + 3] = vmn;
                            km[m_off + 4] = vsc;
                            km[m_off + 5] = vmn;
                            let k_off = (hk * cap + slot) * hd;
                            let v_off = (hk * cap + slot) * 64;
                            for dim in 0..hd {
                                let qi = (k_raw[k_off + dim] * 127.0).round().clamp(-127.0, 127.0) as i8;
                                kk[k_off + dim] = qi as u8;
                            }
                            for idx in 0..64usize {
                                if is_sink && const_v {
                                    kv[v_off + idx] = 0;
                                } else {
                                    let n0 = ((v_raw[k_off + 2 * idx] * 0.5 + 0.5) * 15.0)
                                        .round()
                                        .clamp(0.0, 15.0) as u8;
                                    let n1 = ((v_raw[k_off + 2 * idx + 1] * 0.5 + 0.5) * 15.0)
                                        .round()
                                        .clamp(0.0, 15.0) as u8;
                                    kv[v_off + idx] = n0 | (n1 << 4);
                                }
                            }
                            if use_pkv && !is_sink {
                                pkv_idx[hk * cap + slot] = (slot % 4) as u8;
                            }
                        }
                    }

                    let d_kk = ctx.upload_bytes(&kk);
                    let d_kv = ctx.upload_bytes(&kv);
                    let d_km = ctx.upload_bytes(&u16_bytes(&km));
                    let d_q = ctx.upload_f32(&q);
                    let d_b = ctx.upload_f32(&bias);
                    let d_out = ctx.arena.alloc(ck * nh * hd * 4).expect("out");
                    let d_pat = if use_pkv { Some(ctx.upload_f32(&pkv_pat)) } else { None };
                    let d_idx = if use_pkv { Some(ctx.upload_bytes(&pkv_idx)) } else { None };
                    let pat_ptr = d_pat.as_ref().map_or(std::ptr::null(), |buf| buf.as_f32().cast_const());
                    let idx_ptr = d_idx.as_ref().map_or(std::ptr::null(), inkwell_cuda::DeviceSlice::as_const_ptr);
                    let stream = &ctx.gpu.streams.compute;
                    let (hk_rot, hv_rot) = if use_pkv { (1, 0) } else { (1, 1) };
                    unsafe {
                        inkwell_prefill_attn(
                            d_kk.as_const_ptr(), d_kv.as_const_ptr(), d_km.as_const_ptr().cast(),
                            d_q.as_f32(), d_b.as_f32(), d_out.as_f32(),
                            ck as i32, pos0 as i32, nh as i32, hkv as i32,
                            cap as i32, swa as i32, scale,
                            hk_rot, hv_rot, pat_ptr, idx_ptr, stream.raw(),
                        );
                    }
                    stream.synchronize().expect("sync");
                    let out = ctx.download_f32(d_out, ck * nh * hd, stream);

                    let mut want = vec![0f32; ck * nh * hd];
                    for tok in 0..ck {
                        let qp = pos0 + tok;
                        let kstart = if swa > 0 { (qp + 1).saturating_sub(swa) } else { 0 };
                        for head in 0..nh {
                            let hk = head / 3;
                            let q64: Vec<f64> = q[(tok * nh + head) * hd..(tok * nh + head + 1) * hd]
                                .iter()
                                .map(|&val| f64::from(val))
                                .collect();
                            let qrot = refops::inkling::had128(&q64);
                            let mut scores = Vec::with_capacity(qp + 1 - kstart);
                            for kj in kstart..=qp {
                                let slot = if swa > 0 { kj % cap } else { kj };
                                let m_off = (hk * cap + slot) * 6;
                                let k_off = (hk * cap + slot) * hd;
                                let mut dot = 0f64;
                                for grp in 0..2usize {
                                    let ksc = refops::f16_to_f64(km[m_off + grp]);
                                    for idx in 0..64usize {
                                        let dim = grp * 64 + idx;
                                        dot += qrot[dim] * f64::from(kk[k_off + dim] as i8) * ksc;
                                    }
                                }
                                let dist = (qp - kj).min(1024);
                                let logit = dot * f64::from(scale)
                                    + f64::from(bias[(tok * nh + head) * 1025 + dist]);
                                scores.push((logit, slot));
                            }
                            let mx = scores.iter().map(|entry| entry.0).fold(0f64, f64::max);
                            let mut den = (-mx).exp();
                            for &(logit, _) in &scores {
                                den += (logit - mx).exp();
                            }
                            let mut acc = vec![0f64; hd];
                            for &(logit, slot) in &scores {
                                let prob = (logit - mx).exp();
                                let m_off = (hk * cap + slot) * 6;
                                let v_off = (hk * cap + slot) * 64;
                                let pid = if use_pkv {
                                    usize::from(pkv_idx[hk * cap + slot])
                                } else {
                                    255usize
                                };
                                for grp in 0..2usize {
                                    let vsc = refops::f16_to_f64(km[m_off + 2 + 2 * grp]);
                                    let vmn = refops::f16_to_f64(km[m_off + 3 + 2 * grp]);
                                    for idx in 0..32usize {
                                        let byte = kv[v_off + grp * 32 + idx];
                                        let dim0 = grp * 64 + 2 * idx;
                                        let mut v0 = f64::from(byte & 0xf) * vsc + vmn;
                                        let mut v1 = f64::from(byte >> 4) * vsc + vmn;
                                        if pid < refops::inkling::PKV_MAX_PAT {
                                            let po = (hk * refops::inkling::PKV_MAX_PAT + pid) * hd + dim0;
                                            v0 += f64::from(pkv_pat[po]);
                                            v1 += f64::from(pkv_pat[po + 1]);
                                        }
                                        acc[dim0] += prob * v0;
                                        acc[dim0 + 1] += prob * v1;
                                    }
                                }
                            }
                            for val in &mut acc {
                                *val /= den;
                            }
                            let final_row = if hv_rot != 0 {
                                refops::inkling::had128(&acc)
                            } else {
                                acc
                            };
                            for dim in 0..hd {
                                want[(tok * nh + head) * hd + dim] = final_row[dim] as f32;
                            }
                        }
                    }

                    let (cos_ref, sqnr_ref) = common::cosine_sqnr(&want, &out);
                    let max_abs = maxdiff(&want, &out);
                    println!(
                        "sink={label} pkv={use_pkv} swa={swa}: cos={cos_ref:.9} sqnr={sqnr_ref:.2} dB max_abs={max_abs:.3e}"
                    );
                    if cos_ref < min_cos || sqnr_ref < min_sqnr {
                        failures.push(format!(
                            "sink={label} pkv={use_pkv} swa={swa}: cos={cos_ref:.9} (min {min_cos}) sqnr={sqnr_ref:.2} dB (min {min_sqnr})"
                        ));
                    }
                });
            }
        }
    }
    assert!(
        failures.is_empty(),
        "extreme sink parity failures:\n{}",
        failures.join("\n")
    );
}

fn upload_f32_chunked(ctx: &mut Ctx, data: &[f32]) -> inkwell_cuda::DeviceSlice {
    const CHUNK_FLOATS: usize = 1024 * 1024; // 4 MiB per chunk
    let total_bytes = data.len() * 4;
    let dst = ctx.arena.alloc(total_bytes.max(1)).expect("arena alloc");
    for (idx, chunk) in data.chunks(CHUNK_FLOATS).enumerate() {
        ctx.gpu.streams.compute.synchronize().expect("chunk h2d sync");
        ctx.ring.reset();
        let bytes = chunk.len() * 4;
        let mut pin = ctx.ring.alloc(bytes).expect("pinned chunk alloc");
        pin.as_mut_slice()[..bytes].copy_from_slice(unsafe {
            std::slice::from_raw_parts(chunk.as_ptr().cast(), bytes)
        });
        inkwell_cuda::sys::memcpy_async(
            unsafe { dst.as_ptr().add(idx * CHUNK_FLOATS * 4).cast() },
            pin.ptr().cast(),
            bytes,
            inkwell_cuda::sys::MEMCPY_H2D,
            ctx.gpu.streams.compute.raw(),
        )
        .expect("chunk h2d");
    }
    ctx.gpu.streams.compute.synchronize().expect("final chunk h2d sync");
    ctx.ring.reset();
    dst
}

#[test]
#[ignore = "GPU throughput microbenchmark; run explicitly with --ignored --nocapture"]
fn bench_k8v4_flash_speeds() {
    let (nh, hkv, hd) = (24usize, 8usize, 128usize);
    let scale = 0.088_388_35f32;
    let shapes = [
        (64usize, 1024usize, 1024usize),
        (128usize, 2048usize, 1024usize),
        (256usize, 4096usize, 1024usize),
        (64usize, 1024usize, 0usize),
        (128usize, 2048usize, 0usize),
        (256usize, 4096usize, 0usize),
    ];
    let warmup = 5usize;
    let iters = 20usize;
    for &(ck, t_len, swa) in &shapes {
        let pos0 = t_len - ck;
        let cap = t_len;
        for use_pkv in [false, true] {
            common::with_ctx(|ctx: &mut Ctx| {
                ctx.reset();
                let kk: Vec<u8> = lcg(901, hkv * cap * hd)
                    .into_iter()
                    .map(|val| (val * 127.0).round().clamp(-127.0, 127.0) as i8 as u8)
                    .collect();
                let kv: Vec<u8> = (0..hkv * cap * 64)
                    .map(|idx| (((idx * 37 + 13) & 0xf) | (((idx * 53 + 7) & 0xf) << 4)) as u8)
                    .collect();
                let mut km = vec![0u16; hkv * cap * 6];
                let ksc = refops::f64_to_f16(0.02);
                let vsc = refops::f64_to_f16(0.05);
                let vmn = refops::f64_to_f16(-0.375);
                for slot in 0..(hkv * cap) {
                    let off = slot * 6;
                    km[off] = ksc;
                    km[off + 1] = ksc;
                    km[off + 2] = vsc;
                    km[off + 3] = vmn;
                    km[off + 4] = vsc;
                    km[off + 5] = vmn;
                }
                let q = lcg(902, ck * nh * hd);
                let bias: Vec<f32> = lcg(903, ck * nh * 1025)
                    .into_iter()
                    .map(|val| val * 0.25)
                    .collect();
                let d_kk = ctx.upload_bytes(&kk);
                let d_kv = ctx.upload_bytes(&kv);
                let d_km = ctx.upload_bytes(&u16_bytes(&km));
                let d_q = upload_f32_chunked(ctx, &q);
                let d_b = upload_f32_chunked(ctx, &bias);
                let d_out = ctx.arena.alloc(ck * nh * hd * 4).expect("out");
                let d_pat = if use_pkv {
                    Some(ctx.upload_f32(&lcg(904, hkv * refops::inkling::PKV_MAX_PAT * hd)))
                } else {
                    None
                };
                let d_idx = if use_pkv {
                    Some(ctx.upload_bytes(&(0..hkv * cap).map(|i| (i % 4) as u8).collect::<Vec<_>>()))
                } else {
                    None
                };
                let pat_ptr = d_pat.as_ref().map_or(std::ptr::null(), |buf| buf.as_f32().cast_const());
                let idx_ptr = d_idx.as_ref().map_or(std::ptr::null(), inkwell_cuda::DeviceSlice::as_const_ptr);
                let (hk_rot, hv_rot) = if use_pkv { (1, 0) } else { (1, 1) };
                let stream = &ctx.gpu.streams.compute;
                stream.synchronize().expect("h2d sync");

                for _ in 0..warmup {
                    unsafe {
                        inkwell_prefill_attn(
                            d_kk.as_const_ptr(), d_kv.as_const_ptr(), d_km.as_const_ptr().cast(),
                            d_q.as_f32(), d_b.as_f32(), d_out.as_f32(),
                            ck as i32, pos0 as i32, nh as i32, hkv as i32,
                            cap as i32, swa as i32, scale,
                            hk_rot, hv_rot, pat_ptr, idx_ptr, stream.raw(),
                        );
                    }
                }
                stream.synchronize().expect("warmup sync");

                let total_ms = inkwell_cuda::time_stream(stream, || {
                    for _ in 0..iters {
                        unsafe {
                            inkwell_prefill_attn(
                                d_kk.as_const_ptr(), d_kv.as_const_ptr(), d_km.as_const_ptr().cast(),
                                d_q.as_f32(), d_b.as_f32(), d_out.as_f32(),
                                ck as i32, pos0 as i32, nh as i32, hkv as i32,
                                cap as i32, swa as i32, scale,
                                hk_rot, hv_rot, pat_ptr, idx_ptr, stream.raw(),
                            );
                        }
                    }
                    Ok(())
                }).expect("bench time_stream");
                let ms = f64::from(total_ms) / iters as f64;
                let pairs: usize = (0..ck)
                    .map(|tok| {
                        let visible = pos0 + tok + 1;
                        let attended = if swa > 0 { visible.min(swa) } else { visible };
                        attended * nh
                    })
                    .sum();
                let flops = 4.0 * hd as f64 * pairs as f64;
                let tflops = flops / (ms * 1.0e9);
                println!(
                    "C={ck:3} T={t_len:4} swa={swa:4} pkv={use_pkv:<5}: {ms:7.3} ms  {tflops:5.2} TF/s"
                );
            });
        }
    }
}
