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
    fn inkwell_prefill_attn(
        k: *const u8, v: *const u8, q: *const f32, bias: *const f32, out: *mut f32,
        c: i32, pos0: i32, nh: i32, n_kv_head: i32, kv_cap: i32, swa_win: i32,
        scale: f32, stream: cudaStream_t,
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
                dk.as_const_ptr(), dv.as_const_ptr(), dq.as_f32(), db.as_f32(),
                dout.as_f32(), ck as i32, pos0 as i32, nh as i32, hkv as i32,
                cap as i32, swa as i32, scale, stream.raw(),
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
                dk.as_const_ptr(), dv.as_const_ptr(), dq.as_f32(), db.as_f32(),
                dout.as_f32(), ck as i32, pos0 as i32, nh as i32, hkv as i32,
                cap as i32, swa as i32, scale, stream.raw(),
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
