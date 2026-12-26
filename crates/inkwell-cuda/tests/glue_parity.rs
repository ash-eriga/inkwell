//! Parity for the fused Inkling decode-glue kernels (port of Inkwell HEAD's
//! decode_fuse.cuh / loop-controller fusions): the residual-stack mix, the
//! Q/K/V/R pre-projection with the sink gather, the loop controllers, and the
//! fused gate GEMV + router — each against its f64 reference (DESIGN §6).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    reason = "bounded test-shape math"
)]
#![allow(clippy::doc_markdown, reason = "kernel names read better unquoted")]
mod common;

use common::{Ctx, assert_parity, cosine_sqnr};
use inkwell_cuda::inkling;


fn u16_of(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn i32_of(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Host pointer table for `mix_ptrs` pointing at `rows` device columns of
/// `embd` f32 laid out contiguously at `base`.
#[allow(clippy::cast_ptr_alignment, reason = "arena allocations are 256-byte aligned")]
fn column_ptrs(base: *const u8, rows: usize, embd: usize) -> Vec<*const f32> {
    (0..rows)
        // SAFETY: the caller's allocation holds rows * embd f32 at `base`;
        // arena allocations are 256-byte aligned so the f32 cast is aligned.
        .map(|j| unsafe { base.add(j * embd * 4) }.cast::<f32>())
        .collect()
}

#[test]
fn mix_ptrs_matches_f64_refops() {
    unsafe extern "C" {
        fn inkwell_aux_init() -> i32;
    }
    common::with_ctx(|c: &mut Ctx| {
        // SAFETY: the fixture initialized CUDA, and its lock serializes aux access.
        let _ = unsafe { inkwell_aux_init() };
        // the Inkling 2304 geometry (shared-memory variant) across the row
        // range the decode loop uses, a multi-query shape, and a generic
        // (non-2304) embedding for the generic kernel.
        for &(embd, rows, qcols) in &[
            (2304usize, 1usize, 1usize),
            (2304, 6, 1),
            (2304, 9, 3),
            (512, 4, 2),
        ] {
            let cols: Vec<Vec<f32>> = (0..rows)
                .map(|j| refops::lcg_f32(101 + j as u64, embd).iter().map(|v| 2.0 * v).collect())
                .collect();
            let flat: Vec<f32> = cols.iter().flatten().copied().collect();
            let q = refops::lcg_f32(200, qcols * embd);
            let want = refops::inkling::mix_ref(
                &cols.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                &q,
                qcols,
                embd,
                0.088,
            );
            let base = c.upload_f32(&flat);
            let qd = c.upload_f32(&q);
            let od = c.arena.alloc(qcols * embd * 4).expect("out");
            inkling::mix_ptrs(
                &column_ptrs(base.as_const_ptr(), rows, embd),
                &qd,
                &od,
                embd,
                rows,
                qcols,
                0.088,
                &c.gpu.streams.compute,
            )
            .expect("mix_ptrs launch");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(od, qcols * embd, &c.gpu.streams.compute);
            assert_parity(&want, &got, &format!("mix embd={embd} rows={rows} qcols={qcols}"));
            let pointers: Vec<u8> = column_ptrs(base.as_const_ptr(), rows, embd)
                .iter().map(|p| *p as u64).chain(std::iter::repeat(0))
                .take(9).flat_map(u64::to_le_bytes).collect();
            let pointers = c.upload_bytes(&pointers);
            let count = c.upload_bytes(&i32::try_from(rows).unwrap().to_le_bytes());
            let fresh = c.upload_f32(&vec![f32::NAN; qcols * embd]);
            let launch = inkling::mix_ptrs_dev(&pointers, &count, &qd, &fresh, embd, qcols, 0.088, &c.gpu.streams.compute);
            if embd != 2304 {
                assert!(matches!(launch, Err(inkwell_core::Error::Invalid(_))));
                c.gpu.streams.compute.synchronize().expect("sync");
                continue;
            }
            launch.expect("device-table mix launch");
            let got = c.download_f32(fresh, qcols * embd, &c.gpu.streams.compute);
            assert_parity(&want, &got, &format!("device-table mix embd={embd} rows={rows} qcols={qcols}"));
        }
    });
}

/// Build and run one `attn_qkvr_prep` case, comparing the head outputs
/// (cosine/SQNR gates) and the fp16 ring rows (bit-exact) against the f64
/// reference.
#[allow(clippy::too_many_lines, reason = "one helper mirrors one fused kernel")]
fn check_qkvr(c: &mut Ctx, nkv: usize, mode: i32, swa: i32, pos: usize, seed: u64) {
    let hd = 128usize;
    let nh = 6usize;
    let hkv = 2usize;
    let nrel = 16usize;
    let nmax = nh * hd;
    let ch = hkv * hd;
    let ncols2 = 36usize;
    let kvcap = 512usize;

    // proj blocks: Q at 0, R at 2*nmax, K at 3*nmax, V at 4*nmax
    let mut proj = vec![0f32; 5 * nmax];
    proj[..nh * hd].copy_from_slice(&refops::lcg_f32(seed, nh * hd));
    proj[2 * nmax..2 * nmax + nh * nrel].copy_from_slice(&refops::lcg_f32(seed + 1, nh * nrel));
    proj[3 * nmax..3 * nmax + ch].copy_from_slice(&refops::lcg_f32(seed + 2, ch));
    proj[4 * nmax..4 * nmax + ch].copy_from_slice(&refops::lcg_f32(seed + 3, ch));

    let qw = refops::lcg_f32(seed + 4, nh * hd);
    let rw = refops::lcg_f32(seed + 5, nh * nrel);
    let kw = refops::lcg_f32(seed + 6, 4 * ch);
    let vw = refops::lcg_f32(seed + 7, 4 * ch);
    let dynkv = refops::lcg_f32(seed + 8, 64);
    let tau = vec![1.3f32];

    // state rings: K region at 0, V region at ch
    let k_region_off = 0usize;
    let v_region_off = ch;
    let state = refops::lcg_f32(seed + 9, 6 * ch)
        .iter()
        .map(|v| 0.5 * v)
        .collect::<Vec<_>>();

    let sink_w: Vec<u16> = refops::lcg_f32(seed + 10, nh * 2 * ncols2)
        .iter()
        .map(|v| refops::bf16_trunc(*v))
        .collect();
    let sink_inp = refops::lcg_f32(seed + 11, 2 * ncols2);
    let rel_extent = 64usize;
    let sink_rel_bias: Vec<u16> = refops::lcg_f32(seed + 12, (rel_extent + 1) * 16)
        .iter()
        .map(|v| refops::bf16_trunc(4.0 * v))
        .collect();

    let (want_out, want_k_halfs, want_v_words) = refops::inkling::qkvr_prep_ref(
        &proj,
        nmax,
        Some(&dynkv),
        Some(&kw),
        Some(&vw),
        Some(&qw),
        Some(&rw),
        Some(1.3),
        &mut state.clone(),
        k_region_off,
        v_region_off,
        hd,
        nh,
        hkv,
        nrel,
        0.5,
        2.0,
        2.0,
        pos,
        Some(&sink_w),
        Some(&sink_inp),
        Some(&sink_rel_bias),
        nkv,
        ncols2,
        mode,
        swa,
        rel_extent,
        nkv,
    );

    let bias_off = (nh + 2 * hkv) * hd + nh * nrel;
    let out_len = bias_off + nh * nkv;

    let projd = c.upload_f32(&proj);
    let d_dynk = c.upload_f32(&dynkv);
    let kwd = c.upload_f32(&kw);
    let vwd = c.upload_f32(&vw);
    let qwd = c.upload_f32(&qw);
    let rwd = c.upload_f32(&rw);
    let taud = c.upload_f32(&tau);
    let stated = c.upload_f32(&state);
    let outd = c.arena.alloc(out_len * 4).expect("out");
    let kvposd = c.upload_bytes(&i32_of(&[pos as i32]));
    let kdstd = c.arena.alloc(hkv * kvcap * hd * 2).expect("kdst");
    let vdstd = c.arena.alloc(hkv * kvcap * hd * 2).expect("vdst");
    let sinkwd = c.upload_bytes(&u16_of(&sink_w));
    let sinkinpd = c.upload_f32(&sink_inp);
    let relbiasd = c.upload_bytes(&u16_of(&sink_rel_bias));
    let posd = c.upload_bytes(&i32_of(&[pos as i32]));

    inkling::attn_qkvr_prep(
        &projd,
        nmax,
        Some(&d_dynk),
        Some(&kwd),
        Some(&vwd),
        Some(&qwd),
        Some(&rwd),
        Some(&taud),
        &stated,
        k_region_off,
        v_region_off,
        &outd,
        &kvposd,
        Some(&kdstd),
        Some(&vdstd),
        None,
        kvcap,
        hd,
        nh,
        hkv,
        nrel,
        0.5,
        2.0,
        2.0,
        Some(inkling::SinkGather {
            w: Some(&sinkwd),
            inp: Some(&sinkinpd),
            rel_bias: Some(&relbiasd),
            pos: Some(&posd),
            dnkv: None,
            bias_off,
            ystride: nkv,
            nkv_static: nkv,
            ncols2,
            mode,
            swa,
            rel_extent,
        }),
        None,
        &c.gpu.streams.compute,
    )
    .expect("qkvr launch");
    c.gpu.streams.compute.synchronize().expect("sync");
    let got_out = c.download_f32(outd, out_len, &c.gpu.streams.compute);
    let tag = format!("qkvr nkv={nkv} mode={mode} swa={swa} pos={pos}");
    // per-block diagnostics first: which section drifts
    let q_end = nh * hd;
    let k_end = q_end + hkv * hd;
    let v_end = k_end + hkv * hd;
    let r_end = v_end + nh * nrel;
    for (name, lo, hi) in [
        ("Q", 0usize, q_end),
        ("K", q_end, k_end),
        ("V", k_end, v_end),
        ("R", v_end, r_end),
        ("sink", r_end, out_len),
    ] {
        let (cos, sqnr) = cosine_sqnr(&want_out[lo..hi], &got_out[lo..hi]);
        println!("{tag} block {name}: cos {cos:.9} sqnr {sqnr:.1} dB");
    }
    assert_parity(&want_out, &got_out, &tag);

    // fp16 ring rows appended at `pos`: bit-exact against the reference
    let row = pos % kvcap;
    let got_k16 = c.download_u16(kdstd, hkv * kvcap * hd, &c.gpu.streams.compute);
    let got_vbits = c.download_u16(vdstd, hkv * kvcap * hd, &c.gpu.streams.compute);
    for h in 0..hkv {
        let off = (h * kvcap + row) * hd;
        assert_eq!(
            &got_k16[off..off + hd],
            &want_k_halfs[h * hd..(h + 1) * hd],
            "{tag}: fp16 K row {h}"
        );
        assert_eq!(
            &got_vbits[off..off + hd],
            &want_v_words[h * hd..(h + 1) * hd],
            "{tag}: fp16 V row {h}"
        );
    }
}

#[test]
fn qkvr_prep_matches_f64_refops() {
    common::with_ctx(|c: &mut Ctx| {
        // GQA3 decode geometry: the reverse ring, SWA wrap (inside and past
        // the window), and the linear clamp. Every case keeps nkv <= pos + 1
        // for the relative-position modes: the engine can never attend to
        // more keys than positions, and the donor's SWA arithmetic would
        // otherwise read rel_bias below row 0.
        check_qkvr(c, 77, 2, 0, 40, 11);
        check_qkvr(c, 21, 1, 32, 20, 12);
        check_qkvr(c, 77, 1, 32, 100, 13);
        check_qkvr(c, 77, 0, 0, 300, 14);
    });
}

#[test]
fn qkvr_prep_wraps_swa_ring_past_kvcap() {
    common::with_ctx(|c: &mut Ctx| {
        // `check_qkvr` allocates kvcap=512; pos=550 forces K/V writes to wrap to row 38.
        check_qkvr(c, 77, 2, 32, 550, 15);
    });
}

#[test]
fn qkvr_prep_k8v4_compact_and_wrapped_matches_refops() {
    common::with_ctx(|c: &mut Ctx| {
        let hd = 128usize;
        let nh = 6usize;
        let hkv = 2usize;
        let nrel = 16usize;
        let nmax = nh * hd;
        let ch = hkv * hd;
        let ncols2 = 36usize;
        let kvcap = 512usize;
        let nkv = 32usize;
        let rel_extent = 64usize;

        for (pos, mode, swa, seed) in [(40usize, 0i32, 0i32, 211u64), (550usize, 2i32, 32i32, 212u64)] {
            for use_pkv in [false, true] {
                c.reset();
                let mut proj = vec![0f32; 5 * nmax];
                proj[..nh * hd].copy_from_slice(&refops::lcg_f32(seed, nh * hd));
                proj[2 * nmax..2 * nmax + nh * nrel].copy_from_slice(&refops::lcg_f32(seed + 1, nh * nrel));
                proj[3 * nmax..3 * nmax + ch].copy_from_slice(&refops::lcg_f32(seed + 2, ch));
                proj[4 * nmax..4 * nmax + ch].copy_from_slice(&refops::lcg_f32(seed + 3, ch));

                let qw = refops::lcg_f32(seed + 4, nh * hd);
                let rw = refops::lcg_f32(seed + 5, nh * nrel);
                let kw = refops::lcg_f32(seed + 6, 4 * ch);
                let vw = refops::lcg_f32(seed + 7, 4 * ch);
                let dynkv = refops::lcg_f32(seed + 8, 64);
                let tau = vec![1.3f32];
                let state: Vec<f32> = refops::lcg_f32(seed + 9, 6 * ch).iter().map(|v| 0.5 * v).collect();
                let sink_w: Vec<u16> = refops::lcg_f32(seed + 10, nh * 2 * ncols2)
                    .iter().map(|v| refops::bf16_trunc(*v)).collect();
                let sink_inp = refops::lcg_f32(seed + 11, 2 * ncols2);
                let sink_rel_bias: Vec<u16> = refops::lcg_f32(seed + 12, (rel_extent + 1) * 16)
                    .iter().map(|v| refops::bf16_trunc(4.0 * v)).collect();

                let (want_out, _, _) = refops::inkling::qkvr_prep_ref(
                    &proj, nmax, Some(&dynkv), Some(&kw), Some(&vw), Some(&qw), Some(&rw), Some(1.3),
                    &mut state.clone(), 0, ch, hd, nh, hkv, nrel, 0.5, 2.0, 2.0, pos,
                    Some(&sink_w), Some(&sink_inp), Some(&sink_rel_bias),
                    nkv, ncols2, mode, swa, rel_extent, nkv,
                );

                let bias_off = (nh + 2 * hkv) * hd + nh * nrel;
                let out_len = bias_off + nh * nkv;
                let k_base = nh * hd;
                let v_base = k_base + hkv * hd;
                let mut head_pats = vec![[[0.0f32; 128]; refops::inkling::PKV_MAX_PAT]; hkv];
                let mut pkv_pat_flat = vec![0.0f32; hkv * refops::inkling::PKV_MAX_PAT * hd];
                if use_pkv {
                    // Head 0 pattern 0 closely tracks V[h=0] so the z-test accepts pid=0.
                    for d in 0..hd {
                        head_pats[0][0][d] = want_out[v_base + d] * 0.9;
                    }
                    // Head 1 patterns are large orthogonal noise so the z-test falls back to 255.
                    let noise = refops::lcg_f32(seed + 77, refops::inkling::PKV_MAX_PAT * hd);
                    for p in 0..refops::inkling::PKV_MAX_PAT {
                        for d in 0..hd {
                            head_pats[1][p][d] = noise[p * hd + d] * 10.0;
                        }
                    }
                    for h in 0..hkv {
                        for p in 0..refops::inkling::PKV_MAX_PAT {
                            let dst = (h * refops::inkling::PKV_MAX_PAT + p) * hd;
                            pkv_pat_flat[dst..dst + hd].copy_from_slice(&head_pats[h][p]);
                        }
                    }
                }

                let projd = c.upload_f32(&proj);
                let d_dynk = c.upload_f32(&dynkv);
                let kwd = c.upload_f32(&kw);
                let vwd = c.upload_f32(&vw);
                let qwd = c.upload_f32(&qw);
                let rwd = c.upload_f32(&rw);
                let taud = c.upload_f32(&tau);
                let stated = c.upload_f32(&state);
                let outd = c.arena.alloc(out_len * 4).expect("out");
                let kvposd = c.upload_bytes(&i32_of(&[pos as i32]));
                let kdstd = c.arena.alloc(hkv * kvcap * hd).expect("kdst");
                let vdstd = c.arena.alloc(hkv * kvcap * 64).expect("vdst");
                let mdstd = c.arena.alloc(hkv * kvcap * 6 * 2).expect("mdst");
                let sinkwd = c.upload_bytes(&u16_of(&sink_w));
                let sinkinpd = c.upload_f32(&sink_inp);
                let relbiasd = c.upload_bytes(&u16_of(&sink_rel_bias));
                let posd = c.upload_bytes(&i32_of(&[pos as i32]));
                let pkv_pat_d = use_pkv.then(|| c.upload_f32(&pkv_pat_flat));
                let pkv_idx_d = use_pkv.then(|| c.upload_bytes(&vec![0xaa_u8; hkv * kvcap]));
                let pkv_npat_d = use_pkv.then(|| c.upload_bytes(&i32_of(&[16; 2])));

                let hv_rot = !use_pkv;
                let k8v4_opts = inkling::K8v4Quality {
                    hk_rot: true,
                    hv_rot,
                    pkv_pat: pkv_pat_d.as_ref(),
                    pkv_idx: pkv_idx_d.as_ref(),
                    pkv_npat: pkv_npat_d.as_ref(),
                };
                inkling::attn_qkvr_prep(
                    &projd, nmax, Some(&d_dynk), Some(&kwd), Some(&vwd), Some(&qwd), Some(&rwd), Some(&taud),
                    &stated, 0, ch, &outd, &kvposd, Some(&kdstd), Some(&vdstd), Some(&mdstd), kvcap,
                    hd, nh, hkv, nrel, 0.5, 2.0, 2.0,
                    Some(inkling::SinkGather {
                        w: Some(&sinkwd), inp: Some(&sinkinpd), rel_bias: Some(&relbiasd),
                        pos: Some(&posd), dnkv: None, bias_off, ystride: nkv,
                        nkv_static: nkv, ncols2, mode, swa, rel_extent,
                    }),
                    Some(k8v4_opts),
                    &c.gpu.streams.compute,
                ).expect("qkvr k8v4 launch");
                c.gpu.streams.compute.synchronize().expect("sync");

                let got_out = c.download_f32(outd, out_len, &c.gpu.streams.compute);
                let tag = format!("qkvr_k8v4 pos={pos} mode={mode} pkv={use_pkv}");
                assert_parity(&want_out, &got_out, &tag);

                let got_k16 = c.download_u16(kdstd, hkv * kvcap * hd / 2, &c.gpu.streams.compute);
                let got_v16 = c.download_u16(vdstd, hkv * kvcap * 64 / 2, &c.gpu.streams.compute);
                let got_m16 = c.download_u16(mdstd, hkv * kvcap * 6, &c.gpu.streams.compute);
                let got_idx: Vec<u8> = pkv_idx_d.map(|d| {
                    c.download_u16(d, hkv * kvcap / 2, &c.gpu.streams.compute)
                        .into_iter()
                        .flat_map(u16::to_le_bytes)
                        .collect()
                }).unwrap_or_default();
                let row = if mode == 2 { pos % kvcap } else { pos };
                for h in 0..hkv {
                    let (want_kq, want_km) = refops::inkling::k8v4_quant_k_opts(
                        &want_out[k_base + h * hd..k_base + (h + 1) * hd], true,
                    );
                    let pats_opt = use_pkv.then_some(head_pats[h].as_slice());
                    let (want_vq, want_vm, want_pid) = refops::inkling::k8v4_quant_v_opts(
                        &want_out[v_base + h * hd..v_base + (h + 1) * hd], hv_rot, pats_opt,
                        if use_pkv { refops::inkling::PKV_MAX_PAT } else { 0 },
                    );
                    if use_pkv {
                        let got_pid = got_idx[h * kvcap + row];
                        assert_eq!(got_pid, want_pid, "{tag} h={h} pkv_idx mismatch");
                        if h == 0 {
                            assert_eq!(got_pid, 0, "{tag}: expected head 0 to match pattern 0");
                        } else {
                            assert_eq!(got_pid, refops::inkling::PKV_NO_PAT, "{tag}: expected head 1 fallback 255");
                        }
                    }
                    let mut got_kq = [0i8; 128];
                    let k_off = (h * kvcap + row) * (hd / 2);
                    for i in 0..64 {
                        let w = got_k16[k_off + i];
                        got_kq[2 * i] = (w & 0xff) as u8 as i8;
                        got_kq[2 * i + 1] = (w >> 8) as u8 as i8;
                    }
                    let mut got_vq = [0u8; 64];
                    let v_off = (h * kvcap + row) * 32;
                    for i in 0..32 {
                        let w = got_v16[v_off + i];
                        got_vq[2 * i] = (w & 0xff) as u8;
                        got_vq[2 * i + 1] = (w >> 8) as u8;
                    }
                    let m_off = (h * kvcap + row) * 6;
                    let got_km = [got_m16[m_off], got_m16[m_off + 1]];
                    let got_vm = [got_m16[m_off + 2], got_m16[m_off + 3], got_m16[m_off + 4], got_m16[m_off + 5]];
                    for g in 0..2 {
                        assert!(got_km[g].abs_diff(want_km[g]) <= 1, "{tag} h={h} km[{g}] mismatch");
                    }
                    for g in 0..4 {
                        assert!(got_vm[g].abs_diff(want_vm[g]) <= 1, "{tag} h={h} vm[{g}] mismatch");
                    }
                    let kd_got: Vec<f32> = refops::inkling::k8v4_dequant_k(&got_kq, &got_km).iter().map(|&x| x as f32).collect();
                    let kd_want: Vec<f32> = refops::inkling::k8v4_dequant_k(&want_kq, &want_km).iter().map(|&x| x as f32).collect();
                    let (kcos, _) = cosine_sqnr(&kd_want, &kd_got);
                    assert!(kcos >= 0.9999, "{tag} h={h} K dequant cos {kcos}");
                    let vd_got: Vec<f32> = refops::inkling::k8v4_dequant_v_opts(&got_vq, &got_vm, hv_rot, pats_opt, want_pid).iter().map(|&x| x as f32).collect();
                    let vd_want: Vec<f32> = refops::inkling::k8v4_dequant_v_opts(&want_vq, &want_vm, hv_rot, pats_opt, want_pid).iter().map(|&x| x as f32).collect();
                    let (vcos, _) = cosine_sqnr(&vd_want, &vd_got);
                    assert!(vcos >= 0.9999, "{tag} h={h} V dequant cos {vcos}");
                    for d in 0..128 {
                        assert!(i16::from(got_kq[d]).abs_diff(i16::from(want_kq[d])) <= 1, "{tag} h={h} kq[{d}]");
                    }
                }
            }
        }
    });
}

#[test]
fn ctrl_apply_matches_f64_refops() {
    common::with_ctx(|c: &mut Ctx| {
        for &n in &[1usize, 7, 1024, 2304] {
            let ng = n;
            let g3: Vec<f32> = refops::lcg_f32(401, n + ng).iter().map(|v| 3.0 * v).collect();
            let cur = refops::lcg_f32(403, n);
            let msg = refops::lcg_f32(405, n);
            let want = refops::inkling::ctrl_ref(&g3, &cur, &msg, n, ng);
            let g3d = c.upload_f32(&g3);
            let cud = c.upload_f32(&cur);
            let md = c.upload_f32(&msg);
            let yd = c.arena.alloc(n * 4).expect("y");
            inkling::ctrl_apply(&g3d, &cud, &md, &yd, n, ng, &c.gpu.streams.compute)
                .expect("ctrl launch");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(yd, n, &c.gpu.streams.compute);
            assert_parity(&want, &got, &format!("ctrl n={n}"));
        }
    });
}

#[test]
fn gf_apply_matches_f64_refops() {
    common::with_ctx(|c: &mut Ctx| {
        for &n in &[1usize, 7, 64] {
            for &fo_gap in &[0usize, 3] {
                let fo = n + fo_gap;
                let x = refops::lcg_f32(421, (fo + n) * 64)
                    .iter()
                    .map(|v| 2.0 * v)
                    .collect::<Vec<_>>();
                // bf16 view of the same rows: the reference widens the same
                // words, so the gate measures the kernel's arithmetic only
                let xb: Vec<u16> = x.iter().map(|v| refops::bf16_trunc(*v)).collect();
                let y = refops::lcg_f32(423, 64);
                let cur = refops::lcg_f32(425, n);
                let msg = refops::lcg_f32(427, n);
                let want = refops::inkling::gf_ref(&x, &y, &cur, &msg, n, fo);
                let want_b = refops::inkling::gf_ref_bf16(&xb, &y, &cur, &msg, n, fo);
                let xd = c.upload_f32(&x);
                let xbd = c.upload_bytes(&u16_of(&xb));
                let yd = c.upload_f32(&y);
                let cud = c.upload_f32(&cur);
                let md = c.upload_f32(&msg);
                let dd = c.arena.alloc(n * 4).expect("dst");
                inkling::gf_apply(&xd, false, &yd, &cud, &md, &dd, n, fo, &c.gpu.streams.compute)
                    .expect("gf f32 launch");
                c.gpu.streams.compute.synchronize().expect("sync");
                let got = c.download_f32(dd, n, &c.gpu.streams.compute);
                assert_parity(&want, &got, &format!("gf f32 n={n} fo={fo}"));
                inkling::gf_apply(&xbd, true, &yd, &cud, &md, &dd, n, fo, &c.gpu.streams.compute)
                    .expect("gf bf16 launch");
                c.gpu.streams.compute.synchronize().expect("sync");
                let got = c.download_f32(dd, n, &c.gpu.streams.compute);
                assert_parity(&want_b, &got, &format!("gf bf16 n={n} fo={fo}"));
            }
        }
    });
}

#[test]
fn gate_router_fused_matches_refops() {
    common::with_ctx(|c: &mut Ctx| {
        // 128 experts over the Inkling gate width (2304) and a smaller
        // shape; k = 8 rounds as the engine's decode router uses.
        for &ncols2 in &[512usize, 1152usize] {
            let w: Vec<u16> = refops::lcg_f32(501, 128 * 2 * ncols2)
                .iter()
                .map(|v| refops::bf16_trunc(2.0 * v))
                .collect();
            let x = refops::lcg_f32(503, 2 * ncols2);
            let bias = refops::lcg_f32(505, 128).iter().map(|v| 0.25 * v).collect::<Vec<_>>();
            let (want_w, want_ids) =
                refops::inkling::gate_router_ref(&w, &x, &bias, ncols2, 8, 1.0, 1.0e-3);
            let wd = c.upload_bytes(&u16_of(&w));
            let xd = c.upload_f32(&x);
            let bd = c.upload_f32(&bias);
            let od = c.arena.alloc(16 * 4).expect("out");
            inkling::gate_router_fused(
                &wd, &xd, &bd, &od, 128, ncols2, 8, 1.0, 1.0e-3, &c.gpu.streams.compute,
            )
            .expect("gate_router launch");
            c.gpu.streams.compute.synchronize().expect("sync");
            let got = c.download_f32(od, 16, &c.gpu.streams.compute);
            let got_ids: Vec<usize> = got[8..]
                .iter()
                .map(|v| usize::try_from(i64::from(v.to_bits())).expect("id in range"))
                .collect();
            assert_eq!(got_ids, want_ids, "router ids ncols2={ncols2}");
            assert_parity(&want_w, &got[..8], &format!("router weights ncols2={ncols2}"));
            let (cos, sqnr) = cosine_sqnr(&want_w, &got[..8]);
            println!("gate_router ncols2={ncols2}: cos {cos:.9} sqnr {sqnr:.1} dB");
        }
    });
}

#[allow(dead_code)]
#[path = "../src/refops.rs"]
mod refops;
