//! Full-f64 reference for layer 1 at pos 0, built from the donor-verified
//! layer-0 outputs, with `refops` EXL3 oracles for every gemv.
//!
//! `cargo run --release -p inkwell-engine --example layer1_check -- <model_dir> [dump_dir]`

use std::path::PathBuf;

use inkwell_cuda::refops;
use inkwell_st::ModelDir;

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f32::from_bits(((u32::from(c[1]) << 8) | u32::from(c[0])) << 16))
        .collect()
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn load_dump(dir: &str, name: &str) -> Vec<f32> {
    f32s(&std::fs::read(format!("{dir}/{name}.f32")).expect("dump"))
}

struct W {
    trel: Vec<u16>,
    suh: Vec<u16>,
    svh: Vec<u16>,
    tk: usize,
    tn: usize,
    ka: usize,
    halfk: bool,
    k: usize,
    n: usize,
}

fn load_w(md: &ModelDir, base: &str) -> W {
    let tr = md.tensor(&format!("{base}.trellis")).expect("trellis");
    let (tk, tn, k16) = (tr.shape[0] as usize, tr.shape[1] as usize, tr.shape[2] as usize);
    let ka = k16 / 16;
    let halfk = k16 % 16 != 0;
    W {
        trel: u16s(&md.data_by_name(&format!("{base}.trellis")).expect("trel")),
        suh: u16s(&md.data_by_name(&format!("{base}.suh")).expect("suh")),
        svh: u16s(&md.data_by_name(&format!("{base}.svh")).expect("svh")),
        tk,
        tn,
        ka,
        halfk,
        k: tk * 16,
        n: tn * 16,
    }
}

fn gemv(w: &W, x: &[f32]) -> Vec<f32> {
    let xh = refops::exl3_had_in_ref(x, &w.suh, w.k);
    let t = refops::exl3_gemv_ref(&w.trel, w.tk, w.tn, w.ka, w.halfk, &xh, false);
    refops::exl3_had_out_ref(&t, &w.svh, w.n)
}

fn gemv_gated(w: &W, x: &[f32], gate: &[f32]) -> Vec<f32> {
    let xg: Vec<f32> = x
        .iter()
        .zip(gate.iter())
        .map(|(&a, &g)| a * (1.0 / (1.0 + (-g).exp())))
        .collect();
    gemv(w, &xg)
}

fn rms(v: &[f64], eps: f64) -> Vec<f64> {
    let s: f64 = v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64;
    let inv = 1.0 / (s + eps).sqrt();
    v.iter().map(|x| x * inv).collect()
}

fn mix(states: &[Vec<f64>], q: &[f32]) -> Vec<f64> {
    let dim = states[0].len();
    let scale = 1.0 / (dim as f64).sqrt();
    let st: Vec<Vec<f64>> = states.iter().map(|s| rms(s, 1e-6)).collect();
    let scores: Vec<f64> = st
        .iter()
        .map(|s| {
            let d: f64 = s.iter().zip(q.iter()).map(|(a, b)| a * f64::from(*b)).sum();
            d * scale
        })
        .collect();
    let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
    let z: f64 = ex.iter().sum();
    (0..dim)
        .map(|d| {
            st.iter()
                .zip(ex.iter())
                .map(|(s, e)| s[d] * e / z)
                .sum::<f64>()
        })
        .collect()
}

/// Second use of a conv ring: rot=1, history row0 = previous visit's input.
fn conv2(x3: &[f64], taps: &[f32], hist0: &[f64], scale: f64) -> Vec<f64> {
    x3.iter()
        .enumerate()
        .map(|(c, &x)| {
            let acc = f64::from(taps[c * 4 + 2]) * hist0[c] + f64::from(taps[c * 4 + 3]) * x;
            (x + acc) * scale
        })
        .collect()
}

fn clip_tau(rows: usize, dim: usize, x: &[f64], scale: &[f32], thr: f64, tau: f64) -> Vec<f64> {
    (0..rows)
        .flat_map(|h| {
            let n2: f64 = (0..dim)
                .map(|d| {
                    let v = x[h * dim + d] * f64::from(scale[h * dim + d]);
                    v * v
                })
                .sum();
            let f = (thr / (n2.sqrt() + 1e-6)).min(1.0) * tau;
            (0..dim)
                .map(move |d| x[h * dim + d] * f64::from(scale[h * dim + d]) * f)
        })
        .collect()
}

#[expect(clippy::cast_precision_loss, clippy::too_many_lines, reason = "debug oracle")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let md = ModelDir::open(PathBuf::from(&args[1]).as_path())?;
    let dumps = args.get(2).map_or("/tmp/p2-mine", String::as_str);

    let embd0: Vec<f64> = load_dump(dumps, "inpsa_L0").iter().copied().map(f64::from).collect();
    let lout0: Vec<f64> = load_dump(dumps, "lout_L0").iter().copied().map(f64::from).collect();
    let kraw0: Vec<f64> = load_dump(dumps, "kraw_L0").iter().copied().map(f64::from).collect();
    let vraw0: Vec<f64> = load_dump(dumps, "vraw_L0").iter().copied().map(f64::from).collect();
    let wo0: Vec<f64> = load_dump(dumps, "wo_L0").iter().copied().map(f64::from).collect();
    let moe0: Vec<f64> = load_dump(dumps, "moe_L0").iter().copied().map(f64::from).collect();

    let b = |n: &str| md.data_by_name(&format!("model.llm.layers.1.{n}")).expect(n);
    let attn_norm = bf16s(&b("attn_norm.weight"));
    let q_clip = bf16s(&b("attn.q_l2_clip.scale"));
    let rel_clip = bf16s(&b("attn.rel_l2_clip.scale"));
    let k_taps = bf16s(&b("attn.k_sconv.weight"));
    let v_taps = bf16s(&b("attn.v_sconv.weight"));
    let attn_taps = bf16s(&b("attn_sconv.weight"));
    let mlp_taps = bf16s(&b("mlp_sconv.weight"));
    let ffn_norm = bf16s(&b("mlp_norm.weight"));
    let gate_bias = f32s(&md.data_by_name("model.llm.layers.1.mlp.gate.bias")?);
    let gate_inp_packed = u16s(&md.data_by_name("model.llm.layers.1.mlp.gate.weight")?); // [128][1152 u16]
    let rel_proj: Vec<f64> =
        bf16s(&b("attn.rel_logits_proj.proj")).iter().copied().map(f64::from).collect();
    let sink_neg: Vec<f64> =
        bf16s(&b("attn.attn_sink_proj.weight")).iter().copied().map(f64::from).map(|v| -v).collect();

    let wq = load_w(&md, "model.llm.layers.1.attn.wq_du");
    let wk = load_w(&md, "model.llm.layers.1.attn.wk_dv");
    let wv = load_w(&md, "model.llm.layers.1.attn.wv_dv");
    let wr = load_w(&md, "model.llm.layers.1.attn.wr_du");
    let wo = load_w(&md, "model.llm.layers.1.attn.wo_ud");
    let wg = load_w(&md, "model.llm.layers.1.attn.gate_attn");

    let attn_q = f32s(&md.data_by_name("model.llm.attn_res.attn_queries.0")?);
    let ffn_q = f32s(&md.data_by_name("model.llm.attn_res.mlp_queries.1")?);

    let dim = 2304usize;
    let kvsc = 1.0 / (5.0f64).sqrt();

    // attention mix -> normed input
    let amix = mix(&[embd0.clone(), lout0.clone()], &attn_q);
    let in0 = {
        let r = rms(&amix, 1e-6);
        r.iter().zip(attn_norm.iter()).map(|(a, w)| a * f64::from(*w)).collect::<Vec<f64>>()
    };
    println!("amix sum {:.4} (dump {})", amix.iter().sum::<f64>(), load_dump(dumps, "amix_L1").iter().sum::<f32>());
    println!("in0 sum {:.4} (dump {})", in0.iter().sum::<f64>(), load_dump(dumps, "inpn_L1").iter().sum::<f32>());

    // five gemvs (k/v share in0 on SWA layers)
    let in0f: Vec<f32> = in0.iter().map(|v| *v as f32).collect();
    let q = gemv(&wq, &in0f);
    let k = gemv(&wk, &in0f);
    let v = gemv(&wv, &in0f);
    let r = gemv(&wr, &in0f);
    let gate = gemv(&wg, &in0f);
    println!(
        "q sum {:.4} (dump {}) | k {:.4} ({} | dump {:.4})",
        q.iter().map(|v| f64::from(*v)).sum::<f64>(),
        load_dump(dumps, "qraw_L1").iter().sum::<f32>(),
        k.iter().map(|v| f64::from(*v)).sum::<f64>(),
        "",
        load_dump(dumps, "kraw_L1").iter().sum::<f32>()
    );
    println!(
        "v sum {:.4} (dump {:.4}) | r {:.4} | gate {:.4}",
        v.iter().map(|v| f64::from(*v)).sum::<f64>(),
        load_dump(dumps, "vraw_L1").iter().sum::<f32>(),
        r.iter().map(|v| f64::from(*v)).sum::<f64>(),
        gate.iter().map(|v| f64::from(*v)).sum::<f64>()
    );

    // convs with layer-0 history + clips
    let kf: Vec<f64> = k.iter().copied().map(f64::from).collect();
    let vf: Vec<f64> = v.iter().copied().map(f64::from).collect();
    let kpost = conv2(&kf, &k_taps, &kraw0, kvsc);
    let vpost = conv2(&vf, &v_taps, &vraw0, kvsc);
    let mut k_ready = kpost.clone();
    for h in 0..8usize {
        let n2: f64 = kpost[h * 128..(h + 1) * 128].iter().map(|x| x * x).sum();
        let f = (22.627_417_f64 / (n2.sqrt() + 1e-6)).min(1.0);
        for d in 0..128 {
            k_ready[h * 128 + d] = kpost[h * 128 + d] * f;
        }
    }
    let mut v_ready = vpost.clone();
    for h in 0..8usize {
        let n2: f64 = vpost[h * 128..(h + 1) * 128].iter().map(|x| x * x).sum::<f64>() / 128.0;
        let inv = 1.0 / (n2 + 1e-6).sqrt();
        for d in 0..128 {
            v_ready[h * 128 + d] = vpost[h * 128 + d] * inv;
        }
    }
    let q_ready = clip_tau(24, 128, &q.iter().copied().map(f64::from).collect::<Vec<_>>(), &q_clip, 22.627_417, 1.0);
    let r_ready = clip_tau(24, 16, &r.iter().copied().map(f64::from).collect::<Vec<_>>(), &rel_clip, 8.0, 1.0);

    // bias: table[0][h] - sinks[h] (n_kv = 1, dist = 0)
    let mut kqb = vec![0f64; 24];
    for h in 0..24usize {
        let mut sn = 0f64;
        for c in 0..dim {
            sn += sink_neg[h * dim + c] * in0[c];
        }
        let mut acc = sn;
        for i in 0..16usize {
            acc += rel_proj[i * 1024] * r_ready[h * 16 + i];
        }
        kqb[h] = acc;
    }

    // attention (n_kv = 1: p = sigmoid(scale*dot + bias))
    let scale = 1.0 / (128.0f64).sqrt();
    let mut kqv = vec![0f64; 3072];
    for h in 0..24usize {
        let hk = h / 3;
        let dot: f64 = (0..128)
            .map(|d| q_ready[h * 128 + d] * k_ready[hk * 128 + d])
            .sum();
        let p = 1.0 / (1.0 + (-(scale * dot + kqb[h])).exp());
        for d in 0..128 {
            kqv[h * 128 + d] = v_ready[hk * 128 + d] * p;
        }
    }
    println!("kqv sum {:.4} (dump {})", kqv.iter().map(|v| f64::from(*v)).sum::<f64>(), load_dump(dumps, "kqv_L1").iter().sum::<f32>());

    let woh = gemv_gated(&wo, &kqv.iter().map(|v| *v as f32).collect::<Vec<_>>(), &gate);
    println!("wo sum {:.4} (dump {})", woh.iter().map(|v| f64::from(*v)).sum::<f64>(), load_dump(dumps, "wo_L1").iter().sum::<f32>());

    let wof: Vec<f64> = woh.iter().copied().map(f64::from).collect();
    let ataps64: Vec<f32> = attn_taps.clone();
    let ffn_inp = conv2(&wof, &ataps64, &wo0, kvsc);
    let ffn_inp: Vec<f64> = ffn_inp.iter().zip(lout0.iter()).map(|(a, b)| a + b).collect();
    println!("ffn_inp sum {:.4} (dump {})", ffn_inp.iter().sum::<f64>(), load_dump(dumps, "ffn_inp_L1").iter().sum::<f32>());

    // ffn mix + norm
    let fmix = mix(&[embd0.clone(), ffn_inp.clone()], &ffn_q);
    let fcur_n: Vec<f64> = {
        let r = rms(&fmix, 1e-6);
        r.iter().zip(ffn_norm.iter()).map(|(a, w)| a * f64::from(*w)).collect()
    };
    println!("fcur_n sum {:.4} (dump {})", fcur_n.iter().sum::<f64>(), load_dump(dumps, "fcur_n_L1").iter().sum::<f32>());

    // router: packed-pair bf16 dot
    let fcur_nf: Vec<f32> = fcur_n.iter().map(|v| *v as f32).collect();
    let mut logits = vec![0f32; 128];
    for (i, row) in gate_inp_packed.chunks_exact(2304).enumerate() {
        let mut acc = 0f64;
        for (j, &w16) in row.iter().enumerate() {
            acc += f64::from(f32::from_bits(u32::from(w16) << 16)) * f64::from(fcur_nf[j]);
        }
        logits[i] = acc as f32;
    }
    // route (same semantics as the engine)
    let mut pr = vec![0f32; 128];
    for (i, l) in logits.iter().enumerate() {
        pr[i] = 1.0 / (1.0 + (-l).exp());
    }
    let mut used = vec![false; 128];
    let mut picks = Vec::with_capacity(8);
    for _ in 0..8 {
        let mut best = usize::MAX;
        let mut bv = f32::NEG_INFINITY;
        for i in 0..128 {
            let s = pr[i] + gate_bias[i];
            if !used[i] && s > bv {
                bv = s;
                best = i;
            }
        }
        used[best] = true;
        picks.push(best);
    }
    let wsum: f32 = picks.iter().map(|b| pr[*b]).sum();
    let inv = 8.0 / wsum.max(6.103_515_6e-5);
    let wts: Vec<f64> = picks.iter().map(|b| f64::from(pr[*b] * inv)).collect();
    println!("ids {picks:?} wts sums {:.4}", wts.iter().sum::<f64>());

    // experts
    let mut moe = vec![0f64; dim];
    for (sl, eid) in picks.iter().enumerate() {
        let base = format!("model.llm.layers.1.mlp.experts.{eid}");
        let g = load_w(&md, &format!("{base}.gate_proj"));
        let u = load_w(&md, &format!("{base}.up_proj"));
        let d = load_w(&md, &format!("{base}.down_proj"));
        let mut gu = gemv(&g, &fcur_nf);
        gu.extend(gemv(&u, &fcur_nf));
        let hid = refops::situ_ref(&gu, None, 4.0, 25.0, 1, 1152);
        let dnf = gemv(&d, &hid);
        for c in 0..dim {
            moe[c] += wts[sl] * f64::from(dnf[c]);
        }
    }
    println!("moe sum {:.4} (dump {})", moe.iter().sum::<f64>(), load_dump(dumps, "moe_L1").iter().sum::<f32>());

    let moef: Vec<f64> = moe.iter().copied().map(f64::from).collect();
    let lout1 = conv2(&moef, &mlp_taps, &moe0, kvsc);
    let lout1: Vec<f64> = lout1.iter().zip(ffn_inp.iter()).map(|(a, b)| a + b).collect();
    println!(
        "lout1 f64 sum {:.4} | device {} | donor 16.024014",
        lout1.iter().sum::<f64>(),
        load_dump(dumps, "lout_L1").iter().sum::<f32>()
    );
    let _ = u16s; // keep helper symmetric
    Ok(())
}
