//! Host-side f64 verification of the layer-0 FFN tail. Reads the engine's
//! dumped intermediates from /tmp/p2-mine and the real weights from the model
//! dir, recomputes wo / MoE / conv in f64, and compares against the dumps and
//! the donor's `s_lout0`.
//!
//! `cargo run --release -p inkwell-engine --example ffn_check -- <model_dir>`

use std::path::PathBuf;

use inkwell_cuda::refops;
use inkwell_st::ModelDir;

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn load(name: &str) -> Vec<f32> {
    let b = std::fs::read(format!("/tmp/p2-mine/{name}.f32")).expect(name);
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn chain(trel: &[u16], suh: &[u16], svh: &[u16], tk: usize, tn: usize, ka: usize, halfk: bool, x: &[f32]) -> Vec<f32> {
    let k = tk * 16;
    let n = tn * 16;
    let xh = refops::exl3_had_in_ref(x, suh, k);
    let t = refops::exl3_gemv_ref(trel, tk, tn, ka, halfk, &xh, false);
    refops::exl3_had_out_ref(&t, svh, n)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(std::env::args().nth(1).expect("model dir"));
    let md = ModelDir::open(&dir)?;

    let attn = load("attn_out_host");
    let (ao, gate) = (&attn[..3072], &attn[3072..]);
    let wo_out = load("wo_out");
    let ffn_inp = load("ffn_inp");
    let fcur_n = load("fcur_n");
    let moe_out = load("moe_out");
    let lout = load("lout");

    // ---- wo chain in f64 from the dumped attention output + gate
    let base = "model.llm.layers.0.attn.wo_ud";
    let tr = md.tensor(&format!("{base}.trellis")).ok_or("wo trellis")?;
    let (tk, tn) = (tr.shape[0] as usize, tr.shape[1] as usize);
    let k16 = tr.shape[2] as usize;
    let (ka, halfk) = (k16 / 16, k16 % 16 != 0);
    let trel = u16s(md.data_by_name(&format!("{base}.trellis"))?);
    let suh = u16s(md.data_by_name(&format!("{base}.suh"))?);
    let svh = u16s(md.data_by_name(&format!("{base}.svh"))?);
    let xg: Vec<f32> = ao
        .iter()
        .zip(gate)
        .map(|(a, g)| (f64::from(*a) / (1.0 + (-f64::from(*g)).exp())) as f32)
        .collect();
    let wo_ref = chain(&trel, &suh, &svh, tk, tn, ka, halfk, &xg);
    let md_wo = wo_ref.iter().zip(&wo_out).map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs()).fold(0.0f64, f64::max);
    println!("wo: maxdiff(device vs f64) = {md_wo:.3e}  sum_ref={:.4} sum_dev={:.4}",
        wo_ref.iter().sum::<f32>(), wo_out.iter().sum::<f32>());

    // ---- MoE chain in f64 from the dumped fcur_n + router picks
    let route = std::fs::read("/tmp/p2-mine/route.bin")?;
    let ids: Vec<i32> = route[..32].chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let w8: Vec<f32> = route[32..64].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    println!("route ids={ids:?} w8={w8:?}");

    let mut dn = vec![0f32; 8 * 2304];
    for (s, eid) in ids.iter().enumerate() {
        let eb = format!("model.llm.layers.0.mlp.experts.{eid}");
        for (proj, off) in [("gate_proj", 0usize), ("up_proj", 1152usize)] {
            let pb = format!("{eb}.{proj}");
            let t = md.tensor(&format!("{pb}.trellis")).ok_or("expert trellis")?;
            let (etk, etn) = (t.shape[0] as usize, t.shape[1] as usize);
            let ek16 = t.shape[2] as usize;
            let tr = u16s(md.data_by_name(&format!("{pb}.trellis"))?);
            let su = u16s(md.data_by_name(&format!("{pb}.suh"))?);
            let sv = u16s(md.data_by_name(&format!("{pb}.svh"))?);
            let y = chain(&tr, &su, &sv, etk, etn, ek16 / 16, ek16 % 16 != 0, &fcur_n);
            dn[s * 2304 + off..s * 2304 + off + 1152].copy_from_slice(&y);
        }
        let pb = format!("{eb}.down_proj");
        let t = md.tensor(&format!("{pb}.trellis")).ok_or("down trellis")?;
        let (dtk, dtn) = (t.shape[0] as usize, t.shape[1] as usize);
        let dk16 = t.shape[2] as usize;
        let tr = u16s(md.data_by_name(&format!("{pb}.trellis"))?);
        let su = u16s(md.data_by_name(&format!("{pb}.suh"))?);
        let sv = u16s(md.data_by_name(&format!("{pb}.svh"))?);
        let hid = refops::situ_ref(&dn[s * 2304..s * 2304 + 2304], None, 4.0, 25.0, 1, 1152);
        let y = chain(&tr, &su, &sv, dtk, dtn, dk16 / 16, dk16 % 16 != 0, &hid);
        dn[s * 2304..s * 2304 + 2304].copy_from_slice(&y);
    }
    let moe_ref = refops::expert_wsum_ref(&dn, &w8, None, 8, 2304);
    let md_moe = moe_ref.iter().zip(&moe_out).map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs()).fold(0.0f64, f64::max);
    println!("moe: maxdiff(device vs f64) = {md_moe:.3e}  sum_ref={:.4} sum_dev={:.4}",
        moe_ref.iter().sum::<f32>(), moe_out.iter().sum::<f32>());

    // ---- ffn post-conv + residual (donor kernel math)
    let taps_raw = md.data_by_name("model.llm.layers.0.mlp_sconv.weight")?;
    let taps: Vec<f32> = taps_raw
        .chunks_exact(2)
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect();
    let scale = 1.0 / 5.0f32.sqrt();
    let mut lout_ref = vec![0f32; 2304];
    for c in 0..2304 {
        let x3 = moe_ref[c];
        // first-token state: history zeros
        let acc = taps[c * 4] * 0.0 + taps[c * 4 + 1] * 0.0 + taps[c * 4 + 2] * 0.0 + taps[c * 4 + 3] * x3;
        lout_ref[c] = (x3 + acc) * scale + ffn_inp[c];
    }
    let md_l = lout_ref.iter().zip(&lout).map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs()).fold(0.0f64, f64::max);
    println!("lout: maxdiff(device vs f64) = {md_l:.3e}  sum_ref={:.4} sum_dev={:.4} (donor s_lout0 = -31.3698)",
        lout_ref.iter().sum::<f32>(), lout.iter().sum::<f32>());
    Ok(())
}
