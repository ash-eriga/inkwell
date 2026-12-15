use super::*;
use std::path::Path;

#[test]
#[allow(clippy::float_cmp)]
fn mul1_codebook_matches_the_reference() {
    let lut = mul1_codebook();
    // Reference values from the exllamav3 codec (state 1: prod bytesum 29).
    let prod = 1u32.wrapping_mul(0x83DC_D12D);
    let bsum = (prod & 0xff)
        + ((prod >> 8) & 0xff)
        + ((prod >> 16) & 0xff)
        + ((prod >> 24) & 0xff);
    let bsum = u16::try_from(bsum).expect("bytesum of one u32 stays under 1021");
        let h = half::f16::from_f32(1024.0 + f32::from(bsum));
    let expect = (h * half::f16::from_bits(0x1eee) + half::f16::from_bits(0xc931)).to_f32();
    assert_eq!(lut[1], expect);
    assert_eq!(lut[0], (half::f16::from_f32(1024.0) * half::f16::from_bits(0x1eee) + half::f16::from_bits(0xc931)).to_f32());
}

#[test]
fn exl3_k_covers_the_shipped_tile_words() {
    assert_eq!(exl3_k(32), Some(Exl3K::K2));
    assert_eq!(exl3_k(64), Some(Exl3K::K4));
    assert_eq!(exl3_k(40), Some(Exl3K::K2_5));
    assert_eq!(exl3_k(80), Some(Exl3K::K5));
    assert_eq!(exl3_k(33), None);
}

#[test]
#[allow(clippy::float_cmp)]
fn ngram_row_round_trips_through_pack() {
    // Pack one row by the codec's own scheme and decode it back.
    let k = 4usize;
    let dim = 32usize;
    #[expect(clippy::cast_possible_truncation, reason = "test sizes are small")]
    let syms: Vec<u16> = (0..dim).map(|i| (i * 7 + 3) as u16 & 0xF).collect();
    let mut words = vec![0u16; 1 + dim * k / 16];
    for (i, &s) in syms.iter().enumerate() {
        for b in 0..k {
            let bit = i * k + b;
            if (s >> b) & 1 == 1 {
                words[1 + bit / 16] |= 1 << (bit % 16);
            }
        }
    }
    let scale = half::f16::from_f32(0.5);
    words[0] = scale.to_bits();
    let mut packed = Vec::new();
    for w in &words {
        packed.extend_from_slice(&w.to_le_bytes());
    }
    let mut out = vec![0.0f32; dim];
    decode_ngram_row(&packed, 4, None, &mut out).expect("decodes");
    let lut = mul1_codebook();
    for i in 0..dim {
        // state_i stacks symbols i, i-1, ... from bit 0 up.
        let mut st: u32 = 0;
        for j in 0..4 {
            st |= u32::from(syms[(i + dim - j) % dim]) << (j * k);
        }
        let expect = lut[(st & 0xFFFF) as usize] * scale.to_f32();
        assert_eq!(out[i], expect, "position {i}");
    }
}

#[test]
fn real_qwen4_model_dir_loads_and_classifies() {
    let dir = Path::new("/home/ash/models/qwen4-35b-a3b-exl3-v2-12gb");
    if !dir.exists() {
        eprintln!("qwen4 model not present; skipping");
        return;
    }
    let t0 = std::time::Instant::now();
    let md = ModelDir::open(dir).expect("opens");
    let dt = t0.elapsed();
    println!("qwen4 open+classify: {dt:?}, {} tensors", md.tensors().len());
    assert!(md.tensors().len() > 100_000);
    assert_eq!(md.metadata.get("K").map(String::as_str), Some("4"));
    // One expert group of the real shard: [512, 2048] at K2.
    let name = "model.language_model.layers.30.mlp.experts.10.down_proj";
    let t = md.tensor(&format!("{name}.trellis")).expect("expert trellis");
    assert_eq!(t.shape, vec![32, 128, 32]);
    assert_eq!(md.tensor(&format!("{name}.suh")).expect("suh").shape, vec![512]);
    assert_eq!(md.tensor(&format!("{name}.svh")).expect("svh").shape, vec![2048]);
    // 40 language layers x 256 experts, plus the MTP drafter's own
    // 256-expert MoE (same layer numbering, different name prefix).
    assert_eq!(md.experts.len(), 41 * 256);
    let ng = md.ngram.as_ref().expect("ngram table");
    assert_eq!(ng.k, 4);
    assert_eq!(ng.row_dim, 128);
    assert_eq!(ng.shards.len(), 128);
    assert!(dt.as_millis() < 2_000, "open+classify too slow: {dt:?}");
}

#[test]
fn real_inkling_model_dir_loads() {
    let dir = Path::new("/home/ash/models/inkling");
    if !dir.exists() {
        eprintln!("inkling model not present; skipping");
        return;
    }
    let t0 = std::time::Instant::now();
    let md = ModelDir::open(dir).expect("opens");
    let dt = t0.elapsed();
    println!("inkling open+classify: {dt:?}, {} tensors", md.tensors().len());
    assert!(md.tensors().len() > 50_000);
    assert!(!md.experts.is_empty());
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[test]
fn expert_advice_stays_inside_whole_pages() {
    assert_eq!(super::model::whole_pages(1, 8193, 4096), Some((4096, 4096)));
    assert_eq!(super::model::whole_pages(4096, 8192, 4096), Some((4096, 4096)));
    assert_eq!(super::model::whole_pages(1, 8191, 4096), None);
    assert_eq!(super::model::whole_pages(u64::MAX, u64::MAX, 4096), None);
    assert_eq!(super::model::whole_pages(0, 8192, 0), None);
}
