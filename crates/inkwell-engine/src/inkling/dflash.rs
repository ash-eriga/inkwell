//! `DFlash` 2 block drafter for Inkling-2-Mini (`dflash2.safetensors`, a Q4
//! quantization of `incoai/Inkling-2-Mini-DFlash2`).
//!
//! One non-autoregressive pass denoises `k + 1` positions (the anchor plus `k`
//! mask tokens) against an FP16 ring of projected target features. A low-rank
//! bigram selector then walks the per-position top-16 on the host.
//!
//! VRAM choices for the GTX 1060 6 GB:
//! - The two BF16 `[201024, 256]` selector codebooks stay in host mmap.
//! - The context ring covers just the 2048-row attention window (`~40 MiB`).
//! - Hidden states project through the target's already-resident `unembed`.

mod forward;
mod load;
mod sample;
#[cfg(test)]
mod tests;

pub(super) use load::DFlashDrafter;

const N_LAYERS: usize = 5;
const H: usize = 2304;
const FF: usize = 6912;
const NH: usize = 32;
const NKV: usize = 8;
const HD: usize = 128;
const G: usize = NH / NKV;
const WINDOW: usize = 2048;
const THETA: f32 = 10_000.0;
const EPS: f32 = 1e-6;
const MASK_TOKEN_ID: u32 = 200_056;
const TOP_K: usize = 16;
const SEL_RANK: usize = 256;
const VOCAB: usize = 200_058;
/// Rows of each selector codebook (the padded vocabulary).
const CODEBOOK_ROWS: usize = 201_024;
/// Dynamic conv coefficients per row: `[start, finish] x [2 taps] x [H / 16]`.
const CONV_COEF: usize = 4 * (H / 16);
