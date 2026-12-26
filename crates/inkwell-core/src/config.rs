//! Model configs for the two EXL3 checkpoints V0.2 serves. Both are plain
//! data: the loader fills them from the checkpoint's metadata, and everything
//! downstream reads fields instead of re-parsing files.
use crate::error::ConfigError;
/// Passes the loop region may repeat. `n_loop` multiplies the layer count, so
/// an unbounded value makes [`InklingConfig::n_visits`] saturate and the
/// schedule reserve hundreds of gigabytes.
const MAX_LOOP_PASSES: u32 = 64;
/// Layer visits per token the scheduler accepts.
const MAX_VISITS: u32 = 1024;
/// Longest shortconv tap cache a checkpoint may declare.
const MAX_SCONV_L_CACHE: u32 = 64;
/// Which checkpoint family a run serves; picks the block kinds and KV plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// Inkling-2-Mini (`inkling2_loop`, looped dense+MoE, GQA3 rel-bias attention).
    Inkling2Mini,
    /// Qwen4-35B-A3B EXL3 (deltanet/QSA/HC blocks, 256-expert `MoE`, MTP head).
    Qwen4_35BA3B,
}
/// Static config of an Inkling-2-Mini EXL3 checkpoint.
#[derive(Debug, Clone)]
pub struct InklingConfig {
    /// logical layers (24)
    pub n_layer: u32,
    /// loop passes for middle layers (3)
    pub n_loop: u32,
    /// 6
    pub loop_start: u32,
    /// 18 (exclusive)
    pub loop_end: u32,
    /// 64
    pub loop_gate_rank: u32,
    /// 2304
    pub n_embd: u32,
    /// 24
    pub n_head: u32,
    /// 8
    pub n_head_kv: u32,
    /// 128
    pub head_dim: u32,
    /// 16
    pub n_rel: u32,
    /// 1024
    pub rel_extent: u32,
    /// 1024
    pub swa: u32,
    /// 128
    pub n_expert: u32,
    /// 8
    pub n_expert_used: u32,
    /// 1152
    pub expert_ff: u32,
    /// 201024
    pub vocab: u32,
    /// 1048576
    pub ctx_train: u32,
    /// 22.627
    pub qk_clip: f32,
    /// 8.0
    pub rel_clip: f32,
    /// 30.0
    pub softcap: f32,
    /// layers between block-stack splits (6)
    pub attn_res_block_size: u32,
    /// SITU activation beta (4.0)
    pub situ_beta: f32,
    /// SITU linear beta (25.0)
    pub situ_linear_beta: f32,
    /// expert weight scale (8.0)
    pub expert_weights_scale: f32,
    /// log-position alpha for full-attn layers (0.1)
    pub log_scale_alpha: f32,
    /// log-position floor (8192)
    pub log_scale_floor: u32,
    /// shortconv kernel/state length (4)
    pub sconv_l_cache: u32,
    /// real vocab without padding (200058)
    pub vocab_unpadded: u32,
    /// rms norm epsilon (1e-6)
    pub rms_eps: f32,
}
impl InklingConfig {
    /// Config of the Inkling-2-Mini EXL3 checkpoint. Every EXL3 repack of this
    /// model fixes the same hyper-parameters, so the config is a constant and
    /// the loader only checks tensor shapes against it.
    #[must_use]
    pub fn inkling2_mini() -> Self {
        InklingConfig {
            n_layer: 24,
            n_loop: 3,
            loop_start: 6,
            loop_end: 18,
            loop_gate_rank: 64,
            n_embd: 2304,
            n_head: 24,
            n_head_kv: 8,
            head_dim: 128,
            n_rel: 16,
            rel_extent: 1024,
            swa: 1024,
            n_expert: 128,
            n_expert_used: 8,
            expert_ff: 1152,
            vocab: 201_024,
            ctx_train: 1_048_576,
            qk_clip: 22.627_417,
            rel_clip: 8.0,
            softcap: 30.0,
            attn_res_block_size: 6,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            expert_weights_scale: 8.0,
            log_scale_alpha: 0.1,
            log_scale_floor: 8192,
            sconv_l_cache: 4,
            vocab_unpadded: 200_058,
            rms_eps: 1e-6,
        }
    }
    /// Check that every field is inside the range the scheduler and kernels
    /// rely on.
    ///
    /// # Errors
    /// [`ConfigError::Invalid`] naming the first field that fails its check.
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (name, v) in [
            ("n_layer", self.n_layer),
            ("n_loop", self.n_loop),
            ("n_head", self.n_head),
            ("n_head_kv", self.n_head_kv),
            ("head_dim", self.head_dim),
            ("n_embd", self.n_embd),
            ("n_expert", self.n_expert),
            ("n_expert_used", self.n_expert_used),
            ("expert_ff", self.expert_ff),
            ("n_rel", self.n_rel),
            ("loop_gate_rank", self.loop_gate_rank),
            ("attn_res_block_size", self.attn_res_block_size),
            ("swa", self.swa),
            ("rel_extent", self.rel_extent),
            ("vocab", self.vocab),
            ("vocab_unpadded", self.vocab_unpadded),
            ("ctx_train", self.ctx_train),
            ("log_scale_floor", self.log_scale_floor),
            ("sconv_l_cache", self.sconv_l_cache),
        ] {
            if v == 0 {
                return Err(ConfigError::Invalid(format!("{name} must be > 0")));
            }
        }
        if self.n_loop > MAX_LOOP_PASSES {
            return Err(ConfigError::Invalid(format!(
                "n_loop {} exceeds {MAX_LOOP_PASSES} passes",
                self.n_loop
            )));
        }
        if self.sconv_l_cache > MAX_SCONV_L_CACHE {
            return Err(ConfigError::Invalid(format!(
                "sconv_l_cache {} exceeds {MAX_SCONV_L_CACHE} taps",
                self.sconv_l_cache
            )));
        }
        for (name, v) in [
            ("qk_clip", self.qk_clip),
            ("rel_clip", self.rel_clip),
            ("softcap", self.softcap),
            ("situ_beta", self.situ_beta),
            ("situ_linear_beta", self.situ_linear_beta),
            ("expert_weights_scale", self.expert_weights_scale),
            ("log_scale_alpha", self.log_scale_alpha),
        ] {
            if !v.is_finite() {
                return Err(ConfigError::Invalid(format!(
                    "{name} must be finite, got {v}"
                )));
            }
        }
        // The full-attention layers multiply Q and R by
        // `alpha * ln(ctx_train / log_scale_floor)`; bounding alpha to ±1 keeps
        // that product inside f32 for any context.
        if self.log_scale_alpha.abs() > 1.0 {
            return Err(ConfigError::Invalid(format!(
                "log_scale_alpha {} exceeds 1.0 in magnitude",
                self.log_scale_alpha
            )));
        }
        if !(self.rms_eps.is_finite() && self.rms_eps > 0.0) {
            return Err(ConfigError::Invalid(format!(
                "rms_eps must be finite and > 0, got {}",
                self.rms_eps
            )));
        }
        if self.n_head.checked_mul(self.head_dim).is_none() {
            return Err(ConfigError::Invalid(format!(
                "n_head {} * head_dim {} overflows u32",
                self.n_head, self.head_dim
            )));
        }
        if self.vocab_unpadded > self.vocab {
            return Err(ConfigError::Invalid(format!(
                "vocab_unpadded {} > vocab {}",
                self.vocab_unpadded, self.vocab
            )));
        }
        if self.loop_start > self.loop_end || self.loop_end > self.n_layer {
            return Err(ConfigError::Invalid(format!(
                "loop region {}..{} does not nest inside 0..{}",
                self.loop_start, self.loop_end, self.n_layer
            )));
        }
        if self.n_expert_used > self.n_expert {
            return Err(ConfigError::Invalid(format!(
                "n_expert_used {} > n_expert {}",
                self.n_expert_used, self.n_expert
            )));
        }
        let visits = self.n_visits();
        if visits > MAX_VISITS {
            return Err(ConfigError::Invalid(format!(
                "n_visits {visits} exceeds {MAX_VISITS} layer visits"
            )));
        }
        Ok(())
    }
    /// Every `(layer, pass)` of the execution schedule, in order.
    ///
    /// Pre-loop layers run once with pass 0, the middle region runs `n_loop`
    /// times (passes `1..=n_loop`), then the post-loop layers run once. This
    /// is the single source of truth for the visit order.
    pub fn visits(&self) -> impl Iterator<Item = (u32, u32)> {
        let (start, end, loop_passes, layers) =
            (self.loop_start, self.loop_end, self.n_loop, self.n_layer);
        (0..start)
            .map(|layer| (layer, 0))
            .chain((1..=loop_passes).flat_map(move |pass| (start..end).map(move |layer| (layer, pass))))
            .chain((end..layers).map(|layer| (layer, 0)))
    }
    /// Layer-visits per token; saturates instead of wrapping at `u32::MAX`.
    #[must_use]
    pub fn n_visits(&self) -> u32 {
        let looped = self
            .loop_end
            .saturating_sub(self.loop_start)
            .saturating_mul(self.n_loop);
        self.loop_start
            .saturating_add(looped)
            .saturating_add(self.n_layer.saturating_sub(self.loop_end))
    }
    /// Whether `layer` is conv-gated and runs full (indexed rel-bias)
    /// attention instead of the sliding window: every
    /// `attn_res_block_size`-th layer (`% 6 == 5` on the shipped checkpoint).
    #[must_use]
    pub fn is_full_attn(&self, layer: u32) -> bool {
        self.attn_res_block_size != 0
            && layer % self.attn_res_block_size == self.attn_res_block_size - 1
    }
}
/// Sliding-window ring capacity (in rows) for one Inkling SWA visit.
///
/// Guarantees zero write-before-read collisions during chunked prefill:
/// `pf_kv_conv_kernel` writes up to `prefill_chunk` new rows before
/// `pf_attn_kernel` reads `[pos0 - swa + 1, pos0 + C - 1]`.
#[must_use]
pub fn inkling_swa_cap(cfg: &InklingConfig, max_ctx: usize, prefill_chunk: usize) -> usize {
    max_ctx.min(cfg.swa as usize + prefill_chunk.max(1))
}
/// Exact device bytes allocated for all Inkling FP16 KV arenas (K and V).
#[must_use]
pub fn inkling_kv_bytes(cfg: &InklingConfig, max_ctx: usize, prefill_chunk: usize) -> usize {
    let swa_cap = inkling_swa_cap(cfg, max_ctx, prefill_chunk);
    let floats = |cap: usize| cap * (cfg.n_head_kv as usize * cfg.head_dim as usize).div_ceil(2) + 64;
    cfg.visits()
        .map(|(layer, _)| {
            let cap = if cfg.is_full_attn(layer) { max_ctx } else { swa_cap };
            2 * floats(cap) * 4
        })
        .sum()
}
/// Static architecture config of a Qwen4-35B-A3B EXL3 checkpoint.
/// The loader reads per-tensor bitrates from the checkpoint shard map.
///
/// Constants follow the Qwen4-EXL3 family: a mix of gated-delta-net recurrent
/// blocks and full-attention blocks with a sparse (QSA) KV tier, a
/// hyper-connection residual mixer, an n-gram Engram (PLE) layer, and an MTP
/// head after the last served block.
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    /// blocks the engine serves; the checkpoint also carries an MTP head (41)
    pub n_layer: u32,
    /// 2048
    pub n_embd: u32,
    /// 16
    pub n_head: u32,
    /// 2
    pub n_head_kv: u32,
    /// 256
    pub head_dim: u32,
    /// rotary pairs (64)
    pub n_rot: u32,
    /// 1/16
    pub attn_scale: f32,
    /// rms norm epsilon (1e-6)
    pub rms_eps: f32,
    /// `RoPE` theta base (1e7)
    pub freq_base: f32,
    /// hyper-connection width multiplier (4)
    pub hc_mult: u32,
    /// hyper-connection rank (256)
    pub hc_rank: u32,
    /// gated-delta-net state width per head (128)
    pub ssm_d_state: u32,
    /// gated-delta-net k heads (16)
    pub ssm_n_k_head: u32,
    /// gated-delta-net v heads (32)
    pub ssm_n_v_head: u32,
    /// gated-delta-net inner width (4096)
    pub ssm_d_inner: u32,
    /// shortconv taps (4)
    pub ssm_conv_k: u32,
    /// shortconv channels (8192)
    pub ssm_conv_channels: u32,
    /// QSA indexer heads (4)
    pub idx_n_head: u32,
    /// QSA indexer head dim (128)
    pub idx_dim: u32,
    /// full-attention layer interval (every 4th)
    pub full_attn_interval: u32,
    /// 256
    pub n_expert: u32,
    /// 8
    pub n_expert_used: u32,
    /// 512
    pub expert_ff: u32,
    /// vocab size
    pub vocab: u32,
}
impl Qwen4Config {
    /// Architecture config shared by the Qwen4-35B-A3B EXL3 checkpoints.
    #[must_use]
    pub fn qwen4_35b_a3b() -> Self {
        Qwen4Config {
            n_layer: 40,
            n_embd: 2048,
            n_head: 16,
            n_head_kv: 2,
            head_dim: 256,
            n_rot: 64,
            attn_scale: 1.0 / 16.0,
            rms_eps: 1e-6,
            freq_base: 1.0e7,
            hc_mult: 4,
            hc_rank: 256,
            ssm_d_state: 128,
            ssm_n_k_head: 16,
            ssm_n_v_head: 32,
            ssm_d_inner: 4096,
            ssm_conv_k: 4,
            ssm_conv_channels: 8192,
            idx_n_head: 4,
            idx_dim: 128,
            full_attn_interval: 4,
            n_expert: 256,
            n_expert_used: 8,
            expert_ff: 512,
            vocab: 0,
        }
    }
    /// Whether `layer` is a gated-delta-net block (`true`) or a
    /// full-attention block with the QSA sparse tier.
    #[must_use]
    pub fn is_recurrent(&self, layer: u32) -> bool {
        self.full_attn_interval != 0 && !(layer + 1).is_multiple_of(self.full_attn_interval)
    }
    /// Value width of one recurrent state: `n_vh * d_state^2`.
    #[must_use]
    pub fn ssm_state_len(&self) -> u64 {
        u64::from(self.ssm_n_v_head) * u64::from(self.ssm_d_state) * u64::from(self.ssm_d_state)
    }
    /// Check the fields downstream sizing depends on.
    ///
    /// # Errors
    /// [`ConfigError::Invalid`] naming the first field that fails its check.
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (name, v) in [
            ("n_layer", self.n_layer),
            ("n_embd", self.n_embd),
            ("n_head", self.n_head),
            ("n_head_kv", self.n_head_kv),
            ("head_dim", self.head_dim),
            ("n_expert", self.n_expert),
            ("n_expert_used", self.n_expert_used),
            ("expert_ff", self.expert_ff),
        ] {
            if v == 0 {
                return Err(ConfigError::Invalid(format!("{name} must be > 0")));
            }
        }
        if self.n_expert_used > self.n_expert {
            return Err(ConfigError::Invalid(format!(
                "n_expert_used {} > n_expert {}",
                self.n_expert_used, self.n_expert
            )));
        }
        if !(self.rms_eps.is_finite() && self.rms_eps > 0.0) {
            return Err(ConfigError::Invalid(format!(
                "rms_eps must be finite and > 0, got {}",
                self.rms_eps
            )));
        }
        if !(self.attn_scale.is_finite() && self.attn_scale > 0.0) {
            return Err(ConfigError::Invalid(format!(
                "attn_scale must be finite and > 0, got {}",
                self.attn_scale
            )));
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inkling2_mini_visits_and_full_attn() {
        let cfg = InklingConfig::inkling2_mini();
        cfg.validate().expect("shipped checkpoint config is valid");
        assert_eq!(cfg.n_visits(), 48);
        assert_eq!(cfg.visits().count(), 48);
        // Pass-major loop schedule: pre-loop once, then the 6..18 region once
        // per pass 1..=3, then post-loop once.
        assert_eq!(cfg.visits().nth(5), Some((5, 0)));
        assert_eq!(cfg.visits().nth(6), Some((6, 1)));
        assert_eq!(cfg.visits().nth(17), Some((17, 1)));
        assert_eq!(cfg.visits().nth(18), Some((6, 2)));
        assert_eq!(cfg.visits().nth(41), Some((17, 3)));
        assert_eq!(cfg.visits().nth(42), Some((18, 0)));
        assert_eq!(cfg.visits().nth(47), Some((23, 0)));
        for layer in [5, 11, 17, 23] {
            assert!(cfg.is_full_attn(layer), "layer {layer}");
        }
        assert!(!cfg.is_full_attn(4));
    }
    #[test]
    fn inkling_kv_bytes_uses_f16_and_swa_ring() {
        let cfg = InklingConfig::inkling2_mini();
        assert_eq!(inkling_swa_cap(&cfg, 32_768, 128), 1152);
        assert_eq!(inkling_swa_cap(&cfg, 512, 128), 512);
        assert_eq!(inkling_swa_cap(&cfg, 32_768, 0), 1025);
        let bytes_32k = inkling_kv_bytes(&cfg, 32_768, 128);
        assert_eq!(bytes_32k, 40 * (1152 * 4096 + 512) + 8 * (32_768 * 4096 + 512));
        assert_eq!(bytes_32k / 1_048_576, 1204);
    }
    #[test]
    fn inkling2_mini_rejects_bad_loop_and_experts() {
        let mut cfg = InklingConfig::inkling2_mini();
        cfg.n_loop = 0;
        assert!(cfg.validate().is_err());
        cfg = InklingConfig::inkling2_mini();
        cfg.n_expert_used = cfg.n_expert + 1;
        assert!(cfg.validate().is_err());
        cfg = InklingConfig::inkling2_mini();
        cfg.log_scale_alpha = 4.0;
        assert!(cfg.validate().is_err());
    }
    #[test]
    fn qwen4_35b_a3b_layout() {
        let cfg = Qwen4Config::qwen4_35b_a3b();
        cfg.validate().expect("shipped checkpoint config is valid");
        assert_eq!(cfg.ssm_state_len(), 32 * 128 * 128);
        assert!(cfg.is_recurrent(0));
        assert!(!cfg.is_recurrent(3), "every 4th layer is full attention");
        assert!(!cfg.is_recurrent(39));
    }
    #[test]
    fn qwen4_rejects_zero_layers() {
        let mut cfg = Qwen4Config::qwen4_35b_a3b();
        cfg.n_layer = 0;
        assert!(cfg.validate().is_err());
    }
}
