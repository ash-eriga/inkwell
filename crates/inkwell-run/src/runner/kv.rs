//! KV cache formats, arenas, visit planning and conv-state snapshots.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum KvFormat {
    F16,
    Int8,
    Fp8E4m3,
    Fp8E5m2,
    K8V4,
    K8V4G32,
    K8V6,
    K10V6,
    K4V2,
}

impl KvFormat {
    pub(super) fn from_env(max_ctx: i64) -> Self {
        let v = std::env::var("INKWELL_KV").unwrap_or_default().to_ascii_lowercase();
        match v.as_str() {
            "" | "auto" => {
                if max_ctx > 8192 && dyn_nkv_enabled() {
                    Self::K8V4
                } else {
                    Self::F16
                }
            }
            "f16" | "fp16" => Self::F16,
            "int8" | "k8v8" => Self::Int8,
            "fp8" | "e4m3" | "fp8e4m3" => {
                if std::env::var("INKWELL_FP8").is_ok_and(|x| x.eq_ignore_ascii_case("e5m2")) { Self::Fp8E5m2 } else { Self::Fp8E4m3 }
            }
            "fp8e5m2" | "e5m2" => Self::Fp8E5m2,
            "k8v4" => Self::K8V4,
            "k8v4g32" | "k8v4v32" => Self::K8V4G32,
            "k8v6" | "k8v6g64" => Self::K8V6,
            "k10v6" => Self::K10V6,
            "k4v2" => Self::K4V2,
            other => panic!("unknown INKWELL_KV={other}; expected auto|f16|int8|fp8|k8v4|k8v4g32|k8v6|k10v6|k4v2"),
        }
    }
    pub(super) fn code(self) -> i32 {
        match self { Self::Int8 => 1, Self::Fp8E4m3 => 2, Self::K8V4 => 3, Self::K4V2 => 4, Self::Fp8E5m2 => 5, Self::K8V4G32 => 6, Self::K8V6 => 7, Self::K10V6 => 8, Self::F16 => 0 }
    }
    pub(super) fn rows(self) -> (usize, usize, usize) {
        match self {
            Self::Int8 | Self::Fp8E4m3 | Self::Fp8E5m2 => (1024, 1024, if self == Self::Int8 { 96 } else { 0 }),
            Self::K8V4 => (1024, 512, 96),
            Self::K8V4G32 => (1024, 512, 192),
            Self::K8V6 => (1024, 768, 96),
            Self::K10V6 => (1280, 768, 96),
            Self::K4V2 => (512, 256, 96),
            Self::F16 => (0, 0, 0),
        }
    }
    pub(super) fn quantized(self) -> bool { self != Self::F16 }
}

#[derive(Debug)]
pub(super) struct KvQPass {
    pub(super) buf: inkwell_cuda::DevBuf,
    pub(super) desc: inkwell_cuda::KvQSlot,
    pub(super) bytes: usize,
}

#[derive(Debug)]
pub(super) struct KvQ {
    pub(super) passes: Vec<Option<Box<KvQPass>>>,
    pub(super) quant_bytes: usize,
    pub(super) hp_bytes: usize,
    pub(super) format: KvFormat,
    pub(super) sinks: i32,
    pub(super) local: i32,
}

impl KvQ {
    pub(super) fn format_enabled(max_ctx: i64) -> KvFormat { KvFormat::from_env(max_ctx) }

    pub(super) fn slot_enabled(fmt: KvFormat, slot_is_swa: bool) -> bool {
        if !fmt.quantized() { return false; }
        match std::env::var("INKWELL_KV_SCOPE").as_deref() {
            Ok("full") | Ok("global") => !slot_is_swa,
            Ok("swa") => slot_is_swa,
            _ => true,
        }
    }

    pub(super) fn hp_sizes(fmt: KvFormat) -> (i32, i32) {
        if let Ok(v) = std::env::var("INKWELL_KV_HP") {
            let mut it = v.split(':');
            let s = it.next().and_then(|x| x.parse().ok()).unwrap_or(0);
            let l = it.next().and_then(|x| x.parse().ok()).unwrap_or(0);
            return (s.clamp(0, 1024), l.clamp(0, 1024));
        }
        if fmt == KvFormat::K4V2 {
            let sinks = std::env::var("INKWELL_K4V2_SINKS").ok().and_then(|v| v.parse().ok()).unwrap_or(8).clamp(4, 8);
            let local = std::env::var("INKWELL_K4V2_LOCAL").ok().and_then(|v| v.parse().ok()).unwrap_or(56).clamp(32, 1024);
            (sinks, local)
        } else { (0, 0) }
    }

    pub(super) fn new_pass(fmt: KvFormat, cap: i64, is_swa: bool, sinks: i32, local: i32, swa: i64) -> Box<KvQPass> {
        let (krow, vrow, mrow) = fmt.rows();
        let hp_cap = if local > 0 { sinks + local } else { 0 };
        let qbytes = cap as usize * (krow + vrow + mrow);
        let hp_one = 8 * hp_cap as usize * 128 * 2;
        let total = qbytes + 2 * hp_one + 512;
        let buf = inkwell_cuda::DevBuf::new_bytes(total);
        buf.zero();
        let base = buf.dev_ptr() as usize;
        let mut off = 0usize;
        let kq = base; off += cap as usize * krow;
        let vq = base + off; off += cap as usize * vrow;
        let meta = base + off; off += cap as usize * mrow;
        off = (off + 255) & !255;
        let khp = base + off; off += hp_one;
        off = (off + 255) & !255;
        let vhp = base + off;
        Box::new(KvQPass { buf, bytes: total, desc: inkwell_cuda::KvQSlot {
            kq: kq as *mut u8, vq: vq as *mut u8, meta: if mrow == 0 { std::ptr::null_mut() } else { meta as *mut u8 },
            khp: if hp_cap == 0 { std::ptr::null_mut() } else { khp as *mut u8 }, vhp: if hp_cap == 0 { std::ptr::null_mut() } else { vhp as *mut u8 },
            cap: cap as i32, hp_cap, swa: swa as i32, sinks, local, is_swa: i32::from(is_swa), fmt: fmt.code(),
            krow: krow as i32, vrow: vrow as i32, mrow: mrow as i32,
        }})
    }

    pub(super) fn new(fmt: KvFormat, slots: &[(i64, bool, bool)]) -> Self {
        let (sinks, local) = Self::hp_sizes(fmt);
        let mut passes = Vec::new();
        let (mut quant_bytes, mut hp_bytes) = (0usize, 0usize);
        for &(cap, is_swa, enabled) in slots {
            if enabled {
                let p = Self::new_pass(fmt, cap, is_swa, sinks, local, if is_swa { cap } else { 0 });
                let (kr, vr, mr) = fmt.rows();
                quant_bytes += cap as usize * (kr + vr + mr);
                hp_bytes += p.bytes - cap as usize * (kr + vr + mr);
                passes.push(Some(p));
            } else { passes.push(None); }
        }
        Self { passes, quant_bytes, hp_bytes, format: fmt, sinks, local }
    }

    pub(super) fn active(&self, slot: usize) -> bool { self.passes.get(slot).is_some_and(|p| p.is_some()) }
}

/// Quantized KV launches a fixed-capacity worst-case chunk grid before reading exact n_kv.
pub(super) fn kvq_chunk_len(regime: u8, cap: i64) -> i32 {
    attn_chunk_len(regime).max(i32::try_from((cap + 511) / 512).expect("attention capacity fits i32"))
}

/// SWA windows are small enough that 32-row split chunks spend a large share of
/// their time in split reduction. Use 256 rows by default there; an explicit
/// INKWELL_ATTNSPLIT_CHUNK override still controls both SWA and full attention.
pub(super) fn kvq_swa_chunk_len(regime: u8, cap: i64) -> i32 {
    let base = kvq_chunk_len(regime, cap);
    if attn_split_cfg().2 == 0 { base.max(256) } else { base }
}


/// Element type of the per-visit KV arenas (K and V share it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvElem {
    /// f16 K + f16 V (safetensors loader)
    F16,
    /// f32 K + f32 V (gguf loader)
    F32,
}

impl KvElem {
    /// Bytes per stored element.
    const fn elem_size(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    /// ggml type id of the arena tensors.
    const fn ggml_type(self) -> i32 {
        match self {
            Self::F16 => F16,
            Self::F32 => F32,
        }
    }
}

/// Pre-flight KV/conv VRAM estimate plus the visit split it assumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvEstimate {
    /// visits whose KV arena is a full-attention cache
    pub(super) n_full: usize,
    /// visits whose KV arena is a sliding window ring
    pub(super) n_swa: usize,
    /// estimated KV + conv bytes
    pub(super) bytes: usize,
}

/// Layer visits per token in execution order: `(layer, kv slot)`.
///
/// `loop_start` pre-loop layers run once, `loop_start..loop_end` runs
/// `n_loop` times (one slot per pass), `loop_end..n_layer` runs once. The
/// slots cover `0..visits.len()` exactly, one KV arena each.
pub(super) fn plan_visits(cfg: &InklingConfig) -> Vec<(usize, usize)> {
    let (start, end, nphys) = (cfg.loop_start as usize, cfg.loop_end as usize, cfg.n_layer as usize);
    let np = cfg.n_loop as usize;
    let mut visits = Vec::with_capacity(cfg.n_visits() as usize);
    for il in 0..start { visits.push((il, il)); }
    for pass in 0..np {
        for ip in start..end {
            let slot = if pass == 0 { ip } else { nphys + (pass - 1) * (end - start) + (ip - start) };
            visits.push((ip, slot));
        }
    }
    for il in end..nphys { visits.push((il, il)); }
    visits
}

/// Bounds of the layer-visit driver: `prelude()` runs once, `loop_region()`
/// runs `passes` times, `tail()` runs once.
///
/// Sourced from the config so the graph-build, `step_block` and prefill
/// drivers cannot drift from [`plan_visits`] on a non-default architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct VisitPlan {
    /// layers before the repeated region
    pub(super) start: usize,
    /// end of the repeated region (exclusive)
    pub(super) end: usize,
    /// passes over `start..end` (`n_loop`)
    pub(super) passes: usize,
    /// physical layer count
    pub(super) n_layer: usize,
}

impl VisitPlan {
    pub(super) fn new(cfg: &InklingConfig) -> Self {
        Self {
            start: cfg.loop_start as usize,
            end: cfg.loop_end as usize,
            passes: cfg.n_loop as usize,
            n_layer: cfg.n_layer as usize,
        }
    }

    /// Visits per token; equals `plan_visits(cfg).len()` for a valid config.
    pub(super) fn len(self) -> usize {
        self.start + self.loop_region().len() * self.passes + self.tail().len()
    }

    /// Layers that run once before the repeated region.
    pub(super) fn prelude(self) -> std::ops::Range<usize> { 0..self.start }

    /// Layers the repeated region covers, in order, once per pass.
    pub(super) fn loop_region(self) -> std::ops::Range<usize> { self.start..self.end }

    /// Layers that run once after the repeated region.
    pub(super) fn tail(self) -> std::ops::Range<usize> { self.end..self.n_layer }

    /// Layer index of every visit, in execution order.
    pub(super) fn layers(self) -> impl Iterator<Item = usize> {
        self.prelude()
            .chain((0..self.passes).flat_map(move |_| self.loop_region()))
            .chain(self.tail())
    }
}

/// Estimate the KV + conv VRAM `max_ctx` tokens need, counting full-attention
/// visits from the architecture (`attn_res_block_size`) instead of a fixed
/// 12/36 split.
///
/// The shipped 48-visit Inkling plan is 8 full + 40 sliding, so the old
/// hardcoded 12/36 over-reserved 4 full-attention arenas: 1.0 GiB at 64k with
/// f16 KV and 2.0 GiB with f32 KV.
pub(crate) fn estimate_kv_bytes(
    cfg: &InklingConfig,
    max_ctx: usize,
    swa_cap: usize,
    elem: KvElem,
    kv_quantized: bool,
) -> KvEstimate {
    let (hd, hkv) = (cfg.head_dim as usize, cfg.n_head_kv as usize);
    let bytes_per_tok = if kv_quantized {
        // Conservative upper bound for quantized KV slots (1..2 bytes/elem + scales/hp).
        hd * hkv * 2
    } else {
        // K + V of one token
        hd * hkv * 2 * elem.elem_size()
    };
    let visits = plan_visits(cfg);
    let n_full = visits.iter().filter(|&&(il, _)| cfg.is_full_attn(il as u32)).count();
    let n_swa = visits.len() - n_full;
    let conv = visits.len() * 3 * (2 * hd * hkv + 2 * cfg.n_embd as usize) * 4;
    KvEstimate {
        n_full,
        n_swa,
        bytes: n_full * max_ctx * bytes_per_tok + n_swa * swa_cap * bytes_per_tok + conv,
    }
}

/// Per-visit KV arenas + conv states, allocated out of one device buffer.
pub(super) struct KvArenas {
    /// `(layer, slot)` visits in execution order
    pub(super) visits: Vec<(usize, usize)>,
    /// full-attention or sliding ring arena per slot (null when quantized)
    pub(super) k_arena: Vec<Ptr>,
    pub(super) v_arena: Vec<Ptr>,
    /// per-slot conv state `[3, n_sconv]`
    pub(super) conv_state: Vec<Ptr>,
    /// quantized KV cache state (opt-in `INKWELL_KV`)
    pub(super) kvq: Option<KvQ>,
    /// bytes of the (leaked) arena buffer, excluding quantized KV scratch
    pub(super) kv_bytes: usize,
}

/// Size and allocate the KV/conv arenas for `cfg` at `max_ctx`.
///
/// Full-attention visits are the `attn_res_block_size - 1` layers of each
/// block stack (8 of the 48 Inkling visits), so they get a `max_ctx` cache and
/// everything else gets a `swa_cap` sliding ring.
pub(super) fn build_kv_arenas(
    rt: &Rt,
    buft: Ptr,
    cfg: &InklingConfig,
    max_ctx: i64,
    elem: KvElem,
    swa_oracle: bool,
) -> KvArenas {
    let visits = plan_visits(cfg);
    let n_slots = visits.len();
    let (hd, hkv) = (cfg.head_dim as i64, cfg.n_head_kv as i64);
    let swa_cap = if swa_oracle { max_ctx } else { i64::from(cfg.swa) };
    let n_sconv = 2 * hd * hkv + 2 * i64::from(cfg.n_embd);
    // slot -> physical layer
    let mut layer_of = vec![0usize; n_slots];
    for &(il, slot) in &visits {
        assert!(slot < n_slots, "kv slot {slot} outside the {n_slots}-slot plan");
        layer_of[slot] = il;
    }
    let kvfmt = KvQ::format_enabled(max_ctx);
    assert!(!kvfmt.quantized() || dyn_nkv_enabled(),
        "INKWELL_KV quantized formats require dynamic n_kv; unset INKWELL_NO_DYN_NKV/INKWELL_NO_RELGATHER/INKWELL_ATTN_DUMP_DIR");
    let mut k_arena = Vec::with_capacity(n_slots);
    let mut v_arena = Vec::with_capacity(n_slots);
    let mut conv_state = Vec::with_capacity(n_slots);
    let mut kvq_slots = Vec::with_capacity(n_slots);
    for &il_phys in &layer_of {
        let full = cfg.is_full_attn(il_phys as u32);
        let cap = if full { max_ctx } else { swa_cap };
        let use_q = KvQ::slot_enabled(kvfmt, !full);
        kvq_slots.push((cap, !full, use_q));
        if use_q {
            k_arena.push(Ptr(std::ptr::null_mut()));
            v_arena.push(Ptr(std::ptr::null_mut()));
        } else {
            k_arena.push(t::new(rt.ctx(), elem.ggml_type(), &[hd, cap, hkv]));
            v_arena.push(t::new(rt.ctx(), elem.ggml_type(), &[hd, cap, hkv]));
        }
        conv_state.push(t::new(rt.ctx(), F32, &[3, n_sconv]));
    }
    let kvq = kvfmt.quantized().then(|| KvQ::new(kvfmt, &kvq_slots));
    // allocate KV + conv in one extra device buffer
    let kv_bytes: usize = k_arena.iter().chain(v_arena.iter()).filter(|x| !x.is_null()).map(|x| t::nbytes(*x) + 256).sum::<usize>()
        + conv_state.iter().map(|x| t::nbytes(*x) + 256).sum::<usize>();
    let kv_buf = rt.buf(buft, kv_bytes);
    let mut o = 0usize;
    for x in k_arena.iter().chain(v_arena.iter()).chain(conv_state.iter()).filter(|x| !x.is_null()) {
        o = (o + 127) & !127;
        kv_buf.assign(*x, o);
        o += t::nbytes(*x);
    }
    // `Buf` is a plain handle: the ggml buffer outlives the Runner, so dropping
    // the handle does not free the arena bytes.
    let _ = kv_buf;
    KvArenas { visits, k_arena, v_arena, conv_state, kvq, kv_bytes }
}


/// Sliding-window ring geometry plus the full-attention rel-pos clamp: the
/// knobs every rel-pos / mask fill needs.
///
/// Plain data, so the fills below are testable without a CUDA context.
#[derive(Debug, Clone, Copy)]
pub(super) struct RelGeo {
    /// ring capacity (`swa`), i.e. the modulus of [`Self::swa_kv_idx`]
    pub(super) swa: i64,
    /// largest relative distance the kernels can index (`rel_extent`)
    pub(super) rel_extent: i64,
    /// the "ring" is the plain position: cache sized `max_ctx`, no wrap
    pub(super) swa_oracle: bool,
    /// ring wrap disabled: the slot saturates at `swa - 1`
    pub(super) swa_legacy_min: bool,
}

impl RelGeo {
    /// Tokens of the window that exist after `n` positions.
    pub(super) fn swa_positions(self, n: i64) -> i64 { if self.swa_oracle { n } else { n.min(self.swa) } }

    /// KV slot position `pos` is written to / read from.
    pub(super) fn swa_kv_idx(self, pos: i64) -> i64 {
        if self.swa_oracle { pos }
        else if self.swa_legacy_min { pos.min(self.swa - 1) }
        else { pos.rem_euclid(self.swa) }
    }

    /// Slots holding a written row after `pos`.
    pub(super) fn swa_filled_count(self, pos: i64) -> i64 { self.swa_positions(pos + 1) }

    /// Whether slot `slot` holds a written row after `pos`.
    pub(super) fn swa_filled(self, pos: i64, slot: i64) -> bool {
        if self.swa_oracle { (0..=pos).contains(&slot) }
        else { (0..self.swa_filled_count(pos)).contains(&slot) }
    }

    /// Whether the query at `pos` sees slot `slot`.
    pub(super) fn swa_visible(self, pos: i64, slot: i64) -> bool {
        if self.swa_oracle { self.swa_filled(pos, slot) && slot + self.swa - 1 >= pos }
        else { self.swa_filled(pos, slot) }
    }

    /// Relative distance from the query at `pos` to the key in `slot`, clamped
    /// to `rel_extent` because the bias table has `rel_extent + 1` rows.
    pub(super) fn swa_rel_pos(self, pos: i64, slot: i64) -> i32 {
        let d = if self.swa_oracle { pos - slot }
        else if self.swa_legacy_min { self.swa_filled_count(pos) - 1 - slot }
        else { (pos - slot).rem_euclid(self.swa) };
        d.min(self.rel_extent).clamp(0, i64::from(i32::MAX)) as i32
    }
}

/// Fill one visit's rel-pos vector for a query at `pos`.
///
/// Full attention: distance to the key, clamped to `rel_extent`. Sliding
/// window: the ring distance ([`RelGeo::swa_rel_pos`]). Slots at or past `raw`
/// hold no written row; they get a harmless index because their mask column is
/// `-inf` before the softmax.
pub(super) fn fill_rel_pos_into(dst: &mut [i32], g: RelGeo, is_swa: bool, pos: i64, raw: i64) {
    for (j, out) in dst.iter_mut().enumerate() {
        let j = j as i64;
        *out = if j >= raw {
            0
        } else if is_swa {
            g.swa_rel_pos(pos, j)
        } else {
            (raw - 1 - j).min(g.rel_extent).clamp(0, i64::from(i32::MAX)) as i32
        };
    }
}

/// Fill one visit's attention mask (`n_kv + 1` entries) for a query at `pos`:
/// `0.0` for a visible key and for the trailing sink column, `-inf` for every
/// slot the query must not see.
pub(super) fn fill_mask_into(dst: &mut [f32], g: RelGeo, is_swa: bool, pos: i64, raw: i64) {
    let sink = dst.len().saturating_sub(1);
    for (j, out) in dst.iter_mut().enumerate() {
        let visible = if is_swa { g.swa_visible(pos, j as i64) } else { (j as i64) < raw };
        *out = if j == sink || visible { 0.0 } else { f32::NEG_INFINITY };
    }
}


impl Runner {
    /// Host snapshot of every conv state tensor (`[3][n_sconv]` f32 each) —
    /// restore with [`Runner::restore_conv`] to rewind stateful conv layers.
    pub fn snapshot_conv(&self) -> Vec<Vec<f32>> {
        self.conv_state.iter().map(|s| unsafe {
            let n = t::ne(*s, 0) as usize * t::ne(*s, 1) as usize;
            let mut v = vec![0f32; n];
            t::get(*s, v.as_mut_ptr().cast(), 0, n * 4);
            v
        }).collect()
    }

    /// Rewind conv states to a `snapshot_conv` copy.
    pub fn restore_conv(&self, snap: &[Vec<f32>]) {
        for (s, v) in self.conv_state.iter().zip(snap.iter()) {
            unsafe { t::set(*s, v.as_ptr().cast(), 0, v.len() * 4) };
        }
    }

    /// Reset per-sequence state (zero conv states and clear cached step graph)
    /// so the runner can serve a fresh prompt from position 0 without reloading weights.
    pub fn reset(&mut self) {
        inkwell_cuda::DevBuf::sync();
        self.clear_step_cache();
        self.userdata.clear();
        // One zero-filled scratch for every conv state: the old loop allocated
        // and freed ~80 KiB per visit (~3.8 MB of churn) on a path that runs
        // once per sequence.
        let mut zeros: Vec<f32> = Vec::new();
        for s in &self.conv_state {
            unsafe {
                let n = t::ne(*s, 0) as usize * t::ne(*s, 1) as usize;
                if zeros.len() < n { zeros.resize(n, 0.0); }
                t::set(*s, zeros.as_ptr().cast(), 0, n * 4);
            }
        }
    }

    /// Configured maximum context length in tokens.
    #[must_use]
    pub fn max_ctx(&self) -> i64 {
        self.max_ctx
    }

    /// The tensors a state snapshot walks, in file order: KV arenas, conv
    /// states, then the quantized-KV passes.
    ///
    /// [`Runner::save_state`] and [`Runner::load_state`] must agree on this
    /// order byte for byte, so both take it from here.
    pub(super) fn state_snapshot(&self) -> (Vec<Ptr>, Vec<&KvQPass>) {
        let tensors: Vec<Ptr> = self.k_arena.iter().chain(self.v_arena.iter()).chain(self.conv_state.iter())
            .copied().filter(|x| !x.is_null()).collect();
        let qpasses: Vec<&KvQPass> = self.kvq.as_ref().map_or_else(Vec::new, |q| q.passes.iter().flatten().map(|p| &**p).collect());
        (tensors, qpasses)
    }

    /// Save all persistent decode state tensors (KV arenas/cache + conv states).
    pub fn save_state(&self, path: &str) {
        let (tensors, qpasses) = self.state_snapshot();
        let mut f = std::fs::File::create(path).expect("create state snapshot");
        use std::io::Write as _;
        f.write_all(b"INKWST03").expect("write state magic");
        f.write_all(&((tensors.len() + qpasses.len()) as u64).to_le_bytes()).expect("write state count");
        for x in tensors {
            let n = t::nbytes(x);
            let mut v = vec![0u8; n];
            unsafe { t::get(x, v.as_mut_ptr(), 0, n) };
            f.write_all(&(n as u64).to_le_bytes()).expect("write state length");
            f.write_all(&v).expect("write state tensor");
        }
        for q in qpasses {
            f.write_all(&(q.bytes as u64).to_le_bytes()).expect("write quantized state length");
            let mut v = vec![0u8; q.bytes];
            unsafe { inkwell_cuda::memcpy_d2h_sync(v.as_mut_ptr().cast(), q.buf.dev_ptr().cast_const().cast(), q.bytes) };
            f.write_all(&v).expect("write quantized state");
        }
    }

    /// Load state written by [`Runner::save_state`].
    pub fn load_state(&self, path: &str) {
        let (tensors, qpasses) = self.state_snapshot();
        let mut f = std::fs::File::open(path).expect("open state snapshot");
        use std::io::Read as _;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).expect("read state magic");
        let has_k8v4 = self.kvq.as_ref().is_some_and(|q| q.format == KvFormat::K8V4 && !qpasses.is_empty());
        if &magic == b"INKWST02" {
            assert!(!has_k8v4,
                "state snapshot uses legacy INKWST02 token-major K8V4 layout; re-capture or convert to INKWST03 with opt/kvq64/front4e/transpose_state.py");
        } else {
            assert_eq!(&magic, b"INKWST03", "state snapshot magic");
        }
        let mut u64b = [0u8; 8];
        f.read_exact(&mut u64b).expect("read state count");
        assert_eq!(u64::from_le_bytes(u64b) as usize, tensors.len() + qpasses.len(), "state tensor count");
        for x in tensors {
            f.read_exact(&mut u64b).expect("read state length");
            let n = u64::from_le_bytes(u64b) as usize;
            assert_eq!(n, t::nbytes(x), "state tensor byte length");
            let mut v = vec![0u8; n];
            f.read_exact(&mut v).expect("read state tensor");
            unsafe { t::set(x, v.as_ptr(), 0, n) };
        }
        // `memcpy_h2d_async` only enqueues the copy: the host staging bytes must
        // outlive it, so keep every chunk and drain the stream once at the end
        // instead of dropping the buffer that the pending copy still reads.
        let mut keep: Vec<Vec<u8>> = Vec::with_capacity(qpasses.len());
        for q in qpasses {
            f.read_exact(&mut u64b).expect("read quantized state length");
            let n = u64::from_le_bytes(u64b) as usize;
            assert_eq!(n, q.bytes, "quantized state byte length");
            let mut v = vec![0u8; n];
            f.read_exact(&mut v).expect("read quantized state");
            unsafe { inkwell_cuda::memcpy_h2d_async(q.buf.dev_ptr(), v.as_ptr().cast(), n) };
            keep.push(v);
        }
        if !keep.is_empty() { inkwell_cuda::DevBuf::sync(); }
        drop(keep);
    }
}

#[cfg(test)]
mod kv_estimate_tests {
    use super::load::proj0_row_off;
    use super::{dequant_embd_row, estimate_kv_bytes, plan_visits, KvElem};
    use inkwell_core::InklingConfig;

    const CTX_64K: usize = 65_536;

    /// Conv-state bytes of the estimate (one `[3, 2*hd*hkv + 2*n_embd]` per visit).
    pub(super) fn conv_bytes(cfg: &InklingConfig) -> usize {
        let (hd, hkv) = (cfg.head_dim as usize, cfg.n_head_kv as usize);
        plan_visits(cfg).len() * 3 * (2 * hd * hkv + 2 * cfg.n_embd as usize) * 4
    }

    /// The shipped 48-visit plan is 8 full-attention + 40 sliding-window visits
    /// (`attn_res_block_size = 6`), not the old hardcoded 12/36.
    #[test]
    pub(super) fn rexl3_plan_splits_8_full_40_sliding() {
        let cfg = InklingConfig::rexl3();
        let visits = plan_visits(&cfg);
        assert_eq!(visits.len(), 48);
        assert_eq!(visits.len(), cfg.n_visits() as usize);
        let mut slots: Vec<usize> = visits.iter().map(|&(_, slot)| slot).collect();
        slots.sort_unstable();
        assert_eq!(slots, (0..48).collect::<Vec<usize>>(), "one KV arena per visit, no gaps");

        let est = estimate_kv_bytes(&cfg, CTX_64K, cfg.swa as usize, KvElem::F16, false);
        assert_eq!((est.n_full, est.n_swa), (8, 40));
    }

    #[test]
    pub(super) fn full_attention_count_follows_attn_res_block_size() {
        let mut cfg = InklingConfig::rexl3();
        // block 8: full layers 7, 15, 23 -> visits {7,15} x3 passes + {23}
        cfg.attn_res_block_size = 8;
        let est = estimate_kv_bytes(&cfg, CTX_64K, cfg.swa as usize, KvElem::F16, false);
        assert_eq!((est.n_full, est.n_swa), (7, 41));

        // block 4: full layers 3, 7, 11, 15, 19, 23 -> 1 + 3*3 + 2 visits
        cfg.attn_res_block_size = 4;
        let est = estimate_kv_bytes(&cfg, CTX_64K, cfg.swa as usize, KvElem::F16, false);
        assert_eq!((est.n_full, est.n_swa), (12, 36));
    }

    /// The 8/40 split drops 4 full-attention arenas: 2.0 GiB of full-cache
    /// reservation at 64k f32 KV and 1.0 GiB at 64k f16 KV. The 4 freed visits
    /// keep a 1024-token sliding ring each, so the net saving is 32 MiB smaller.
    #[test]
    pub(super) fn split_frees_2_gib_at_64k_f32_and_1_gib_at_f16() {
        let cfg = InklingConfig::rexl3();
        let (hd, hkv) = (cfg.head_dim as usize, cfg.n_head_kv as usize);
        let conv = conv_bytes(&cfg);
        for (elem, freed) in [(KvElem::F32, 2usize << 30), (KvElem::F16, 1usize << 30)] {
            let bytes_per_tok = hd * hkv * 2 * elem.elem_size();
            let legacy = (12 * CTX_64K + 36 * cfg.swa as usize) * bytes_per_tok;
            let est = estimate_kv_bytes(&cfg, CTX_64K, cfg.swa as usize, elem, false);
            assert_eq!(est.bytes - conv,
                (8 * CTX_64K + 40 * cfg.swa as usize) * bytes_per_tok);
            let saved = legacy - (est.bytes - conv);
            assert_eq!(saved, freed - 4 * cfg.swa as usize * bytes_per_tok,
                "4 full arenas of {freed} bytes freed, less the 4 rings they become");
        }
    }

    #[test]
    pub(super) fn quantized_kv_estimate_ignores_the_element_type() {
        let cfg = InklingConfig::rexl3();
        let f16 = estimate_kv_bytes(&cfg, CTX_64K, cfg.swa as usize, KvElem::F16, true);
        let f32_ = estimate_kv_bytes(&cfg, CTX_64K, cfg.swa as usize, KvElem::F32, true);
        assert_eq!(f16, f32_);
    }

    /// A token id past the table must panic instead of reading past the mmap.
    #[test]
    #[should_panic(expected = "outside the 100-row embedding table")]
    pub(super) fn dequant_embd_row_rejects_out_of_range_token() {
        let mut row = [0f32; 2304];
        let table: (*const u8, i32, usize) = (std::ptr::null(), -2, 2304 * 2);
        // Panics before dereferencing the (null) table pointer.
        unsafe { dequant_embd_row(table, 100, 100, row.as_mut_ptr(), row.len()) };
    }

    /// Member row strides in the cat weight are whole for every quantized
    /// type (2304 input columns = a whole number of blocks), so the member's
    /// output row start is the exact byte offset divided by the row stride.
    #[test]
    pub(super) fn proj0_row_offset_is_exact_for_every_quantized_row() {
        // (block elems, block bytes): Q8_0, Q6_K, IQ2_XXS, IQ4_XS, F32
        const TYPES: [(usize, usize); 5] = [(32, 34), (256, 210), (256, 66), (32, 18), (1, 4)];
        for (be, bb) in TYPES {
            assert_eq!(2304 % be, 0, "block size {be} must divide the 2304 input columns");
            let stride = (2304 / be) * bb; // bytes per output row
            for rows in [384i64, 3072] {
                let n = stride * rows as usize;
                assert_eq!(proj0_row_off(0, n, rows), 0, "first member starts at row 0");
                assert_eq!(proj0_row_off(n, n, rows), rows, "second member starts after the first");
                assert_eq!(proj0_row_off(2 * n, n, rows), 2 * rows);
            }
        }
    }

    /// The offset must be integral: a hypothetical row stride that does not
    /// divide the member bytes is a loader bug, not silent truncation.
    #[test]
    #[should_panic(expected = "not a whole number")]
    pub(super) fn proj0_row_offset_rejects_ragged_member_bytes() {
        // 100 bytes cannot be split into 3 equal row strides.
        let _ = proj0_row_off(0, 100, 3);
    }

    /// Byte offsets handed to `t::view1` are `row_offset * 4` into the F32
    /// `mul_mat` output; the last row of the last member must stay inside it.
    #[test]
    pub(super) fn proj0_row_offset_byte_span_fits_the_f32_output() {
        let rows = [3072i64, 3072, 384];
        let stride = (2304 / 32) * 34; // Q8_0
        let total: i64 = rows.iter().sum();
        let mut boff = 0usize;
        for r in rows {
            let n = stride * r as usize;
            let off = proj0_row_off(boff, n, r);
            assert!(off >= 0 && off + r <= total);
            let byte_off = off * 4;
            assert!(byte_off + r * 4 <= total * 4, "member output slice stays inside the cat output");
            boff += n;
        }
        assert_eq!(proj0_row_off(boff - stride * 384, stride * 384, 384), 6144);
    }
}
