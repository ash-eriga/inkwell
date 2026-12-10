//! Chunked batched prefill driver (direct row-major CUDA path).

use super::*;
use super::kv::VisitPlan;

pub(super) struct PfArena {
    /// owner of the arena bytes `base` points into (`None` when borrowed)
    #[expect(dead_code, reason = "owns the device bytes behind `base`; never read directly")]
    buf: Option<inkwell_cuda::DevBuf>,
    exact_attn_ws: Option<inkwell_cuda::DevBuf>,
    base: *mut u8,
    c: usize,
    off: HashMap<&'static str, usize>,
    bytes: usize,
}

impl PfArena {
    pub(super) fn layout(c: usize) -> (HashMap<&'static str, usize>, usize) {
        fn al(x: usize) -> usize { (x + 255) & !255 }
        let mut off = HashMap::new();
        let mut o = 0usize;
        macro_rules! put_seq {
            ($name:expr, $bytes:expr) => {{
                o = al(o);
                off.insert($name, o);
                o += $bytes;
            }};
        }
        macro_rules! put_abs {
            ($name:expr, $pos:expr) => {{ off.insert($name, $pos); }};
        }

        let h = c * 2304 * 4;
        put_seq!("cur", h);
        put_seq!("prelude", h);
        let prelude_pos = off["prelude"];
        put_abs!("head", prelude_pos);
        for name in ["blk0","blk1","blk2","blk3","bank","bankout"] {
            put_seq!(name, h);
        }
        put_seq!("router", c * 128 * 4);
        put_seq!("ids", c * 8 * 4);
        put_seq!("wts", c * 8 * 4);
        put_seq!("tokids", c * 4);
        put_seq!("sort", c * 8 * 8 * 4 + 8192);

        let union = al(o);
        macro_rules! put_rel {
            ($name:expr, $pos:expr) => {{ off.insert($name, union + $pos); }};
        }

        put_rel!("tmp2", 0);
        let mix_pos = h;
        put_rel!("mixbuf", mix_pos);
        let kb = c * 1024 * 4;
        put_rel!("k", mix_pos);
        put_rel!("v", mix_pos + kb);
        put_rel!("msgbuf", 4 * h);
        put_rel!("x0", 8 * h);
        put_rel!("x1", 9 * h);
        put_rel!("x2", 10 * h);

        let ctrl = 11 * h;
        put_rel!("cn", ctrl);
        put_rel!("cm", ctrl + h);
        let cat_pos = ctrl + 2 * h;
        let scratch_bytes = c * (3072 + 3072) * 4;
        let cat_scratch = 2 * h;
        put_rel!("cat", cat_pos);
        put_rel!("ctrlg", cat_pos);
        let cg_pos = cat_pos + cat_scratch;
        put_rel!("cg", cg_pos);
        let ctrl_end = cg_pos + h;

        let qb = c * 3072 * 4;
        let mut t = ctrl;
        macro_rules! rel_alloc {
            ($name:expr, $bytes:expr) => {{
                t = al(t);
                off.insert($name, union + t);
                t += $bytes;
            }};
        }
        let q_pos = t;
        rel_alloc!("q", qb);
        let gate_pos = t;
        rel_alloc!("gate", qb);
        rel_alloc!("attn", qb);
        rel_alloc!("r", c * 384 * 4);
        rel_alloc!("kout", kb);
        rel_alloc!("vout", kb);
        rel_alloc!("ksnap", c * 1024 * 2);
        rel_alloc!("vsnap", c * 1024 * 2);
        rel_alloc!("kdyn", c * 32 * 4);
        rel_alloc!("vdyn", c * 32 * 4);
        rel_alloc!("sink", c * 24 * 4);
        rel_alloc!("rel", 24 * 1025 * 16 * 4);
        let transient_end = al(t);
        put_rel!("scratch", transient_end);
        let scratch_end = transient_end + scratch_bytes;
        put_abs!("wo", union + q_pos);
        put_abs!("woout", union + gate_pos);

        let p = c * 8;
        let moews_bytes = p * (if pf_micro_enabled() { 9216usize } else { 6912usize }) * 4 + p * 4 + 256;
        put_rel!("moews", 0);
        let fcur_pos = al(moews_bytes);
        put_rel!("fcur", fcur_pos);
        let moeout_pos = fcur_pos + h;
        put_rel!("moe_out", moeout_pos);
        put_rel!("ffnout", 0);
        put_rel!("logits", 0);

        let union_need = std::cmp::max(moeout_pos + h, std::cmp::max(scratch_end, ctrl_end));
        o = union + union_need;
        (off, o)
    }

    pub(super) fn new(c: usize) -> Self {
        Self::try_new(c).expect("cudaMalloc prefill arena")
    }
    pub(super) fn try_new(c: usize) -> Option<Self> {
        let (off, bytes) = Self::layout(c);
        let buf = inkwell_cuda::DevBuf::try_new_bytes(bytes)?;
        let base = buf.dev_ptr().cast();
        Some(Self { buf: Some(buf), exact_attn_ws: None, base, c, off, bytes })
    }
    /// Borrow an already allocated device buffer. The caller guarantees that
    /// it remains alive for the whole encode and is not otherwise in use.
    pub(super) fn borrowed(c: usize, base: *mut u8) -> Self {
        let (off, bytes) = Self::layout(c);
        Self { buf: None, exact_attn_ws: None, base, c, off, bytes }
    }
    pub(super) fn ptr(&self, name: &'static str) -> *mut f32 {
        unsafe { self.base.add(self.off[name]).cast() }
    }
}

pub(super) struct PfExpertStageBuf {
    pub(super) buf: inkwell_cuda::DevBuf,
    pub(super) dg: inkwell_cuda::DevBuf,
    pub(super) du: inkwell_cuda::DevBuf,
    pub(super) dd: inkwell_cuda::DevBuf,
    pub(super) reuse_event: *mut std::ffi::c_void,
    pub(super) done_event: *mut std::ffi::c_void,
    pub(super) layer: i32,
}

pub(super) struct PfExpertStage {
    bufs: Vec<PfExpertStageBuf>,
    next: usize,
    table_keepalive: Vec<Vec<u64>>,
}

pub(super) type PfMoeDescs = (*const std::ffi::c_void, *const std::ffi::c_void, *const std::ffi::c_void, *mut std::ffi::c_void);

impl PfExpertStage {
    pub(super) fn new(bytes: usize) -> Option<Self> {
        let mut bufs = Vec::new();
        for _ in 0..2 {
            bufs.push(PfExpertStageBuf {
                buf: inkwell_cuda::DevBuf::try_new_bytes(bytes)?,
                dg: inkwell_cuda::DevBuf::new_bytes(4096),
                du: inkwell_cuda::DevBuf::new_bytes(4096),
                dd: inkwell_cuda::DevBuf::new_bytes(4096),
                reuse_event: inkwell_cuda::new_event(),
                done_event: inkwell_cuda::new_event(),
                layer: -1,
            });
        }
        Some(Self { bufs, next: 0, table_keepalive: Vec::new() })
    }
}

pub(super) struct PfPinnedPool {
    meta_pin: inkwell_cuda::PinnedBuf,
    table_pins: Vec<inkwell_cuda::PinnedBuf>,
}

pub(super) fn pf_pinned_pool() -> &'static PfPinnedPool {
    static POOL: std::sync::OnceLock<PfPinnedPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| PfPinnedPool {
        // Holds eo[129] + te[max_tiles<=512] + tn[1] as i32 (<= 2.6 KiB).
        meta_pin: inkwell_cuda::host_alloc_mapped(4096),
        // 16-slot ring of 3*512*8 B descriptor tables for zero-alloc pinned side-stream H2D.
        table_pins: (0..16).map(|_| inkwell_cuda::host_alloc_mapped(3 * 4096)).collect(),
    })
}

#[derive(Debug)]
pub(super) struct PfMicroSlot {
    /// owner of the slot bytes `base` points into (a tiny placeholder when the
    /// storage is borrowed from the MoE layer's cache).
    #[expect(dead_code, reason = "owns the device bytes behind `base`; never read directly")]
    buf: inkwell_cuda::DevBuf,
    base: u64,
    bytes: usize,
    dtab: inkwell_cuda::DevBuf,
    reuse_event: *mut std::ffi::c_void,
    done_event: *mut std::ffi::c_void,
    layer: i32,
    batch: i32,
}

#[derive(Debug)]
pub(super) struct PfCacheUse {
    base: u64,
    bytes: usize,
    next: usize,
    offsets: [u32; 128],
    stride: usize,
    used: bool,
}

#[derive(Debug)]
pub(super) struct PfMicroStage {
    bufs: Vec<PfMicroSlot>,
    batch_experts: usize,
    meta_event: *mut std::ffi::c_void,
    table_ring: usize,
    cache_use: Vec<Option<PfCacheUse>>,
    borrowed_layers: Vec<i32>,
    copy_bytes: usize,
    cache_hit_bytes: usize,
    skipped_bytes: usize,
}

impl PfMicroStage {
    pub(super) fn new(bytes: usize, batch_experts: usize, borrows: &[(i32, u64, usize)], depth: usize) -> Option<Self> {
        let mut bufs = Vec::new();
        for i in 0..depth {
            let (buf, base, actual_bytes) = if let Some(&(_, bbase, bbytes)) = borrows.get(i) {
                // The cache allocation remains owned by its MoE layer.  Keep
                // only a tiny owner here so the slot type can use one code
                // path for borrowed and allocated storage.
                (inkwell_cuda::DevBuf::new_bytes(8), bbase, bbytes)
            } else {
                let buf = inkwell_cuda::DevBuf::try_new_bytes(bytes)?;
                let base = buf.dev_ptr() as u64;
                let actual = buf.len * 4;
                (buf, base, actual)
            };
            bufs.push(PfMicroSlot {
                buf,
                base,
                bytes: actual_bytes,
                dtab: inkwell_cuda::DevBuf::new_bytes(3 * 4096),
                reuse_event: inkwell_cuda::new_event(),
                done_event: inkwell_cuda::new_event(),
                layer: -1,
                batch: -1,
            });
        }
        Some(Self { bufs, batch_experts, meta_event: inkwell_cuda::new_event(), table_ring: 0, cache_use: Vec::new(),
            borrowed_layers: borrows.iter().take(depth).map(|&(layer, _, _)| layer).collect(),
            copy_bytes: 0, cache_hit_bytes: 0, skipped_bytes: 0 })
    }
}

pub(super) fn pf_micro_enabled() -> bool {
    env_not_zero!("INKWELL_PF_MICRO_STAGING")
}

pub(super) fn pf_spec_batches(nb: usize) -> usize {
    static CFG: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let n = *CFG.get_or_init(|| {
        std::env::var("INKWELL_PF_SPEC_BATCHES").ok().and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2).clamp(1, 8)
    });
    n.min(nb)
}

/// Speculative expert copies before the router has run. `INKWELL_PF_SPEC_COPY`
/// overrides the 128-row chunk threshold (`0`/`1`); read once per process.
pub(super) fn pf_spec_copy(c: usize) -> bool {
    static CFG: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    match env_str(&CFG, "INKWELL_PF_SPEC_COPY") {
        Some("0") => false,
        Some("1") => true,
        _ => c >= 128,
    }
}

pub(super) fn pf_expert_byte_range(m: &crate::moe::MoeArgsExl3, e0: usize, e1: usize) -> (usize, usize) {
    let base = m.expert_dev_base as u64;
    let begin_at = |e: usize| -> usize {
        let mut v = u64::MAX;
        for pi in 0..3 {
            for j in 0..3 {
                v = v.min(m.descs_host[pi * 512 + e * 4 + j]);
            }
        }
        (v - base) as usize
    };
    let start = if e0 == 0 { 0 } else { begin_at(e0) };
    let end = if e1 >= 128 { m.expert_total } else { begin_at(e1) };
    (start, end)
}

pub(super) fn pf_micro_slot_bytes(r: &Runner, batch_experts: usize) -> usize {
    let mut out = 0usize;
    for m in &r.moe_args_exl3 {
        if m.on_dev || m.expert_host_base == 0 { continue; }
        for e0 in (0..128).step_by(batch_experts) {
            let e1 = (e0 + batch_experts).min(128);
            let (s0, s1) = pf_expert_byte_range(m, e0, e1);
            out = out.max(s1 - s0);
        }
    }
    out
}

pub(super) fn pf_cache_is_empty(c: &crate::moe::Exl3Cache) -> bool {
    let mut tags = vec![0u8; c.k as usize * 4];
    c.tag.read_bytes(&mut tags);
    tags.iter().all(|&b| b == 0xff)
}

/// Pick empty decode-cache arenas to use as the two micro-staging slots.
/// Prefer non-loop layers: their cache contents have less reuse value than
/// L9/L13/L15, and borrowing already-allocated VRAM avoids pushing prefill
/// above the 5,080 MiB process cap.  The arenas stay owned by the caches.
pub(super) fn pf_stage_borrows(r: &Runner, stage_max: usize, depth: usize) -> Vec<(i32, u64, usize)> {
    let mut candidates: Vec<(i32, u64, usize)> = r.moe_args_exl3.iter()
        .filter_map(|m| {
            let c = m.cache.as_ref()?;
            let bytes = c.buf.len * 4;
            (bytes >= stage_max && pf_cache_is_empty(c)).then_some((m.layer, c.buf.dev_ptr() as u64, bytes))
        })
        .collect();
    candidates.sort_by_key(|&(layer, _, bytes)| (matches!(layer, 9 | 13 | 15), bytes));
    candidates.truncate(depth);
    candidates
}

pub(super) fn pf_init_cache_use(r: &Runner, stage: &mut PfMicroStage) {
    if !stage.cache_use.is_empty() { return; }
    if !env_not_zero!("INKWELL_PF_CACHE_SCRATCH") {
        stage.cache_use = (0..24).map(|_| None).collect();
        return;
    }
    stage.cache_use = (0..24).map(|_| None).collect();
    for mm in &r.moe_args_exl3 {
        if mm.on_dev || mm.expert_host_base == 0 { continue; }
        let Some(cache) = &mm.cache else { continue };
        let bytes = cache.buf.len * 4;
        let li = mm.layer as usize;
        // Never overwrite a warm decode cache.  The common benchmark path
        // reaches prefill before any decode, when every tag is still -1;
        // those empty arenas are ideal scratch.  Warm caches fall back to
        // ordinary micro staging and keep their contents intact.
        let empty_cache = pf_cache_is_empty(cache);
        if li < stage.cache_use.len() && bytes > 4096 && empty_cache && !stage.borrowed_layers.contains(&mm.layer) {
            let avg_expert = (mm.expert_total / 128).max(1);
            let cap_experts = (bytes / avg_expert).clamp(1, 128);
            stage.cache_use[li] = Some(PfCacheUse {
                base: cache.buf.dev_ptr() as u64,
                bytes,
                next: 0,
                offsets: [u32::MAX; 128],
                stride: if env_not_zero!("INKWELL_PF_CACHE_STRIDE") {
                    128usize.div_ceil(cap_experts).max(1)
                } else { 1 },
                used: false,
            });
        }
    }
}

pub(super) fn pf_prime_cache(r: &Runner, stage: &mut PfMicroStage, il: usize, rows128: Option<&[i32; 128]>) {
    pf_init_cache_use(r, stage);
    let Some(m) = pf_host_experts(r, il) else { return };
    let mut segments: Vec<(usize, u64, usize)> = Vec::new();
    if let Some(cu) = stage.cache_use.get_mut(il).and_then(|x| x.as_mut()) {
        let mut order: Vec<usize> = (0..128).collect();
        if let Some(rows) = rows128 {
            order.sort_by_key(|&e| std::cmp::Reverse(rows[e]));
        }
        for e in order {
            if rows128.is_none() && e % cu.stride != 0 { continue; }
            if rows128.is_some_and(|rows| rows[e] <= 0) { continue; }
            if cu.offsets[e] != u32::MAX { continue; }
            let (xs0, xs1) = pf_expert_byte_range(m, e, e + 1);
            let len = xs1 - xs0;
            if cu.next + len > cu.bytes { continue; }
            let off = cu.next;
            cu.offsets[e] = off as u32;
            cu.next += len;
            cu.used = true;
            segments.push((xs0, cu.base + off as u64, len));
            stage.copy_bytes += len;
        }
    }
    let mut merged: Vec<(usize, u64, usize)> = Vec::new();
    for (src, dst, len) in segments {
        if let Some(last) = merged.last_mut() {
            let (ls, ld, ll): &mut (usize, u64, usize) = last;
            if *ls + *ll == src && *ld + *ll as u64 == dst {
                *ll += len;
                continue;
            }
        }
        merged.push((src, dst, len));
    }
    unsafe {
        for (src, dst, bytes) in &merged {
            inkwell_cuda::memcpy_h2d_async_side((*dst) as *mut std::ffi::c_void,
                (m.expert_host_base + *src) as *const std::ffi::c_void, *bytes);
        }
    }
}

pub(super) fn pf_prepare_micro(r: &Runner, stage: &mut PfMicroStage, il: usize, batch: usize,
    rows128: Option<&[i32; 128]>) -> Option<usize> {
    let m = pf_host_experts(r, il)?;
    let nb = 128usize.div_ceil(stage.batch_experts);
    if batch >= nb { return None; }
    let bi = batch % stage.bufs.len();
    if stage.bufs[bi].layer == il as i32 && stage.bufs[bi].batch == batch as i32 { return Some(bi); }
    let e0 = batch * stage.batch_experts;
    let e1 = (e0 + stage.batch_experts).min(128);

    // Copy only experts that have at least one routed row when routing is
    // known.  The old contiguous batch copy moved every expert in the
    // 32-expert range, including completely unrouted experts; that dominated
    // short-prompt prefill PCIe traffic.  Speculative calls pass `None` and
    // deliberately copy the whole batch before routing is known.
    pf_init_cache_use(r, stage);

    let mut expert_src = [usize::MAX; 128];
    let mut expert_dst = [usize::MAX; 128];
    let mut expert_cache = [0u64; 128];
    let mut segments: Vec<(usize, usize, usize)> = Vec::new(); // host offset, staged offset, bytes
    let mut cache_segments: Vec<(usize, u64, usize)> = Vec::new(); // host offset, cache ptr, bytes
    let mut dst_off = 0usize;
    for e in e0..e1 {
        let active = rows128.is_none_or(|rows| rows[e] > 0);
        let (xs0, xs1) = pf_expert_byte_range(m, e, e + 1);
        let len = xs1 - xs0;
        if !active { stage.skipped_bytes += len; continue; }
        expert_src[e] = xs0;
        // The decode cache arena is otherwise idle during prefill.  Use it as
        // an append-only prefill-resident expert store; repeated loop passes
        // then point their descriptors at VRAM and avoid another PCIe copy.
        // Metadata is invalidated before decode because this host-side scratch
        // layout is not the kslot free-list layout.
        let mut cached = 0u64;
        if let Some(cu) = stage.cache_use.get_mut(il).and_then(|x| x.as_mut()) {
            cached = if cu.offsets[e] != u32::MAX {
                cu.base + cu.offsets[e] as u64
            } else if e % cu.stride == 0 && cu.next + len <= cu.bytes {
                let off = cu.next;
                cu.offsets[e] = off as u32;
                cu.next += len;
                cu.used = true;
                cache_segments.push((xs0, cu.base + off as u64, len));
                cu.base + off as u64
            } else { 0 };
        }
        if cached != 0 {
            expert_cache[e] = cached;
            if !cache_segments.iter().any(|&(src, _, _)| src == xs0) {
                stage.cache_hit_bytes += len;
            } else {
                stage.copy_bytes += len;
            }
        } else {
            expert_dst[e] = dst_off;
            segments.push((xs0, dst_off, len));
            dst_off += len;
            stage.copy_bytes += len;
        }
    }

    // Adjacent active experts are contiguous in the pinned blob and in both
    // destination layouts.  Merge those runs back into large PCIe copies; this
    // keeps the dense-prompt copy count close to the old one-copy-per-batch
    // behaviour while sparse prompts still skip every unrouted expert.
    let mut merged_cache: Vec<(usize, u64, usize)> = Vec::new();
    for (src, dst, len) in cache_segments {
        if let Some(last) = merged_cache.last_mut() {
            let (ls, ld, ll): &mut (usize, u64, usize) = last;
            if *ls + *ll == src && *ld + *ll as u64 == dst {
                *ll += len;
                continue;
            }
        }
        merged_cache.push((src, dst, len));
    }
    let cache_segments = merged_cache;
    let mut merged_stage: Vec<(usize, usize, usize)> = Vec::new();
    for (src, dst, len) in segments {
        if let Some(last) = merged_stage.last_mut() {
            let (ls, ld, ll): &mut (usize, usize, usize) = last;
            if *ls + *ll == src && *ld + *ll == dst {
                *ll += len;
                continue;
            }
        }
        merged_stage.push((src, dst, len));
    }
    let segments = merged_stage;

    let stage_cap = stage.bufs[bi].bytes;
    let stage_base = stage.bufs[bi].base;
    let old_layer = stage.bufs[bi].layer;
    let reuse_wait = stage.bufs[bi].reuse_event;
    if dst_off > stage_cap { return None; }
    unsafe {
        // Cache-resident payload bytes do not write the reusable slot, so they
        // can run before waiting for the slot's previous consumer.  Only the
        // overflow payload and descriptor tables in the slot need that wait.
        for (src, dst, bytes) in &cache_segments {
            inkwell_cuda::memcpy_h2d_async_side((*dst) as *mut std::ffi::c_void,
                (m.expert_host_base + *src) as *const std::ffi::c_void, *bytes);
        }
        if old_layer >= 0 { inkwell_cuda::side_wait_event(reuse_wait); }
        for (src, dst, bytes) in &segments {
            inkwell_cuda::memcpy_h2d_async_side((stage_base as *mut u8).add(*dst).cast(),
                (m.expert_host_base + *src) as *const std::ffi::c_void, *bytes);
        }
    }
    let pool = pf_pinned_pool();
    let pin_idx = stage.table_ring & 15;
    stage.table_ring = stage.table_ring.wrapping_add(1);
    let b = &mut stage.bufs[bi];
    let dev_base = m.expert_dev_base as u64;
    let table_ptr = pool.table_pins[pin_idx].host.cast::<u64>();
    let mut k = 0usize;
    for pi in 0..3 {
        for e in 0..128 {
            let remap_e = expert_cache[e] != 0 || expert_dst[e] != usize::MAX;
            let base_delta = if expert_cache[e] != 0 {
                expert_cache[e].wrapping_sub(dev_base + expert_src[e] as u64)
            } else if expert_dst[e] != usize::MAX {
                (stage_base + expert_dst[e] as u64).wrapping_sub(dev_base + expert_src[e] as u64)
            } else {
                0
            };
            for j in 0..4 {
                let v = m.descs_host[pi * 512 + e * 4 + j];
                unsafe {
                    *table_ptr.add(k) = if j < 3 && remap_e { v.wrapping_add(base_delta) } else { v };
                }
                k += 1;
            }
        }
    }
    unsafe {
        inkwell_cuda::memcpy_h2d_async_side(b.dtab.dev_ptr(), table_ptr.cast(), 3 * 4096);
        inkwell_cuda::event_record(b.done_event, inkwell_cuda::side_stream_raw());
    }
    b.layer = il as i32;
    b.batch = batch as i32;
    Some(bi)
}

pub(super) fn pf_stream_experts_enabled() -> bool {
    env_not_zero!("INKWELL_PF_STREAM_EXPERTS")
}

/// Releasing a decode expert cache wipes it, and the experts it held then have
/// to come back over PCIe during decode. Keep every cache the prefill arena
/// and expert stage do not need (killswitch: INKWELL_PF_KEEP_CACHE=0).
pub(super) fn pf_keep_cache_enabled() -> bool {
    env_not_zero!("INKWELL_PF_KEEP_CACHE")
}

pub(super) fn pf_reset_cache_metadata(c: &mut crate::moe::Exl3Cache, arena_bytes: usize) {
    c.tag.write_bytes(&vec![0xFFu8; c.k as usize * 4]);
    c.cnt.write_bytes(&vec![0u8; 128 * 4]);
    c.hm.write_bytes(&[0u8; 8]);
    if let Some(soff) = &mut c.soff {
        soff.write_bytes(&vec![0u8; 3 * c.k as usize * 8]);
    }
    if let Some(fl) = &mut c.fl {
        let mut fl_h = vec![0i32; 513];
        fl_h[0] = 1;
        fl_h[257] = (arena_bytes / 6912) as i32;
        fl.write_bytes(unsafe { std::slice::from_raw_parts(fl_h.as_ptr().cast::<u8>(), 513 * 4) });
    }
}

pub(super) fn pf_host_experts(r: &Runner, il: usize) -> Option<&crate::moe::MoeArgsExl3> {
    let mi = r.layers[il].moe_exl3?;
    let m = &r.moe_args_exl3[mi];
    (!m.on_dev && m.expert_host_base != 0 && m.expert_total != 0).then_some(m)
}

/// Start an asynchronous side-stream copy of one host-backed layer into the
/// next double-buffer slot.  The reuse event is recorded before the caller
/// enqueues the current layer's compute, so the copy overlaps that compute but
/// cannot overwrite the slot before all previously enqueued consumers retire.
pub(super) fn pf_prepare_experts(r: &Runner, stage: &mut PfExpertStage, il: usize) -> Option<usize> {
    let m = pf_host_experts(r, il)?;
    // Repeated loop layers revisit identical weights with only the other loop
    // layer interleaved.  If either double-buffer slot already holds this
    // layer, reuse it instead of streaming hundreds of MiB again.
    if let Some(hit) = stage.bufs.iter().position(|b| b.layer == il as i32) {
        return Some(hit);
    }
    let bi = stage.next;
    stage.next ^= 1;
    let b = &mut stage.bufs[bi];
    if m.expert_total > b.buf.len * 4 { return None; }
    unsafe {
        inkwell_cuda::event_record_current(b.reuse_event);
        inkwell_cuda::side_wait_event(b.reuse_event);
        inkwell_cuda::memcpy_h2d_async_side(b.buf.dev_ptr(), m.expert_host_base as *const std::ffi::c_void, m.expert_total);
    }
    let stage_base = b.buf.dev_ptr() as u64;
    let old_base = m.expert_dev_base as u64;
    let mut table = Vec::with_capacity(3 * 512);
    for pi in 0..3 {
        for e in 0..128 {
            for j in 0..4 {
                let v = m.descs_host[pi * 512 + e * 4 + j];
                table.push(if j < 3 { v - old_base + stage_base } else { v });
            }
        }
    }
    unsafe {
        for (pi, dst) in [&b.dg, &b.du, &b.dd].into_iter().enumerate() {
            let src = table.as_ptr().add(pi * 512).cast::<std::ffi::c_void>();
            inkwell_cuda::memcpy_h2d_async_side(dst.dev_ptr(), src, 4096);
        }
        inkwell_cuda::event_record(b.done_event, inkwell_cuda::side_stream_raw());
    }
    stage.table_keepalive.push(table);
    b.layer = il as i32;
    Some(bi)
}

pub(super) fn pf_stage_ready(stage: &PfExpertStage, map: &[Option<usize>], pos: usize) -> Option<PfMoeDescs> {
    let bi = (*map.get(pos)?)?;
    let b = &stage.bufs[bi];
    Some((b.dg.dev_ptr() as *const std::ffi::c_void,
        b.du.dev_ptr() as *const std::ffi::c_void,
        b.dd.dev_ptr() as *const std::ffi::c_void,
        b.done_event))
}

/// Advance the host-expert pipeline for one sequence position: hand back the
/// stage descriptors for the layer at `seq_pos`, then start the side-stream
/// copy of the next host-backed layer into the other double-buffer slot.
///
/// All three layer loops of `prefill_chunked` (prologue, loop passes, epilogue)
/// run exactly this step.
pub(super) fn pf_stage_next(
    r: &Runner,
    stage: Option<&mut PfExpertStage>,
    staged_pos: &mut [Option<usize>],
    prep_idx: &mut usize,
    host_positions: &[usize],
    seq: &[usize],
    seq_pos: usize,
    micro: bool,
) -> (Option<PfMoeDescs>, Option<usize>) {
    let md = stage.as_ref().and_then(|st| pf_stage_ready(st, staged_pos, seq_pos));
    if host_positions.binary_search(&seq_pos).is_ok() && *prep_idx < host_positions.len() {
        let hp = host_positions[*prep_idx];
        *prep_idx += 1;
        if !micro {
            if let Some(st) = stage {
                if let Some(bi) = pf_prepare_experts(r, st, seq[hp]) {
                    staged_pos[hp] = Some(bi);
                }
            }
        }
    }
    let next_host = host_positions.iter().copied().find(|&hp| hp > seq_pos).map(|hp| seq[hp]);
    (md, next_host)
}

pub(super) fn tdata(x: Ptr) -> *mut f32 { unsafe { inkwell_ggml::ink_tensor_data(x.0).cast() } }
pub(super) fn ttype(x: Ptr) -> i32 { unsafe { inkwell_ggml::ink_tensor_type(x.0) } }

pub(super) fn pf_dense_exact_layout(w: Ptr, n: usize, k: usize) -> bool {
    if k & 1 != 0 { return false; }
    let ts: i64 = match ttype(w) {
        BF16 => 2,
        F32 => 4,
        _ => return false,
    };
    let pair = 2 * ts;
    unsafe {
        inkwell_ggml::ink_tensor_ne(w.0, 0) == k as i64
            && inkwell_ggml::ink_tensor_ne(w.0, 1) == n as i64
            && inkwell_ggml::ink_tensor_nb(w.0, 0) == ts
            && inkwell_ggml::ink_tensor_nb(w.0, 1) == k as i64 * ts
            && (inkwell_ggml::ink_tensor_data(w.0) as usize) % (pair as usize) == 0
            && inkwell_ggml::ink_tensor_nb(w.0, 2) % pair == 0
            && inkwell_ggml::ink_tensor_nb(w.0, 3) % pair == 0
    }
}

pub(super) fn pf_copy(dst: *mut f32, src: *const f32, bytes: usize) {
    if bytes == 0 || dst as *const f32 == src { return; }
    assert_eq!(bytes % 4, 0, "pf_copy float bytes");
    unsafe { inkwell_cuda::pf_copy_f32_async(dst, src, (bytes / 4) as i64) };
}
pub(super) fn pf_exl3(e: &Exl3W, x: *const f32, y: *mut f32, c: usize, scratch: *mut f32) {
    unsafe {
        inkwell_cuda::exl3_gemm_smem_async(e.trel.dev_ptr().cast_const(), e.suh.dev_ptr().cast_const(),
            e.svh.dev_ptr().cast_const(), x, y, c as i32, e.k, e.n, e.ka, e.halfk, scratch);
    }
}

pub(super) fn pf_exact_attn_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("INKWELL_PF_EXACT_ATTN").is_ok_and(|v| v == "1"))
}

/// `INKWELL_PFDBG`: dump prefill stage tensors. Read once — the guarded call
/// sites run per layer and would otherwise format a name for every visit.
pub(super) fn pf_dbg_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    env_flag(&ENABLED, "INKWELL_PFDBG")
}

pub(super) fn pf_dbg(name: &str, x: *const f32, n: usize) {
    if !pf_dbg_enabled() { return; }
    let mut v = vec![0f32; n];
    unsafe {
        inkwell_cuda::memcpy_d2h_async(v.as_mut_ptr().cast(), x.cast(), n * 4);
        inkwell_cuda::DevBuf::sync();
    }
    eprintln!("PFDBG {name} sum={:.6} first8={:?}", v.iter().sum::<f32>(), &v[..8.min(n)]);
}

/// Residual states one prefill mix can read: the `PfMixStates.p[8]` array the
/// `pf_mix` kernels index with `rows`.
pub(super) const PF_MIX_MAX_STATES: usize = 8;

/// Arena bank slot holding residual block `b` (`blocks` entries are bank ids).
pub(super) fn pf_bank_name(b: &usize) -> &'static str {
    match b { 0 => "blk0", 1 => "blk1", 2 => "blk2", _ => "blk3" }
}

/// Bank names of the residual stack `blocks`, newest first, capped at
/// [`PF_MIX_MAX_STATES`] - 1 (one slot is reserved for the current state).
///
/// The kernels read `states.p[j]` for every `j < rows` but the launch wrapper
/// only copies 8 pointers, so a longer stack would either panic on the host
/// array or hand the kernel a zeroed (null) state pointer. Keeping the newest
/// blocks drops the oldest residuals instead of reading past the array.
pub(super) fn pf_mix_banks(blocks: &[usize]) -> ([&'static str; PF_MIX_MAX_STATES - 1], usize) {
    let mut names = ["blk0"; PF_MIX_MAX_STATES - 1];
    let keep = blocks.len().min(PF_MIX_MAX_STATES - 1);
    let mut ns = 0;
    for &b in blocks[blocks.len() - keep..].iter().rev() {
        names[ns] = pf_bank_name(&b);
        ns += 1;
    }
    (names, ns)
}

/// Resolved residual stack for one mix: the bank entries of `blocks` followed
/// by `cur`, never more than [`PF_MIX_MAX_STATES`] pointers.
pub(super) fn pf_mix_stack(a: &PfArena, blocks: &[usize], cur: *const f32)
    -> ([*const f32; PF_MIX_MAX_STATES], usize) {
    let (names, ns) = pf_mix_banks(blocks);
    let mut states = [std::ptr::null::<f32>(); PF_MIX_MAX_STATES];
    for (slot, name) in states.iter_mut().zip(&names[..ns]) {
        *slot = a.ptr(name).cast_const();
    }
    states[ns] = cur;
    (states, ns + 1)
}

impl Runner {
    pub(super) fn pf_norm(&self, x: *mut f32, w: Ptr, rows: usize, n: usize) {
        unsafe { inkwell_cuda::pf_rmsnorm_async(x, tdata(w).cast_const(), rows as i32, n as i32, 1e-6) };
    }
    pub(super) fn pf_norm_oob(&self, src: *const f32, dst: *mut f32, w: Ptr, rows: usize, n: usize) {
        if src == dst.cast_const() {
            self.pf_norm(dst, w, rows, n);
        } else {
            unsafe { inkwell_cuda::pf_rmsnorm_oob_async(src, dst, tdata(w).cast_const(), rows as i32, n as i32, 1e-6) };
        }
    }
    pub(super) fn pf_dense(&self, x: *const f32, w: Ptr, y: *mut f32, c: usize, n: usize, k: usize) {
        let bf = i32::from(ttype(w) == BF16);
        unsafe {
            if pf_dense_exact_layout(w, n, k) && (x as usize) % 8 == 0 {
                inkwell_cuda::pf_dense_gemm_exact_async(x, tdata(w).cast(), y, c as i32, n as i32, k as i32, bf);
            } else {
                inkwell_cuda::pf_dense_gemm_tiled_async(x, tdata(w).cast(), y, c as i32, n as i32, k as i32, bf);
            }
        }
    }
    /// # Panics
    /// If `states` holds more than [`PF_MIX_MAX_STATES`] pointers: the CUDA
    /// launcher copies at most 8 into `PfMixStates` while passing `rows`
    /// through unchanged, so a longer slice reads null state pointers.
    pub(super) fn pf_mix_run(&self, states: &[*const f32], query: Ptr, out: *mut f32, c: usize, qcols: usize) {
        assert!(states.len() <= PF_MIX_MAX_STATES,
            "pf mix with {} residual states; the kernel reads at most {PF_MIX_MAX_STATES}",
            states.len());
        let mut ps = [std::ptr::null::<std::ffi::c_void>(); PF_MIX_MAX_STATES];
        for (i, s) in states.iter().enumerate() { ps[i] = (*s).cast(); }
        let rows = i32::try_from(states.len()).expect("residual state count fits i32");
        unsafe {
            inkwell_cuda::pf_mix_async(ps.as_ptr(), rows, tdata(query).cast_const(),
                out, c as i32, 2304, qcols as i32, 1.0 / (2304f32).sqrt(), 1e-6);
        }
    }
    pub(super) fn pf_control(&self, a: &PfArena, cur_in: *const f32, cur_out: *mut f32, msg: *const f32, l: &L, ctrl: usize) {
        let c = a.c;
        let (n, h) = (2304usize, c * 2304);
        let (x0, x1, cat, gate, gain) =
            (a.ptr("cn"), a.ptr("cm"), a.ptr("cat"), a.ptr("cg"), a.ptr("ctrlg"));
        let dn = l.ctrl_down[ctrl].expect("ctrl_down");
        if let Some(gfcat) = l.ctrl_gf_cat[ctrl] {
            let [go, fo] = l.ctrl_gf_off[ctrl];
            let exact = unsafe {
                inkwell_ggml::ink_tensor_type(dn.0) == BF16
                    && inkwell_ggml::ink_tensor_type(gfcat.0) == BF16
                    && inkwell_ggml::ink_tensor_ne(dn.0, 0) == 2 * n as i64
                    && inkwell_ggml::ink_tensor_ne(dn.0, 1) == 64
                    && inkwell_ggml::ink_tensor_ne(gfcat.0, 0) == 64
                    && go == 0 && fo == n as i64
                    && inkwell_ggml::ink_tensor_ne(gfcat.0, 1) - fo == n as i64
            };
            if exact {
                unsafe {
                    inkwell_cuda::pf_ctrl_exact_async(cur_in, msg, tdata(dn).cast(),
                        tdata(gfcat).cast(), gate, cur_out, c as i32, n as i32, 64, 1e-6, fo as i32);
                }
                return;
            }
        }
        pf_copy(cur_out, cur_in, h * 4);
        pf_copy(x0, cur_out, h * 4);
        pf_copy(x1, msg, h * 4);
        unsafe {
            inkwell_cuda::pf_rmsnorm_async(x0, std::ptr::null(), c as i32, n as i32, 1e-6);
            inkwell_cuda::pf_rmsnorm_async(x1, std::ptr::null(), c as i32, n as i32, 1e-6);
            for j in 0..c {
                pf_copy(cat.add(j * 2 * n), x0.add(j * n).cast_const(), n * 4);
                pf_copy(cat.add(j * 2 * n + n), x1.add(j * n).cast_const(), n * 4);
            }
        }
        self.pf_dense(cat.cast_const(), dn, gate, c, 64, 2 * n);
        if let Some(gfcat) = l.ctrl_gf_cat[ctrl] {
            self.pf_dense(gate.cast_const(), gfcat, gain, c, 2 * n, 64);
            unsafe { inkwell_cuda::pf_ctrl_apply_cat_async(gain.cast_const(), cur_out, msg, c as i32, n as i32) };
        } else {
            self.pf_dense(gate.cast_const(), l.ctrl_gain[ctrl].expect("ctrl_gain"), gain, c, n, 64);
            self.pf_dense(gate.cast_const(), l.ctrl_forget[ctrl].expect("ctrl_forget"), unsafe{gain.add(c*n)}, c, n, 64);
            unsafe { inkwell_cuda::pf_ctrl_apply_async(gain.cast_const(), gain.add(c*n).cast_const(), cur_out, msg, (h) as i64) };
        }
    }

    /// EXL3 weight of layer `il` by projection key. Panics naming the layer and
    /// key instead of a bare `HashMap` index error when the checkpoint lacks it.
    pub(super) fn pf_exl3_w(&self, il: usize, key: &'static str) -> &Exl3W {
        let Some(&wi) = self.layers[il].exl3.get(key) else {
            panic!("layer {il} has no EXL3 `{key}` weight: prefill needs a full REXL3 checkpoint");
        };
        self.exl3_w.get(wi).map_or_else(
            || panic!("layer {il} `{key}` references EXL3 weight {wi} but only {} are loaded",
                self.exl3_w.len()),
            |w| &**w,
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn pf_layer(&self, a: &PfArena, il: usize, ip: usize, slot: usize, _pass: usize,
        blocks: &mut Vec<usize>, cur_name: &'static str, messages: bool, pos0: i64,
        moe_descs: Option<PfMoeDescs>, mut micro_stage: Option<&mut PfMicroStage>, next_host: Option<usize>) {
        let c = a.c;
        let l = &self.layers[il];
        let is_swa = self.is_swa_layer(il);
        let n = 2304usize;
        let hbytes = c * n * 4;
        let cur = a.ptr(cur_name);
        // Start the first two expert-stage batches before the dense attention
        // half of this layer.  This uses the long dense window on the copy
        // stream instead of leaving it idle until the router has run.  These
        // speculative copies are a superset; when the router metadata arrives,
        // later batches are compacted to routed experts only.  Short prompts
        // default to non-speculative copies because their routing is sparse.
        let spec_copy = pf_spec_copy(c);
        if spec_copy && pf_host_experts(self, il).is_some() {
            if let Some(st) = micro_stage.as_deref_mut() {
                let nb = 128usize.div_ceil(st.batch_experts);
                for batch in 0..pf_spec_batches(nb) {
                    let _ = pf_prepare_micro(self, st, il, batch, None);
                }
                if env_is_one!("INKWELL_PF_SPEC_PRIME") {
                    pf_prime_cache(self, st, il, None);
                }
            }
        }

        // Residual-stack attention queries (q/k/v input selectors).
        let mut inputs = [cur, cur, cur];
        if let Some(rq) = l.attn_res_query {
            let (states, ns) = pf_mix_stack(a, blocks, cur.cast_const());
            self.pf_mix_run(&states[..ns], rq, a.ptr("mixbuf"), c, if is_swa {1} else {3});
            inputs = if is_swa { [a.ptr("mixbuf"), a.ptr("mixbuf"), a.ptr("mixbuf")] } else { [a.ptr("mixbuf"), unsafe{a.ptr("mixbuf").add(c*n)}, unsafe{a.ptr("mixbuf").add(2*c*n)}] };
        }
        // Loop-pass controller messages. The message tensor rows are materialized by mixbuf.
        if messages {
            let states = [a.ptr("bank").cast_const(), a.ptr("bankout").cast_const()];
            self.pf_mix_run(&states, l.msg_query.expect("msg_query"), a.ptr("msgbuf"), c, 4);
            for j in 0..3 {
                let dst = a.ptr(match j {0=>"x0",1=>"x1",_=>"x2"});
                self.pf_control(a, inputs[j].cast_const(), dst, unsafe{a.ptr("msgbuf").add(j*c*n)}.cast_const(), l, j);
                inputs[j] = dst;
            }
        }
        if il == 0 { pf_dbg("inputs0", inputs[0], 8.min(c*n).max(8)); }
        let (x0,x1,x2) = (a.ptr("x0"),a.ptr("x1"),a.ptr("x2"));
        if is_swa && messages {
            for (z,x) in [x0,x1,x2].into_iter().enumerate() { let _=z; self.pf_norm(x, l.attn_norm.expect("attn_norm"), c, n); inputs = match z {0=>[x,x1,x2],1=>[x0,x,x2],_=>[x0,x1,x]}; }
        } else if is_swa {
            self.pf_norm_oob(inputs[0].cast_const(), x0, l.attn_norm.expect("attn_norm"), c, n);
            inputs = [x0,x0,x0];
        } else {
            for (j,x) in [x0,x1,x2].into_iter().enumerate() {
                self.pf_norm_oob(inputs[j].cast_const(), x, [l.attn_q_inp_norm,l.attn_k_inp_norm,l.attn_v_inp_norm][j].expect("full norm"), c, n);
                inputs[j] = x;
            }
        }

        let (q,gate,r,kbuf,vbuf,scratch) = (a.ptr("q"),a.ptr("gate"),a.ptr("r"),a.ptr("k"),a.ptr("v"),a.ptr("scratch"));
        for (key,x,y) in [("wq",inputs[0],q),("gate",inputs[0],gate),("rel",inputs[0],r),("wk",inputs[1],kbuf),("wv",inputs[2],vbuf)] {
            let e = self.pf_exl3_w(il, key);
            pf_exl3(e, x.cast_const(), y, c, scratch);
        }
        if !is_swa {
            self.pf_dense(inputs[1].cast_const(), l.attn_k_conv_proj.expect("kcp"), a.ptr("kdyn"), c, 32, n);
            self.pf_dense(inputs[2].cast_const(), l.attn_v_conv_proj.expect("vcp"), a.ptr("vdyn"), c, 32, n);
        }
        let scale_static = 1.0 / 5f32.sqrt();
        let scale_dyn = 1.0 / 3.0f32;
        let conv_state = unsafe { inkwell_ggml::ink_tensor_data(self.conv_state[slot].0).cast::<f32>() };
        // Optional per-head clip weights: a null scale means "no learned scale"
        // (the kernel then clips with a unit scale), same as decode's `wptr`.
        let qclip = l.attn_q_clip.map_or(std::ptr::null(), |x| tdata(x).cast_const());
        let rclip = l.attn_rel_clip.map_or(std::ptr::null(), |x| tdata(x).cast_const());
        unsafe {
            inkwell_cuda::conv_prefill_async(kbuf.cast_const(), conv_state, 0, tdata(l.attn_k_conv.expect("kconv")).cast_const(),
                if is_swa {std::ptr::null()} else {a.ptr("kdyn").cast_const()}, c as i32, 1024, if is_swa {0} else {8}, if is_swa {scale_static} else {scale_dyn}, a.ptr("kout"));
            inkwell_cuda::conv_prefill_async(vbuf.cast_const(), conv_state, 1024, tdata(l.attn_v_conv.expect("vconv")).cast_const(),
                if is_swa {std::ptr::null()} else {a.ptr("vdyn").cast_const()}, c as i32, 1024, if is_swa {0} else {8}, if is_swa {scale_static} else {scale_dyn}, a.ptr("vout"));
            inkwell_cuda::pf_clip_async(q, qclip, c as i32, 24, 128, self.cfg.qk_clip);
            inkwell_cuda::pf_clip_async(a.ptr("kout"), std::ptr::null(), c as i32, 8, 128, self.cfg.qk_clip);
            inkwell_cuda::pf_rmsnorm_async(a.ptr("vout"), std::ptr::null(), c as i32 * 8, 128, 1e-6);
            inkwell_cuda::pf_clip_async(r, rclip, c as i32, 24, 16, self.cfg.rel_clip);
        }
        if il == 0 { pf_dbg("Qcur-0", q, 8); pf_dbg("Kcur-0", a.ptr("kout"), 8); pf_dbg("Vcur-0", a.ptr("vout"), 8); pf_dbg("Rcur-0", r, 8); }
        if !is_swa {
            unsafe { inkwell_cuda::pf_tau_qr_async(q, r, c as i32, self.cfg.log_scale_alpha, self.cfg.log_scale_floor as f32, pos0 as i32) };
        }
        self.pf_dense(inputs[0].cast_const(), l.attn_sink_proj.expect("sink"), a.ptr("sink"), c, 24, n);
        unsafe {
            // `attn_rel_bias_pad` is BF16 while the fused decode sink/relbias
            // path is active (m3a, default on). Reinterpreting those bytes as
            // FP32 silently corrupts every prefill attention bias, so dispatch
            // on the real tensor type.
            let rb = l.attn_rel_bias_pad.expect("relbias");
            if inkwell_ggml::ink_tensor_type(rb.0) == BF16 {
                inkwell_cuda::pf_expand_rel_bf16_async(tdata(rb).cast(), a.ptr("rel"));
            } else {
                inkwell_cuda::pf_expand_rel_async(tdata(rb).cast_const(), a.ptr("rel"));
            }
            let useq = self.kvq.as_ref().is_some_and(|x| x.active(slot));
            let cap = if is_swa { self.swa_capacity() } else { self.max_ctx };
            let swa = if is_swa { self.swa as i32 } else { 0 };
            let (snap_start, snap_len) = if is_swa {
                let start = (pos0 - self.swa).max(0) as i32;
                let end = pos0 as i32 + c as i32 - swa;
                (start, (end - start).max(0))
            } else { (0, 0) };
            if useq {
                let pass = self.kvq.as_ref().expect("kvq").passes[slot].as_ref().expect("kvq slot");
                let qdesc = &pass.desc as *const inkwell_cuda::KvQSlot;
                if snap_len > 0 {
                    inkwell_cuda::pf_snapshot_kvq_async(qdesc, a.ptr("ksnap").cast(), a.ptr("vsnap").cast(),
                        snap_start, snap_len, cap as i32, swa, pos0 as i32 - 1);
                }
                inkwell_cuda::kvq_write_batch_async(a.ptr("kout").cast_const(), a.ptr("vout").cast_const(), qdesc, c as i32, pos0 as i32);
                assert!(!(a.exact_attn_ws.is_some() && pf_exact_attn_enabled()), "quantized KV does not yet support INKWELL_PF_EXACT_ATTN");
                inkwell_cuda::flash_prefill_gqa3_snap_kvq_async(qdesc, q.cast_const(), r.cast_const(),
                    a.ptr("rel").cast_const(), a.ptr("sink").cast_const(), a.ptr("attn"), c as i32, pos0 as i32,
                    cap as i32, swa, 1.0 / (128f32).sqrt(), a.ptr("ksnap").cast::<std::ffi::c_void>().cast_const(), a.ptr("vsnap").cast::<std::ffi::c_void>().cast_const(), snap_start, snap_len);
            } else {
                let kd = inkwell_ggml::ink_tensor_data(self.k_arena[slot].0);
                let vd = inkwell_ggml::ink_tensor_data(self.v_arena[slot].0);
                if snap_len > 0 {
                    inkwell_cuda::pf_snapshot_kv_async(kd.cast_const(), vd.cast_const(), a.ptr("ksnap").cast(), a.ptr("vsnap").cast(),
                        snap_start, snap_len, cap as i32, swa);
                }
                inkwell_cuda::pf_write_kv_async(a.ptr("kout").cast_const(), a.ptr("vout").cast_const(), kd, vd, c as i32, pos0 as i32, cap as i32, swa);
                if let Some(ws) = a.exact_attn_ws.as_ref().filter(|_| pf_exact_attn_enabled()) {
                    inkwell_cuda::pf_exact_attn_gqa3_snap_async(kd.cast_const(), vd.cast_const(), q.cast_const(), r.cast_const(),
                        a.ptr("rel").cast_const(), a.ptr("sink").cast_const(), a.ptr("attn"), ws.dev_ptr().cast::<f32>(),
                        self.max_ctx as i32, c as i32, pos0 as i32, cap as i32, swa, 1.0 / (128f32).sqrt(),
                        a.ptr("ksnap").cast::<std::ffi::c_void>().cast_const(), a.ptr("vsnap").cast::<std::ffi::c_void>().cast_const(), snap_start, snap_len);
                } else {
                    inkwell_cuda::flash_prefill_gqa3_snap_async(kd.cast_const(), vd.cast_const(), q.cast_const(), r.cast_const(),
                        a.ptr("rel").cast_const(), a.ptr("sink").cast_const(), a.ptr("attn"), c as i32, pos0 as i32,
                        cap as i32, swa, 1.0 / (128f32).sqrt(), a.ptr("ksnap").cast::<std::ffi::c_void>().cast_const(), a.ptr("vsnap").cast::<std::ffi::c_void>().cast_const(), snap_start, snap_len);
                }
            }
            if il == 0 { pf_dbg("kqv_out-0", a.ptr("attn"), 8); }
            inkwell_cuda::pf_mul_sigmoid_async(a.ptr("attn"), gate.cast_const(), (c * 3072) as i64);
        }
        let ewo = self.pf_exl3_w(il, "wo");
        pf_exl3(ewo, a.ptr("attn").cast_const(), a.ptr("wo"), c, scratch);
        let res_block = ip % (self.cfg.attn_res_block_size as usize) == 0;
        let attn_out = if res_block { cur } else { a.ptr("woout") };
        if res_block {
            // Four residual bank slots. Past the fourth checkpoint (only
            // possible with `attn_res_block_size < 6`) the newest residuals
            // share `blk3`; `pf_mix_stack` caps how many of them a mix reads,
            // so the stack never exceeds the kernel's state array.
            let bi = blocks.len().min(3);
            pf_copy(a.ptr(pf_bank_name(&bi)), cur, hbytes);
            blocks.push(bi);
        }
        unsafe {
            inkwell_cuda::conv_prefill_async(a.ptr("wo").cast_const(), conv_state, 2048, tdata(l.attn_post_conv.expect("postconv")).cast_const(),
                std::ptr::null(), c as i32, 2304, 0, scale_static, attn_out);
            if il == 0 { pf_dbg("attn_post-0", attn_out, 8); }
            if !res_block { inkwell_cuda::pf_add_async(cur, a.ptr("woout"), (c*n) as i64) };
        }
        // FFN input mix/control/norm.
        let fcur = a.ptr("fcur");
        let mut ffn_in = cur.cast_const();
        let mut fcur_ready = false;
        if let Some(fq) = l.ffn_res_query {
            let (states, ns) = pf_mix_stack(a, blocks, cur.cast_const());
            self.pf_mix_run(&states[..ns], fq, fcur, c, 1);
            ffn_in = fcur.cast_const();
            fcur_ready = true;
        }
        if messages {
            self.pf_control(a, ffn_in, fcur, unsafe{a.ptr("msgbuf").add(3*c*n)}.cast_const(), l, 3);
            fcur_ready = true;
        }
        if fcur_ready {
            self.pf_norm(fcur, l.ffn_norm.expect("ffn_norm"), c, n);
        } else {
            self.pf_norm_oob(cur.cast_const(), fcur, l.ffn_norm.expect("ffn_norm"), c, n);
        }
        if il == 0 { pf_dbg("ffn_inp-0", cur, 8); pf_dbg("moe_in-0", fcur, 8); }
        self.pf_dense(fcur.cast_const(), l.ffn_gate_inp.expect("gate"), a.ptr("router"), c, 128, n);
        unsafe {
            inkwell_cuda::pf_router8_async(a.ptr("router").cast_const(), tdata(l.ffn_exp_probs_b.expect("pb")).cast_const(), c as i32,
                self.cfg.expert_weights_scale, 6.103515625e-5, a.ptr("ids").cast(), a.ptr("wts"));
        }
        let p = c * 8;
        let so = a.ptr("sort");
        let (eo, stok, sslot, sw, inv, te, ts, tc, tn) = unsafe {
            (so.cast::<i32>(), so.add(129).cast::<i32>(), so.add(129+p).cast::<i32>(), so.add(129+2*p).cast::<f32>().cast::<i32>(),
             so.add(129+3*p).cast::<i32>(), so.add(129+4*p).cast::<i32>(), so.add(129+5*p).cast::<i32>(), so.add(129+6*p).cast::<i32>(), so.add(129+7*p).cast::<i32>())
        };
        let mi = l.moe_exl3.expect("moe exl3");
        let m = &self.moe_args_exl3[mi];
        let (dg, du, dd, copy_done) = moe_descs.unwrap_or((m.descs_g.dev(), m.descs_u.dev(), m.descs_d.dev(), std::ptr::null_mut()));
        unsafe {
            if il == 0 { pf_dbg("router-0", a.ptr("router"), 8); }
            inkwell_cuda::exl3_moe_group_sort_async(a.ptr("ids").cast(), a.ptr("wts").cast(), c as i32,
                eo, stok, sslot, sw.cast(), inv, te, ts, tc, tn);
            let mut micro_used = false;
            if micro_stage.is_some() && pf_host_experts(self, il).is_some() {
                if let Some(st) = micro_stage.as_deref_mut() {
                    micro_used = true;
                    let max_tiles = p / 64 + 128;
                    let pool = pf_pinned_pool();
                    let meta_ptr = pool.meta_pin.host.cast::<i32>();
                    let meta_dev = pool.meta_pin.dev.cast::<f32>();
                    let eo_p = meta_ptr;
                    let te_p = meta_ptr.add(129);
                    let tn_p = meta_ptr.add(129 + max_tiles);
                    inkwell_cuda::pf_copy_f32_async(meta_dev, eo.cast_const().cast(), 129);
                    inkwell_cuda::pf_copy_f32_async(meta_dev.add(129), te.cast_const().cast(), max_tiles as i64);
                    inkwell_cuda::pf_copy_f32_async(meta_dev.add(129 + max_tiles), tn.cast_const().cast(), 1);
                    inkwell_cuda::event_record_current(st.meta_event);
                    inkwell_cuda::event_sync(st.meta_event);
                    let eo_h = std::slice::from_raw_parts(eo_p, 129);
                    let te_h = std::slice::from_raw_parts(te_p, max_tiles);
                    // Clamp: a negative or oversized device tile count must
                    // never index past the `max_tiles` host copy.
                    let nt = ((*tn_p) as usize).min(max_tiles);
                    let nb = 128usize.div_ceil(st.batch_experts);
                    let spec_batches = pf_spec_batches(nb);
                    let mut rows128 = [0i32; 128];
                    for e in 0..128 { rows128[e] = eo_h[e + 1] - eo_h[e]; }
                    if env_is_one!("INKWELL_PF_PRIME") {
                        pf_prime_cache(self, st, il, Some(&rows128));
                    }
                    let batch_rows: Vec<i32> = (0..nb).map(|batch| {
                        let e0 = batch * st.batch_experts;
                        let e1 = (e0 + st.batch_experts).min(128);
                        eo_h[e1] - eo_h[e0]
                    }).collect();
                    let last_rows_batch = batch_rows.iter().rposition(|&rows| rows > 0);
                    // Seed both double-buffer slots before the loop.  Preparing
                    // batch 2 before batch 1 would otherwise put copy 2 ahead of
                    // copy 1 on the side stream and break the overlap pipeline.
                    let depth = st.bufs.len();
                    for batch in 0..nb.min(depth) {
                        let _ = pf_prepare_micro(self, st, il, batch, Some(&rows128));
                    }
                    for batch in 0..nb {
                        let e0 = batch * st.batch_experts;
                        let e1 = (e0 + st.batch_experts).min(128);
                        let row0 = eo_h[e0];
                        let rows = eo_h[e1] - row0;
                        if rows == 0 {
                            // Keep the two-slot copy pipeline primed even when
                            // this batch has no routed rows.  The overwrite is
                            // safe because there is no compute consumer for the
                            // skipped batch, and same-key preparation is
                            // idempotent if another iteration already did it.
                            if batch + depth < nb {
                                let _ = pf_prepare_micro(self, st, il, batch + depth, Some(&rows128));
                            } else if let Some(nl) = next_host {
                                let next_batch = batch + depth - nb;
                                let _ = (spec_copy && next_batch < spec_batches).then(|| pf_prepare_micro(self, st, nl, next_batch, None));
                            }
                            continue;
                        }
                        let tile_base = (0..nt).position(|i| te_h[i] >= e0 as i32).unwrap_or(nt);
                        let mut tile_end = tile_base;
                        while tile_end < nt && te_h[tile_end] < e1 as i32 { tile_end += 1; }
                        let tile_batches = tile_end - tile_base;
                        let Some(bi) = pf_prepare_micro(self, st, il, batch, Some(&rows128)) else {
                            // Staging slot cannot hold this batch (dst_off >
                            // slot capacity): give up on the micro path and let
                            // the direct-descriptor driver below run the whole
                            // layer. Nothing reads the slots already queued.
                            vlog!("pf: micro stage full at layer {il} batch {batch}; using direct expert descriptors");
                            micro_used = false;
                            break;
                        };
                        let (bdg, bdu, bdd, done, reuse) = {
                            let sl = &st.bufs[bi];
                            let base = sl.dtab.dev_ptr().cast::<u8>();
                            (base.cast::<std::ffi::c_void>(), base.add(4096).cast::<std::ffi::c_void>(),
                             base.add(8192).cast::<std::ffi::c_void>(), sl.done_event, sl.reuse_event)
                        };
                        inkwell_cuda::stream_wait_current(done);
                        inkwell_cuda::exl3_moe_grouped_gemm_batch_async(bdg.cast(), bdu.cast(), bdd.cast(),
                            fcur.cast_const(), c as i32, row0, rows, tile_base as i32, tile_batches as i32,
                            i32::from(Some(batch) == last_rows_batch), 1, stok, te, ts, tc, tn, sw.cast(), inv,
                            a.ptr("moews"), a.ptr("moe_out"));
                        inkwell_cuda::event_record_current(reuse);
                        if batch + depth < nb {
                            let _ = pf_prepare_micro(self, st, il, batch + depth, Some(&rows128));
                        } else if let Some(nl) = next_host {
                            let next_batch = batch + depth - nb;
                            let _ = (spec_copy && next_batch < spec_batches).then(|| pf_prepare_micro(self, st, nl, next_batch, None));
                        }
                    }
                }
            }
            if !micro_used {
                if !copy_done.is_null() { inkwell_cuda::stream_wait_current(copy_done); }
                inkwell_cuda::exl3_moe_grouped_gemm_async(dg, du, dd,
                    fcur.cast_const(), c as i32, stok, te, ts, tc, tn, sw.cast(), inv,
                    a.ptr("moews"), a.ptr("moe_out"));
            }
            inkwell_cuda::conv_prefill_async(a.ptr("moe_out").cast_const(), conv_state, 2048 + 2304,
                tdata(l.ffn_post_conv.expect("fpc")).cast_const(), std::ptr::null(), c as i32, 2304, 0, scale_static, a.ptr("ffnout"));
            if il == 0 { pf_dbg("ffn_out-0", a.ptr("ffnout"), 8); }
            inkwell_cuda::pf_add_async(cur, a.ptr("ffnout"), (c*n) as i64);
        }
        if pf_dbg_enabled() && matches!(il, 0|1|2|5|6|11|12|17|18|23) {
            let name = format!("l_out-{il}");
            pf_dbg(&name, cur, 8);
            if c > 1 {
                let last = format!("llast_out-{il}");
                pf_dbg(&last, unsafe { cur.add((c - 1) * n) }, 8);
            }
        }
    }

    /// Whether this runner has the EXL3 weights the batched prefill path needs.
    #[must_use]
    pub fn supports_batched_prefill(&self) -> bool { !self.exl3_w.is_empty() }

    /// Encode token ids in chunks through the batched prefill path. Returns the
    /// final row's unpadded logits. State writes match serial teacher forcing.
    pub fn prefill_chunked(&mut self, ids: &[u32], pos0: i64) -> Vec<f32> {
        self.prefill_chunked_inner(ids, pos0, true)
    }

    /// Chunked prefill for the state only: the same KV/conv writes as
    /// [`Self::prefill_chunked`], but the final chunk skips the output mix, the
    /// lm_head GEMV, the vocab-wide logits buffer and its device readback, so a
    /// caller that discards the logits pays none of it.
    ///
    /// # Panics
    /// On a start position above `i64::MAX`, on a span past the KV arenas and on
    /// a runner without EXL3 weights — the same preconditions as
    /// [`Self::prefill_chunked`].
    pub fn prefill_chunked_state_only(&mut self, ids: &[u32], pos: usize) {
        let pos0 = i64::try_from(pos).expect("prefill start position fits i64");
        let _ = self.prefill_chunked_inner(ids, pos0, false);
    }

    /// Shared body of the two prefills: `want_logits = false` returns an empty
    /// vector and skips the output head entirely.
    pub(super) fn prefill_chunked_inner(&mut self, ids: &[u32], pos0: i64, want_logits: bool) -> Vec<f32> {
        // An enqueued-but-unwaited decode step must not race a new prefill.
        self.set_queued(i64::MIN);
        self.set_marshaled(i64::MIN);
        self.check_ctx_span(pos0, ids.len() as i64, "prefill");
        assert!(!self.exl3_w.is_empty(),
            "prefill_chunked needs an EXL3 (SAGE-REXL3) checkpoint; \
             this runner was loaded from GGUF, which only supports step()");
        let configured_cmax = std::env::var("INKWELL_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(1024).clamp(1, 1024);
        // Size the arena to the prompt actually being encoded.  Long configured
        // chunks are useful for p512+, but they made a 63-token prompt allocate
        // the same 512-row arena and then evict decode expert caches for no
        // benefit.  The final short chunk already runs correctly in a larger
        // arena, and a one-chunk short prompt runs correctly in an exact-size
        // arena; every row count is handled by the CUDA kernels.
        let cmax = configured_cmax.min(ids.len()).max(1);
        let need = PfArena::layout(cmax).1;
        let stream_experts = pf_stream_experts_enabled();
        let micro = pf_micro_enabled();
        let micro_batch = std::env::var("INKWELL_PF_MICRO_BATCH").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(32).clamp(1, 128);
        let stage_max = if stream_experts {
            if micro {
                pf_micro_slot_bytes(self, micro_batch)
            } else {
                self.moe_args_exl3.iter()
                    .filter(|m| !m.on_dev && m.expert_host_base != 0)
                    .map(|m| m.expert_total).max().unwrap_or(0)
            }
        } else { 0 };
        let stage_depth = std::env::var("INKWELL_PF_DEPTH").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).clamp(1, 8);
        let stage_borrows = if micro && stage_max > 0 { pf_stage_borrows(self, stage_max, stage_depth) } else { Vec::new() };
        let allocated_stage_bytes = stage_max.saturating_mul(stage_depth.saturating_sub(stage_borrows.len().min(stage_depth)));
        // Reuse the largest decode expert-cache arena while encoding. The
        // direct driver reads expert weights from their resident/pinned source
        // instead of those caches; cache metadata is invalidated before decode.
        let borrow = if stage_max == 0 {
            self.moe_args_exl3.iter()
                .filter_map(|m| m.cache.as_ref().map(|c| (m.layer, c.buf.dev_ptr().cast::<u8>(), c.buf.len * 4)))
                .filter(|&(_, _, bytes)| bytes >= need)
                .max_by_key(|&(_, _, bytes)| bytes)
        } else { None };
        let mut released_caches: Vec<(i32, usize)> = Vec::new();
        let (mut a, borrowed_layer) = if let Some((layer, base, _)) = borrow {
            (PfArena::borrowed(cmax, base), Some(layer))
        } else {
            let mut candidates: Vec<(i32, usize)> = self.moe_args_exl3.iter()
                .filter(|m| !stage_borrows.iter().any(|&(layer, _, _)| layer == m.layer))
                .filter_map(|m| m.cache.as_ref().map(|c| (m.layer, c.buf.len * 4)))
                .collect();
            candidates.sort_by_key(|&(_, bytes)| std::cmp::Reverse(bytes));
            let n_cand = candidates.len();
            let total: usize = candidates.iter().map(|&(_, bytes)| bytes).sum();
            let required = need.saturating_add(allocated_stage_bytes).saturating_add(8 << 20);
            let (free_vram, _) = inkwell_cuda::mem_info();
            let fits_free = (free_vram as usize) >= required;
            if !fits_free && (stage_max > 0 || total >= need) {
                // Old behaviour released every cache whenever the expert stage
                // was in play; that wiped the whole decode cache for a few
                // hundred MiB. Free only what the arena and stage need — and
                // only when free VRAM cannot already hold them.
                let target = if pf_keep_cache_enabled() {
                    need.saturating_add(allocated_stage_bytes)
                } else if stage_max == 0 {
                    need
                } else {
                    usize::MAX
                };
                let mut have = 0usize;
                for (layer, bytes) in candidates {
                    if have >= target { break; }
                    if let Some(m) = self.moe_args_exl3.iter_mut().find(|m| m.layer == layer) {
                        if let Some(c) = &mut m.cache {
                            let old = std::mem::replace(&mut c.buf, inkwell_cuda::DevBuf::new_bytes(8));
                            drop(old);
                            released_caches.push((layer, bytes));
                            have += bytes;
                        }
                    }
                }
                vlog!("prefill arena: released {} of {} caches, {} MiB (need {} MiB, free {} MiB)",
                    released_caches.len(), n_cand, have >> 20, target >> 20, free_vram >> 20);
            }
            (PfArena::new(cmax), None)
        };
        let mut expert_stage = if !micro && stage_max > 0 { PfExpertStage::new(stage_max) } else { None };
        let mut micro_stage = if micro && stage_max > 0 { PfMicroStage::new(stage_max, micro_batch, &stage_borrows, stage_depth) } else { None };
        if !stage_borrows.is_empty() && micro_stage.is_some() {
            vlog!("prefill experts: borrowed staging cache {}", stage_borrows.iter().take(stage_depth).map(|&(l, _, _)| format!("L{l}")).collect::<Vec<_>>().join(","));
        }
        if stage_max > 0 && expert_stage.is_none() && micro_stage.is_none() {
            vlog!("prefill experts: stage allocation {} MiB failed; using direct expert memory", stage_max >> 20);
        }
        if pf_exact_attn_enabled() {
            a.exact_attn_ws = Some(inkwell_cuda::DevBuf::new(24 * self.max_ctx as usize));
        }
        vlog!("prefill arena: {} MiB chunk={cmax}{}", a.bytes >> 20,
            borrowed_layer.map_or(String::new(), |l| format!(" borrowed=L{l}")));
        let mut pos = pos0;
        let mut out_logits = Vec::new();
        let plan = VisitPlan::new(&self.cfg);
        debug_assert_eq!(plan.len(), self.visits.len(), "visit plan and KV slots agree");
        let seq: Vec<usize> = plan.layers().collect();
        let host_positions: Vec<usize> = seq.iter().enumerate()
            .filter_map(|(pos, &il)| pf_host_experts(self, il).map(|_| pos))
            .collect();
        // See the `host_ids_keep` push inside the loop.
        let mut host_ids_keep: Vec<Vec<i32>> = Vec::new();
        for chunk in ids.chunks(cmax) {
            let c = chunk.len();
            a.c = c;
            let host_ids: Vec<i32> = chunk.iter().map(|&x| x as i32).collect();
            // The async HtoD below reads these bytes long after this iteration
            // ends, and the stream is only drained after the whole chunk loop:
            // keep them alive until then (4 B/token).
            host_ids_keep.push(host_ids);
            let host_ids = host_ids_keep.last().expect("just pushed");
            unsafe {
                inkwell_cuda::memcpy_h2d_async(a.ptr("tokids").cast(), host_ids.as_ptr().cast(), c*4);
                let embd_dev: *const u8 = if self.embd_dev.is_null() { self.embd_src.0 } else { self.embd_dev.cast() };
                inkwell_cuda::pf_embed_async(embd_dev.cast(), a.ptr("tokids").cast(), a.ptr("cur"), c as i32, 2304, self.embd_src.2 as i64);
                inkwell_cuda::pf_rmsnorm_async(a.ptr("cur"), tdata(self.tok_norm).cast_const(), c as i32, 2304, 1e-6);
            }
            let mut blocks: Vec<usize> = Vec::new();
            let mut vi = 0usize;
            let mut staged_pos = vec![None; seq.len()];
            let mut seq_pos = 0usize;
            let mut prep_idx = 0usize;
            if !micro {
                if let Some(st) = expert_stage.as_mut() {
                    if let Some(&hp) = host_positions.first() {
                        if let Some(bi) = pf_prepare_experts(self, st, seq[hp]) {
                            staged_pos[hp] = Some(bi);
                        }
                        prep_idx = 1;
                    }
                }
            }
            for il in plan.prelude() {
                let (md, next_host) = pf_stage_next(self, expert_stage.as_mut(), &mut staged_pos,
                    &mut prep_idx, &host_positions, &seq, seq_pos, micro);
                self.pf_layer(&a, il, il, self.visits[vi].1, 0, &mut blocks, "cur", false, pos, md, micro_stage.as_mut(), next_host);
                vi += 1;
                seq_pos += 1;
            }
            pf_copy(a.ptr("prelude"), a.ptr("cur"), c*2304*4);
            let prelude_blocks = blocks.clone();
            for pass in 0..plan.passes {
                if pass > 0 {
                    // The loop message bank is the layer-12 residual checkpoint of the
                    // previous pass; bank_out is that pass's final loop output.
                    pf_copy(a.ptr("bank"), a.ptr("blk2"), c*2304*4);
                    pf_copy(a.ptr("bankout"), a.ptr("cur"), c*2304*4);
                    pf_copy(a.ptr("cur"), a.ptr("prelude"), c*2304*4);
                    blocks = prelude_blocks.clone();
                }
                for ip in plan.loop_region() {
                    let (md, next_host) = pf_stage_next(self, expert_stage.as_mut(), &mut staged_pos,
                        &mut prep_idx, &host_positions, &seq, seq_pos, micro);
                    self.pf_layer(&a, ip, ip, self.visits[vi].1, pass, &mut blocks, "cur", pass > 0, pos, md, micro_stage.as_mut(), next_host);
                    vi += 1;
                    seq_pos += 1;
                }
            }
            for il in plan.tail() {
                let (md, next_host) = pf_stage_next(self, expert_stage.as_mut(), &mut staged_pos,
                    &mut prep_idx, &host_positions, &seq, seq_pos, micro);
                self.pf_layer(&a, il, il, self.visits[vi].1, 0, &mut blocks, "cur", false, pos, md, micro_stage.as_mut(), next_host);
                vi += 1;
                seq_pos += 1;
            }
            debug_assert_eq!(vi, self.visits.len(), "prefill drove every layer visit");
            // final mix + norm; compute lm_head only for the last row of the final chunk.
            let is_last_chunk = pos + c as i64 == pos0 + ids.len() as i64;
            if is_last_chunk && want_logits {
            let (states, ns) = pf_mix_stack(&a, &blocks, a.ptr("cur").cast_const());
            self.pf_mix_run(&states[..ns], self.output_res_query, a.ptr("head"), c, 1);
            self.pf_norm(a.ptr("head"), self.output_norm, c, 2304);
            let last = unsafe { a.ptr("head").add((c-1)*2304) };
            if let Some(oi) = self.output_exl3 {
                let e = &*self.exl3_w[oi];
                unsafe {
                    inkwell_cuda::exl3_gemv_async(e.trel.dev_ptr().cast_const(), e.suh.dev_ptr().cast_const(),
                        e.svh.dev_ptr().cast_const(), last.cast_const(), a.ptr("logits"), e.k, e.n, e.ka, e.halfk,
                        e.scratch.dev_ptr().cast());
                }
                let mut logits = vec![0f32; self.cfg.vocab_unpadded as usize];
                if self.cfg.softcap != 0.0 {
                    unsafe { inkwell_cuda::pf_softcap_async(a.ptr("logits"), logits.len() as i32, self.cfg.softcap) };
                }
                unsafe { inkwell_cuda::memcpy_d2h_sync(logits.as_mut_ptr().cast(), a.ptr("logits").cast_const().cast(), logits.len()*4) };
                out_logits = logits;
            }
            }
            pos += c as i64;
        }
        inkwell_cuda::DevBuf::sync();
        let mut pf_cache_layers: Vec<i32> = micro_stage.as_ref().map_or_else(Vec::new, |st| {
            st.cache_use.iter().enumerate().filter_map(|(il, cu)| {
                cu.as_ref().filter(|cu| cu.used).map(|_| il as i32)
            }).collect()
        });
        if let Some(st) = micro_stage.as_ref() {
            for &layer in &st.borrowed_layers {
                if !pf_cache_layers.contains(&layer) { pf_cache_layers.push(layer); }
            }
        }
        for layer in &pf_cache_layers {
            if let Some(m) = self.moe_args_exl3.iter_mut().find(|m| m.layer == *layer) {
                if let Some(c) = &mut m.cache {
                    let bytes = c.buf.len * 4;
                    pf_reset_cache_metadata(c, bytes);
                }
            }
        }
        if !pf_cache_layers.is_empty() {
            vlog!("prefill experts: cache-resident scratch used on {} layers; metadata invalidated, allocations kept", pf_cache_layers.len());
        }
        if let Some(st) = micro_stage.as_ref() {
            vlog!("prefill experts: H2D {} MiB, cache hits {} MiB, unrouted skipped {} MiB",
                st.copy_bytes >> 20, st.cache_hit_bytes >> 20, st.skipped_bytes >> 20);
        }
        if let Some(layer) = borrowed_layer {
            if let Some(m) = self.moe_args_exl3.iter_mut().find(|m| m.layer == layer) {
                if let Some(c) = &mut m.cache {
                    let bytes = c.buf.len * 4;
                    pf_reset_cache_metadata(c, bytes);
                }
            }
            vlog!("prefill arena: invalidated borrowed cache L{layer}");
        }
        if !released_caches.is_empty() {
            drop(a);
            drop(expert_stage);
            for (layer, bytes) in released_caches {
                if let Some(m) = self.moe_args_exl3.iter_mut().find(|m| m.layer == layer) {
                    if let Some(c) = &mut m.cache {
                        let old = std::mem::replace(&mut c.buf, inkwell_cuda::DevBuf::new_bytes(bytes));
                        drop(old);
                        pf_reset_cache_metadata(c, bytes);
                    }
                }
                vlog!("prefill arena: restored released cache L{layer}");
            }
        }
        out_logits
    }
}
