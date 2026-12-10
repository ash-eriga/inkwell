//! Weight loading (GGUF and safetensors) plus the pin/copy helpers it uses.

use super::*;
use super::{
    kv::{build_kv_arenas, estimate_kv_bytes, KvArenas, KvElem, KvQ},
    prefill::pf_pinned_pool,
    vram::{
        plan_dynamic_cache_mb, plan_dynamic_expert_placement, process_vram_bytes,
        VRAM_6GB_PROFILE_MAX_BYTES,
    },
};


mod madv {
    use std::ffi::c_void;
    unsafe extern "C" {
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }
    /// Drop a file-mapped range from the page cache (keeps the pinned copy only).
    pub unsafe fn dontneed(addr: *const u8, len: usize) {
        let a = addr as usize & !4095;
        let end = (addr as usize + len + 4095) & !4095;
        unsafe { madvise(a as *mut c_void, end - a, 4 /* MADV_DONTNEED */); }
    }
}


/// Rows of the padded embedding table in the shipped gguf checkpoint
/// (`token_embd`): the fallback when the file does not say (it always does).
pub(super) const GGUF_EMBD_ROWS: usize = 201_024;

/// Row count of the embedding table tensor `ti`, i.e. its second ggml dim.
///
/// The row stride is `nbytes / rows`, so the value has to come from the tensor
/// itself: assuming the shipped checkpoint's 201_024 rows mis-strides every row
/// of any other table and reads past the end of the last one. Falls back to the
/// shipped constant when the metadata is missing or does not divide evenly.
pub(super) fn embd_rows_of(ti: &inkwell_gguf::TensorInfo) -> usize {
    let nbytes = ti.nbytes as usize;
    ti.dims
        .get(1)
        .and_then(|&n| usize::try_from(n).ok())
        .filter(|&n| n > 0 && nbytes % n == 0)
        .unwrap_or(GGUF_EMBD_ROWS)
}

pub(super) fn warm_file_pages(addr: *const u8, len: usize) {
    if len == 0 { return; }
    for off in (0..len).step_by(4096) {
        unsafe { std::ptr::read_volatile(addr.add(off)) };
    }
    unsafe { std::ptr::read_volatile(addr.add(len - 1)) };
}

/// tensor dims (ne0..) of a gguf tensor
pub(super) fn gguf_dims(t: &inkwell_gguf::TensorInfo) -> Vec<i64> {
    t.dims.iter().map(|d| *d as i64).collect()
}

pub(super) const CTRL_NAMES: [&str; 4] = ["q", "k", "v", "ffn"];


/// One memcpy segment: src/dst as usize so copy plans are `Send`.
#[derive(Debug)]
pub(super) struct CopySeg {
    src: usize,
    dst: usize,
    len: usize,
}

/// `INKWELL_PIN_COPY_THREADS`, clamped to `1..=hi`.
///
/// The loader spawns exactly this many threads per pinned expert layer, so an
/// unbounded env value (a typo'd 100000) is a thread bomb, not a speedup.
pub(super) fn clamp_pin_copy_threads(req: Option<usize>, hi: usize) -> usize {
    req.unwrap_or(1).clamp(1, hi.max(1))
}

/// Pinned expert-copy worker count: `INKWELL_PIN_COPY_THREADS` (default 1)
/// clamped to at least 8 and at most the machine's parallelism.
pub(super) fn pin_copy_threads() -> usize {
    static NTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *NTH.get_or_init(|| {
        let hi = std::thread::available_parallelism().map_or(8, usize::from).max(8);
        let req = std::env::var("INKWELL_PIN_COPY_THREADS").ok()
            .and_then(|v| v.parse::<usize>().ok());
        clamp_pin_copy_threads(req, hi)
    })
}

/// Copy disjoint segments with `nth` workers and drop source PTEs as in the
/// original loader. `INKWELL_NO_PARCOPY=1` forces serial copying.
pub(super) fn par_memcpy_abs(segs: &[CopySeg], nth: usize) {
    let one = |seg: &CopySeg| {
        unsafe {
            std::ptr::copy_nonoverlapping(seg.src as *const u8, seg.dst as *mut u8, seg.len);
            madv::dontneed(seg.src as *const u8, seg.len);
        }
    };
    if std::env::var_os("INKWELL_NO_PARCOPY").is_some() || nth < 2 || segs.len() < 8 {
        for seg in segs { one(seg); }
        return;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..nth {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= segs.len() { break; }
                one(&segs[i]);
            });
        }
    });
}

pub(super) struct PinJob {
    rx: std::sync::mpsc::Receiver<(usize, usize)>,
    handle: std::thread::JoinHandle<inkwell_cuda::PinnedBuf>,
}

pub(super) struct ExpertLoad {
    il: usize,
    descs: Vec<u64>,
    on_dev: bool,
    max_slot: usize,
    total: usize,
    host_base: usize,
    dev_base: usize,
    pin: Option<PinJob>,
}

/// Allocate a pinned expert layer and copy it in the background. Allocation
/// coordinates are sent back as soon as `cudaHostAlloc` returns; the copy keeps
/// overlapping subsequent device-resident expert uploads and CUDA setup.
pub(super) fn spawn_pin_job(mut segs: Vec<CopySeg>, total: usize) -> PinJob {
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::Builder::new()
        .name(format!("inkwell-pinload-{total}"))
        .spawn(move || {
            let pb = inkwell_cuda::host_alloc_mapped(total);
            tx.send((pb.host as usize, pb.dev as usize)).expect("pinload channel");
            let base = pb.host as usize;
            for seg in &mut segs { seg.dst += base; }
            par_memcpy_abs(&segs, pin_copy_threads());
            pb
        })
        .expect("spawn pinned expert loader");
    PinJob { rx, handle }
}

/// bf16 bytes -> f32 bytes; `T`: transpose first (HF `[in,out]` -> ggml `[in,out]` col-major).
///
/// Widens one source row at a time through [`bf16_to_f32_into`] (so the AVX2
/// path applies) into a reused line buffer and scatters it transposed into the
/// returned buffer — two allocations, versus three for widen-all/transpose/copy.
pub(super) fn bf16_to_f32_t(d: &[u8], shape: &[u64]) -> Vec<u8> {
    let (r, c) = (shape[0] as usize, shape[1] as usize);
    let mut out = vec![0u8; r * c * 4];
    let mut line = vec![0u8; c * 4];
    for a in 0..r {
        let start = a * c * 2;
        if start >= d.len() { break; }
        let end = (start + c * 2).min(d.len());
        let pairs = (end - start) / 2;
        bf16_to_f32_into(&d[start..start + pairs * 2], &mut line[..pairs * 4]);
        // A short input leaves the tail zero, as the old widen-everything loop
        // did; the normal exact-length tensor skips this fill.
        if pairs < c { line[pairs * 4..].fill(0); }
        // A[r][c] row-major -> B[c][r] row-major = ggml dims [r,c] col-major
        for b in 0..c {
            let dst = (b * r + a) * 4;
            out[dst..dst + 4].copy_from_slice(&line[b * 4..b * 4 + 4]);
        }
    }
    out
}

/// BF16 bytes transposed as raw 2-byte elements, same layout as `bf16_to_f32_t`.
pub(super) fn bf16_t(d: &[u8], shape: &[u64]) -> Vec<u8> {
    let (r, c) = (shape[0] as usize, shape[1] as usize);
    let mut out = vec![0u8; d.len()];
    for a in 0..r {
        for b in 0..c {
            let src = (a * c + b) * 2;
            let dst = (b * r + a) * 2;
            out[dst..dst + 2].copy_from_slice(&d[src..src + 2]);
        }
    }
    out
}

/// bf16 bytes -> f32 bytes, into a caller-owned buffer (`out.len() >= 2 * d.len()`).
///
/// The single widening implementation: `runner` uploads bytes and `draft`
/// reinterprets its f32 slice, so both sides widen identically.
pub(crate) fn bf16_to_f32_into(d: &[u8], out: &mut [u8]) {
    assert!(out.len() >= d.len() * 2, "f32 output buffer smaller than 2x the bf16 input");
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { bf16_to_f32_avx2(d, out) };
        return;
    }
    bf16_to_f32_scalar(d, out);
}

/// bf16 bytes -> f32 bytes.
pub(super) fn bf16_to_f32(d: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; d.len() * 2];
    bf16_to_f32_into(d, &mut out);
    out
}

pub(super) fn bf16_to_f32_scalar(d: &[u8], out: &mut [u8]) {
    for (i, ch) in d.chunks_exact(2).enumerate() {
        let bits = u32::from(ch[0]) | (u32::from(ch[1]) << 8);
        out[i * 4..i * 4 + 4].copy_from_slice(&(bits << 16).to_le_bytes());
    }
}

/// Widening is an exact bit shift, so SIMD conversion is bit-identical to the
/// scalar loop while doing eight elements per iteration.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn bf16_to_f32_avx2(d: &[u8], out: &mut [u8]) {
    use core::arch::x86_64::{
        _mm_loadu_si128, _mm256_cvtepu16_epi32, _mm256_slli_epi32, _mm256_storeu_si256,
    };
    let n = d.len() / 2;
    let mut i = 0usize;
    while i + 8 <= n {
        let x = unsafe { _mm_loadu_si128(d.as_ptr().add(i * 2).cast()) };
        let wide = _mm256_cvtepu16_epi32(x);
        let shifted = _mm256_slli_epi32(wide, 16);
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(i * 4).cast(), shifted) };
        i += 8;
    }
    while i < n {
        let bits = u32::from(d[i * 2]) | (u32::from(d[i * 2 + 1]) << 8);
        out[i * 4..i * 4 + 4].copy_from_slice(&(bits << 16).to_le_bytes());
        i += 1;
    }
}

/// Tensor layout and bytes for a safetensors mul_mat weight, using the same
/// BF16-storage rule as the `densew!` loader macro.
pub(super) fn st_densew_parts(repo: &inkwell_st::StRepo, name: &str, bf16w: bool) -> (i32, Vec<i64>, Vec<u8>) {
    let ti = repo.tensor(name).unwrap_or_else(|| panic!("missing {name}"));
    let mut dims: Vec<i64> = ti.shape.iter().rev().map(|&d| d as i64).collect();
    dims.retain(|&d| d != 1);
    let keep_bf16 = bf16w && ti.dtype == "BF16" && (name.contains(".controllers.")
        || name.ends_with("mlp.gate.weight") || name.ends_with("attn.attn_sink_proj.weight")
        || name.ends_with("sconv.weight_proj"));
    let bytes = if keep_bf16 {
        repo.data(name).unwrap_or_else(|| panic!("missing data {name}")).to_vec()
    } else if ti.dtype == "BF16" {
        bf16_to_f32(repo.data(name).unwrap_or_else(|| panic!("missing data {name}")))
    } else {
        assert_eq!(ti.dtype, "F32");
        repo.data(name).unwrap_or_else(|| panic!("missing data {name}")).to_vec()
    };
    ((if keep_bf16 { BF16 } else { F32 }), dims, bytes)
}


/// Output-row index of a member's first row inside the concatenated
/// `proj0_cat` weight.
///
/// `boff` is the member's byte offset in the cat matrix, `n` its byte size and
/// `rows` its number of output rows. `n / rows` is the member's row stride in
/// bytes, so the quotient is exactly the number of output rows that precede it
/// — provided the stride divides `n`, which holds because every member has 2304
/// input columns and `n = rows * blocks_per_row * block_bytes`, so `n / rows` is
/// integral (no truncation) for every ggml quantized type.
///
/// `attn`/`verify` turn the returned row index into a byte offset into the F32
/// `mul_mat` output with `* 4` (see `t::view1`'s byte-offset semantics).
pub(super) fn proj0_row_off(boff: usize, n: usize, rows: i64) -> i64 {
    let rows = usize::try_from(rows).expect("proj member rows");
    assert!(rows > 0, "proj member has no rows");
    assert_eq!(n % rows, 0, "member bytes {n} are not a whole number of {rows}-row strides");
    i64::try_from(boff / (n / rows)).expect("proj row offset fits i64")
}

/// Host copy of a tensor's bytes.
pub(super) fn host_bytes(src: Ptr) -> Vec<u8> {
    let n = t::nbytes(src);
    let mut v = vec![0u8; n];
    unsafe { t::get(src, v.as_mut_ptr(), 0, n) };
    v
}

/// Append one same-type concat tensor to `dev_buf` and fill it from `parts`,
/// the way the loaders fuse `{attn_q, attn_gate, attn_rel}` and
/// `{ctrl_gain, ctrl_forget}` into a single GEMV.
///
/// Returns the tensor, each part's `(byte offset, byte length)` inside it, and
/// the advanced device offset. Members must share `ty` and their row counts
/// must add up to `ne[1]`; the ggml type's block layout makes row offsets
/// integral (see [`proj0_row_off`]).
pub(super) fn concat_fuse(rt: &Rt, dev_buf: &Buf, off_dev: usize, ty: i32, ne: [i64; 2], parts: &[&[u8]])
    -> (Ptr, Vec<(usize, usize)>, usize) {
    let cat = t::new(rt.ctx(), ty, &ne);
    let o = (off_dev + 127) & !127;
    dev_buf.assign(cat, o);
    let mut offs = Vec::with_capacity(parts.len());
    let mut boff = 0usize;
    for p in parts {
        unsafe { t::set(cat, p.as_ptr(), boff, p.len()) };
        offs.push((boff, p.len()));
        boff += p.len();
    }
    let total = t::nbytes(cat);
    assert_eq!(boff, total, "concat members total {boff} B, tensor holds {total} B");
    (cat, offs, o + total)
}

/// Two-backend (CUDA, CPU) scheduler over the caller's buffers with 32k graph
/// nodes — the shape both loaders build.
pub(super) fn make_sched(cuda: Ptr, cpu: Ptr, buft_dev: Ptr, buft_cpu: Ptr) -> Ptr {
    Ptr(unsafe {
        let mut bs = [cuda.0, cpu.0];
        let mut bufts = [buft_dev.0, buft_cpu.0];
        inkwell_ggml::ink_sched_new(bs.as_mut_ptr(), bufts.as_mut_ptr(), 2, 32768)
    })
}

/// Both sink+relbias fusions need BF16 weights and exactly `n_rel` bias lanes;
/// anything else has to fall back to the two separate ops.
pub(super) fn sink_relbias_fusable(sink_w: Ptr, rel_w: Ptr, n_rel: i64) -> bool {
    unsafe {
        inkwell_ggml::ink_tensor_type(sink_w.0) == BF16
            && inkwell_ggml::ink_tensor_type(rel_w.0) == BF16
            && inkwell_ggml::ink_tensor_ne(rel_w.0, 0) == n_rel
    }
}

/// Reject a config the kernels cannot run.
///
/// The loaders build fixed-shape arenas and every sliding-window layer divides
/// by `swa` (`swa_kv_idx`), so an out-of-range field (notably `swa == 0`) must
/// fail here with the field name instead of dividing by zero mid-decode.
///
/// # Panics
/// When `cfg.validate()` rejects the config.
pub(super) fn check_config(cfg: &InklingConfig) {
    if let Err(e) = cfg.validate() {
        panic!("invalid InklingConfig: {e}; refusing to load a runner that would divide by swa/rel_extent");
    }
}


impl Runner {
    /// Load the model: tensors → device buffer (dense) / pinned host (experts).
    ///
    /// # Panics
    /// On missing tensors or alloc failure.
    #[must_use]
    pub fn load(gg: &GgufFile, cfg: &InklingConfig, max_ctx: i64) -> Self {
        check_config(cfg);
        let rt = Rt::cuda();
        let cpu = Ptr(unsafe { inkwell_ggml::ink_backend_cpu(4) });
        // Reuse the backend `Rt` owns and frees: a second `ink_backend_cuda(0)`
        // handle is never released by `Rt::drop`, so it leaks a whole backend.
        let cuda = rt.backend();
        let buft_dev = rt.device_buft();
        let buft_cpu = Ptr(unsafe { inkwell_ggml::ink_cpu_buft() });
        let sched = make_sched(cuda, cpu, buft_dev, buft_cpu);

        // classify + create tensors
        let mut dev_bytes = 0usize;
        let mut plan: Vec<(&String, &inkwell_gguf::TensorInfo, bool, bool)> = Vec::new();
        for (name, ti) in &gg.tensors {
            let expert = name.contains("exps") && !name.contains("probs") && !name.contains("scale");
            // keep quantized (IQ2_XXS): embd handled host-side, output via mmvq
            let host_only = name == "token_embd.weight";
            if !expert && !host_only { dev_bytes += ti.nbytes as usize + 256; }
            plan.push((name, ti, expert, host_only));
        }
        dev_bytes += 240 << 20; // headroom for materialized views (padded rel_bias)
        let dev_buf = rt.buf(buft_dev, dev_bytes);
        // mark as a weight buffer: the scheduler runs matmuls on the backend
        // where the weights live (experts -> PCIe/pinned, like upstream -ncmoe)
        unsafe { inkwell_ggml::ink_buf_set_usage(dev_buf.ptr().0, 1) }; // USAGE_WEIGHTS
        let mut off_dev = 0usize;
        let mut w = HashMap::new();
        let mut pinned: Vec<inkwell_cuda::PinnedBuf> = Vec::new();
        // layer → (gu pinned idx, dn pinned idx, gu stride, dn stride)
        let mut moe_w: HashMap<usize, (usize, usize, usize, usize)> = HashMap::new();
        let mut embd_src: (*const u8, i32, usize) = (std::ptr::null(), 0, 0);
        let mut embd_rows = GGUF_EMBD_ROWS;
        let embd_dev = std::ptr::null_mut();
        for (name, ti, expert, host_only) in plan {
            if host_only {
                let src = unsafe { gg.mmap.as_ptr().add(gg.data_start as usize + ti.offset as usize) };
                embd_rows = embd_rows_of(ti);
                embd_src = (src, ti.ggml_type as i32, ti.nbytes as usize / embd_rows);
                continue;
            }
            if expert {
                
                // copy into cudaHostAlloc'd pinned+mapped memory (file-backed
                // mmap cannot be registered — verified)
                let pb = inkwell_cuda::host_alloc_mapped(ti.nbytes as usize);
                let src = unsafe { gg.mmap.as_ptr().add(gg.data_start as usize + ti.offset as usize) };
                unsafe { std::ptr::copy_nonoverlapping(src, pb.host, ti.nbytes as usize) };
                // free the duplicated range: the pinned copy is the only one needed
                unsafe { madv::dontneed(src, ti.nbytes as usize) };
                let layer: usize = name.split('.').nth(1).expect("blk.N").parse().expect("layer idx");
                let idx = pinned.len();
                pinned.push(pb);
                let e = moe_w.entry(layer).or_insert((usize::MAX, usize::MAX, 0, 0));
                let stride = ti.nbytes as usize / 128;
                if name.contains("gate_up") { e.0 = idx; e.2 = stride; } else { e.1 = idx; e.3 = stride; }
                continue;
            }
            let tensor = t::new(rt.ctx(), ti.ggml_type as i32, &gguf_dims(ti));
            let o = (off_dev + 127) & !127;
            dev_buf.assign(tensor, o);
            let src = unsafe { gg.mmap.as_ptr().add(gg.data_start as usize + ti.offset as usize) };
            unsafe { t::set(tensor, src, 0, ti.nbytes as usize) };
            off_dev = o + t::nbytes(tensor);
            w.insert(name.clone(), tensor);
        }

        let (f1,_) = inkwell_cuda::mem_info();
        vlog!("MEM after weights: {f1}");
        // the dequantized embedding row lives on the device: a CPU tensor here
        // forced a backend split per step, which blocks CUDA-graph capture.
        let embd_row = t::new(rt.ctx(), F32, &[2304, 1, 1, 1]);
        // Advance `off_dev` past the row: the later `attn_rel_bias_pad` and
        // `proj0_cat` assignments align from `off_dev`, so a missing advance
        // (a) aliases the row they overwrite and (b) writes past dev_bytes.
        { let o = (off_dev + 127) & !127; dev_buf.assign(embd_row, o); off_dev = o + t::nbytes(embd_row); }
        unsafe { inkwell_ggml::ink_sched_set_tensor_backend(sched.0, embd_row.0, cuda.0) };

        let get = |n: &str| -> Ptr {
            *w.get(n).unwrap_or_else(|| panic!("missing {n}"))
        };
        let opt = |n: &str| -> Option<Ptr> { w.get(n).copied() };

        let mut moe_args: Vec<Box<crate::moe::MoeArgs>> = Vec::new();
        let mut moe_pos: HashMap<usize, usize> = HashMap::new();
        // VRAM LRU expert cache: size from free VRAM after dense weights.
        let (vfree, _vtotal) = inkwell_cuda::mem_info();
        let budget = vfree.saturating_sub(1500 << 20); // fill free VRAM; headroom covers dev_buf (~840 MiB) + margin
        let budget_per_layer = budget / 24;
        for i in 0..24usize {
            let Some(&(gi, di, gs, ds)) = moe_w.get(&i) else { continue };
            let gu_ti = gg.tensors.get(&format!("blk.{i}.ffn_gate_up_exps.weight")).expect("gu ti");
            let dn_ti = gg.tensors.get(&format!("blk.{i}.ffn_down_exps.weight")).expect("dn ti");
            moe_pos.insert(i, moe_args.len());
            let k = (budget_per_layer / (gs + ds)).min(128);
            let caches = (k > 0).then(|| {
                std::sync::Mutex::new(Some((
                    crate::moe::Cache::new(k, gs),
                    crate::moe::Cache::new(k, ds),
                )))
            }).unwrap_or_else(|| std::sync::Mutex::new(None));
            if i == 0 { vlog!("VRAM cache: vfree={vfree} k={k} experts/layer ({:.1} MiB/layer)", k as f64 * (gs + ds) as f64 / 1e6); }
            moe_args.push(Box::new(crate::moe::MoeArgs {
                gu_w: pinned[gi].dev, gu_stride: gs, gu_type: gu_ti.ggml_type as i32,
                dn_w: pinned[di].dev, dn_stride: ds, dn_type: dn_ti.ggml_type as i32,
                has_sgu: gg.tensors.contains_key(&format!("blk.{i}.ffn_gate_up_exps.scale")),
                has_sdn: gg.tensors.contains_key(&format!("blk.{i}.ffn_down_exps.scale")),
                gu_host: pinned[gi].host, dn_host: pinned[di].host,
                caches,
            }));
        }

        let mut layers = Vec::with_capacity(24);
        for i in 0..24usize {
            let p = |s: &str| format!("blk.{i}.{s}.weight");
            let pb = |s: &str| format!("blk.{i}.{s}.bias");
            let loop_p = |s: &str| format!("blk.{i}.loop_{s}.weight");
            let mut l = L {
                attn_norm: opt(&p("attn_norm")),
                attn_q_inp_norm: opt(&p("attn_q_inp_norm")),
                attn_k_inp_norm: opt(&p("attn_k_inp_norm")),
                attn_v_inp_norm: opt(&p("attn_v_inp_norm")),
                attn_res_query: opt(&p("attn_res_query")),
                ffn_res_query: opt(&p("ffn_res_query")),
                wq: opt(&p("attn_q")),
                wk: opt(&p("attn_k")),
                wv: opt(&p("attn_v")),
                wo: opt(&p("attn_output")),
                attn_rel: opt(&p("attn_rel")),
                // The only rel-bias form the kernels read: the base weight with
                // a zero column appended, materialised once here. `Some` iff the
                // gguf has `attn_rel_bias`, which every consumer relies on.
                attn_rel_bias_pad: opt(&p("attn_rel_bias")).map(|b| {
                    // pad(b, 0,1,0,0) materialized once: appends a zero column [n0, n1+1]
                    let n0 = t::ne(b, 0) as usize;
                    let n1 = t::ne(b, 1) as usize;
                    let esz = t::nbytes(b) / (n0 * n1);
                    assert_eq!(esz, 4, "rel_bias not f32");
                    let np = t::new(rt.ctx(), F32, &[n0 as i64, n1 as i64 + 1, 1, 1]);
                    let o = (off_dev + 127) & !127;
                    dev_buf.assign(np, o);
                    let mut src = vec![0u8; n0 * n1 * esz];
                    let mut dst = vec![0u8; n0 * (n1 + 1) * esz];
                    unsafe { t::get(b, src.as_mut_ptr(), 0, src.len()) };
                    dst[..n0 * n1 * esz].copy_from_slice(&src);
                    unsafe { t::set(np, dst.as_ptr(), 0, dst.len()) };
                    off_dev = o + t::nbytes(np);
                    np
                }),
                attn_rel_clip: opt(&p("attn_rel_clip")),
                attn_q_clip: opt(&p("attn_q_clip")),
                attn_sink_proj: opt(&p("attn_sink_proj")),
                wqkv_gate: opt(&p("attn_gate")),
                attn_k_conv: opt(&p("attn_k_conv")),
                attn_v_conv: opt(&p("attn_v_conv")),
                attn_post_conv: opt(&p("attn_post_conv")),
                ffn_post_conv: opt(&p("ffn_post_conv")),
                attn_k_conv_proj: opt(&p("attn_k_conv_proj")),
                attn_v_conv_proj: opt(&p("attn_v_conv_proj")),
                ffn_norm: opt(&p("ffn_norm")),
                ffn_gate_inp: opt(&p("ffn_gate_inp")),
                ffn_exp_probs_b: opt(&pb("exp_probs_b")),
                moe: moe_pos.get(&i).copied(),
                gate_up_scale: opt(&format!("blk.{i}.ffn_gate_up_exps.scale")),
                down_scale: opt(&format!("blk.{i}.ffn_down_exps.scale")),
                msg_query: opt(&p("loop_msg_query")),
                ..Default::default()
            };
            for (c, cn) in CTRL_NAMES.iter().enumerate() {
                l.ctrl_down[c] = opt(&loop_p(&format!("{cn}_ctrl_down")));
                l.ctrl_gain[c] = opt(&loop_p(&format!("{cn}_ctrl_gain")));
                l.ctrl_forget[c] = opt(&loop_p(&format!("{cn}_ctrl_forget")));
            }
            // concat same-type {attn_q, attn_gate, attn_rel} -> one GEMV on inputs[0]
            {
                const MEMBERS: [(&str, i64); 3] =
                    [("attn_q", 3072), ("attn_gate", 3072), ("attn_rel", 384)];
                let tys: Vec<u32> = MEMBERS
                    .iter()
                    .map(|(n, _)| gg.tensors.get(&p(n)).map(|ti| ti.ggml_type).unwrap_or(u32::MAX))
                    .collect();
                let mut by_ty: HashMap<u32, Vec<usize>> = HashMap::new();
                for (mi, &ty) in tys.iter().enumerate() {
                    by_ty.entry(ty).or_default().push(mi);
                }
                l.proj0_off = [-1; 3];
                let group = by_ty
                    .values()
                    .filter(|g| g.len() >= 2)
                    .max_by_key(|g| g.iter().map(|&mi| MEMBERS[mi].1).sum::<i64>())
                    .cloned();
                if let Some(g) = group.filter(|_| std::env::var("INKWELL_NOCAT").is_err()) {
                    let total: i64 = g.iter().map(|&mi| MEMBERS[mi].1).sum();
                    let owned: Vec<Vec<u8>> = g.iter()
                        .map(|&mi| host_bytes(opt(&p(MEMBERS[mi].0)).expect("proj member")))
                        .collect();
                    let parts: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
                    let (cat, offs, next) = concat_fuse(
                        &rt, &dev_buf, off_dev, tys[g[0]] as i32, [2304, total], &parts);
                    for (&mi, &(boff, n)) in g.iter().zip(&offs) {
                        l.proj0_off[mi] = proj0_row_off(boff, n, MEMBERS[mi].1);
                    }
                    l.proj0_cat = Some(cat);
                    off_dev = next;
                }
            }
            layers.push(l);
        }

        let tok_norm = opt("token_embd_norm.weight").unwrap_or_else(|| opt("output_norm.weight").expect("tok_norm"));
        let output = get("output.weight");
        let out_head = {
            let tinfo = gg.tensors.get("output.weight");
            if tinfo.map(|t| t.ggml_type as i32) == Some(23) {
                Some(unsafe {
                    (
                        {
                            // Wp array lives on device: kernel derefs Wp[slot] on GPU
                            let mut wp_dev = inkwell_cuda::DevBuf::new_bytes(8);
                            wp_dev.write_bytes(&(inkwell_ggml::ink_tensor_data(output.0) as usize).to_ne_bytes());
                            wp_dev
                        },
                        inkwell_cuda::DevBuf::new(cfg.n_embd as usize),
                        inkwell_cuda::DevBuf::new(cfg.vocab as usize),
                    )
                })
            } else {
                None
            }
        };
        let output_norm = get("output_norm.weight");
        let output_res_query = get("output_res_query.weight");

        // KV arenas + conv states per visit (one arena per visit slot)
        let swa_oracle = std::env::var_os("INKWELL_SWA_ORACLE").is_some();
        let swa_legacy_min = std::env::var_os("INKWELL_SWA_LEGACY_MIN").is_some();
        let swa = i64::from(cfg.swa);
        let KvArenas { visits, k_arena, v_arena, conv_state, kvq, kv_bytes: _ } =
            build_kv_arenas(&rt, buft_dev, cfg, max_ctx, KvElem::F32, swa_oracle);
        // Every tensor above was assigned into `dev_buf`; a layout change that
        // overran it would corrupt unrelated device memory instead of failing.
        assert!(off_dev <= dev_bytes, "dev_buf overflow: use={off_dev} alloc={dev_bytes}");
        // Last lazy device buffers: allocate them now, never inside capture.
        crate::moe::warmup_staging();

        Self {
            sched_cpu: Some((sched, cpu)),
            conv_args: std::cell::UnsafeCell::new(Vec::new()),
            conv_arg_idx: std::cell::Cell::new(0),
            userdata: UserDataArena::default(),
            cur_ctx: Ptr(std::ptr::null_mut()),
            mix_prefix: std::cell::UnsafeCell::new(None),
            dump_list: std::cell::UnsafeCell::new(Vec::new()),
            in_buf: None, in_buf_bytes: 0,
            rt, sched, dev_buf, pinned, expert_dev: Vec::new(), moe_args,
            exl3_w: Vec::new(), exl3_blk: Vec::new(), moe_args_exl3: Vec::new(), output_exl3: None,
            cfg: cfg.clone(), layers,
            embd_src, embd_rows, embd_dev, embd_row, tok_norm, output, output_norm, output_res_query,
            host_scratch: std::cell::RefCell::new(HostScratch::default()),
            msg_query_packed: Ptr(std::ptr::null_mut()), out_head,
            k_arena, v_arena, conv_state, kvq, conv_snap: Vec::new(), block_feats: None, feat_ud: std::cell::RefCell::new(Vec::new()), feat_ops: std::cell::RefCell::new(Vec::new()), max_ctx, swa, swa_oracle, swa_legacy_min, visits,
            relbias_zeroed: std::cell::Cell::new((0, 0, 0, 0)), step_gcache: None, sid: None,
        }
    }

    /// Load a SAGE-REXL3 safetensors repo (dir with `model.safetensors.index.json`).
    /// Dense tensors -> F32 ggml; attention/expert projections -> EXL3 descriptors.
    ///
    /// # Panics
    /// On missing tensors or alloc failure.
    #[must_use]
    #[expect(clippy::too_many_lines)]
    pub fn load_st(repo: &inkwell_st::StRepo, cfg: &InklingConfig, max_ctx: i64) -> Self {
        check_config(cfg);
        crate::prof::init();
        let _g_rt = crate::prof::guard("rt_cuda_init");
        let rt = Rt::cuda();
        let (vram_baseline_free, vram_total) = inkwell_cuda::mem_info();
        let is_6gb_profile = vram_total <= VRAM_6GB_PROFILE_MAX_BYTES;
        vlog!("gpu_vram: total={}MiB baseline_free={}MiB profile={}",
            vram_total >> 20, vram_baseline_free >> 20,
            if is_6gb_profile { "6gb-tuned" } else { "dynamic" });
        let cpu = Ptr(unsafe { inkwell_ggml::ink_backend_cpu(4) });
        // Reuse the backend `Rt` owns and frees (see `Runner::load`).
        let cuda = rt.backend();
        let buft_dev = rt.device_buft();
        let buft_cpu = Ptr(unsafe { inkwell_ggml::ink_cpu_buft() });
        let sched = make_sched(cuda, cpu, buft_dev, buft_cpu);

        drop(_g_rt);
        let lp = |il: usize, name: &str| format!("model.llm.layers.{il}.{name}");
        let tp = |name: &str| repo.tensor(name).unwrap_or_else(|| panic!("missing {name}"));
        let dtp = |name: &str| repo.data(name).unwrap_or_else(|| panic!("missing data {name}"));

        // ---- device byte budget: dense F32 (mul_mat weights BF16) + headroom ----
        // INKWELL_NO_BF16CTRL=1 restores F32 storage for the mul_mat-consumed
        // weights (controllers, router gate, sinks, conv projections).
        let bf16w = std::env::var_os("INKWELL_NO_BF16CTRL").is_none();
        let bf16_ok = |name: &str| bf16w && (name.contains(".controllers.")
            || name.ends_with("mlp.gate.weight") || name.ends_with("attn.attn_sink_proj.weight")
            || name.ends_with("sconv.weight_proj"));
        // The old loader reserved 160 MiB of slack. Measured occupancy after
        // the gain/forget dedup is within a few MiB of the exact tensor sum;
        // keep 8 MiB for alignment/derived tensors. INKWELL_NO_DEVBUF_TRIM=1
        // restores the old reserve.
        let devbuf_trim = std::env::var_os("INKWELL_NO_DEVBUF_TRIM").is_none();
        let dev_headroom: usize = if devbuf_trim {
            std::env::var("INKWELL_DEVBUF_HEADROOM_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(8)
        } else { 160 } << 20;
        let count_dup_gfcat = devbuf_trim
            && std::env::var_os("INKWELL_NO_GFCAT_TRIM").is_some()
            && std::env::var_os("INKWELL_NOCTRLCAT").is_none();
        let relbias_bf16 = bf16w && std::env::var_os("INKWELL_NO_SINKRELBIAS").is_none();
        let mut dev_bytes = dev_headroom;
        for (n, t) in &repo.tensors {
            let (name, ti) = (n.as_str(), &t.1);
            if name.contains(".experts.") || name.contains(".trellis") || name.contains(".suh")
                || name.contains(".svh") || name.contains(".mul1") || name == "model.llm.embed.weight"
                || name.contains("visual") { continue; }
            let rb2 = relbias_bf16 && name.ends_with("attn.rel_logits_proj.proj");
            let w = if (bf16_ok(name) || rb2) && ti.dtype == "BF16" { 2 } else { 4 };
            let bytes = (ti.elems() * w) as usize;
            dev_bytes += bytes + 256;
            if count_dup_gfcat && name.contains(".controllers.")
                && (name.ends_with("gain_weight") || name.ends_with("forget_weight")) {
                dev_bytes += bytes;
            }
        }
        let dev_buf = rt.buf(buft_dev, dev_bytes);
        // Mark as a weight buffer: the scheduler runs matmuls on the backend
        // where the weights live. (The loader used to pair this with a dead
        // 9 KiB CPU-buft buffer that no tensor was ever assigned to.)
        unsafe { inkwell_ggml::ink_buf_set_usage(dev_buf.ptr().0, 1) }; // USAGE_WEIGHTS
        let mut off_dev = 0usize;

        /// upload a dense tensor as F32 ggml tensor, dims = reversed HF shape (drop ==1 middles)
        macro_rules! dense {
            ($name:expr) => {{
                let _pg = crate::prof::guard("dense_upload");
                let ti = tp($name);
                let mut dims: Vec<i64> = ti.shape.iter().rev().map(|&d| d as i64).collect();
                dims.retain(|&d| d != 1);
                let ten = t::new(rt.ctx(), F32, &dims);
                let o = (off_dev + 127) & !127;
                dev_buf.assign(ten, o);
                let src = dtp($name);
                if ti.dtype == "BF16" {
                    let bytes = bf16_to_f32(src);
                    unsafe { t::set(ten, bytes.as_ptr(), 0, bytes.len()) };
                } else {
                    assert_eq!(ti.dtype, "F32");
                    // F32 safetensors already have the exact upload bytes;
                    // copying them into a temporary Vec first is pure startup cost.
                    unsafe { t::set(ten, src.as_ptr(), 0, src.len()) };
                }
                off_dev = o + t::nbytes(ten);
                ten
            }};
        }

        /// upload a mul_mat weight: keep the file's BF16 bytes when enabled
        /// (ggml-cuda mmvf reads BF16 src0 with identical F32 accumulation
        /// order on sm_61); widen to F32 otherwise.
        macro_rules! densew {
            ($name:expr) => {{
                let _pg = crate::prof::guard("densew_upload");
                let ti = tp($name);
                let mut dims: Vec<i64> = ti.shape.iter().rev().map(|&d| d as i64).collect();
                dims.retain(|&d| d != 1);
                let src = dtp($name);
                let keep_bf16 = bf16_ok($name) && ti.dtype == "BF16";
                let ty = if keep_bf16 { BF16 } else { F32 };
                let ten = t::new(rt.ctx(), ty, &dims);
                let o = (off_dev + 127) & !127;
                dev_buf.assign(ten, o);
                if ti.dtype == "BF16" && !keep_bf16 {
                    let bytes = bf16_to_f32(src);
                    unsafe { t::set(ten, bytes.as_ptr(), 0, bytes.len()) };
                } else {
                    if !keep_bf16 { assert_eq!(ti.dtype, "F32"); }
                    // Keep-BF16 and F32 inputs upload straight from the mmap
                    // without a host-side copy.
                    unsafe { t::set(ten, src.as_ptr(), 0, src.len()) };
                }
                off_dev = o + t::nbytes(ten);
                ten
            }};
        }

        /// build an Exl3W from `<base>.{trellis,suh,svh}` on device
        fn exl3_of(repo: &inkwell_st::StRepo, base: &str) -> Box<Exl3W> {
            let _pg = crate::prof::guard("exl3proj_upload");
            let tr = repo.tensor(&format!("{base}.trellis")).unwrap_or_else(|| panic!("{base}.trellis"));
            let (k, n) = ((tr.shape[0] * 16) as usize, (tr.shape[1] * 16) as usize);
            let k16 = tr.shape[2] as usize;
            let (ka, halfk) = (k16 / 16, k16 % 16 != 0);
            let mut trel = inkwell_cuda::DevBuf::new_bytes(tr.nbytes() as usize);
            trel.write_bytes(repo.data(&format!("{base}.trellis")).unwrap());
            let su = repo.tensor(&format!("{base}.suh")).unwrap();
            let mut suh = inkwell_cuda::DevBuf::new_bytes(su.nbytes() as usize);
            suh.write_bytes(repo.data(&format!("{base}.suh")).unwrap());
            let sv = repo.tensor(&format!("{base}.svh")).unwrap();
            let mut svh = inkwell_cuda::DevBuf::new_bytes(sv.nbytes() as usize);
            svh.write_bytes(repo.data(&format!("{base}.svh")).unwrap());
            // fused sgemv uses scratch[k + 8n .. +512) as atomic strip
            // counters: must start zeroed (kernel self-resets per launch).
            let scratch = inkwell_cuda::DevBuf::new(k + 8 * n + 512);
            scratch.zero();
            Box::new(Exl3W { trel, suh, svh, ka, halfk, k, n, scratch })
        }

        // ---- globals ----
        let mut pinned: Vec<inkwell_cuda::PinnedBuf> = Vec::new();
        let embd_bytes = dtp("model.llm.embed.weight");
        // bf16 rows of n_embd, so the row count bounds the token id
        let embd_rows_st = embd_bytes.len() / (cfg.n_embd as usize * 2);
        let (embd_src, embd_dev): ((*const u8, i32, usize), *mut std::ffi::c_void) =
            if std::env::var_os("INKWELL_NO_PIPESTEP").is_none() {
                let pb = inkwell_cuda::host_alloc_mapped(embd_bytes.len());
                unsafe {
                    std::ptr::copy_nonoverlapping(embd_bytes.as_ptr(), pb.host, embd_bytes.len());
                    madv::dontneed(embd_bytes.as_ptr(), embd_bytes.len());
                }
                let r = ((pb.host.cast_const(), -2, 2304 * 2), pb.dev);
                pinned.push(pb);
                r
            } else {
                ((embd_bytes.as_ptr(), -2, 2304 * 2), std::ptr::null_mut())
            };
        let tok_norm = dense!("model.llm.embed_norm.weight");
        let output_norm = dense!("model.llm.norm.weight");
        let output_res_query = dense!("model.llm.attn_res.output_query");
        let mut exl3_w: Vec<Box<Exl3W>> = Vec::new();
        let output_exl3 = Some(exl3_w.len());
        exl3_w.push(exl3_of(repo, "model.llm.unembed"));
        let output = Ptr(std::ptr::null_mut());
        let out_head = None;
        let embd_row = t::new(rt.ctx(), F32, &[2304, 1, 1, 1]);
        { let o = (off_dev + 127) & !127; dev_buf.assign(embd_row, o); off_dev = o + t::nbytes(embd_row); }
        unsafe { inkwell_ggml::ink_sched_set_tensor_backend(sched.0, embd_row.0, cuda.0) };

        // ---- middle_cycle queries: loop_msg_query(il) cols = [q[2i], kv[2i], kv[2i+1], q[2i+1]] ----
        let mcq = dtp("model.llm.middle_cycle_cross_pass_queries");
        let mckv = dtp("model.llm.middle_cycle_cross_pass_kv_queries");
        let row: fn(&[u8], usize) -> &[u8] = |b, r| &b[r * 2304 * 4..(r + 1) * 2304 * 4];

        // ---- on_dev expert placement plan ----
        // Loop layers (6..18) run 3 passes/token, the rest 1: plan which layers'
        // expert blobs sit in VRAM by visits/byte desc within an expert budget,
        // instead of greedy index order (which put all of 0-11 on_dev while loop
        // layers 12-17 paid PCIe misses). INKWELL_PLACE_INDEX=1 restores the old
        // index-order policy; INKWELL_DEV_LAYERS="6-17,..." forces an explicit set;
        // INKWELL_DEV_EXPERT_MB overrides the budget. A planned layer still falls
        // back to pinned at load time if it does not fit (same margin check).
        //
        // Precompute per-layer expert totals and remaining non-expert VRAM needs
        // (attention EXL3 projections + KV/conv arenas) so GPUs with > 6 GiB VRAM
        // automatically place as many layers (up to all 24) in VRAM as fit.
        let mut expert_totals = [0usize; 24];
        let mut attn_exl3_per_layer = [0usize; 24];
        for il in 0..24usize {
            let pre = lp(il, "mlp.experts");
            for e in 0..128usize {
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    for part in ["trellis", "suh", "svh"] {
                        expert_totals[il] += tp(&format!("{pre}.{e}.{proj}.{part}")).nbytes() as usize;
                    }
                }
            }
            let lpre = format!("model.llm.layers.{il}.");
            for (name, (_, ti)) in &repo.tensors {
                if !name.starts_with(&lpre) || name.contains(".experts.") {
                    continue;
                }
                if name.ends_with(".trellis") || name.ends_with(".suh") || name.ends_with(".svh") {
                    attn_exl3_per_layer[il] += ti.nbytes() as usize;
                    if name.ends_with(".trellis") && ti.shape.len() >= 2 {
                        let k = (ti.shape[0] * 16) as usize;
                        let n = (ti.shape[1] * 16) as usize;
                        attn_exl3_per_layer[il] += (k + 8 * n + 512) * 4;
                    }
                }
            }
        }
        let kv_est = {
            let swa_oracle = std::env::var_os("INKWELL_SWA_ORACLE").is_some();
            let swa_cap = if swa_oracle { max_ctx as usize } else { cfg.swa as usize };
            let kvfmt = KvQ::format_enabled(max_ctx);
            estimate_kv_bytes(cfg, max_ctx as usize, swa_cap, KvElem::F16, kvfmt.quantized())
        };
        let kv_est_bytes = kv_est.bytes;
        vlog!("kv_est: {}MiB ({} full + {} sliding visits at ctx={max_ctx})",
            kv_est_bytes >> 20, kv_est.n_full, kv_est.n_swa);
        let mut dynamic_cache_reserve_bytes = 0usize;
        let place_plan: Option<Vec<bool>> = if std::env::var_os("INKWELL_PLACE_INDEX").is_some() {
            None
        } else {
            let totals = expert_totals;
            let mut plan = vec![false; 24];
            let mut budget = None;
            let joint_default = is_6gb_profile
                && std::env::var_os("INKWELL_NO_JOINTPLACE").is_none()
                && std::env::var("INKWELL_DEV_LAYERS").is_err()
                && std::env::var("INKWELL_DEV_EXPERT_MB").is_err();
            if joint_default {
                // Joint placement/cache optimum replayed on the short-context
                // routing trace: keeping these layers resident frees more cache
                // bytes than it costs, and lowers miss traffic by ~13% without reducing resident expert bytes.
                for il in [3usize, 6, 7, 8, 10, 11, 12, 14, 16, 17] { plan[il] = true; }
            } else if let Ok(spec) = std::env::var("INKWELL_DEV_LAYERS") {
                for tok in spec.split(',') {
                    let t = tok.trim();
                    if t.is_empty() { continue }
                    let (a, b) = t.split_once('-').unwrap_or((t, t));
                    if let (Ok(a), Ok(b)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                        for il in a..=b.min(23) { plan[il] = true; }
                    }
                }
            } else if let Ok(bud_mb) = std::env::var("INKWELL_DEV_EXPERT_MB")
                .ok().and_then(|v| v.parse::<usize>().ok()).ok_or(()) {
                let bud = bud_mb << 20;
                budget = Some(bud);
                let mut ord: Vec<usize> = (0..24).collect();
                ord.sort_by(|&a, &b| {
                    let va = if (6..18).contains(&a) { 3usize } else { 1 };
                    let vb = if (6..18).contains(&b) { 3usize } else { 1 };
                    (vb * totals[a]).cmp(&(va * totals[b]))
                });
                let mut used = 0usize;
                for &il in &ord {
                    if used + totals[il] <= bud { plan[il] = true; used += totals[il]; }
                }
            } else if !is_6gb_profile {
                let (free_now, _) = inkwell_cuda::mem_info();
                let rem_attn: usize = attn_exl3_per_layer.iter().sum();
                let (dyn_plan, dyn_bud, dyn_cache_res) =
                    plan_dynamic_expert_placement(&totals, free_now, rem_attn, kv_est_bytes);
                plan = dyn_plan;
                budget = Some(dyn_bud);
                dynamic_cache_reserve_bytes = dyn_cache_res;
            } else {
                // 6 GiB profile with INKWELL_NO_JOINTPLACE=1 fallback
                let bud = 3_121_348_608usize;
                budget = Some(bud);
                let mut ord: Vec<usize> = (0..24).collect();
                ord.sort_by(|&a, &b| {
                    let va = if (6..18).contains(&a) { 3usize } else { 1 };
                    let vb = if (6..18).contains(&b) { 3usize } else { 1 };
                    (vb * totals[a]).cmp(&(va * totals[b]))
                });
                let mut used = 0usize;
                for &il in &ord {
                    if used + totals[il] <= bud { plan[il] = true; used += totals[il]; }
                }
            }
            let on: Vec<usize> = (0..24).filter(|&i| plan[i]).collect();
            let mib: usize = on.iter().map(|&i| totals[i] >> 20).sum();
            vlog!("place: on_dev={on:?} ({}/24) experts={mib}MiB budget={}MiB cache_reserve={}MiB kv_est={}MiB",
                on.len(),
                budget.map_or("inf".to_string(), |b| (b >> 20).to_string()),
                dynamic_cache_reserve_bytes >> 20,
                kv_est_bytes >> 20);
            Some(plan)
        };

        let joint_place_active = is_6gb_profile && place_plan.as_ref().map_or(false, |p| {
            [3usize, 6, 7, 8, 10, 11, 12, 14, 16, 17].iter().all(|&i| p[i])
                && std::env::var_os("INKWELL_NO_JOINTPLACE").is_none()
                && std::env::var("INKWELL_DEV_LAYERS").is_err()
                && std::env::var("INKWELL_DEV_EXPERT_MB").is_err()
        });

        // ---- per-layer ----
        let mut layers = Vec::with_capacity(24);
        // One packed [2304, 48] query tensor backs all 12 middle layers'
        // zero-copy [2304, 4] views. The packed tensor also lets passes 1/2
        // evaluate all 48 queries in one mix launch group.
        let msg_query_packed = t::new(rt.ctx(), F32, &[2304, 48]);
        {
            let o = (off_dev + 127) & !127;
            dev_buf.assign(msg_query_packed, o);
            off_dev = o + t::nbytes(msg_query_packed);
        }
        let mut pinned_bytes = 0usize;
        let mut expert_dev: Vec<inkwell_cuda::DevBuf> = Vec::new();
        let mut moe_args_exl3: Vec<Box<crate::moe::MoeArgsExl3>> = Vec::new();
        let mut moe_gw: Vec<[u32; 384]> = Vec::new();
        let mut expert_loads: Vec<ExpertLoad> = Vec::with_capacity(24);
        let conv = |il: usize| cfg.is_conv_layer(il as u32);
        for il in 0..24usize {
            let mut l = L {
                attn_norm: (!conv(il)).then(|| dense!(&lp(il, "attn_norm.weight"))),
                attn_q_inp_norm: conv(il).then(|| dense!(&lp(il, "q_input_norm.weight"))),
                attn_k_inp_norm: conv(il).then(|| dense!(&lp(il, "k_input_norm.weight"))),
                attn_v_inp_norm: conv(il).then(|| dense!(&lp(il, "v_input_norm.weight"))),
                attn_rel_bias_pad: Some({
                    // HF stores [in,out]=[16,1024]; ggml wants dims [16,1024]
                    // col-major, so transpose while widening (or while keeping
                    // BF16 for the fused sink+relbias kernels). No separate
                    // unpadded F32 copy: every consumer reads this tensor.
                    let n0 = 16usize; let n1 = 1024usize;
                    let raw = dtp(&lp(il, "attn.rel_logits_proj.proj"));
                    let fused = bf16w && std::env::var_os("INKWELL_NO_SINKRELBIAS").is_none();
                    let (ty, esz, bytes) = if fused {
                        (BF16, 2usize, bf16_t(raw, &[16, 1024]))
                    } else {
                        (F32, 4usize, bf16_to_f32_t(raw, &[16, 1024]))
                    };
                    let np = t::new(rt.ctx(), ty, &[n0 as i64, n1 as i64 + 1, 1, 1]);
                    let o = (off_dev + 127) & !127;
                    dev_buf.assign(np, o);
                    let mut dst = vec![0u8; n0 * (n1 + 1) * esz];
                    dst[..n0 * n1 * esz].copy_from_slice(&bytes);
                    unsafe { t::set(np, dst.as_ptr(), 0, dst.len()) };
                    off_dev = o + t::nbytes(np);
                    np
                }),
                attn_rel_clip: Some(dense!(&lp(il, "attn.rel_l2_clip.scale"))),
                attn_q_clip: Some(dense!(&lp(il, "attn.q_l2_clip.scale"))),
                attn_sink_proj: Some(densew!(&lp(il, "attn.attn_sink_proj.weight"))),
                attn_k_conv: if conv(il) {
                    // HF static_w is [4,1024] [tap,ch] — ggml [4,1024] col-major wants taps contiguous per ch -> transpose
                    let bytes = bf16_to_f32_t(dtp(&lp(il, "attn.k_sconv.static_w")), &[4, 1024]);
                    let ten = t::new(rt.ctx(), F32, &[4, 1024]);
                    let o = (off_dev + 127) & !127;
                    dev_buf.assign(ten, o);
                    unsafe { t::set(ten, bytes.as_ptr(), 0, bytes.len()) };
                    off_dev = o + t::nbytes(ten);
                    Some(ten)
                } else { Some(dense!(&lp(il, "attn.k_sconv.weight"))) },
                attn_v_conv: if conv(il) {
                    let bytes = bf16_to_f32_t(dtp(&lp(il, "attn.v_sconv.static_w")), &[4, 1024]);
                    let ten = t::new(rt.ctx(), F32, &[4, 1024]);
                    let o = (off_dev + 127) & !127;
                    dev_buf.assign(ten, o);
                    unsafe { t::set(ten, bytes.as_ptr(), 0, bytes.len()) };
                    off_dev = o + t::nbytes(ten);
                    Some(ten)
                } else { Some(dense!(&lp(il, "attn.v_sconv.weight"))) },
                attn_k_conv_proj: conv(il).then(|| densew!(&lp(il, "attn.k_sconv.weight_proj"))),
                attn_v_conv_proj: conv(il).then(|| densew!(&lp(il, "attn.v_sconv.weight_proj"))),
                attn_post_conv: Some(dense!(&lp(il, "attn_sconv.weight"))),
                ffn_post_conv: Some(dense!(&lp(il, "mlp_sconv.weight"))),
                ffn_norm: Some(dense!(&lp(il, "mlp_norm.weight"))),
                ffn_gate_inp: Some(densew!(&lp(il, "mlp.gate.weight"))),
                ffn_exp_probs_b: Some(dense!(&lp(il, "mlp.gate.bias"))),
                attn_res_query: (il >= 1).then(|| {
                    let q = tp(&format!("model.llm.attn_res.attn_queries.{}", il - 1));
                    let dims: Vec<i64> = q.shape.iter().rev().map(|&d| d as i64).collect();
                    let ten = t::new(rt.ctx(), F32, &dims);
                    let o = (off_dev + 127) & !127;
                    dev_buf.assign(ten, o);
                    let b = dtp(&format!("model.llm.attn_res.attn_queries.{}", il - 1));
                    unsafe { t::set(ten, b.as_ptr(), 0, b.len()) };
                    off_dev = o + t::nbytes(ten);
                    ten
                }),
                ffn_res_query: Some(dense!(&format!("model.llm.attn_res.mlp_queries.{il}"))),
                msg_query: (il >= 6 && il < 18).then(|| {
                    let i = il - 6;
                    // cols [q[2i], kv[2i], kv[2i+1], q[2i+1]] contiguous col-major
                    let mut buf = Vec::with_capacity(4 * 2304 * 4);
                    buf.extend_from_slice(row(mcq, 2 * i));
                    buf.extend_from_slice(row(mckv, 2 * i));
                    buf.extend_from_slice(row(mckv, 2 * i + 1));
                    buf.extend_from_slice(row(mcq, 2 * i + 1));
                    let off = i * 4 * 2304 * 4;
                    unsafe { t::set(msg_query_packed, buf.as_ptr(), off, buf.len()) };
                    t::view2(rt.ctx(), msg_query_packed, 2304, 4, t::nb(msg_query_packed, 1), off as i64)
                }),
                ..Default::default()
            };
            // exl3 attn projections
            for (key, hf) in [("wq", "attn.wq_du"), ("gate", "attn.gate_attn"), ("wk", "attn.wk_dv"),
                ("wv", "attn.wv_dv"), ("rel", "attn.wr_du"), ("wo", "attn.wo_ud")] {
                l.exl3.insert(key, exl3_w.len());
                exl3_w.push(exl3_of(repo, &lp(il, hf)));
            }
            // loop controllers
            if il >= 6 && il < 18 {
                for (ci, cn) in CTRL_NAMES.iter().enumerate() {
                    let hn = match *cn { "q" => "attn", "ffn" => "mlp", x => x };
                    l.ctrl_down[ci] = Some(densew!(&lp(il, &format!("controllers.{hn}.down_weight"))));
                    let gain_name = lp(il, &format!("controllers.{hn}.gain_weight"));
                    let forget_name = lp(il, &format!("controllers.{hn}.forget_weight"));
                    // Concatenate directly from host bytes instead of uploading
                    // gain/forget and then a second concatenated copy.
                    // INKWELL_NO_GFCAT_TRIM=1 restores the duplicate copies.
                    if std::env::var_os("INKWELL_NO_GFCAT_TRIM").is_none()
                        && std::env::var_os("INKWELL_NOCTRLCAT").is_none() {
                        let (tg, dg, bg) = st_densew_parts(repo, &gain_name, bf16w);
                        let (tf, df, bf) = st_densew_parts(repo, &forget_name, bf16w);
                        if tg == tf && dg.len() == 2 && df.len() == 2 && dg[0] == df[0] {
                            let parts: [&[u8]; 2] = [&bg, &bf];
                            let (cat, _, next) = concat_fuse(&rt, &dev_buf, off_dev, tg, [dg[0], dg[1] + df[1]], &parts);
                            l.ctrl_gf_cat[ci] = Some(cat);
                            l.ctrl_gf_off[ci] = [0, dg[1]];
                            off_dev = next;
                        }
                    }
                    if l.ctrl_gf_cat[ci].is_none() {
                        l.ctrl_gain[ci] = Some(densew!(&gain_name));
                        l.ctrl_forget[ci] = Some(densew!(&forget_name));
                    }
                }
            }
            // concat same-type {ctrl_gain, ctrl_forget} -> one GEMV on shared input
            for ci in 0..4 {
                let (Some(gw), Some(fw)) = (l.ctrl_gain[ci], l.ctrl_forget[ci]) else { continue };
                let (tg, tf) = unsafe { (inkwell_ggml::ink_tensor_type(gw.0), inkwell_ggml::ink_tensor_type(fw.0)) };
                if tg != tf || std::env::var("INKWELL_NOCTRLCAT").is_ok() { continue }
                let (ng, ne0, nf) = unsafe {
                    (inkwell_ggml::ink_tensor_ne(gw.0, 1),
                     inkwell_ggml::ink_tensor_ne(gw.0, 0),
                     inkwell_ggml::ink_tensor_ne(fw.0, 1))
                };
                let (bg, bf) = (host_bytes(gw), host_bytes(fw));
                let parts: [&[u8]; 2] = [&bg, &bf];
                let (cat, _, next) = concat_fuse(&rt, &dev_buf, off_dev, tg, [ne0, ng + nf], &parts);
                l.ctrl_gf_cat[ci] = Some(cat);
                l.ctrl_gf_off[ci] = [0, ng];
                off_dev = next;
            }
            // ---- experts: VRAM blob + 3 desc tables (pinned host staging) ----
            {
                let pre = lp(il, "mlp.experts");
                // Same sum the placement plan already computed above.
                let total = expert_totals[il];
                if il == 6 { let (f0, _) = inkwell_cuda::mem_info(); vlog!("MEM before experts: {f0}"); }
                let mut descs: Vec<u64> = vec![0; 3 * 128 * 4];
                let mut off = 0usize;
                let mut max_slot = 0usize;
                let mut gxp = [0u32; 384];
                let mut segs: Vec<CopySeg> = Vec::with_capacity(3 * 128 * 3);
                for e in 0..128usize {
                    for (pi, proj) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                        let base = format!("{pre}.{e}.{proj}");
                        for (ai, part) in ["trellis", "suh", "svh"].iter().enumerate() {
                            let b = dtp(&format!("{base}.{part}"));
                            segs.push(CopySeg { src: b.as_ptr() as usize, dst: off, len: b.len() });
                            descs[pi * 512 + e * 4 + ai] = off as u64; // patched after upload
                            off += b.len();
                        }
                        let k16 = tp(&format!("{base}.trellis")).shape[2] as usize;
                        descs[pi * 512 + e * 4 + 3] = (k16 / 16) as u64 | (((k16 % 16 != 0) as u64) << 8);
                        // per-layer cache slot = max expert blob (trellis+suh+svh)
                        let w = (k16 / 16) * 8 + usize::from(k16 % 16 != 0) * 4;
                        let blob = 10368 * w * 4 + 6912;
                        gxp[e * 3 + pi] = (blob / 6912) as u32; // = 6*w + 1 granules
                        max_slot = max_slot.max(blob);
                    }
                }
                moe_gw.push(gxp);
                let (f_free, _) = inkwell_cuda::mem_info();
                vlog!("experts il={il}: free={}MiB total={}MiB", f_free >> 20, total >> 20);
                let rem_attn_after: usize = attn_exl3_per_layer[il + 1..].iter().sum();
                let default_dev_margin: usize = if is_6gb_profile {
                    1300
                } else {
                    (rem_attn_after
                        .saturating_add(kv_est_bytes)
                        .saturating_add(dynamic_cache_reserve_bytes)
                        .saturating_add(384usize << 20)) >> 20
                };
                let dev_margin: usize = std::env::var("INKWELL_DEV_MARGIN_MB")
                    .ok().and_then(|v| v.parse().ok()).unwrap_or(default_dev_margin);
                let on_dev = place_plan.as_ref().map_or(true, |p| p[il])
                    && (f_free as usize) > total + (dev_margin << 20);
                let mut host_base = 0usize;
                let mut dev_base = 0usize;
                let mut pin = None;
                if std::env::var_os("INKWELL_NO_PINDIR").is_some() {
                    // Compatibility path: gather into pageable memory first, then
                    // copy once more into the final pinned/device destination.
                    let mut host = vec![0u8; total];
                    let mut off2 = 0usize;
                    for e in 0..128usize {
                        for proj in ["gate_proj", "up_proj", "down_proj"] {
                            let base = format!("{pre}.{e}.{proj}");
                            for part in ["trellis", "suh", "svh"] {
                                let b = dtp(&format!("{base}.{part}"));
                                host[off2..off2 + b.len()].copy_from_slice(b);
                                unsafe { madv::dontneed(b.as_ptr(), b.len()) };
                                off2 += b.len();
                            }
                        }
                    }
                    if on_dev {
                        let mut blob = inkwell_cuda::DevBuf::new_bytes(total);
                        blob.write_bytes(&host);
                        dev_base = blob.dev_ptr() as usize;
                        expert_dev.push(blob);
                    } else {
                        let pb = inkwell_cuda::host_alloc_mapped(total);
                        unsafe { std::ptr::copy_nonoverlapping(host.as_ptr(), pb.host, total) };
                        pinned_bytes += total;
                        host_base = pb.host as usize;
                        dev_base = pb.dev as usize;
                        pinned.push(pb);
                    }
                } else if on_dev {
                    // Parallel-gather the layer once, then keep the existing
                    // synchronous contiguous H2D upload. Pinned layers copy in
                    // background threads underneath these device uploads.
                    let mut blob = inkwell_cuda::DevBuf::new_bytes(total);
                    let mut host = vec![0u8; total];
                    let base_addr = host.as_mut_ptr() as usize;
                    for seg in &mut segs { seg.dst += base_addr; }
                    let nth = std::env::var("INKWELL_LOAD_THREADS").ok()
                        .and_then(|v| v.parse::<usize>().ok()).unwrap_or(4);
                    {
                        let _pg = crate::prof::guard("expdev_gather");
                        par_memcpy_abs(&segs, nth);
                    }
                    {
                        let _pg = crate::prof::guard("expdev_h2d");
                        blob.write_bytes(&host);
                    }
                    dev_base = blob.dev_ptr() as usize;
                    expert_dev.push(blob);
                } else if std::env::var_os("INKWELL_NO_PINBG").is_some() {
                    // Direct mmap -> pinned copy, but synchronous on the loader
                    // thread (killswitch for the default overlapped loader).
                    let pb = inkwell_cuda::host_alloc_mapped(total);
                    let base_addr = pb.host as usize;
                    for seg in &mut segs { seg.dst += base_addr; }
                    let nth = std::env::var("INKWELL_LOAD_THREADS").ok()
                        .and_then(|v| v.parse::<usize>().ok()).unwrap_or(4);
                    par_memcpy_abs(&segs, nth);
                    pinned_bytes += total;
                    host_base = pb.host as usize;
                    dev_base = pb.dev as usize;
                    pinned.push(pb);
                } else {
                    {
                        let _pg = crate::prof::guard("exppin_spawn");
                        pin = Some(spawn_pin_job(segs, total));
                    }
                }
                expert_loads.push(ExpertLoad {
                    il, descs, on_dev, max_slot, total, host_base, dev_base, pin,
                });
            }
            l.proj0_off = [-1; 3];
            layers.push(l);
        }
        // Materialize expert descriptors after the layer loop. Background
        // pinned jobs report their cudaHostAlloc coordinates as soon as the
        // allocation exists; their byte copies keep running while dense setup,
        // device-resident expert uploads, KV allocation, and cache setup proceed.
        let mut pin_handles = Vec::new();
        for mut x in expert_loads {
            if let Some(job) = x.pin {
                let (h, d) = job.rx.recv().expect("pinned expert allocation channel");
                x.host_base = h;
                x.dev_base = d;
                pinned_bytes += x.total;
                pin_handles.push(job.handle);
            }
            let base = x.dev_base as u64;
            for d in x.descs.chunks_exact_mut(4) {
                d[0] += base; d[1] += base; d[2] += base;
            }
            let v2_descs_ok = crate::moe::exl3_descs_v2_ok(&x.descs);
            let mk = |pi: usize| {
                crate::moe::DescTable::from_bytes(unsafe {
                    std::slice::from_raw_parts(x.descs[pi * 512..].as_ptr().cast::<u8>(), 128 * 32)
                })
            };
            layers[x.il].moe_exl3 = Some(moe_args_exl3.len());
            moe_args_exl3.push(Box::new(crate::moe::MoeArgsExl3 {
                descs_g: mk(0), descs_u: mk(1), descs_d: mk(2),
                v2_descs_ok, on_dev: x.on_dev, cache: None, max_slot: x.max_slot,
                layer: x.il as i32,
                descs_host: x.descs.clone(), expert_host_base: x.host_base,
                expert_dev_base: x.dev_base, expert_total: x.total,
            }));
        }
        assert!(off_dev <= dev_bytes, "dev_buf overflow: use={off_dev} alloc={dev_bytes}");
        vlog!("dev_buf: use={:.1}MiB alloc={:.1}MiB slack={:.1}MiB",
            off_dev as f64 / 1048576.0, dev_bytes as f64 / 1048576.0,
            (dev_bytes - off_dev) as f64 / 1048576.0);
        vlog!("load_st: dev={}MiB exl3_w={} pinned={}MiB", dev_bytes >> 20, exl3_w.len(),
            pinned_bytes >> 20);
        let exl3_blk: Vec<Box<Exl3Blk>> = exl3_w.iter().map(|e| {
            let b = Box::new(Exl3Blk {
                trel: e.trel.dev_ptr(), suh: e.suh.dev_ptr(), svh: e.svh.dev_ptr(),
                k: e.k, n: e.n, ka: e.ka, halfk: e.halfk,
                scratch_len: 8 * e.k + 64 * e.n,
                scratch: std::sync::OnceLock::new(),
            });
            // Eager, always: a first-use cudaMalloc inside CUDA-graph capture
            // would invalidate the capture (the batched GEMV runs in the
            // verify block graph).
            b.ensure_scratch();
            b
        }).collect();

        // visits + KV arenas (same layout as the GGUF path)
        let swa_oracle = std::env::var_os("INKWELL_SWA_ORACLE").is_some();
        let swa_legacy_min = std::env::var_os("INKWELL_SWA_LEGACY_MIN").is_some();
        let swa = i64::from(cfg.swa);
        let _g_kv = crate::prof::guard("kv_arena");
        let KvArenas { visits, k_arena, v_arena, conv_state, kvq, kv_bytes } =
            build_kv_arenas(&rt, buft_dev, cfg, max_ctx, KvElem::F16, swa_oracle);
        let n_slots = visits.len();
        let kv_total = kv_bytes + kvq.as_ref().map_or(0, |q| q.quant_bytes + q.hp_bytes);
        if let Some(q) = &kvq {
            eprintln!("kvq: format={:?} quant={}MiB hp={}MiB sinks={} local={} scope={} hw_dp4a={}",
                q.format, q.quant_bytes >> 20, q.hp_bytes >> 20, q.sinks, q.local,
                std::env::var("INKWELL_KV_SCOPE").unwrap_or_else(|_| "all".into()),
                inkwell_cuda::cuda_has_dp4a());
        }
        vlog!("bufs: dev={}MiB kv={}MiB swa={swa} n_slots={n_slots}",
            dev_bytes >> 20, kv_total >> 20);
        drop(_g_kv);

        {
            let _g = crate::prof::guard("warm_staging");
            crate::moe::warm_staging(); // staging buffers must exist before CUDA-graph capture
            let _ = pf_pinned_pool();
        }
        // Pinned layers stage expert blobs over PCIe every visit (~25-40 ms/tok
        // total). Cache k experts/layer in VRAM; k must be ≥ N_SLOTS(8) so a
        // single visit never evicts its own slots. Runs post-load so f_free is
        // the real remainder: dev_buf, kv_buf and staging already exist — only
        // CUDA-graph capture + desktop fluctuation still need room.
        let ck: usize = std::env::var("INKWELL_EXL3_CACHE_K")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(25);
        let kslot = std::env::var_os("INKWELL_NO_KSLOT").is_none();
        let _g_cache = crate::prof::guard("cache_setup");
        if ck >= 8 {
            let vramcap = std::env::var_os("INKWELL_NO_VRAMCAP").is_none();
            let budgeted = std::env::var_os("INKWELL_NO_CACHE_BUDGET").is_none();
            let (pre_cache_used, vram_src) = process_vram_bytes(vram_baseline_free);
            let explicit_cap_mib = std::env::var("INKWELL_VRAM_CAP_MB").ok()
                .and_then(|v| v.parse::<usize>().ok());
            let (target_mib, reserve_mib) = if let Some(cap) = explicit_cap_mib {
                let res = std::env::var("INKWELL_RUNTIME_RESERVE_MB").ok()
                    .and_then(|v| v.parse().ok()).unwrap_or(if cap > 5080 { 48 } else { 56 });
                (cap, res)
            } else if is_6gb_profile {
                let res = std::env::var("INKWELL_RUNTIME_RESERVE_MB").ok()
                    .and_then(|v| v.parse().ok()).unwrap_or(56);
                (5080usize, res)
            } else {
                // Dynamic GPU-agnostic cap for > 6 GiB VRAM: size directly from
                // remaining free VRAM after dense weights, resident experts, KV
                // arenas, and staging buffers.
                let (free_post_kv, _) = inkwell_cuda::mem_info();
                let res = std::env::var("INKWELL_RUNTIME_RESERVE_MB").ok()
                    .and_then(|v| v.parse().ok()).unwrap_or(384);
                let usable_free_mib = (free_post_kv >> 20).saturating_sub(res);
                let tgt = (pre_cache_used >> 20).saturating_add(usable_free_mib).saturating_add(res);
                (tgt, res)
            };
            let target_bytes = target_mib << 20;
            let reserve_bytes = reserve_mib << 20;
            let budget_mib = target_bytes
                .saturating_sub(pre_cache_used)
                .saturating_sub(reserve_bytes) >> 20;
            let dyn_table: [usize; 24];
            let (table_mib, table): (usize, &[usize; 24]) = if vramcap && budgeted {
                if !is_6gb_profile && explicit_cap_mib.is_none() {
                    let mut on_dev_mask = [false; 24];
                    let mut max_slots = [0usize; 24];
                    for a in &moe_args_exl3 {
                        let il = a.layer as usize;
                        if il < 24 {
                            on_dev_mask[il] = a.on_dev;
                            max_slots[il] = a.max_slot;
                        }
                    }
                    let (sum, tbl) = plan_dynamic_cache_mb(&on_dev_mask, &expert_totals, &max_slots, budget_mib);
                    dyn_table = tbl;
                    (sum, &dyn_table)
                } else if joint_place_active {
                    vram::pick_cache_table(&vram::JOINT_TABLES, budget_mib)
                } else {
                    vram::pick_cache_table(&vram::GREEDY_TABLES, budget_mib)
                }
            } else {
                (940, &vram::CACHEL_MB)
            };
            vlog!("vramcap: target={target_mib}MiB reserve={reserve_mib}MiB used_pre_cache={}MiB budget={budget_mib}MiB table={table_mib}MiB source={vram_src} enabled={vramcap}",
                pre_cache_used >> 20);
            let cachel = std::env::var_os("INKWELL_NO_CACHEL").is_none();
            let over = std::env::var("INKWELL_CACHE_MB_L").unwrap_or_default();
            let per_l = |il: i32| -> Option<usize> {
                if !cachel { return None; }
                for t in over.split(',') {
                    if let Some((a, b)) = t.split_once(':') {
                        if a.trim().parse::<i32>() == Ok(il) {
                            if let Ok(mb) = b.trim().parse::<usize>() { return Some(mb); }
                        }
                    }
                }
                table.get(il as usize).copied()
            };
            let mut cache_allocated = 0usize;
            for (i, a) in moe_args_exl3.iter_mut().enumerate() {
                if a.on_dev || a.max_slot == 0 { continue; }
                let mut cbytes = per_l(a.layer).map_or(ck * 3 * a.max_slot, |mb| mb << 20);
                if cbytes == 0 { continue; }
                if !kslot && cbytes / (3 * a.max_slot) > 64 {
                    eprintln!("uniform EXL3 cache L{}: clamping k={} to 64 (eviction mask is u64)", a.layer, cbytes / (3 * a.max_slot));
                    cbytes = 64 * 3 * a.max_slot;
                }
                let (f, _) = inkwell_cuda::mem_info();
                if vramcap {
                    let (used_now, _) = process_vram_bytes(vram_baseline_free);
                    if used_now.saturating_add(cbytes).saturating_add(reserve_bytes) > target_bytes {
                        vlog!("vramcap: skip L{} cache={}MiB used={}MiB budget_left={}MiB",
                            a.layer, cbytes >> 20, used_now >> 20,
                            target_bytes.saturating_sub(used_now).saturating_sub(reserve_bytes) >> 20);
                        continue;
                    }
                } else {
                    let margin: usize = std::env::var("INKWELL_CACHE_MARGIN_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(50);
                    if f <= cbytes + (margin << 20) { continue; }
                }
                let Some(buf) = inkwell_cuda::DevBuf::try_new_bytes(cbytes) else { continue };
                cache_allocated += cbytes;
                // kslot: same byte budget as ck uniform max-size slots, but as
                // one granule arena with a device-side free list — slots are
                // packed to each expert's real blob, so ~1.4x more experts stay
                // resident under the same global-LFU policy. soff[v*3+p] is the
                // (slot,proj) byte offset maintained by the resolve kernel;
                // gexp = per-(e,proj) granule counts; fl = free-extent list.
                // INKWELL_NO_KSLOT=1 = today's uniform ck x max_slot.
                let mut k_tot = cbytes / (3 * a.max_slot); // = ck at uniform sizing
                let mut gexp = None;
                let mut soff = None;
                let mut flb = None;
                if kslot {
                    let gxp = &moe_gw[i];
                    let arena = cbytes / 6912;
                    // max residents = arena / smallest 3-proj expert footprint
                    let gmin3 = (0..128)
                        .map(|e| (gxp[3 * e] + gxp[3 * e + 1] + gxp[3 * e + 2]) as usize)
                        .min().unwrap_or(1).max(1);
                    let kmax = (arena / gmin3).clamp(1, 64); // claimed mask is u64
                    let gd = inkwell_cuda::DevBuf::new_bytes(384 * 4);
                    gd.write_bytes_async(unsafe {
                        std::slice::from_raw_parts(gxp.as_ptr().cast::<u8>(), 384 * 4)
                    });
                    let sd = inkwell_cuda::DevBuf::new_bytes(3 * kmax * 8);
                    sd.write_bytes_async(&vec![0u8; 3 * kmax * 8]);
                    let mut fl_h = vec![0i32; 513];
                    fl_h[0] = 1;
                    fl_h[257] = arena as i32; // one free extent [0, arena)
                    let fd = inkwell_cuda::DevBuf::new_bytes(513 * 4);
                    fd.write_bytes_async(unsafe {
                        std::slice::from_raw_parts(fl_h.as_ptr().cast::<u8>(), 513 * 4)
                    });
                    k_tot = kmax;
                    gexp = Some(gd);
                    soff = Some(sd);
                    flb = Some(fd);
                    vlog!("kslot L{}: arena={} gran kmax={} (cap {}/{}MiB)",
                        a.layer, arena, kmax,
                        arena * 6912 / 1048576, cbytes / 1048576);
                }
                let tag = inkwell_cuda::DevBuf::new_bytes(k_tot * 4);
                tag.write_bytes_async(&vec![0xFFu8; k_tot * 4]);
                let cnt = inkwell_cuda::DevBuf::new_bytes(128 * 4);
                cnt.write_bytes_async(&[0u8; 128 * 4]);
                a.cache = Some(crate::moe::Exl3Cache {
                    buf, tag, cnt, k: k_tot as i32, slot: a.max_slot,
                    hm: crate::moe::new_hm(),
                    gexp, soff, fl: flb,
                    prefetch: std::env::var_os("INKWELL_MOE_PREFETCH").is_some()
                        .then(|| crate::moe::Exl3Prefetch::new(a.max_slot)).flatten(),
                });
                if std::env::var_os("INKWELL_KSIZES").is_some() {
                    let gxp = &moe_gw[i];
                    let esz: Vec<u32> = (0..128)
                        .map(|e| 6912 * gxp[3 * e..3 * e + 3].iter().max().copied().unwrap_or(0))
                        .collect();
                    let mut sizes: Vec<u32> = esz.clone();
                    sizes.sort_unstable();
                    sizes.dedup();
                    let dist: Vec<String> = sizes.iter()
                        .map(|&s| format!("{}:{}", s >> 10, esz.iter().filter(|&&e| e == s).count()))
                        .collect();
                    let sum: u64 = esz.iter().map(|&e| u64::from(e)).sum();
                    vlog!("KSIZES L{} max={}KiB sum_max={:.1}MiB sum_esz={:.1}MiB k_eff={:.1} [{}]",
                        a.layer, a.max_slot >> 10,
                        128.0 * a.max_slot as f64 / 1048576.0, sum as f64 / 1048576.0,
                        ck as f64 * a.max_slot as f64 * 128.0 / sum as f64,
                        dist.join(" "));
                }
                vlog!("exl3 cache moe={i}: k={ck} slot={}B ({:.0} MiB) CACHED free={}MiB",
                    a.max_slot, cbytes as f64 / 1e6, f >> 20);
            }
            if vramcap {
                let (post_cache_used, _) = process_vram_bytes(vram_baseline_free);
                vlog!("vramcap: cache_allocated={}MiB used_post_cache={}MiB target={target_mib}MiB reserve={reserve_mib}MiB",
                    cache_allocated >> 20, post_cache_used >> 20);
            }
        }
        // Pinned expert bytes must be complete before the first decode can
        // zero-copy them. Joining here keeps the copies overlapped with all of
        // the device upload/cache setup above rather than serializing per layer.
        if !pin_handles.is_empty() {
            let _g = crate::prof::guard("pinbg_wait");
            for h in pin_handles {
                pinned.push(h.join().expect("pinned expert loader panicked"));
            }
        }
        drop(_g_cache);
        crate::prof::mark("load_st_done");
        crate::prof::dump();
        if embd_dev.is_null() && std::env::var_os("INKWELL_NO_EMBED_WARM").is_none() {
            warm_file_pages(embd_src.0, embd_bytes.len());
        }
        // Last lazy device buffers: allocate them now, never inside capture.
        crate::moe::warmup_staging();
        Self {
            sched_cpu: Some((sched, cpu)),
            conv_args: std::cell::UnsafeCell::new(Vec::new()),
            conv_arg_idx: std::cell::Cell::new(0),
            userdata: UserDataArena::default(),
            cur_ctx: Ptr(std::ptr::null_mut()),
            mix_prefix: std::cell::UnsafeCell::new(None),
            dump_list: std::cell::UnsafeCell::new(Vec::new()),
            in_buf: None, in_buf_bytes: 0,
            rt, sched, dev_buf, pinned, expert_dev,
            moe_args: Vec::new(), exl3_w, exl3_blk, moe_args_exl3, output_exl3,
            cfg: cfg.clone(), layers,
            embd_src, embd_rows: embd_rows_st, embd_dev, embd_row, tok_norm, output, output_norm, output_res_query,
            host_scratch: std::cell::RefCell::new(HostScratch::default()),
            msg_query_packed, out_head,
            k_arena, v_arena, conv_state, kvq, conv_snap: Vec::new(), block_feats: None, feat_ud: std::cell::RefCell::new(Vec::new()), feat_ops: std::cell::RefCell::new(Vec::new()), max_ctx, swa, swa_oracle, swa_legacy_min, visits,
            relbias_zeroed: std::cell::Cell::new((0, 0, 0, 0)), step_gcache: None, sid: None,
        }
    }
}
