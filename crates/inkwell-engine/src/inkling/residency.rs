use inkwell_core::{Error, Result};
use inkwell_cuda::{sys, CudaEvent, CudaStream, DeviceSlice};
use inkwell_pager::{ExpertLayout, Pager};
use inkwell_st::ModelDir;
use super::weights::{rate_of, nky_of, ProjGeom, ExpertGeom};
use super::owned::{OwnedAllocs, OwnedPinned};
use super::expert_copy::{fill_layer, CacheDrop};
use super::helpers::{fused_dev_pager, FUSED_MOE};
use super::paged_host::PagedHost;
use super::residency_suh::ResidentDownSuh;
use super::residency_tiers::plan_tiered_pool;
use crate::expert_fill::{fill_layers, ExpertIndex, InklingHostMode};
use crate::inkling_host_pager::HostTierPager;
/// VRAM left beside an explicitly sized pool for the pager tables.
const POOL_TABLE_HEADROOM: usize = 64 << 20;
/// How Inkling backs routed experts in host memory.
pub(super) enum HostBacking {
    /// All 3,072 experts pinned up front via `cudaHostAlloc` (Dedicated mode).
    Pinned(Vec<DeviceSlice>),
    /// Adaptive evictable `SmartMemory` (or pure SSD) with a small pinned H2D
    /// staging ring (Desktop / constrained-RAM mode).
    Paged(Box<PagedHost>),
}
/// How many pool slots to allocate. Env override `INKWELL_POOL_MB` (absolute)
/// else free VRAM after the fixed allocations minus `INKWELL_POOL_RESERVE_MB`
/// (desktop margin), capped at one slot per expert. Chunked prefill is already
/// allocated here, so free VRAM excludes it; an override that no longer fits
/// beside it shrinks instead of failing the load.
pub(super) fn pool_bytes(slot_stride: usize) -> usize {
    let n_experts: usize = 24 * 128;
    let cap = n_experts.saturating_mul(slot_stride);
    let resources = inkwell_core::runtime_config::RuntimeConfig::global().ok().map(inkwell_core::runtime_config::RuntimeConfig::resources);
    let info = sys::device_info(0).ok();
    if let Some(mib) = resources.and_then(|cfg| cfg.pool_mb) {
        let room = info.map_or(usize::MAX, |i| i.free_mem.saturating_sub(POOL_TABLE_HEADROOM));
        return (mib << 20).min(cap).min(room);
    }
    let reserve = resources.and_then(|cfg| cfg.pool_reserve_mib).unwrap_or(1024) << 20;
    let free = info.map_or(0, |i| i.free_mem);
    // Keep at least `reserve` (and a 160 MiB floor for driver/graph-capture
    // pools) so a failed pool alloc never aborts the load.
    free.saturating_sub(reserve.max(160 << 20)).min(cap).max(slot_stride)
}
/// Expert blob geometry for one expert, from its classified tensors.
pub(super) fn expert_geom(e: &inkwell_st::ExpertDesc, host_off: usize) -> Result<ExpertGeom> {
    let proj = |t: &inkwell_st::Exl3Tensor| -> Result<ProjGeom> {
        let k = t.rows as usize;
        let n = t.cols as usize;
        let rate = rate_of(t.k);
        Ok(ProjGeom { k, n, rate, nky: nky_of(k) })
    };
    let gate = proj(&e.gate)?;
    let up = proj(&e.up)?;
    let down = proj(&e.down)?;
    let mut off = [0usize; 9];
    let mut cur = 0usize;
    for (i, p) in [&gate, &up, &down].into_iter().enumerate() {
        for j in 0..3 {
            off[i * 3 + j] = cur;
            cur += match j {
                0 => p.trel_bytes(),
                1 => ExpertGeom::suh_bytes(p),
                _ => ExpertGeom::svh_bytes(p),
            };
        }
    }
    let down_off = off[6];
    Ok(ExpertGeom { gate, up, down, off, down_off, host_off, bytes: cur })
}
/// Largest slot stride of any layer region, from the checkpoint geometry
/// alone: what one chunked-prefill staging slot must hold.
pub(super) fn max_slot_stride(md: &ModelDir) -> Result<usize> {
    let mut bytes = 1;
    for e in &md.experts {
        bytes = expert_geom(e, 0)?.bytes.max(bytes);
    }
    Ok(bytes.next_multiple_of(256))
}
/// VRAM expert pool: layer-private device-pager regions with per-layer stride and pinned host copies.
pub(super) struct ExpertPool {
    pub(super) cache: DeviceSlice,
    /// max slot stride across layers (legacy uniform stride; stats)
    pub(super) slot_stride: usize,
    /// total slots across all layer regions
    pub(super) n_slots: usize,
    /// per-layer region base (global slot id offset)
    pub(super) base: Vec<u32>,
    /// per-layer slot count (small + large)
    pub(super) nsl: Vec<usize>,
    /// per-layer small-tier slot count (local slots `0..nsl_s[l]`)
    pub(super) nsl_s: Vec<usize>,
    /// per-layer large-tier slot stride (bytes; local slots `nsl_s[l]..nsl[l]`)
    pub(super) strides: Vec<usize>,
    /// per-layer small-tier slot stride (bytes; equals `strides[l]` when 1-tier)
    pub(super) small_strides: Vec<usize>,
    /// per-layer region byte offset inside `cache`
    pub(super) reg_off: Vec<u64>,
    pub(super) pager: Pager,
    /// device dispatch tables indexed by expert id: per layer, 128 experts
    /// x 9 blob-offset pointers (gate trel/suh/svh, up trel/suh/svh, down
    /// trel/suh/svh) and 8 rate bytes. Entries point at the pinned host
    /// blob (zero-copy) until the pager stages the expert into a VRAM slot,
    /// then at the slot. The fused kernels read them through the gather
    /// kernel, so router ids never reach the host.
    pub(super) desc_rows: DeviceSlice,
    pub(super) desc_rates: DeviceSlice,
    /// pinned bump buffer for async descriptor entry updates
    pub(super) desc_pin: DeviceSlice,
    /// bump offset into `desc_pin` (bytes)
    pub(super) desc_off: usize,
    /// device pager state: `n_slots` tag i32 (-1 free, >= 0 valid key,
    /// <= -2 pending fill), `n_keys` LFU counter i32, then 128 per-visit
    /// rings of 8 map i32 followed by 8 miss i32
    pub(super) dp: DeviceSlice,
    /// per-slot pending-fill part counters (i32): the fill kernel's last
    /// part to finish flips the slot's tag
    pub(super) pctl: DeviceSlice,
    /// hit/miss counters (u64[2]) maintained by the resolve kernel
    pub(super) hm: DeviceSlice,
    /// blob bytes per (layer, expert) (u64), read by the fill kernel
    pub(super) bytes_tab: DeviceSlice,
    /// H2D fill bytes staged by the fill kernel since load (u64)
    pub(super) fill_bytes: DeviceSlice,
    /// host backing for routed experts: either all pinned blobs (Dedicated)
    /// or adaptive `SmartMemory` + small pinned staging ring (Desktop/paged).
    pub(super) host: HostBacking,
    pub(super) geom: Vec<Box<[ExpertGeom]>>,
    /// high-priority H2D staging stream (legacy host-pump and paged paths)
    pub(super) h2d: CudaStream,
    /// compute-stream gates: m>=2 gate/up, all gate/up, m>=2 down, all pieces
    pub(super) ev_gu_hi: CudaEvent,
    pub(super) ev_gu: CudaEvent,
    pub(super) ev_dn_hi: CudaEvent,
    pub(super) ev_dn: CudaEvent,
    /// permanently VRAM-resident `down.suh` vectors in `Paged` mode (6.75 MiB)
    pub(super) down_suh: Option<ResidentDownSuh>,
    /// compute-stream progress gate: the fill stream waits this before
    /// overwriting slots, so a refill can never race a still-queued gemv
    /// that reads the slot it evicts (the pager has no GPU-side occupancy)
    pub(super) ev_cd: CudaEvent,
    /// bytes staged H2D since load (legacy host-pump path)
    pub staged_bytes: u64,
}
impl ExpertPool {
    /// Load expert geometry, allocate the VRAM slot arena, and initialize
    /// either pinned host blobs (`InklingHostMode::Pinned`) or adaptive
    /// `SmartMemory` + small staging ring (`InklingHostMode::Paged`).
    ///
    /// # Errors
    /// Missing tensors, unsupported shapes, or CUDA failures.
    #[expect(clippy::too_many_lines, reason = "one linear load pipeline: classify, size, back, table, upload")]
    pub(super) fn load(
        md: ModelDir,
        mem: &mut OwnedAllocs,
        host_mode: InklingHostMode,
        cache_drop: CacheDrop,
    ) -> Result<Self> {
        let n_layers = 24usize;
        let mut geom: Vec<Vec<Option<ExpertGeom>>> =
            (0..n_layers).map(|_| (0..128).map(|_| None).collect()).collect();
        let mut layer_bytes = vec![0usize; n_layers];
        let mut layer_used = vec![0usize; n_layers];
        for e in &md.experts {
            let l = usize::try_from(e.layer).map_err(|_| Error::Format("expert layer".into()))?;
            let x = usize::try_from(e.expert).map_err(|_| Error::Format("expert index".into()))?;
            if l >= n_layers || x >= 128 {
                return Err(Error::Format(format!("expert {l}.{x} out of range")));
            }
            let g = expert_geom(e, layer_used[l].div_ceil(256) * 256)?;
            layer_used[l] += g.bytes;
            layer_bytes[l] = layer_bytes[l].max(g.bytes);
            geom[l][x] = Some(g);
        }
        let geom: Vec<Box<[ExpertGeom]>> = geom
            .into_iter()
            .map(|v| {
                v.into_iter()
                    .map(|g| g.ok_or_else(|| Error::Format("expert slot missing".into())))
                    .collect::<Result<Vec<_>>>()
                    .map(Vec::into_boxed_slice)
            })
            .collect::<Result<Vec<_>>>()?;
        let h2d = CudaStream::with_priority(-1)?;
        // Keep all `down.suh` vectors resident in VRAM for `Paged` mode before
        // sizing `cache`, so `pool_bytes` accounts for the 6.75 MiB allocation.
        let down_suh = if host_mode == InklingHostMode::Paged {
            Some(ResidentDownSuh::load(&md, &geom, mem, &h2d)?)
        } else {
            None
        };
        let slot_stride = layer_bytes.iter().copied().max().unwrap_or(1).div_ceil(256) * 256;
        // Use the 2-tier per-layer pool for both Pinned (dev pager) and Paged
        // modes whenever fused MoE is enabled. Only a non-fused fallback keeps
        // the old uniform global pool.
        let use_tiered = FUSED_MOE.load(std::sync::atomic::Ordering::Relaxed)
            && (fused_dev_pager() || host_mode == InklingHostMode::Paged);
        let (bases, nsl, nsl_s, strides, small_strides, cache_bytes) = if use_tiered {
            let plan = plan_tiered_pool(&geom, &layer_bytes, &layer_used, pool_bytes(slot_stride));
            (plan.bases, plan.nsl, plan.nsl_s, plan.strides, plan.small_strides, plan.cache_bytes)
        } else {
            let budget = pool_bytes(slot_stride);
            let n = (budget / slot_stride).clamp(1, n_layers * 128);
            let mut nsl = vec![0usize; n_layers];
            nsl[0] = n;
            let strides = vec![slot_stride; n_layers];
            (vec![0u32; n_layers], nsl.clone(), nsl, strides.clone(), strides, n * slot_stride)
        };
        let n_slots: usize = nsl.iter().sum();
        let reg_off: Vec<u64> = (0..n_layers)
            .scan(0u64, |acc, l| {
                let o = *acc;
                let ns = u64::try_from(nsl_s[l]).unwrap_or(0);
                let nl = u64::try_from(nsl[l].saturating_sub(nsl_s[l])).unwrap_or(0);
                *acc += ns * u64::try_from(small_strides[l]).unwrap_or(0)
                    + nl * u64::try_from(strides[l]).unwrap_or(0);
                Some(o)
            })
            .collect();
        let cache = mem.alloc_bytes(cache_bytes)?;
        let pager = Pager::new(
            ExpertLayout {
                bytes_per_expert: layer_bytes.clone(),
                n_expert: 128,
                n_expert_used: 8,
            },
            n_layers,
            n_slots * slot_stride,
        );
        let runtime = inkwell_core::runtime_config::RuntimeConfig::global()?;
        let host = match host_mode {
            InklingHostMode::Pinned => {
                // Pin the host copies, then fill them in place from the mmaps
                // (releasing shard pages every 8 experts when streaming drops).
                let experts = ExpertIndex::new(&md.experts, n_layers, 128)?;
                let pinned = layer_used
                    .iter()
                    .map(|&bytes| mem.pin_host(bytes))
                    .collect::<Result<Vec<_>>>()?;
                let mut blobs: Vec<&mut [u8]> = pinned
                    .iter()
                    // SAFETY: each buffer is its own live pinned allocation of
                    // `len` bytes, owned by `mem`; nothing else touches it
                    // during the fill.
                    .map(|buf| unsafe { std::slice::from_raw_parts_mut(buf.as_ptr(), buf.len()) })
                    .collect();
                fill_layers(&mut blobs, |l, dst| {
                    fill_layer(&md, &experts, l, &geom[l], dst, cache_drop)
                })?;
                // Close shard mappings immediately so subsequent fadvise can
                // drop every clean page left over from the copy.
                drop(md);
                HostBacking::Pinned(pinned)
            }
            InklingHostMode::Paged => {
                let host_pager = HostTierPager::new(
                    nsl.clone(),
                    nsl_s.clone(),
                    bases.clone(),
                    strides.clone(),
                    small_strides.clone(),
                    reg_off.clone(),
                ); // Static 2-tier 5:2 layout; global arena regressed decode via per-miss scan, fragmentation, and churn.
                let paged = PagedHost::new(
                    md,
                    mem,
                    runtime.resources().host_ram_mb,
                    n_layers,
                    slot_stride,
                    host_pager,
                )?;
                HostBacking::Paged(paged)
            }
        };
        let ev_gu_hi = CudaEvent::dependency()?;
        let ev_gu = CudaEvent::dependency()?;
        let ev_dn_hi = CudaEvent::dependency()?;
        let ev_dn = CudaEvent::dependency()?;
        let ev_cd = CudaEvent::dependency()?;
        // dispatch tables: in Pinned mode every expert starts addressed at
        // its pinned host blob; in Paged mode entries start zeroed and are
        // populated on Fill / Overflow (and refreshed after chunked prefill).
        // Rates are static in both modes.
        let desc_rows = mem.alloc_bytes(n_layers * 128 * 9 * 8)?;
        let desc_rates = mem.alloc_bytes(n_layers * 128 * 8)?;
        let desc_pin = mem.pin_host(4 << 20)?;
        let n_keys = n_layers * 128;
        // tags + LFU counters + 128 per-visit rings of 8 map/miss entries
        let dp = mem.alloc_bytes(n_slots * 4 + n_keys * 4 + 2 * 128 * 8 * 4)?;
        // pending-fill part counters (one per slot), resolve hit/miss stats,
        // per-expert blob sizes for the fill kernel, and its H2D byte total
        let pctl = mem.alloc_bytes(n_slots * 4)?;
        let hm = mem.alloc_bytes(16)?;
        let fill_bytes = mem.alloc_bytes(8)?;
        let bytes_tab = mem.alloc_bytes(n_layers * 128 * 8)?;
        let mut rows_h = vec![0u64; n_layers * 128 * 9];
        let mut rates_h = vec![0u8; n_layers * 128 * 8];
        let mut bytes_h = vec![0u64; n_layers * 128];
        for (l, lgeom) in geom.iter().enumerate() {
            let hb = match &host {
                HostBacking::Pinned(blobs) => Some(blobs[l].as_ptr() as usize),
                HostBacking::Paged(_) => None,
            };
            for (x, g) in lgeom.iter().enumerate() {
                if let Some(hb) = hb {
                    let eb = hb + g.host_off;
                    let t = &mut rows_h[(l * 128 + x) * 9..(l * 128 + x) * 9 + 9];
                    for (k, slot) in t.iter_mut().enumerate() {
                        *slot = (eb + g.off[k]) as u64;
                    }
                } else if let Some(ref suh) = down_suh {
                    rows_h[(l * 128 + x) * 9 + 7] = suh.ptr(l, x);
                }
                bytes_h[l * 128 + x] = g.bytes as u64;
                let r = &mut rates_h[(l * 128 + x) * 8..(l * 128 + x) * 8 + 6];
                r[0] = g.gate.rate.ka;
                r[1] = u8::from(g.gate.rate.halfk);
                r[2] = g.up.rate.ka;
                r[3] = u8::from(g.up.rate.halfk);
                r[4] = g.down.rate.ka;
                r[5] = u8::from(g.down.rate.halfk);
            }
        }
        let pin = OwnedPinned::new(rows_h.len() * 8 + rates_h.len())?;
        // SAFETY: the pinned block holds exactly rows + rates bytes and is
        // exclusively owned here until the uploads drain below.
        let base = pin.as_ptr();
        unsafe {
            base.copy_from_nonoverlapping(rows_h.as_ptr().cast::<u8>(), rows_h.len() * 8);
        }
        // SAFETY: the rates region immediately follows the rows region in `pin`.
        unsafe {
            #[expect(clippy::arithmetic_side_effects, reason = "allocation is exactly rows + rates bytes")]
            base.add(rows_h.len() * 8).copy_from_nonoverlapping(rates_h.as_ptr(), rates_h.len());
        }
        // seed the pager state: every slot free (-1), every counter, ring
        // map and miss entry -1 (the resolve overwrites the rings per visit;
        // map -1 makes the pump skip an undrained ring)
        let dp_seed_len = n_slots * 4 + n_keys * 4 + 2 * 128 * 8 * 4;
        let dp_pin = OwnedPinned::new(dp_seed_len)?;
        // SAFETY: the pinned block is exclusively owned here until the
        // upload drains below.
        unsafe {
            #[expect(clippy::cast_ptr_alignment, reason = "pinned allocs are 256-byte aligned")]
            for i in 0..n_slots + n_keys + 2 * 128 * 8 {
                dp_pin.as_ptr().cast::<i32>().add(i).write(-1);
            }
        }
        let tab_off = n_slots * 4 + 16 + 8;
        let zero_len = tab_off + n_layers * 128 * 8;
        let zero_pin = OwnedPinned::new(zero_len)?;
        // SAFETY: the pinned block is exclusively owned here until the
        // upload drains below.
        unsafe {
            std::ptr::write_bytes(zero_pin.as_ptr(), 0, tab_off);
        }
        // SAFETY: `bytes_h` lands inside the tail reserved at `tab_off`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes_h.as_ptr().cast::<u8>(),
                zero_pin.as_ptr().add(tab_off),
                n_layers * 128 * 8,
            );
        }
        let upload = (|| -> Result<()> {
            sys::memcpy_async(desc_rows.as_ptr().cast(), base.cast(), rows_h.len() * 8, sys::MEMCPY_H2D, h2d.raw())?;
            // SAFETY: base points at the rows+rates pinned block.
            let rates_src = unsafe { base.add(rows_h.len() * 8) };
            sys::memcpy_async(desc_rates.as_ptr().cast(), rates_src.cast(), rates_h.len(), sys::MEMCPY_H2D, h2d.raw())?;
            sys::memcpy_async(dp.as_ptr().cast(), dp_pin.as_ptr().cast(), dp_seed_len, sys::MEMCPY_H2D, h2d.raw())?;
            sys::memcpy_async(pctl.as_ptr().cast(), zero_pin.as_ptr().cast(), n_slots * 4, sys::MEMCPY_H2D, h2d.raw())?;
            sys::memcpy_async(hm.as_ptr().cast(), zero_pin.as_ptr().cast(), 16, sys::MEMCPY_H2D, h2d.raw())?;
            sys::memcpy_async(fill_bytes.as_ptr().cast(), zero_pin.as_ptr().cast(), 8, sys::MEMCPY_H2D, h2d.raw())?;
            // SAFETY: zero_pin is exclusively owned and the copy drains below.
            unsafe {
                sys::memcpy_async(
                    bytes_tab.as_ptr().cast(),
                    zero_pin.as_ptr().add(tab_off).cast(),
                    n_layers * 128 * 8,
                    sys::MEMCPY_H2D,
                    h2d.raw(),
                )?;
            }
            Ok(())
        })();
        // Drain the seed uploads before releasing their pinned sources (also
        // when an earlier queued upload failed), then free them immediately.
        let sync = h2d.synchronize();
        drop((pin, dp_pin, zero_pin));
        upload?;
        sync?;
        Ok(Self {
            cache,
            slot_stride,
            n_slots,
            base: bases,
            nsl,
            nsl_s,
            strides,
            small_strides,
            reg_off,
            pager,
            desc_rows,
            desc_rates,
            desc_pin,
            desc_off: 0,
            dp,
            pctl,
            hm,
            bytes_tab,
            fill_bytes,
            host,
            geom,
            h2d,
            ev_gu_hi,
            ev_gu,
            ev_dn_hi,
            ev_dn,
            down_suh,
            ev_cd,
            staged_bytes: 0,
        })
    }
    /// True when the GPU-side device pager owns the VRAM pool (only valid in
    /// [`HostBacking::Pinned`] mode).
    pub(super) fn uses_dev_pager(&self) -> bool {
        fused_dev_pager() && self.n_slots <= 3072 && matches!(self.host, HostBacking::Pinned(_))
    }
    /// True when routed experts use adaptive `SmartMemory` / SSD host backing.
    pub(super) fn is_paged(&self) -> bool {
        matches!(self.host, HostBacking::Paged(_))
    }
    /// Total host-pinned expert bytes held by the pool (all 3,072 blobs in
    /// `Pinned` mode, or just the small H2D staging ring in `Paged` mode).
    pub(super) fn total_host_bytes(&self) -> usize {
        match &self.host {
            HostBacking::Pinned(blobs) => blobs.iter().map(DeviceSlice::len).sum(),
            HostBacking::Paged(ph) => ph.stage.len().saturating_add(ph.overflow_extra_bytes()),
        }
    }
    /// Coalesce `MADV_WILLNEED` across cold misses in `Paged` mode (no-op when pinned).
    pub(super) fn prefetch_experts(&self, layer: usize, experts: &[usize]) {
        if let HostBacking::Paged(ph) = &self.host {
            ph.prefetch_experts(layer, experts);
        }
    }
    /// Permanently resident `down.suh` device address for flat `layer * 128 + expert`.
    #[inline]
    pub(super) fn down_suh_ptr_flat(&self, flat: usize) -> Option<u64> {
        self.down_suh.as_ref().map(|s| s.ptr_flat(flat))
    }
    /// Build the full `desc_rows` host image for `Paged` mode from the current
    /// `HostTierPager` VRAM residency (used after chunked prefill writeback).
    pub(super) fn paged_desc_rows_bytes(&self) -> Option<Vec<u8>> {
        let HostBacking::Paged(ph) = &self.host else {
            return None;
        };
        Some(ph.desc_rows_bytes(&self.geom, self.cache.as_ptr() as usize, self.down_suh.as_ref()))
    }
    /// Zero the device pager's LFU counters at a session boundary while
    /// keeping slotted experts resident, matching `Pager::decay_uses`.
    pub(super) fn decay_lfu(&self, stream: &CudaStream) -> Result<()> {
        decay_lfu_in(&self.dp, self.n_slots, self.geom.len(), stream)
    }
}
/// Byte range `(offset, len)` of the LFU counter table inside the pager
/// state `dp`: `n_slots` tag i32 entries followed by `n_layers * 128`
/// counters. Validates the range against `dp_len`.
pub(super) fn lfu_counter_range(dp_len: usize, n_slots: usize, n_layers: usize) -> Result<(usize, usize)> {
    let offset = n_slots
        .checked_mul(4)
        .ok_or_else(|| Error::Invalid("LFU counter offset overflow".into()))?;
    let len = n_layers
        .checked_mul(128)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error::Invalid("LFU counter length overflow".into()))?;
    let end = offset
        .checked_add(len)
        .ok_or_else(|| Error::Invalid("LFU counter range overflow".into()))?;
    if end > dp_len {
        return Err(Error::Invalid(format!(
            "LFU counters {offset}..{end} exceed pager state {dp_len} bytes"
        )));
    }
    Ok((offset, len))
}
/// Zero the LFU counters inside pager state `dp`, leaving the adjacent tag
/// table and per-visit rings untouched.
pub(super) fn decay_lfu_in(
    dp: &DeviceSlice,
    n_slots: usize,
    n_layers: usize,
    stream: &CudaStream,
) -> Result<()> {
    let (offset, len) = lfu_counter_range(dp.len(), n_slots, n_layers)?;
    if len == 0 {
        return Ok(());
    }
    // SAFETY: the checked range lies inside the live `dp` allocation.
    unsafe { sys::memset_async(dp.as_ptr().add(offset).cast(), 0, len, stream.raw()) }
}
