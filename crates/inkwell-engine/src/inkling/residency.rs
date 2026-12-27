use inkwell_core::{Error, Result};
use inkwell_cuda::{sys, CudaEvent, CudaStream, DeviceSlice};
use inkwell_pager::{ExpertLayout, Pager};
use inkwell_st::ModelDir;
use super::weights::{rate_of, nky_of, ProjGeom, ExpertGeom};
use super::scratch::{OwnedAllocs, OwnedPinned};
use super::expert_copy::{geom_proj_base, copy_expert};
use super::helpers::fused_dev_pager;

/// How many pool slots to allocate. Env override `INKWELL_POOL_MB` (absolute)
/// else free VRAM after the fixed allocations minus `INKWELL_POOL_RESERVE_MB`
/// (desktop margin), capped at one slot per expert.
pub(super) fn pool_bytes(slot_stride: usize) -> usize {
    let n_experts: usize = 24 * 128;
    let cap = n_experts.saturating_mul(slot_stride);
    let resources = inkwell_core::runtime_config::RuntimeConfig::global().ok().map(inkwell_core::runtime_config::RuntimeConfig::resources);
    if let Some(mib) = resources.and_then(|cfg| cfg.pool_mb) {
        return (mib << 20).min(cap);
    }
    let reserve = resources.and_then(|cfg| cfg.pool_reserve_mib).unwrap_or(1504) << 20;
    let free = sys::device_info(0).map_or(0, |i| i.free_mem);
    // 90% cap: free_mem drifts (desktop spikes, internal driver pools) and a
    // failed pool alloc aborts the load
    free.saturating_sub(reserve).min(free / 10 * 9).min(cap).max(slot_stride)
}

/// Exclusive prefix sums of `v` (region base slot ids; totals stay <= 2048,
/// far below u32 wrap).
#[expect(clippy::cast_possible_truncation, reason = "slot totals <= 2048")]
pub(super) fn prefix_sums(v: &[usize]) -> Vec<u32> {
    let mut out = Vec::with_capacity(v.len());
    let mut acc = 0u32;
    for &x in v {
        out.push(acc);
        acc += x as u32;
    }
    out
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

/// The VRAM expert pool: one device arena split into per-layer regions of
/// per-layer-stride slots (a layer's slots only hold its own experts, and
/// each region's stride fits that layer's largest blob instead of the
/// global worst case), pinned host copies of every expert blob, and the
/// device pager state. In the default device-pager path, a slot is a
/// layer-private resource: the resolve kernel only searches and evicts
/// inside the routed layer's region, so hot experts of one layer can never
/// thrash another layer's residents. `INKWELL_NO_DEV_PAGER=1` (legacy host
/// pump) keeps the old uniform-stride global pool.
pub(super) struct ExpertPool {
    pub(super) cache: DeviceSlice,
    /// max slot stride across layers (legacy uniform stride; stats)
    pub(super) slot_stride: usize,
    /// total slots across all layer regions
    pub(super) n_slots: usize,
    /// per-layer region base (global slot id offset)
    pub(super) base: Vec<u32>,
    /// per-layer slot count
    pub(super) nsl: Vec<usize>,
    /// per-layer slot stride (bytes)
    pub(super) strides: Vec<usize>,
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
    /// per-layer pinned host blobs: 128 expert blobs back to back
    pub(super) host: Vec<DeviceSlice>,
    pub(super) geom: Vec<Box<[ExpertGeom]>>,
    /// high-priority H2D staging stream (legacy host-pump path)
    pub(super) h2d: CudaStream,
    /// compute-stream gates: gate/up pieces staged, all pieces staged
    pub(super) ev_gu: CudaEvent,
    pub(super) ev_dn: CudaEvent,
    /// compute-stream progress gate: the fill stream waits this before
    /// overwriting slots, so a refill can never race a still-queued gemv
    /// that reads the slot it evicts (the pager has no GPU-side occupancy)
    pub(super) ev_cd: CudaEvent,
    /// bytes staged H2D since load (legacy host-pump path)
    pub staged_bytes: u64,
}

impl ExpertPool {
    /// Pin every expert blob on the host and allocate the slot arena.
    ///
    /// # Errors
    /// Missing tensors, unsupported shapes, or CUDA failures.
    #[expect(clippy::too_many_lines, reason = "one linear load pipeline: classify, pin, table, upload")]
    pub(super) fn load(md: &ModelDir, mem: &mut OwnedAllocs) -> Result<Self> {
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
        let slot_stride = layer_bytes.iter().copied().max().unwrap_or(1).div_ceil(256) * 256;
        // per-layer regions: each layer gets a private slot set whose
        // stride fits its own largest blob; coverage is proportional to the
        // layer's total expert bytes. The device pager (default) resolves,
        // evicts and fills strictly inside the routed layer's region, so a
        // layer's hot experts can never be evicted by another layer's
        // traffic and no slot wastes space on a stride it never needs.
        // INKWELL_NO_DEV_PAGER=1 keeps the uniform global pool the legacy
        // host pump was built on.
        let (bases, nsl, strides, cache_bytes) = if fused_dev_pager() {
            let strides: Vec<usize> = layer_bytes
                .iter()
                .map(|b| b.div_ceil(256) * 256)
                .collect();
            let used_total: usize = layer_used.iter().sum::<usize>().max(1);
            let avg = strides.iter().sum::<usize>() / n_layers;
            let budget = pool_bytes(avg);
            let t_slots = budget / avg.max(1);
            let mut nsl: Vec<usize> = (0..n_layers)
                .map(|l| ((t_slots * layer_used[l]) / used_total).clamp(8, 128))
                .collect();
            // fit the budget (and the resolve kernel's shared tag array):
            // shrink the regions whose bytes dominate until it fits
            loop {
                let total: usize = nsl.iter().sum();
                let bytes: usize = nsl.iter().zip(&strides).map(|(n, s)| n * s).sum();
                if (total <= 2048 && bytes <= budget) || nsl.iter().all(|&n| n <= 8) {
                    break (prefix_sums(&nsl), nsl, strides.clone(), bytes);
                }
                // drop one slot from the region with the largest footprint
                let worst = (0..n_layers)
                    .filter(|&l| nsl[l] > 8)
                    .max_by_key(|&l| nsl[l] * strides[l])
                    .unwrap_or(0);
                nsl[worst] -= 1;
            }
        } else {
            let budget = pool_bytes(slot_stride);
            let n = (budget / slot_stride).clamp(1, n_layers * 128);
            // legacy uniform pool: one global slot set; nsl only feeds the
            // n_slots total the stats and pager gate read
            let mut nsl = vec![0usize; n_layers];
            nsl[0] = n;
            (vec![0u32; n_layers], nsl, vec![slot_stride; n_layers], n * slot_stride)
        };
        let n_slots: usize = nsl.iter().sum();
        let reg_off: Vec<u64> = nsl
            .iter()
            .zip(&strides)
            .scan(0u64, |acc, (n, s)| {
                let o = *acc;
                *acc += u64::try_from(*n).unwrap_or(0) * u64::try_from(*s).unwrap_or(0);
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
        let required_host = layer_used.iter().sum::<usize>();
        let runtime = inkwell_core::runtime_config::RuntimeConfig::global()?;
        let available = crate::smart_mem::available_bytes();
        let reserve_mib = runtime.resources().host_ram_reserve_mib;
        let host_budget = crate::smart_mem::expert_pin_budget(available, runtime.resources());
        if required_host > host_budget {
            return Err(Error::Invalid(format!(
                "Inkling pinned expert storage exceeds the host RAM budget (needed_mib={}, available_mib={}, reserve_mib={reserve_mib}, budget_mib={}). Close memory-heavy applications or use --profile dedicated on a dedicated machine.",
                required_host.div_ceil(1 << 20), available >> 20, host_budget >> 20,
            )));
        }
        // Pin the host copies, then fill them in place from the mmaps.
        let mut host = Vec::with_capacity(n_layers);
        for (l, lgeom) in geom.iter().enumerate() {
            let buf = mem.pin_host(layer_used[l])?;
            let ptr = buf.as_ptr();
            for (x, g) in lgeom.iter().enumerate() {
                copy_expert(md, &geom_proj_base(&md.experts, l, x, 0)?, ptr, g.host_off + g.off[0], g.gate.trel_bytes())?;
                copy_expert(md, &geom_proj_base(&md.experts, l, x, 1)?, ptr, g.host_off + g.off[3], g.up.trel_bytes())?;
                copy_expert(md, &geom_proj_base(&md.experts, l, x, 2)?, ptr, g.host_off + g.off[6], g.down.trel_bytes())?;
            }
            host.push(buf);
        }
        let h2d = CudaStream::with_priority(-1)?;
        let ev_gu = CudaEvent::dependency()?;
        let ev_dn = CudaEvent::dependency()?;
        let ev_cd = CudaEvent::dependency()?;
        // dispatch tables: every expert starts addressed at its pinned host
        // blob (zero-copy reads inside the gemv); the pump rewrites entries
        // to VRAM slots as the pager stages them. Rates are static.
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
            let hb = host[l].as_ptr() as usize;
            for (x, g) in lgeom.iter().enumerate() {
                let eb = hb + g.host_off;
                let t = &mut rows_h[(l * 128 + x) * 9..(l * 128 + x) * 9 + 9];
                for (k, slot) in t.iter_mut().enumerate() {
                    *slot = (eb + g.off[k]) as u64;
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
        // pending part counters, stats counters and the fill kernel's byte
        // table start zeroed; one pinned seed image covers all of them. The
        // byte table lands at its upload offset FIRST, before any of the
        // async copies are queued: the copies read the pinned block on the
        // h2d stream, so a later host write could race an earlier queued
        // copy and seed a counter with blob bytes.
        let tab_off = n_slots * 4 + 16 + 8;
        let zero_len = tab_off + n_layers * 128 * 8;
        let zero_pin = OwnedPinned::new(zero_len)?;
        // SAFETY: the pinned block is exclusively owned here until the
        // upload drains below.
        unsafe {
            std::ptr::write_bytes(zero_pin.as_ptr(), 0, tab_off);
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
            strides,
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
            ev_gu,
            ev_dn,
            ev_cd,
            staged_bytes: 0,
        })
    }

    pub(super) fn total_host_bytes(&self) -> usize {
        self.host.iter().map(DeviceSlice::len).sum()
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
