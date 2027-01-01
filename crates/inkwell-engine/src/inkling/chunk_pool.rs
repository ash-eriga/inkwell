//! Host-side mirror of the device expert pool for chunked prefill.

use inkwell_core::{Error, Result};
use inkwell_cuda::sys;

use super::chunk::CS;
use super::residency::{ExpertPool, HostBacking};

/// Host-side mirror of the device expert pool's residency during a chunked
/// prefill call. The prefill path promotes the hottest active experts of each
/// layer into the layer's pool slots and writes the tag array, LFU counters
/// and pager stats back before returning, so serial decode sees a coherent,
/// warmed cache.
pub(super) struct PoolCache {
    pub(super) nsl: Vec<usize>,
    pub(super) nsl_s: Vec<usize>,
    pub(super) base: Vec<u32>,
    pub(super) strides: Vec<usize>,
    pub(super) small_strides: Vec<usize>,
    pub(super) reg_off: Vec<u64>,
    pub(super) tags: Vec<i32>,
    /// Device LFU counters (`dp` after the tag table), one per (layer, expert).
    pub(super) cnt: Vec<i32>,
    pub(super) map: Vec<Vec<Option<usize>>>,
    pub(super) slot_expert: Vec<Vec<Option<usize>>>,
    /// Pager hit/miss/H2D-byte deltas accumulated for this prefill call.
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) fill_bytes: u64,
    /// Global exact-size byte arena mirror (present in `HostBacking::Paged`).
    pub(super) arena: Option<crate::inkling_arena::GlobalArena>,
}

impl PoolCache {
    pub(super) fn new(pool: &ExpertPool) -> Result<Self> {
        let nslots = pool.n_slots;
        if nslots == 0 || nslots > 3072 {
            return Err(Error::Invalid("expert pool outside chunk pager range".into()));
        }
        if let HostBacking::Paged(ph) = &pool.host {
            return Ok(Self {
                nsl: ph.pager.nsl.clone(),
                nsl_s: ph.pager.nsl_s.clone(),
                base: ph.pager.base.clone(),
                strides: ph.pager.strides.clone(),
                small_strides: ph.pager.small_strides.clone(),
                reg_off: ph.pager.reg_off.clone(),
                tags: ph.pager.tags(),
                cnt: ph.pager.cnt.clone(),
                map: ph.pager.map.clone(),
                slot_expert: ph.pager.slot_expert.clone(),
                hits: 0,
                misses: 0,
                fill_bytes: 0,
                arena: ph.pager.arena.clone(),
            });
        }
        let n_layers = pool.geom.len();
        let n_keys = n_layers * 128;
        // The tag table and LFU counters are contiguous at the start of `dp`.
        let mut raw = vec![0i32; nslots + n_keys];
        // SAFETY: raw is a host buffer of nslots + n_keys i32 and `dp` starts
        // with exactly that many entries.
        sys::memcpy(
            raw.as_mut_ptr().cast(),
            pool.dp.as_ptr().cast(),
            (nslots + n_keys) * 4,
            sys::MEMCPY_D2H,
        )?;
        let cnt = raw.split_off(nslots);
        let mut tags = raw;
        let mut map = vec![vec![None; 128]; n_layers];
        let mut slot_expert: Vec<Vec<Option<usize>>> =
            pool.nsl.iter().map(|&n| vec![None; n]).collect();
        for l in 0..n_layers {
            let base = pool.base[l] as usize;
            for j in 0..pool.nsl[l] {
                let tag = tags[base + j];
                if tag >= 0 {
                    let key = tag as usize;
                    if key / 128 == l {
                        let e = key % 128;
                        if map[l][e].is_none() {
                            map[l][e] = Some(j);
                            slot_expert[l][j] = Some(e);
                        }
                    }
                } else {
                    tags[base + j] = -1;
                }
            }
        }
        Ok(Self {
            nsl: pool.nsl.clone(),
            nsl_s: pool.nsl_s.clone(),
            base: pool.base.clone(),
            strides: pool.strides.clone(),
            small_strides: pool.small_strides.clone(),
            reg_off: pool.reg_off.clone(),
            tags,
            cnt,
            map,
            slot_expert,
            hits: 0,
            misses: 0,
            fill_bytes: 0,
            arena: None,
        })
    }

    pub(super) fn expert_off(&self, layer: usize, expert: usize) -> Option<usize> {
        if let Some(arena) = self.arena.as_ref() {
            return arena.get(layer, expert);
        }
        self.map[layer][expert].map(|local| self.slot_off(layer, local))
    }

    pub(super) fn slot_off(&self, layer: usize, local: usize) -> usize {
        let ns = self.nsl_s[layer];
        let ss = self.small_strides[layer];
        let reg = self.reg_off[layer] as usize;
        if local < ns {
            reg + local * ss
        } else {
            reg + ns * ss + (local - ns) * self.strides[layer]
        }
    }

    pub(super) fn dp_bytes(&self) -> Vec<u8> {
        self.tags
            .iter()
            .chain(self.cnt.iter())
            .flat_map(|t| t.to_le_bytes())
            .collect()
    }

    /// Age the LFU counters at a prefill/session boundary, matching the
    /// serial pager's `decay_uses`: every counter returns to zero while the
    /// residency map (tags) stays intact, so previously hot experts lose
    /// their eviction advantage without forcing reloads.
    pub(super) fn decay(&mut self) {
        self.cnt.fill(0);
    }

    /// Update LFU counters and hit/miss stats for `layer` without promoting
    /// any new experts into VRAM (avoids mid-macro-block `PCIe` churn).
    pub(super) fn account_layer(&mut self, layer: usize, pair_counts: &[usize; 128]) {
        let cnt_base = layer * 128;
        for (e, &count) in pair_counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let add = i32::try_from(count).unwrap_or(i32::MAX);
            self.cnt[cnt_base + e] = self.cnt[cnt_base + e].saturating_add(add);
            let pairs = u64::try_from(count).unwrap_or(u64::MAX);
            if self.expert_off(layer, e).is_some() {
                self.hits = self.hits.saturating_add(pairs);
            } else {
                self.misses = self.misses.saturating_add(pairs);
            }
        }
    }

    /// Promote the layer's hottest active experts into its pool slots. Any
    /// expert needing a new slot is copied from its pinned host blob on
    /// `stream`. With the compute stream, stream order makes the copy visible
    /// to the visit's kernels; with any other stream the caller must have
    /// drained the readers of evicted slots and must wait before using the
    /// returned experts.
    /// The LFU counters and pager hit/miss/H2D-byte stats are mirrored with
    /// the serial pager's semantics over the chunk's routed pairs.
    pub(super) fn plan_layer(
        &mut self,
        pool: &mut ExpertPool,
        stream: sys::cudaStream_t,
        layer: usize,
        pair_counts: &[usize; 128],
    ) -> Result<Vec<usize>> {
        if let Some(arena) = self.arena.as_mut() {
            let mut stats = crate::inkling_arena::ArenaStats {
                hits: &mut self.hits, misses: &mut self.misses, fill_bytes: &mut self.fill_bytes,
            };
            let smart_ref = match &pool.host {
                HostBacking::Paged(ph) => ph.smart.as_ref(),
                HostBacking::Pinned(_) => None,
            };
            let prom = arena.plan_prefill_layer(
                layer, pair_counts, &mut self.cnt, &mut stats,
                |e| pool.geom[layer][e].bytes,
                |l, e| smart_ref.map_or(2, |sm| sm.tier_rank((u32::try_from(l).unwrap_or(0), u32::try_from(e).unwrap_or(0)))),
            );
            let evicted: Vec<(u8, u8)> = arena.take_evicted().collect();
            if prom.is_empty() {
                if !evicted.is_empty() {
                    if let HostBacking::Paged(ph) = &mut pool.host {
                        if let Some(sm) = ph.smart.as_mut() {
                            for (el, ex) in evicted {
                                sm.clear_vram_resident((u32::from(el), u32::from(ex)));
                            }
                        }
                    }
                }
                return Ok(Vec::new());
            }
            if let HostBacking::Paged(ph) = &mut pool.host {
                if let Some(sm) = ph.smart.as_mut() {
                    for (el, ex) in evicted {
                        sm.clear_vram_resident((u32::from(el), u32::from(ex)));
                    }
                    let lu = u32::try_from(layer).unwrap_or(0);
                    for &(e, _) in &prom {
                        sm.set_vram_resident((lu, u32::try_from(e).unwrap_or(0)));
                    }
                }
            }
            let ids: Vec<usize> = prom.iter().map(|&(e, _)| e).collect();
            pool.prefetch_experts(layer, &ids);
            let mut wave_items = Vec::with_capacity(prom.len());
            let mut wave_bytes = 0u64;
            for &(e, off) in &prom {
                wave_bytes = wave_bytes.saturating_add(pool.geom[layer][e].bytes as u64);
                // SAFETY: `off` lies inside the pool cache covering `geom[layer][e].bytes`.
                wave_items.push((e, unsafe { pool.cache.as_ptr().add(off) }));
            }
            let admit = pool.fill_admit_policy();
            pool.copy_wave_h2d(layer, &wave_items, stream, admit)?;
            CS[1].fetch_add(wave_bytes, std::sync::atomic::Ordering::Relaxed);
            CS[3].fetch_add(ids.len() as u64, std::sync::atomic::Ordering::Relaxed);
            return Ok(ids);
        }
        let n = self.nsl[layer];
        let active: Vec<usize> = (0..128).filter(|&e| pair_counts[e] > 0).collect();
        if n == 0 || active.is_empty() {
            return Ok(Vec::new());
        }
        let cnt_base = layer * 128;
        for &e in &active {
            let add = i32::try_from(pair_counts[e]).unwrap_or(i32::MAX);
            self.cnt[cnt_base + e] = self.cnt[cnt_base + e].saturating_add(add);
        }
        let mut was_resident = [false; 128];
        for &e in &active {
            was_resident[e] = self.map[layer][e].is_some();
        }
        let small_stride = self.small_strides[layer];
        let n_small = self.nsl_s[layer];
        let mut active_small: Vec<usize> = Vec::new();
        let mut active_large: Vec<usize> = Vec::new();
        for &e in &active {
            if pool.geom[layer][e].bytes <= small_stride {
                active_small.push(e);
            } else {
                active_large.push(e);
            }
        }
        let mut promoted: Vec<usize> = Vec::new();
        for (mut tier_active, lo, hi) in [
            (active_small, 0usize, n_small),
            (active_large, n_small, n),
        ] {
            let cap = hi.saturating_sub(lo);
            if cap == 0 || tier_active.is_empty() {
                continue;
            }
            tier_active.sort_unstable_by(|&a, &b| {
                self.cnt[cnt_base + b].cmp(&self.cnt[cnt_base + a]).then(a.cmp(&b))
            });
            let take = tier_active.len().min(cap);
            let mut desired = [false; 128];
            for &e in &tier_active[..take] {
                desired[e] = true;
            }
            // A slot already holding a desired expert stays untouched.
            let mut missing: Vec<usize> = tier_active[..take]
                .iter()
                .copied()
                .filter(|&e| self.map[layer][e].is_none())
                .collect();
            promoted.extend_from_slice(&missing);
            if !missing.is_empty() {
                // Candidate victims inside this size-class range: free slots
                // sort before occupied ones, then coldest counter first.
                let mut victims: Vec<(bool, i32, usize)> = Vec::new();
                for j in lo..hi {
                    let keep = self.slot_expert[layer][j].is_some_and(|e| desired[e]);
                    if !keep {
                        let (occupied, score) = match self.slot_expert[layer][j] {
                            Some(e) => (true, self.cnt[cnt_base + e]),
                            None => (false, 0),
                        };
                        victims.push((occupied, score, j));
                    }
                }
                victims.sort_unstable();
                if missing.len() > victims.len() {
                    return Err(Error::Invalid("expert pool promotion has too few slots".into()));
                }
                pool.prefetch_experts(layer, &missing);
                let mut wave_items = Vec::with_capacity(missing.len());
                let mut wave_bytes = 0u64;
                let wave_cnt = missing.len() as u64;
                for (e, (_, _, slot)) in missing.drain(..).zip(victims.into_iter()) {
                    let evicted = self.slot_expert[layer][slot];
                    if let Some(old) = evicted {
                        self.map[layer][old] = None;
                    }
                    pool.note_vram_fill(layer, e, evicted);
                    let bytes = pool.geom[layer][e].bytes;
                    let off = self.slot_off(layer, slot);
                    // SAFETY: slot lies inside the pool cache allocation.
                    let dst = unsafe { pool.cache.as_ptr().add(off) };
                    wave_items.push((e, dst));
                    wave_bytes = wave_bytes.saturating_add(bytes as u64);
                    self.slot_expert[layer][slot] = Some(e);
                    self.map[layer][e] = Some(slot);
                    self.tags[self.base[layer] as usize + slot] = i32::try_from(layer * 128 + e)
                        .map_err(|_| Error::Invalid("expert key exceeds i32".into()))?;
                }
                let admit = pool.fill_admit_policy();
                pool.copy_wave_h2d(layer, &wave_items, stream, admit)?;
                CS[1].fetch_add(wave_bytes, std::sync::atomic::Ordering::Relaxed);
                CS[3].fetch_add(wave_cnt, std::sync::atomic::Ordering::Relaxed);
                self.fill_bytes = self.fill_bytes.saturating_add(wave_bytes);
            }
        }
        // Account against final residence: a promoted expert's first routed
        // pair misses (the fill) and later ones hit, as serial decode would
        // over the chunk's tokens; an expert left cold (no pool slot) misses
        // on every routed pair.
        for &e in &active {
            let pairs = u64::try_from(pair_counts[e]).unwrap_or(u64::MAX);
            if self.map[layer][e].is_some() {
                if was_resident[e] {
                    self.hits = self.hits.saturating_add(pairs);
                } else {
                    self.misses = self.misses.saturating_add(1);
                    self.hits = self.hits.saturating_add(pairs.saturating_sub(1));
                }
            } else {
                self.misses = self.misses.saturating_add(pairs);
            }
        }
        Ok(promoted)
    }
}
