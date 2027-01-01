use std::time::Instant;
use inkwell_core::{Error, Result};
use inkwell_cuda::{exl3, sys};

use super::chunk::{
    cp_add, i32_of, moe_nc, ChunkScratch, PoolCache, CS, EMB, MOE_STAGE_SLOTS,
};
use super::chunk_macro_dp4a::pf_moe_dp4a_active;
use super::ffi::{
    inkwell_prefill_epilogue_gu_had_in, inkwell_prefill_gather, inkwell_prefill_group_gemv,
    inkwell_prefill_had_in_rows, inkwell_prefill_had_out_scatter_rows, inkwell_prefill_wsum,
};
use super::helpers::f32s;
use super::paged_host::AdmitPolicy;
use super::paged_wave::{allow_lookahead_prefetch, host_ram_reserve_bytes};
use super::InklingEngine;

pub(super) const ALL_128: [usize; 128] = {
    let mut a = [0usize; 128];
    let mut i = 0usize;
    while i < 128 {
        a[i] = i;
        i += 1;
    }
    a
};

pub(super) fn group_router_ids(rb: &[f32], c: usize) -> Result<(Vec<Vec<usize>>, [usize; 128])> {
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); 128];
    let mut pair_counts = [0usize; 128];
    for t in 0..c {
        let base = t * 16;
        for s in 0..8 {
            let e = f32::to_bits(rb[base + 8 + s]) as usize;
            if e >= 128 {
                return Err(Error::Invalid("router expert id out of range".into()));
            }
            groups[e].push(t * 8 + s);
            pair_counts[e] += 1;
        }
    }
    Ok((groups, pair_counts))
}

impl InklingEngine {
    pub(super) fn prefetch_next_layer_experts(&self, layer_ix: usize, next_layer: Option<usize>) {
        if let Some(nl) = next_layer {
            if nl != layer_ix && self.pool.is_paged()
                && allow_lookahead_prefetch(crate::smart_mem::available_bytes(), host_ram_reserve_bytes())
            {
                self.pool.prefetch_experts(nl, &ALL_128);
            }
        }
    }

    #[expect(clippy::too_many_lines, reason = "one grouped MoE pass over the chunk")]
    pub(super) fn chunk_moe(
        &mut self,
        ch: &mut ChunkScratch,
        layer_ix: usize,
        next_layer: Option<usize>,
        c: usize,
        cache: &mut PoolCache,
    ) -> Result<()> {
        // Router weights/ids are on device; one 64 B-per-token readback gives
        // the host the ids needed to group pairs by expert.
        let t0 = Instant::now();
        let pin = Self::d2h(&mut self.down, &self.stream, &[(&ch.route_out, c * 16)])?;
        // d2h synchronized self.stream, so all prior H2D copies from up.ring
        // have completed; reset here so 256-token chunks never exhaust up.ring.
        self.up.ring.reset();
        cp_add(2, t0);
        let t1 = Instant::now();
        let rb = f32s(&pin.as_slice()[..c * 16 * 4]);
        let (groups, pair_counts) = group_router_ids(&rb, c)?;
        let total_rows = c * 8;
        if total_rows > ch.max_rows {
            return Err(Error::Invalid("MoE row count exceeds chunk scratch".into()));
        }
        let nc = moe_nc(c);
        // Promote hot experts on self.stream so the single `hot` wave below
        // runs without fragmenting pf_group_ch2_kernel into extra launches.
        let _ = cache.plan_layer(&mut self.pool, self.stream.raw(), layer_ix, &pair_counts)?;
        let total_slots = MOE_STAGE_SLOTS.min(ch.stage_slots);
        let per_buf = (total_slots / 2).max(1);
        let stride_l = self.pool.strides[layer_ix];
        let buf_bytes = ch.stage_buf_bytes;
        let cache_base = self.pool.cache.as_ptr();
        let mut resident = [None; 128];
        for e in 0..128usize {
            if let Some(off) = cache.expert_off(layer_ix, e) {
                // SAFETY: `off` lies inside the pool cache allocation.
                resident[e] = Some(unsafe { cache_base.add(off) as usize });
            }
        }
        let mut hot: Vec<usize> = Vec::new();
        let mut cold: Vec<usize> = Vec::new();
        for e in 0..128usize {
            if groups[e].is_empty() {
                continue;
            }
            if resident[e].is_some() {
                hot.push(e);
            } else {
                cold.push(e);
            }
        }
        CS[4].fetch_add(hot.len() as u64, std::sync::atomic::Ordering::Relaxed);
        CS[5].fetch_add(cold.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let use_dp4a = pf_moe_dp4a_active() && exl3::grouped_supported();
        let mut bases = [0usize; 128];
        if use_dp4a {
            sys::memset_async(ch.moe_out.as_ptr().cast(), 0, c * EMB * 4, self.stream.raw())?;
            let active: Vec<usize> = (0..128).filter(|&e| !groups[e].is_empty()).collect();
            let mut waves: Vec<Vec<usize>> = Vec::new();
            let mut cold_waves: Vec<Vec<usize>> = Vec::new();
            for chunk in active.chunks(per_buf) {
                let mut cold_w = Vec::new();
                for &e in chunk {
                    if let Some(p) = resident[e] {
                        bases[e] = p;
                    } else {
                        cold_w.push(e);
                    }
                }
                waves.push(chunk.to_vec());
                cold_waves.push(cold_w);
            }
            self.prefetch_next_layer_experts(layer_ix, next_layer);
            if cold_waves.first().is_some_and(|w| !w.is_empty()) {
                self.prefetch_wave(ch, layer_ix, &cold_waves[0], 0, stride_l, cache)?;
                self.chunk_ev_copy[0].record(&self.pool.h2d)?;
            }
            let mut up_used = 0usize;
            for (wi, wave) in waves.iter().enumerate() {
                let b = wi % 2;
                if !cold_waves[wi].is_empty() {
                    self.stream.wait_event(&self.chunk_ev_copy[b])?;
                    let stage_ptr = ch.stage.as_ref().expect("stage").as_ptr();
                    for (j, &e) in cold_waves[wi].iter().enumerate() {
                        // SAFETY: j < per_buf and the buffer is buf_bytes large.
                        bases[e] = unsafe { stage_ptr.add(b * buf_bytes + j * stride_l) } as usize;
                    }
                }
                self.run_rows_single_chunk(ch, layer_ix, wave, &bases, &groups, &rb, c, &mut up_used)?;
                self.chunk_ev_done[b].record(&self.stream)?;
                if let Some(next) = cold_waves.get(wi + 1).filter(|w| !w.is_empty()) {
                    let nb = (wi + 1) % 2;
                    if wi + 1 >= 2 {
                        self.pool.h2d.wait_event(&self.chunk_ev_done[nb])?;
                    }
                    self.prefetch_wave(ch, layer_ix, next, nb, stride_l, cache)?;
                    self.chunk_ev_copy[nb].record(&self.pool.h2d)?;
                }
            }
            cp_add(3, t1);
            if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().profiler_policy.host_prof) {
                let ts = Instant::now();
                self.stream.synchronize()?;
                cp_add(5, ts);
            }
            return Ok(());
        }
        let cold_waves: Vec<Vec<usize>> = cold.chunks(per_buf).map(|s| s.to_vec()).collect();
        self.prefetch_next_layer_experts(layer_ix, next_layer);
        // Prefetch the first cold wave on h2d while `hot` computes on self.stream.
        if let Some(w0) = cold_waves.first() {
            self.prefetch_wave(ch, layer_ix, w0, 0, stride_l, cache)?;
            self.chunk_ev_copy[0].record(&self.pool.h2d)?;
        }
        if !hot.is_empty() {
            for &e in &hot {
                if let Some(p) = resident[e] {
                    bases[e] = p;
                }
            }
            self.launch_moe_wave(ch, layer_ix, &hot, &bases, &groups, nc)?;
        }
        for (ci, wave) in cold_waves.iter().enumerate() {
            let b = ci % 2;
            if let Some(next) = cold_waves.get(ci + 1) {
                let nb = (ci + 1) % 2;
                if ci + 1 >= 2 {
                    self.pool.h2d.wait_event(&self.chunk_ev_done[nb])?;
                }
                self.prefetch_wave(ch, layer_ix, next, nb, stride_l, cache)?;
                self.chunk_ev_copy[nb].record(&self.pool.h2d)?;
            }
            self.stream.wait_event(&self.chunk_ev_copy[b])?;
            let stage_ptr = ch.stage.as_ref().expect("stage").as_ptr();
            for (j, &e) in wave.iter().enumerate() {
                // SAFETY: j < per_buf and the buffer is buf_bytes large.
                bases[e] = unsafe { stage_ptr.add(b * buf_bytes + j * stride_l) } as usize;
            }
            self.launch_moe_wave(ch, layer_ix, wave, &bases, &groups, nc)?;
            self.chunk_ev_done[b].record(&self.stream)?;
        }
        // SAFETY: dn_all holds c*8 rows, route_out c*16, moe_out c*2304.
        unsafe {
            inkwell_prefill_wsum(
                ch.dn_all.as_f32(), ch.route_out.as_f32(), ch.moe_out.as_f32(),
                i32_of(c)?, i32_of(2304)?, self.stream.raw(),
            );
        }
        cp_add(3, t1);
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.inkling().profiler_policy.host_prof) {
            let ts = Instant::now();
            self.stream.synchronize()?;
            cp_add(5, ts);
        }
        Ok(())
    }

    pub(super) fn prefetch_wave(
        &mut self,
        ch: &ChunkScratch,
        layer_ix: usize,
        wave: &[usize],
        buf_idx: usize,
        stride_l: usize,
        cache: &mut PoolCache,
    ) -> Result<()> {
        let stage = ch.stage.ok_or_else(|| Error::Invalid("stage missing".into()))?;
        self.pool.prefetch_experts(layer_ix, wave);
        let h2d = self.pool.h2d.raw();
        let mut items = Vec::with_capacity(wave.len());
        let mut total_bytes = 0u64;
        for (j, &e) in wave.iter().enumerate() {
            let g = self.pool.geom[layer_ix][e];
            // SAFETY: buffer index and slot stay inside the staging arena.
            let dst = unsafe { stage.as_ptr().add(buf_idx * ch.stage_buf_bytes + j * stride_l) };
            items.push((e, dst));
            total_bytes = total_bytes.saturating_add(g.bytes as u64);
        }
        self.pool.copy_wave_h2d(layer_ix, &items, h2d, AdmitPolicy::Scan)?;
        CS[0].fetch_add(total_bytes, std::sync::atomic::Ordering::Relaxed);
        CS[2].fetch_add(wave.len() as u64, std::sync::atomic::Ordering::Relaxed);
        cache.fill_bytes = cache.fill_bytes.saturating_add(total_bytes);
        Ok(())
    }

    #[expect(clippy::too_many_lines, reason = "one wave's metadata build and grouped launches")]
    pub(super) fn launch_moe_wave(
        &mut self,
        ch: &mut ChunkScratch,
        layer_ix: usize,
        wave: &[usize],
        bases: &[usize; 128],
        groups: &[Vec<usize>],
        max_nc: usize,
    ) -> Result<()> {
        // Pad each expert's rows only to the nearest supported group width
        // (2/4/8) so small remainders do not waste GEMV rows.
        let mut wave_groups: Vec<(usize, usize, usize, usize)> = Vec::new();
        for &e in wave {
            let total = groups[e].len();
            let mut start = 0usize;
            while total - start > max_nc {
                wave_groups.push((e, start, max_nc, max_nc));
                start += max_nc;
            }
            let rem = total - start;
            if rem > 0 {
                let nc = if rem <= 2 {
                    2
                } else if rem <= 4 {
                    4
                } else {
                    8
                };
                wave_groups.push((e, start, rem, nc));
            }
        }
        let mut pad_rows = 0usize;
        for &(_, _, _, nc) in &wave_groups {
            pad_rows += nc;
        }
        if pad_rows > ch.max_pad_rows {
            return Err(Error::Invalid("MoE padded rows exceed chunk scratch".into()));
        }
        let mut blob: Vec<u8> = Vec::with_capacity(ch.meta.len());
        let pair_off = 0usize;
        for &(e, start, nm, nc) in &wave_groups {
            for r in 0..nc {
                let v = if r < nm {
                    i32::try_from(groups[e][start + r]).map_err(|_| Error::Invalid("pair".into()))?
                } else {
                    -1
                };
                blob.extend_from_slice(&v.to_le_bytes());
            }
        }
        let align8 = |b: &mut Vec<u8>| {
            while b.len() % 8 != 0 {
                b.push(0);
            }
        };
        align8(&mut blob);
        let mut ptr_offs = [0usize; 6];
        let proj_off = [1usize, 4, 7, 2, 5, 8];
        for (k, &off_idx) in proj_off.iter().enumerate() {
            ptr_offs[k] = blob.len();
            for &(e, _, _, nc) in &wave_groups {
                let g = self.pool.geom[layer_ix][e];
                let addr = bases[e] as u64 + g.off[off_idx] as u64;
                for _ in 0..nc {
                    blob.extend_from_slice(&addr.to_le_bytes());
                }
            }
        }
        align8(&mut blob);
        // Descriptors bucketed by (nc bucket 2/4/8, rate kk 3..=8) so each
        // grouped launch uses a zero-stack rate-specialized kernel.
        let mut buckets: Vec<Vec<Vec<Vec<u8>>>> = vec![vec![vec![Vec::new(); 6]; 3]; 3];
        let xh_base = ch.xh_rows.as_const_ptr() as u64;
        let t_base = ch.t_rows.as_const_ptr() as u64;
        let mut row_base = 0usize;
        for &(e, _, _, nc) in &wave_groups {
            let nb = match nc {
                2 => 0usize,
                4 => 1,
                _ => 2,
            };
            let g = self.pool.geom[layer_ix][e];
            for proj in 0..3usize {
                let pg = match proj {
                    0 => &g.gate,
                    1 => &g.up,
                    _ => &g.down,
                };
                let kk = 2 * u32::from(pg.rate.ka) + u32::from(pg.rate.halfk);
                if !(3..=8).contains(&kk) {
                    return Err(Error::Invalid("expert rate outside prefill kernels".into()));
                }
                let trel = bases[e] as u64 + g.off[3 * proj] as u64;
                let (xh_off, t_off) = match proj {
                    0 => (xh_base + (row_base * 2304 * 4) as u64,
                          t_base + (row_base * 1152 * 4) as u64),
                    1 => (xh_base + (row_base * 2304 * 4) as u64,
                          t_base + (((pad_rows * 1152) + row_base * 1152) as u64 * 4)),
                    _ => (xh_base + (row_base * 1152 * 4) as u64,
                          t_base + (row_base * 2304 * 4) as u64),
                };
                let d = &mut buckets[proj][nb][(kk - 3) as usize];
                d.extend_from_slice(&trel.to_le_bytes());
                d.extend_from_slice(&xh_off.to_le_bytes());
                d.extend_from_slice(&t_off.to_le_bytes());
                d.extend_from_slice(&u32::from(pg.rate.ka).to_le_bytes());
                d.extend_from_slice(&u32::from(pg.rate.halfk).to_le_bytes());
            }
            row_base += nc;
        }
        let mut desc_offs = [[[(0usize, 0usize); 6]; 3]; 3];
        for (proj, proj_buckets) in buckets.iter().enumerate() {
            for (nb, nc_buckets) in proj_buckets.iter().enumerate() {
                for (kb, descs) in nc_buckets.iter().enumerate() {
                    desc_offs[proj][nb][kb] = (blob.len(), descs.len() / 32);
                    blob.extend_from_slice(descs);
                }
            }
        }
        align8(&mut blob);
        if blob.len() > ch.meta.len() {
            return Err(Error::Invalid("MoE metadata exceeds chunk scratch".into()));
        }
        Self::h2d(&mut self.up, &self.stream, &[(ch.meta, blob)])?;
        let meta_ptr = ch.meta.as_const_ptr();
        let ptr_u64 = |off: usize| -> *const u64 {
            // SAFETY: off points inside the meta device buffer.
            unsafe { meta_ptr.add(off).cast::<u64>() }
        };
        let ptr_bytes = |off: usize| -> *const u8 {
            // SAFETY: off points inside the meta device buffer.
            unsafe { meta_ptr.add(off) }
        };
        let pair_ptr = unsafe { meta_ptr.add(pair_off) }.cast::<i32>();
        let r_i = i32_of(pad_rows)?;
        let tg_ptr = ch.t_rows.as_f32();
        // SAFETY: the compact buffers hold pad_rows rows; the metadata tables
        // cover every padded row and group.
        unsafe {
            let tu_ptr = tg_ptr.add(pad_rows * 1152);
            inkwell_prefill_gather(
                ch.fcur_n.as_f32(), pair_ptr, ch.x_batch.as_f32(), r_i, i32_of(2304)?,
                self.stream.raw(),
            );
            inkwell_prefill_had_in_rows(
                ch.x_batch.as_f32(), ch.xh_rows.as_f32(), ptr_u64(ptr_offs[0]),
                r_i, i32_of(2304)?, self.stream.raw(),
            );
            for nb in 0..3usize {
                for kb in 0..6usize {
                    let (off, count) = desc_offs[0][nb][kb];
                    if count > 0 {
                        let nc = [2i32, 4, 8][nb];
                        inkwell_prefill_group_gemv(
                            ptr_bytes(off), i32_of(count)?, 144, 72, nc, i32_of(kb + 3)?,
                            self.stream.raw(),
                        );
                    }
                }
            }
            inkwell_prefill_had_in_rows(
                ch.x_batch.as_f32(), ch.xh_rows.as_f32(), ptr_u64(ptr_offs[1]),
                r_i, i32_of(2304)?, self.stream.raw(),
            );
            for nb in 0..3usize {
                for kb in 0..6usize {
                    let (off, count) = desc_offs[1][nb][kb];
                    if count > 0 {
                        let nc = [2i32, 4, 8][nb];
                        inkwell_prefill_group_gemv(
                            ptr_bytes(off), i32_of(count)?, 144, 72, nc, i32_of(kb + 3)?,
                            self.stream.raw(),
                        );
                    }
                }
            }
            // Fused gate/up had_out + SiTU + down had_in: eliminates ch.hid_rows
            // global traffic and 1 launch per wave.
            inkwell_prefill_epilogue_gu_had_in(
                tg_ptr, tu_ptr, ch.xh_rows.as_f32(), ptr_u64(ptr_offs[3]),
                ptr_u64(ptr_offs[4]), ptr_u64(ptr_offs[2]), r_i, i32_of(1152)?,
                self.cfg.situ_beta, self.cfg.situ_linear_beta, self.stream.raw(),
            );
            for nb in 0..3usize {
                for kb in 0..6usize {
                    let (off, count) = desc_offs[2][nb][kb];
                    if count > 0 {
                        let nc = [2i32, 4, 8][nb];
                        inkwell_prefill_group_gemv(
                            ptr_bytes(off), i32_of(count)?, 72, 144, nc, i32_of(kb + 3)?,
                            self.stream.raw(),
                        );
                    }
                }
            }
            inkwell_prefill_had_out_scatter_rows(
                tg_ptr, ptr_u64(ptr_offs[5]), pair_ptr, ch.dn_all.as_f32(),
                r_i, i32_of(2304)?, self.stream.raw(),
            );
        }
        Ok(())
    }
}
