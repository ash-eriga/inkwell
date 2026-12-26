//! Disk serialization and cold-boot restoration for Qwen4 prefix checkpoints.

use std::io::Write;
use std::ops::Range;

use inkwell_core::{Error, Result};
use inkwell_cuda::{arena::DeviceSlice, qwen4 as k, sys};

use super::prefix::{Checkpoint, copy_draft_ring};
use super::state::{MTP_CELL, MTP_KV_POS, QSA_ROW, QsaMark};
use super::{Engine, Pager, Sess};
use crate::prefix_disk::CacheHit;

const FP16_CELL: usize = 2 * k::N_HEAD_KV * k::HEAD_DIM * 2;
const IO_CHUNK: usize = 4 * 1024 * 1024;

struct PlaneMap {
    ple: Option<Range<usize>>,
    rec: Vec<(Range<usize>, Range<usize>)>,
    acc: Vec<Option<Range<usize>>>,
    m_res_in: Option<Range<usize>>,
    mtp_kv: Option<Range<usize>>,
    total: usize,
}

fn map_planes(e: &Engine, ple_live: Option<usize>, qsa: &[(QsaMark, bool)]) -> PlaneMap {
    let mut off = 0usize;
    let mut take = |len: usize| {
        let r = off..off + len;
        off += len;
        r
    };
    let mut ple = None;
    let mut rec_ranges = Vec::new();
    let mut acc_ranges = Vec::new();
    let mut qi = qsa.iter();
    for (layer, (rec, attn)) in e.plan.rec.iter().zip(&e.plan.attn).enumerate() {
        if ple_live.is_some() && layer == 1 {
            if let Some(p) = &e.plan.ple {
                ple = Some(take(p.hist[0].len()));
            }
        }
        if let Some(r) = rec {
            rec_ranges.push((take(r.state.len()), take(r.conv.len())));
        }
        if let Some(at) = attn {
            let (mark, on_device) = qi.next().expect("checkpoint attention layer");
            if *on_device && mark.acc_n != 0 {
                acc_ranges.push(Some(take(at.acc_dev.len())));
            } else {
                acc_ranges.push(None);
            }
        }
    }
    let m_res_in = (!e.reclaim_mtp).then(|| take(e.scratch.row("m_res_in", 0).len()));
    let mtp_kv = copy_draft_ring(e.plan.ctx_cap, e.reclaim_mtp).then(|| take(e.plan.mtp_kv.len()));
    PlaneMap {
        ple,
        rec: rec_ranges,
        acc: acc_ranges,
        m_res_in,
        mtp_kv,
        total: off,
    }
}

fn mtp_stored_len(mtp: (usize, usize, usize), reclaim_mtp: bool) -> usize {
    if reclaim_mtp {
        0
    } else if mtp.1 == 0 {
        mtp.2.min(MTP_KV_POS) * MTP_CELL
    } else {
        MTP_KV_POS * MTP_CELL
    }
}

fn d2h_stream(e: &mut Engine, plane: DeviceSlice, out: &mut dyn Write) -> Result<()> {
    let stream = &e.gpu.streams.compute;
    stream.synchronize()?;
    e.ring.reset();
    let mut pos = 0usize;
    while pos < plane.len() {
        let take = (plane.len() - pos).min(IO_CHUNK);
        let stage = e.ring.alloc(take)?;
        sys::memcpy_async(
            stage.ptr().cast(),
            plane.range(pos, take).as_const_ptr().cast(),
            take,
            sys::MEMCPY_D2H,
            stream.raw(),
        )?;
        stream.synchronize()?;
        out.write_all(&stage.as_slice()[..take])?;
        e.ring.reset();
        pos += take;
    }
    Ok(())
}

fn h2d_slice(e: &mut Engine, src: &[u8], plane: DeviceSlice) -> Result<()> {
    let stream = &e.gpu.streams.compute;
    stream.synchronize()?;
    e.ring.reset();
    let mut pos = 0usize;
    while pos < src.len() {
        let take = (src.len() - pos).min(IO_CHUNK);
        let mut stage = e.ring.alloc(take)?;
        stage.as_mut_slice()[..take].copy_from_slice(&src[pos..pos + take]);
        sys::memcpy_async(
            plane.range(pos, take).as_ptr().cast(),
            stage.ptr().cast(),
            take,
            sys::MEMCPY_H2D,
            stream.raw(),
        )?;
        stream.synchronize()?;
        e.ring.reset();
        pos += take;
    }
    Ok(())
}

fn write_blob_bytes(w: &mut dyn Write, bytes: &[u8]) -> Result<()> {
    w.write_all(&(bytes.len() as u64).to_le_bytes())?;
    w.write_all(bytes)?;
    Ok(())
}

#[allow(clippy::too_many_lines)]
pub(super) fn save(e: &mut Engine, slot: &Checkpoint, tokens: &[u32]) -> Result<bool> {
    let boundary = slot.boundary();
    let Some(store) = e.disk_prefix.as_ref() else {
        return Ok(false);
    };
    if boundary == 0 || boundary > tokens.len() || !boundary.is_multiple_of(store.block_len()) {
        return Ok(false);
    }
    // Flush any pending NVFP4 RAM KV writebacks before reading host backing.
    for at in e.plan.attn.iter_mut().flatten() {
        if let Some(ram) = at.kv_ram.as_mut() {
            ram.flush_writebacks()?;
        }
    }
    let mtp = slot.mtp();
    let ple_live = slot.ple_live();
    let qsa = slot.qsa();
    let map = map_planes(e, ple_live, qsa);
    let mtp_bytes = mtp_stored_len(mtp, e.reclaim_mtp);
    let is_nvfp4 = e.plan.kv_ram_work.is_some();
    let cell_b = if is_nvfp4 { k::KV_NVFP4_CELL_BYTES } else { FP16_CELL };
    let (n_rec, n_attn) = (map.rec.len(), qsa.len());
    let mut payload_len = 8 + 1 + 8 * 4 + 4 + 4 + 1 + 1;
    if let Some(r) = &map.ple { payload_len += 8 + r.len(); }
    for (s, c) in &map.rec { payload_len += 8 + s.len() + 8 + c.len(); }
    for (ai, (mark, _)) in qsa.iter().enumerate() {
        payload_len += 8 * 3 + 1 + 128 * 4 + 8 + 8 + boundary * cell_b + 8 + mark.pools * QSA_ROW;
        if let Some(r) = &map.acc[ai] { payload_len += r.len(); }
    }
    if let Some(r) = &map.m_res_in { payload_len += 8 + r.len(); }
    payload_len += mtp_bytes;

    let (slot_bytes, qsa_copy) = (slot.bytes(), qsa.to_vec());
    let Some(store) = e.disk_prefix.take() else { return Ok(false); };
    let res = store.save_streaming(&tokens[..boundary], payload_len, |w| {
        let ple_tag = match ple_live { None => 0u8, Some(0) => 1u8, Some(_) => 2u8 };
        let n_rec_u32 = u32::try_from(n_rec).map_err(|_| Error::Invalid("rec count".into()))?;
        let n_attn_u32 = u32::try_from(n_attn).map_err(|_| Error::Invalid("attn count".into()))?;
        w.write_all(&(boundary as u64).to_le_bytes())?;
        w.write_all(&[ple_tag])?;
        for v in [mtp.0, mtp.1, mtp.2, mtp_bytes] {
            w.write_all(&(v as u64).to_le_bytes())?;
        }
        w.write_all(&n_rec_u32.to_le_bytes())?;
        w.write_all(&n_attn_u32.to_le_bytes())?;
        w.write_all(&[u8::from(!e.reclaim_mtp), u8::from(is_nvfp4)])?;
        if let Some(r) = &map.ple { write_blob_bytes(w, &slot_bytes[r.clone()])?; }
        for (s, c) in &map.rec {
            write_blob_bytes(w, &slot_bytes[s.clone()])?;
            write_blob_bytes(w, &slot_bytes[c.clone()])?;
        }
        for ai in 0..n_attn {
            let (mark, on_device) = qsa_copy[ai];
            for v in [mark.cells, mark.pools, mark.acc_n] {
                w.write_all(&(v as u64).to_le_bytes())?;
            }
            w.write_all(&[u8::from(on_device)])?;
            for &v in &mark.acc { w.write_all(&v.to_le_bytes())?; }
            if let Some(r) = &map.acc[ai] {
                write_blob_bytes(w, &slot_bytes[r.clone()])?;
            } else {
                w.write_all(&0u64.to_le_bytes())?;
            }
            let kv_len = boundary * cell_b;
            w.write_all(&(kv_len as u64).to_le_bytes())?;
            if is_nvfp4 {
                let ram = e.plan.attn.iter().flatten().nth(ai).and_then(|at| at.kv_ram.as_ref())
                    .ok_or_else(|| Error::Invalid("missing nvfp4 host backing".into()))?;
                w.write_all(&ram.bytes[..kv_len])?;
            } else {
                let kv = e.plan.attn.iter().flatten().nth(ai)
                    .ok_or_else(|| Error::Invalid("missing fp16 attn layer".into()))?.kv;
                d2h_stream(e, kv.range(0, kv_len), w)?;
            }
            let qsa_len = mark.pools * QSA_ROW;
            w.write_all(&(qsa_len as u64).to_le_bytes())?;
            if qsa_len > 0 {
                let qsa_dev = e.plan.attn.iter().flatten().nth(ai)
                    .ok_or_else(|| Error::Invalid("missing attn qsa".into()))?.qsa;
                d2h_stream(e, qsa_dev.range(0, qsa_len), w)?;
            }
        }
        if let Some(r) = &map.m_res_in {
            write_blob_bytes(w, &slot_bytes[r.clone()])?;
        }
        if mtp_bytes > 0 {
            if let Some(r) = &map.mtp_kv {
                w.write_all(&slot_bytes[r.start..r.start + mtp_bytes])?;
            } else {
                let mtp_dev = e.plan.mtp_kv;
                d2h_stream(e, mtp_dev.range(0, mtp_bytes), w)?;
            }
        }
        Ok(())
    });
    e.disk_prefix = Some(store);
    res
}

struct ParsedAttn<'a> {
    mark: QsaMark,
    on_device: bool,
    acc_dev: &'a [u8],
    kv: &'a [u8],
    qsa: &'a [u8],
}

struct Parsed<'a> {
    boundary: usize,
    ple_live: Option<usize>,
    mtp: (usize, usize, usize),
    ple_bytes: Option<&'a [u8]>,
    rec: Vec<(&'a [u8], &'a [u8])>,
    attn: Vec<ParsedAttn<'a>>,
    m_res_in: Option<&'a [u8]>,
    mtp_kv: &'a [u8],
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.p.checked_add(n)?;
        let out = self.b.get(self.p..end)?;
        self.p = end;
        Some(out)
    }
    fn u8(&mut self) -> Option<u8> { Some(self.take(1)?[0]) }
    fn u32(&mut self) -> Option<u32> { Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?)) }
    fn usize(&mut self) -> Option<usize> {
        usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().ok()?)).ok()
    }
    fn blob(&mut self) -> Option<&'a [u8]> {
        let n = self.usize()?;
        self.take(n)
    }
}

fn parse_payload<'a>(data: &'a [u8], e: &Engine, want_boundary: usize) -> Option<Parsed<'a>> {
    let mut c = Cur { b: data, p: 0 };
    let boundary = c.usize()?;
    let ple_live = match c.u8()? {
        0 => None,
        1 => Some(0),
        2 => Some(1),
        _ => return None,
    };
    let mtp = (c.usize()?, c.usize()?, c.usize()?);
    let mtp_kv_bytes = c.usize()?;
    let n_rec = c.u32()? as usize;
    let n_attn = c.u32()? as usize;
    let has_m_res_in = c.u8()? == 1;
    let is_nvfp4 = c.u8()? == 1;
    let eng_rec = e.plan.rec.iter().flatten().count();
    let eng_attn = e.plan.attn.iter().flatten().count();
    if boundary != want_boundary
        || n_rec != eng_rec
        || n_attn != eng_attn
        || has_m_res_in != !e.reclaim_mtp
        || is_nvfp4 != e.plan.kv_ram_work.is_some()
        || ple_live.is_some() != e.plan.ple.is_some()
        || mtp_kv_bytes != mtp_stored_len(mtp, e.reclaim_mtp)
    {
        return None;
    }
    let ple_bytes = if ple_live.is_some() { Some(c.blob()?) } else { None };
    let mut rec = Vec::with_capacity(n_rec);
    for _ in 0..n_rec {
        rec.push((c.blob()?, c.blob()?));
    }
    let cell_b = if is_nvfp4 { k::KV_NVFP4_CELL_BYTES } else { FP16_CELL };
    let mut attn = Vec::with_capacity(n_attn);
    for _ in 0..n_attn {
        let cells = c.usize()?;
        let pools = c.usize()?;
        let acc_n = c.usize()?;
        let on_device = match c.u8()? { 0 => false, 1 => true, _ => return None };
        let mut acc = [0.0f32; 128];
        let acc_raw = c.take(128 * 4)?;
        for (dst, ch) in acc.iter_mut().zip(acc_raw.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*ch);
        }
        let acc_dev = c.blob()?;
        let kv = c.blob()?;
        let qsa = c.blob()?;
        if cells != boundary || kv.len() != boundary * cell_b || qsa.len() != pools * QSA_ROW {
            return None;
        }
        if (on_device && acc_n != 0) != !acc_dev.is_empty() {
            return None;
        }
        attn.push(ParsedAttn {
            mark: QsaMark { cells, acc, acc_n, pools },
            on_device,
            acc_dev,
            kv,
            qsa,
        });
    }
    let m_res_in = if has_m_res_in { Some(c.blob()?) } else { None };
    let mtp_kv = c.take(mtp_kv_bytes)?;
    if c.p != data.len() {
        return None;
    }
    Some(Parsed { boundary, ple_live, mtp, ple_bytes, rec, attn, m_res_in, mtp_kv })
}

#[allow(clippy::too_many_lines)]
pub(super) fn restore(
    e: &mut Engine,
    mut slot: Option<&mut Checkpoint>,
    hit: &CacheHit,
    tokens: &[u32],
) -> Result<bool> {
    let Some(parsed) = parse_payload(hit.payload(), e, hit.boundary) else {
        return Ok(false);
    };
    let qsa_meta: Vec<(QsaMark, bool)> =
        parsed.attn.iter().map(|a| (a.mark, a.on_device)).collect();
    let map = map_planes(e, parsed.ple_live, &qsa_meta);
    let device_bytes = map.total;
    // Validate every plane length before mutating device state.
    if let (Some(bytes), Some(r)) = (parsed.ple_bytes, &map.ple) {
        if bytes.len() != r.len() { return Ok(false); }
    }
    for (i, (st, cv)) in parsed.rec.iter().enumerate() {
        if st.len() != map.rec[i].0.len() || cv.len() != map.rec[i].1.len() { return Ok(false); }
    }
    for (i, a) in parsed.attn.iter().enumerate() {
        if let Some(r) = &map.acc[i] {
            if a.acc_dev.len() != r.len() { return Ok(false); }
        }
        let at = e.plan.attn.iter().flatten().nth(i).expect("validated attn count");
        if a.qsa.len() > at.qsa.len() { return Ok(false); }
        if e.plan.kv_ram_work.is_none() && a.kv.len() > at.kv.len() { return Ok(false); }
    }
    if parsed.boundary > e.plan.ctx_cap { return Ok(false); }
    if let (Some(bytes), Some(r)) = (parsed.m_res_in, &map.m_res_in) {
        if bytes.len() != r.len() { return Ok(false); }
    }
    if !e.reclaim_mtp && parsed.mtp_kv.len() > e.plan.mtp_kv.len() { return Ok(false); }

    e.plan.ensure_host_kv(parsed.boundary, &e.sources)?;
    for st in e.plan.rec.iter_mut().flatten() {
        st.pending_bank = 0;
        st.pending_slots = 0;
    }
    if e.dp.is_some() {
        e.pager = Pager::new(
            e.w.pager_layout(),
            e.w.config.n_layer as usize,
            e.plan.bank.len(),
        );
    }
    if let Some(policy) = e.mtp_adaptive.as_mut() {
        policy.reset();
    }
    if let Some(s) = slot.as_deref_mut() {
        s.prepare_from_disk(device_bytes, parsed.boundary, parsed.ple_live, parsed.mtp, qsa_meta);
    }
    let write_slot = |s: &mut Option<&mut Checkpoint>, r: &Range<usize>, data: &[u8]| {
        if let Some(cp) = s.as_deref_mut() {
            cp.bytes_mut()[r.clone()].copy_from_slice(data);
        }
    };
    if let (Some(bytes), Some(r), Some(live)) = (parsed.ple_bytes, &map.ple, parsed.ple_live) {
        write_slot(&mut slot, r, bytes);
        let hist = e.plan.ple.as_ref().expect("validated PLE").hist[live];
        h2d_slice(e, bytes, hist)?;
        if let Some(ple) = e.plan.ple.as_mut() {
            ple.live = live;
        }
    }
    for (i, (st_b, cv_b)) in parsed.rec.iter().enumerate() {
        write_slot(&mut slot, &map.rec[i].0, st_b);
        write_slot(&mut slot, &map.rec[i].1, cv_b);
        let (state_dev, conv_dev) = {
            let rec = e.plan.rec.iter().flatten().nth(i).expect("validated rec count");
            (rec.state, rec.conv)
        };
        h2d_slice(e, st_b, state_dev)?;
        h2d_slice(e, cv_b, conv_dev)?;
    }
    for (i, a) in parsed.attn.iter().enumerate() {
        if let Some(r) = &map.acc[i] {
            write_slot(&mut slot, r, a.acc_dev);
            let acc_dev = e.plan.attn.iter().flatten().nth(i).expect("attn").acc_dev;
            h2d_slice(e, a.acc_dev, acc_dev)?;
        }
        let (kv_dev, qsa_dev, upload_nvfp4) = {
            let at = e.plan.attn.iter_mut().flatten().nth(i).expect("attn");
            let upload = if let Some(ram) = at.kv_ram.as_mut() {
                ram.bytes[..a.kv.len()].copy_from_slice(a.kv);
                ram.restore_identity(parsed.boundary)
            } else {
                true
            };
            at.cells = a.mark.cells;
            at.acc.copy_from_slice(&a.mark.acc);
            at.acc_n = a.mark.acc_n;
            at.pools = a.mark.pools;
            at.acc_on_device = a.on_device;
            (at.kv, at.qsa, upload)
        };
        if upload_nvfp4 {
            h2d_slice(e, a.kv, kv_dev.range(0, a.kv.len()))?;
        }
        if !a.qsa.is_empty() {
            h2d_slice(e, a.qsa, qsa_dev.range(0, a.qsa.len()))?;
        }
    }
    if let (Some(bytes), Some(r)) = (parsed.m_res_in, &map.m_res_in) {
        write_slot(&mut slot, r, bytes);
        let m_res_in = e.scratch.row("m_res_in", 0);
        h2d_slice(e, bytes, m_res_in)?;
    }
    if !e.reclaim_mtp {
        if let Some(r) = &map.mtp_kv {
            if let Some(cp) = slot.as_deref_mut() {
                let dst = &mut cp.bytes_mut()[r.clone()];
                dst[..parsed.mtp_kv.len()].copy_from_slice(parsed.mtp_kv);
                dst[parsed.mtp_kv.len()..].fill(0);
            }
        }
        if !parsed.mtp_kv.is_empty() {
            let mtp_dev = e.plan.mtp_kv;
            h2d_slice(e, parsed.mtp_kv, mtp_dev.range(0, parsed.mtp_kv.len()))?;
        }
    }
    e.sess = Sess::default();
    (e.sess.mtp_base, e.sess.mtp_head, e.sess.mtp_len) = parsed.mtp;
    e.sess.tokens.extend_from_slice(&tokens[..parsed.boundary]);
    e.sess.prefilled_until = parsed.boundary;
    if let Some(cp) = slot {
        cp.set_tokens(&tokens[..parsed.boundary]);
    }
    Ok(true)
}
