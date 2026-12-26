//! Disk serialization and cold-boot restoration for Inkling prefix checkpoints.

use std::io::Write;

use inkwell_core::{Error, Result};
use inkwell_cuda::{DeviceSlice, sys};

use super::InklingEngine;
use crate::prefix_disk::CacheHit;

pub(super) const BLOCK_LEN: usize = 256;
const KV_HEADS: usize = 8;
const KV_ROW_BYTES: usize = 128 * 2;
const IO_CHUNK: usize = 4 * 1024 * 1024;

fn kv_span(engine: &InklingEngine, visit: usize, boundary: usize) -> (usize, usize) {
    let layer = engine.visits[visit].0;
    let start = if engine.cfg.is_full_attn(layer) {
        0
    } else {
        boundary.saturating_sub(engine.cfg.swa as usize)
    };
    (start, boundary - start)
}

fn d2h_stream(engine: &mut InklingEngine, plane: DeviceSlice, out: &mut dyn Write) -> Result<()> {
    engine.stream.synchronize()?;
    engine.down.reset();
    let mut off = 0usize;
    while off < plane.len() {
        let take = (plane.len() - off).min(IO_CHUNK);
        let pin = engine.down.alloc(take)?;
        sys::memcpy_async(
            pin.ptr().cast(),
            plane.range(off, take).as_const_ptr().cast(),
            take,
            sys::MEMCPY_D2H,
            engine.stream.raw(),
        )?;
        engine.stream.synchronize()?;
        out.write_all(&pin.as_slice()[..take])?;
        engine.down.reset();
        off += take;
    }
    Ok(())
}

fn h2d_slice(engine: &mut InklingEngine, src: &[u8], plane: DeviceSlice) -> Result<()> {
    engine.stream.synchronize()?;
    engine.up.ring.reset();
    let mut off = 0usize;
    while off < src.len() {
        let take = (src.len() - off).min(IO_CHUNK);
        let mut pin = engine.up.ring.alloc(take)?;
        pin.as_mut_slice()[..take].copy_from_slice(&src[off..off + take]);
        sys::memcpy_async(
            plane.range(off, take).as_ptr().cast(),
            pin.ptr().cast(),
            take,
            sys::MEMCPY_H2D,
            engine.stream.raw(),
        )?;
        engine.stream.synchronize()?;
        engine.up.ring.reset();
        off += take;
    }
    Ok(())
}

fn write_blob(w: &mut dyn Write, engine: &mut InklingEngine, plane: DeviceSlice) -> Result<()> {
    w.write_all(&(plane.len() as u64).to_le_bytes())?;
    d2h_stream(engine, plane, w)
}

pub(super) fn save(engine: &mut InklingEngine, tokens: &[u32]) -> Result<bool> {
    let boundary = tokens.len();
    let Some(store) = engine.disk_prefix.take() else {
        return Ok(false);
    };
    if boundary == 0 || !boundary.is_multiple_of(store.block_len()) {
        engine.disk_prefix = Some(store);
        return Ok(false);
    }
    let n_visits = engine.visits.len();
    let mut payload_len = 8 + 4 + 4;
    for plane in engine
        .conv_a
        .iter()
        .chain(&engine.conv_f)
        .chain(&engine.kv_conv)
    {
        payload_len += 8 + plane.len();
    }
    for v in 0..n_visits {
        let (_, rows) = kv_span(engine, v, boundary);
        let bytes = KV_HEADS * rows * KV_ROW_BYTES;
        payload_len += 8 + 8 + 8 + bytes + 8 + bytes;
    }

    let conv_a = engine.conv_a.clone();
    let conv_f = engine.conv_f.clone();
    let kv_conv = engine.kv_conv.clone();
    let kv_k = engine.kv_k.clone();
    let kv_v = engine.kv_v.clone();
    let kv_cap = engine.kv_cap.clone();
    let swa = engine.cfg.swa;
    let spans: Vec<(usize, usize)> = (0..n_visits).map(|v| kv_span(engine, v, boundary)).collect();

    let res = store.save_streaming(tokens, payload_len, |w| {
        w.write_all(&(boundary as u64).to_le_bytes())?;
        let n_u32 = u32::try_from(n_visits).map_err(|_| Error::Invalid("visit count".into()))?;
        w.write_all(&n_u32.to_le_bytes())?;
        w.write_all(&swa.to_le_bytes())?;
        for &plane in conv_a.iter().chain(&conv_f).chain(&kv_conv) {
            write_blob(w, engine, plane)?;
        }
        for (v, &(start, rows)) in spans.iter().enumerate() {
            let head_stride = kv_cap[v] * KV_ROW_BYTES;
            let row_bytes = rows * KV_ROW_BYTES;
            let total_bytes = KV_HEADS * row_bytes;
            w.write_all(&(start as u64).to_le_bytes())?;
            w.write_all(&(rows as u64).to_le_bytes())?;
            for plane in [kv_k[v], kv_v[v]] {
                w.write_all(&(total_bytes as u64).to_le_bytes())?;
                if row_bytes > 0 {
                    for h in 0..KV_HEADS {
                        let off = h * head_stride + start * KV_ROW_BYTES;
                        d2h_stream(engine, plane.range(off, row_bytes), w)?;
                    }
                }
            }
        }
        Ok(())
    });
    engine.disk_prefix = Some(store);
    res
}

struct ParsedKv<'a> {
    start: usize,
    rows: usize,
    k: &'a [u8],
    v: &'a [u8],
}

struct Parsed<'a> {
    boundary: usize,
    conv_a: Vec<&'a [u8]>,
    conv_f: Vec<&'a [u8]>,
    kv_conv: Vec<&'a [u8]>,
    kv: Vec<ParsedKv<'a>>,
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
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn usize(&mut self) -> Option<usize> {
        usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().ok()?)).ok()
    }
    fn blob(&mut self) -> Option<&'a [u8]> {
        let n = self.usize()?;
        self.take(n)
    }
}

fn parse_payload<'a>(
    data: &'a [u8],
    engine: &InklingEngine,
    want_boundary: usize,
) -> Option<Parsed<'a>> {
    let mut c = Cur { b: data, p: 0 };
    let boundary = c.usize()?;
    let n_visits = c.u32()? as usize;
    let swa = c.u32()?;
    if boundary != want_boundary
        || boundary > engine.max_ctx.min(engine.cfg.ctx_train as usize)
        || n_visits != engine.visits.len()
        || swa != engine.cfg.swa
    {
        return None;
    }
    let mut conv_a = Vec::with_capacity(n_visits);
    for plane in &engine.conv_a {
        let b = c.blob()?;
        if b.len() != plane.len() {
            return None;
        }
        conv_a.push(b);
    }
    let mut conv_f = Vec::with_capacity(n_visits);
    for plane in &engine.conv_f {
        let b = c.blob()?;
        if b.len() != plane.len() {
            return None;
        }
        conv_f.push(b);
    }
    let mut kv_conv = Vec::with_capacity(n_visits);
    for plane in &engine.kv_conv {
        let b = c.blob()?;
        if b.len() != plane.len() {
            return None;
        }
        kv_conv.push(b);
    }
    let mut kv = Vec::with_capacity(n_visits);
    for v in 0..n_visits {
        let start = c.usize()?;
        let rows = c.usize()?;
        let (want_start, want_rows) = kv_span(engine, v, boundary);
        let expect_bytes = KV_HEADS.checked_mul(rows)?.checked_mul(KV_ROW_BYTES)?;
        let k = c.blob()?;
        let val = c.blob()?;
        if start != want_start
            || rows != want_rows
            || boundary > engine.kv_cap[v]
            || k.len() != expect_bytes
            || val.len() != expect_bytes
        {
            return None;
        }
        kv.push(ParsedKv {
            start,
            rows,
            k,
            v: val,
        });
    }
    if c.p != data.len() {
        return None;
    }
    Some(Parsed {
        boundary,
        conv_a,
        conv_f,
        kv_conv,
        kv,
    })
}

pub(super) fn restore(engine: &mut InklingEngine, hit: &CacheHit) -> Result<bool> {
    let Some(parsed) = parse_payload(hit.payload(), engine, hit.boundary) else {
        return Ok(false);
    };
    let pos = u32::try_from(parsed.boundary)
        .map_err(|_| Error::Invalid("Inkling position exceeds u32".into()))?;
    let conv_a = engine.conv_a.clone();
    let conv_f = engine.conv_f.clone();
    let kv_conv = engine.kv_conv.clone();
    let kv_k = engine.kv_k.clone();
    let kv_v = engine.kv_v.clone();
    let kv_cap = engine.kv_cap.clone();
    for (&plane, bytes) in conv_a.iter().zip(&parsed.conv_a) {
        h2d_slice(engine, bytes, plane)?;
    }
    for (&plane, bytes) in conv_f.iter().zip(&parsed.conv_f) {
        h2d_slice(engine, bytes, plane)?;
    }
    for (&plane, bytes) in kv_conv.iter().zip(&parsed.kv_conv) {
        h2d_slice(engine, bytes, plane)?;
    }
    for (v, item) in parsed.kv.iter().enumerate() {
        let row_bytes = item.rows * KV_ROW_BYTES;
        if row_bytes == 0 {
            continue;
        }
        let head_stride = kv_cap[v] * KV_ROW_BYTES;
        for h in 0..KV_HEADS {
            let dev_off = h * head_stride + item.start * KV_ROW_BYTES;
            let src_off = h * row_bytes;
            h2d_slice(engine, &item.k[src_off..src_off + row_bytes], kv_k[v].range(dev_off, row_bytes))?;
            h2d_slice(engine, &item.v[src_off..src_off + row_bytes], kv_v[v].range(dev_off, row_bytes))?;
        }
    }
    engine.pos = pos;
    engine.block_slots.clear();
    engine.prelude_slots.clear();
    engine.bank_slots.clear();
    engine.bank_out_ix = 0;
    engine.bank_out_active = None;
    engine.bank_next = 0;
    engine.stream.synchronize()?;
    Ok(true)
}
