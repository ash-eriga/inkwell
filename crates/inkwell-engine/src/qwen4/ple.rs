//! The Engram (PLE) layer: host n-gram decode + the device PLE chain.
//!
//! Layer 1 carries the checkpoint's per-layer embedding: a 16-head n-gram
//! table (8 bigram heads, 8 trigram heads) decoded on the host — one row of
//! 128 EXL3-K4 values per head — and a small key/value/conv block over the
//! four hyper-connection streams. The decoded row is the only per-token
//! host work; everything else runs on the device.

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, PinnedRing};
use inkwell_cuda::qwen4 as k;
use inkwell_cuda::stream::{CudaEvent, CudaStream};
use inkwell_cuda::sys;
use inkwell_st::{decode_ngram_row, NgramTable};

use super::glue;
use super::state::Scratch;
use super::weights::{nlen, Weights};

mod advice;
use advice::{Residency, Retention};

/// Heads in the n-gram table (8 bigram + 8 trigram).
pub const N_HEADS: usize = 16;
/// Values per head row.
pub const HEAD_DIM: usize = 128;
/// Stored row words: one scale word + `HEAD_DIM * K / 16` payload words.
pub const ROW_WORDS: usize = 33;
const ROW_BYTES: usize = ROW_WORDS * 2;

/// The device side of the Engram layer.
#[derive(Debug)]
pub struct PleDev {
    /// ping-pong conv histories, `9 * 8192` f32 each
    pub hist: [DeviceSlice; 2],
    /// which history is live
    pub live: usize,
    cache: Vec<PackedRow>,
    residency: Residency,
    stage: inkwell_cuda::arena::PinnedBlock,
    copied: CudaEvent,
    pending: bool,
}

impl PleDev {
    /// Allocate the two histories.
    ///
    /// # Errors
    /// [`inkwell_core::Error::Invalid`] when the arena is full.
    pub fn new(arena: &mut inkwell_cuda::arena::VramArena) -> Result<Self> {
        let a = arena.alloc(9 * 8192 * 4)?;
        let b = arena.alloc(9 * 8192 * 4)?;
        Ok(Self {
            hist: [a, b],
            live: 0,
            cache: vec![None; 131_072],
            residency: Residency::default(),
            stage: PinnedRing::new(STAGE_BYTES, STAGE_BYTES)?.alloc(STAGE_BYTES)?,
            copied: CudaEvent::dependency()?,
            pending: false,
        })
    }
}

/// The 3-token window of `cur`: `[cur, prev, prev2]`, with a missing or EOS
/// predecessor forcing EOS for that slot and every older one.
#[must_use]
#[expect(
    clippy::needless_range_loop,
    reason = "slots fill front-to-back behind an EOS cutoff, which an iterator cannot express"
)]
pub fn window(cur: u32, prev: &[u32], eos: u32) -> [u32; 3] {
    let first = 2usize.saturating_sub(prev.len());
    let mut ctx = [cur, eos, eos];
    let mut cut = false;
    for s in 1..3 {
        let j = 2usize - s;
        let t = if cut {
            None
        } else {
            j.checked_sub(first).and_then(|k| prev.get(k).copied())
        };
        cut = cut || t.is_none() || t == Some(eos);
        ctx[s] = if cut { eos } else { t.unwrap_or(eos) };
    }
    ctx
}

/// The 16 table rows of one window: 8 bigram hashes then 8 trigram hashes.
#[must_use]
pub fn indices(
    ctx: &[u32; 3],
    mult: &[u64],
    vocab: &[u64],
    offs: &[u64],
) -> [u32; N_HEADS] {
    let mut out = [0u32; N_HEADS];
    for n in 2..=3usize {
        let mut mixed = u64::from(ctx[0]).wrapping_mul(mult[0]);
        for j in 1..n {
            mixed ^= u64::from(ctx[j]).wrapping_mul(mult[j]);
        }
        let base = (n - 2) * 8;
        for g in 0..8u32 {
            let h = base + g as usize;
            #[expect(clippy::cast_possible_truncation, reason = "row ids bounded by the table")]
            {
                out[h] = (mixed % vocab[h] + offs[h]) as u32;
            }
        }
    }
    out
}

const STAGE_BYTES: usize = super::MAX_ROWS * 2048 * 4;

type PackedRow = Option<(u64, [u8; ROW_BYTES])>;

fn cached_row(entry: &PackedRow, key: u64) -> Option<[u8; ROW_BYTES]> {
    entry.filter(|(stored, _)| *stored == key).map(|(_, bytes)| bytes)
}

/// The table tensor id and byte offset holding row `global`.
fn locate(ng: &NgramTable, global: u64) -> (u32, usize) {
    let shard_rows = u64::from(ng.shard_rows);
    let shard = usize::try_from(global / shard_rows).unwrap_or(0);
    (ng.shards[shard.min(ng.shards.len() - 1)], nlen(global % shard_rows) * ROW_BYTES)
}

#[test]
fn packed_cache_collision_preserves_exact_decoded_bits() {
    let mut cache = [None; 2];
    let mut a = [0x35; 66];
    let mut b = [0x93; 66];
    a[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    b[..2].copy_from_slice(&0x4000_u16.to_le_bytes());
    let decode = |row: [u8; 66]| {
        let mut decoded = [0.0; HEAD_DIM];
        decode_ngram_row(&row, 4, Some(&[0.25; HEAD_DIM]), &mut decoded).unwrap();
        decoded.map(f32::to_bits)
    };
    cache[1] = Some((1, a));
    assert_eq!(decode(cached_row(&cache[1], 1).unwrap()), decode(a));
    assert_eq!(cached_row(&cache[1], 3), None);
    cache[1] = Some((3, b));
    assert_eq!(cached_row(&cache[1], 1), None);
    assert_eq!(decode(cached_row(&cache[1], 3).unwrap()), decode(b));
    assert_ne!(decode(a), decode(b));
}

fn tail(committed: &[u32], prefix: &[u32]) -> ([u32; 2], usize) {
    let mut out = [0; 2];
    let mut start = 2;
    for &token in prefix.iter().rev().chain(committed.iter().rev()).take(2) {
        start -= 1;
        out[start] = token;
    }
    (out, start)
}

/// Append the table location of every uncached row `token` needs.
fn uncached_rows(
    w: &Weights,
    plan: &super::Plan,
    committed: &[u32],
    prefix: &[u32],
    token: u32,
    out: &mut Vec<(u32, usize)>,
) {
    let (Some(ple), Some(ng), Some(dev)) = (&w.global.ple, &w.dir.ngram, &plan.ple) else {
        return;
    };
    let (prev, start) = tail(committed, prefix);
    let ctx = window(token, &prev[start..], ple.eos);
    let ids = indices(&ctx, &ple.layer_multipliers, &ple.head_vocab_sizes, &ple.head_offsets);
    for id in ids {
        let global = u64::from(id);
        let slot = id as usize % dev.cache.len();
        if cached_row(&dev.cache[slot], global).is_none() {
            out.push(locate(ng, global));
        }
    }
}

/// Issue asynchronous OS readahead (`MADV_WILLNEED`) for any uncached n-gram
/// rows needed by `token` (preceded by `committed` then `prefix`).
pub fn prefetch_token(
    w: &Weights,
    plan: &super::Plan,
    committed: &[u32],
    prefix: &[u32],
    token: u32,
) {
    let mut rows = Vec::with_capacity(N_HEADS);
    uncached_rows(w, plan, committed, prefix, token, &mut rows);
    advice::will_need(w, &advice::row_spans(w, rows));
}

/// Issue asynchronous OS readahead (`MADV_WILLNEED`) for any uncached n-gram
/// rows across `rows_tokens` so SSD reads overlap Layer 0 on the GPU. Rows
/// sharing or adjoining a page take one call.
pub fn prefetch_rows(
    w: &Weights,
    plan: &super::Plan,
    committed: &[u32],
    rows_tokens: &[u32],
) {
    let mut rows = Vec::with_capacity(rows_tokens.len() * N_HEADS);
    for (r, &token) in rows_tokens.iter().enumerate() {
        uncached_rows(w, plan, committed, &rows_tokens[..r], token, &mut rows);
    }
    advice::will_need(w, &advice::row_spans(w, rows));
}

/// Decode the table rows of `tokens[batch]` into `host`. All of the batch's
/// misses are advised together, so rows sharing a page share the syscall.
fn fill(
    w: &Weights, cache: &mut [PackedRow], retention: Retention, committed: &[u32],
    tokens: &[u32], batch: std::ops::Range<usize>, host: &mut [u8],
) -> Result<()> {
    let ple = w.global.ple.as_ref().ok_or_else(|| Error::Format("checkpoint has no Engram layer".into()))?;
    let ng = w.dir.ngram.as_ref().ok_or_else(|| Error::Format("checkpoint has no ngram table".into()))?;
    let mut raw = vec![[[0u8; ROW_BYTES]; N_HEADS]; batch.len()];
    let mut misses = Vec::with_capacity(raw.len() * N_HEADS);
    for (r, (heads, t)) in raw.iter_mut().zip(batch).enumerate() {
        let (prev, start) = tail(committed, &tokens[..t]);
        let ctx = window(tokens[t], &prev[start..], ple.eos);
        let ids = indices(&ctx, &ple.layer_multipliers, &ple.head_vocab_sizes, &ple.head_offsets);
        for (h, id) in ids.into_iter().enumerate() {
            let global = u64::from(id);
            let slot = id as usize % cache.len();
            if let Some(bytes) = cached_row(&cache[slot], global) {
                heads[h] = bytes;
                continue;
            }
            misses.push((r, h, global, slot, locate(ng, global)));
        }
    }
    let spans = advice::row_spans(w, misses.iter().map(|miss| miss.4));
    advice::will_need(w, &spans);
    for &(r, h, global, slot, (tensor, at)) in &misses {
        let bytes = w.dir.data(&w.dir.tensors()[tensor as usize])?.get(at..at + ROW_BYTES)
            .ok_or_else(|| Error::Format(format!("ngram row {global} leaves its shard")))?;
        raw[r][h].copy_from_slice(bytes);
        cache[slot] = Some((global, raw[r][h]));
    }
    if retention == Retention::Drop {
        advice::dont_need(w, &spans);
    }
    for (r, heads) in raw.iter().enumerate() {
        for (h, packed) in heads.iter().enumerate() {
            let mut decoded = [0.0; HEAD_DIM];
            decode_ngram_row(packed, ng.k, Some(&ple.head_bias[h * HEAD_DIM..(h + 1) * HEAD_DIM]), &mut decoded)?;
            let start = (r * N_HEADS + h) * HEAD_DIM * 4;
            for (dst, value) in host[start..start + HEAD_DIM * 4].as_chunks_mut::<4>().0.iter_mut().zip(decoded) {
                *dst = value.to_le_bytes();
            }
        }
    }
    Ok(())
}

/// Run the Engram layer for `rows` tokens: host-decode the windows, project,
/// gate, conv (per row, snapshotting the history when asked), and add into
/// the residual.
///
/// `committed` is the token history before the batch; `rows_tokens` the
/// batch's own tokens in row order. `snaps`, when given, receives row `r`'s
/// history state after its conv (the MTP rollback point).
///
/// # Errors
/// Kernel or decode failures surface as [`Error`].
#[expect(
    clippy::too_many_arguments,
    reason = "one engine pass over the PLE state"
)]
pub fn apply(
    w: &Weights,
    plan: &mut super::Plan,
    scratch: &Scratch,
    ring: &mut PinnedRing,
    compute: &CudaStream,
    rows: usize,
    committed: &[u32],
    rows_tokens: &[u32],
    snaps: Option<&[DeviceSlice]>,
) -> Result<()> {
    let ple_w = w
        .global
        .ple
        .as_ref()
        .ok_or_else(|| Error::Format("checkpoint has no Engram layer".to_owned()))?;
    let Some(dev) = plan.ple.as_mut() else {
        return Err(Error::Invalid("no PLE device state for a PLE checkpoint".to_owned()));
    };
    let retention = dev.residency.refresh(w)?;
    let ple_emb = scratch.all("ple_emb");
    if rows > super::MAX_ROWS {
        for first in (0..rows).step_by(64) {
            let chunk = (rows - first).min(64);
            let bytes = chunk * 2048 * 4;
            let mut block = ring.alloc(bytes)?;
            fill(w, &mut dev.cache, retention, committed, rows_tokens, first..first + chunk,
                &mut block.as_mut_slice()[..bytes])?;
            sys::memcpy_async(
                ple_emb.range(first * 2048 * 4, bytes).as_ptr().cast(),
                block.ptr().cast(), bytes, sys::MEMCPY_H2D, compute.raw(),
            )?;
        }
    } else {
        for first in (0..rows).step_by(super::MAX_ROWS) {
            let count = (rows - first).min(super::MAX_ROWS);
            let bytes = count * 2048 * 4;
            if dev.pending {
                dev.copied.synchronize()?;
                dev.pending = false;
            }
            fill(w, &mut dev.cache, retention, committed, rows_tokens, first..first + count,
                dev.stage.as_mut_slice())?;
            sys::memcpy_async(
                ple_emb.range(first * 2048 * 4, bytes).as_ptr().cast(),
                dev.stage.ptr().cast(), bytes, sys::MEMCPY_H2D, compute.raw(),
            )?;
            if let Err(err) = dev.copied.record(compute) {
                compute.synchronize()?;
                return Err(err);
            }
            dev.pending = true;
        }
    }
    // 2. the two projections off the same embedding plane.
    let key = scratch.all("ple_key");
    let val = scratch.all("ple_val");
    glue::gemv_f16(
        &w.dir,
        &ple_w.key,
        &ple_emb,
        &key,
        rows,
        8192,
        2048,
        ring,
        compute,
    )?;
    glue::gemv_f16(
        &w.dir,
        &ple_w.value,
        &ple_emb,
        &val,
        rows,
        2048,
        2048,
        ring,
        compute,
    )?;
    // 3. gate + conv + residual add; the conv runs per row so the history
    // state after each row can be snapshotted (the MTP rollback points).
    let gated = scratch.all("ple_gate");
    let qnorm = scratch.all("ple_qnorm");
    let normed = scratch.all("ple_normed");
    let conv_out = scratch.all("ple_conv");
    k::ple_norm_gate(
        &scratch.all("res"),
        &key,
        &val,
        &ple_w.norm_key.w,
        &ple_w.norm_query.w,
        &gated,
        &qnorm,
        w.config.rms_eps,
        (2048.0f32).sqrt().recip(),
        rows,
        2048,
        4,
        compute,
    )?;
    k::ple_normed(&gated, &ple_w.norm_conv.w, &normed, w.config.rms_eps, rows, 2048, 4, compute)?;
    if snaps.is_none() {
        let hist_in = dev.hist[dev.live];
        let hist_out = dev.hist[1 - dev.live];
        k::ple_conv(
            &normed,
            &ple_w.conv.w,
            &hist_in,
            &conv_out,
            &hist_out,
            rows,
            8192,
            compute,
        )?;
        k::ple_res_add(
            &gated,
            &conv_out,
            &scratch.all("res"),
            rows * 8192,
            compute,
        )?;
        dev.live = 1 - dev.live;
    } else {
        for r in 0..rows {
            let hist_in = dev.hist[dev.live];
            let hist_out = dev.hist[1 - dev.live];
            k::ple_conv(
                &normed.range(r * 8192 * 4, 8192 * 4),
                &ple_w.conv.w,
                &hist_in,
                &conv_out.range(r * 8192 * 4, 8192 * 4),
                &hist_out,
                1,
                8192,
                compute,
            )?;
            if let Some(snaps) = snaps {
                if let Some(dst) = snaps.get(r) {
                    k::conv_copy(dst, &hist_out, 9 * 8192, compute)?;
                }
            }
            k::ple_res_add(
                &gated.range(r * 8192 * 4, 8192 * 4),
                &conv_out.range(r * 8192 * 4, 8192 * 4),
                &scratch.all("res").range(r * 8192 * 4, 8192 * 4),
                8192,
                compute,
            )?;
            dev.live = 1 - dev.live;
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn tail_matches_concatenation() {
    for n in [0, 1, 2, 100] {
        let committed: Vec<_> = (0..n).collect();
        for r in 0..=5 {
            let prefix = & [101, 102, 103, 104, 105][..r];
            let joined = [committed.as_slice(), prefix].concat();
            let (out, start) = tail(&committed, prefix);
            assert_eq!(&out[start..], &joined[joined.len().saturating_sub(2)..]);
        }
    }
}

#[cfg(test)]
mod tests;
