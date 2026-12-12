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
use inkwell_cuda::stream::CudaStream;
use inkwell_cuda::sys;
use inkwell_st::decode_ngram_row;

use super::glue;
use super::state::Scratch;
use super::weights::{nlen, Weights};

/// Heads in the n-gram table (8 bigram + 8 trigram).
pub const N_HEADS: usize = 16;
/// Values per head row.
pub const HEAD_DIM: usize = 128;
/// Stored row words: one scale word + `HEAD_DIM * K / 16` payload words.
pub const ROW_WORDS: usize = 33;

/// The device side of the Engram layer.
#[derive(Debug)]
pub struct PleDev {
    /// ping-pong conv histories, `9 * 8192` f32 each
    pub hist: [DeviceSlice; 2],
    /// which history is live
    pub live: usize,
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

/// Decode the 16 head rows of one window into `out` (`16 * 128` values).
///
/// # Errors
/// [`Error::Format`] on a malformed row; [`Error::Io`] via the mmap.
pub fn embed(
    w: &Weights,
    ctx: &[u32; 3],
    out: &mut [f32],
) -> Result<()> {
    debug_assert_eq!(out.len(), N_HEADS * HEAD_DIM);
    let ple_w = w
        .global
        .ple
        .as_ref()
        .ok_or_else(|| Error::Format("checkpoint has no Engram layer".to_owned()))?;
    let ng = w
        .dir
        .ngram
        .as_ref()
        .ok_or_else(|| Error::Format("checkpoint has no ngram table".to_owned()))?;
    let idx = indices(
        ctx,
        &ple_w.layer_multipliers,
        &ple_w.head_vocab_sizes,
        &ple_w.head_offsets,
    );
    let shard_rows = u64::from(ng.shard_rows);
    let mut touched: Vec<usize> = Vec::with_capacity(N_HEADS);
    for (h, &r) in idx.iter().enumerate() {
        // `indices` already folded `head_offsets[h]` into `r`; adding it again would
        // address a second copy of every head's rows.
        let global = u64::from(r);
        let shard = usize::try_from(global / shard_rows).unwrap_or(0);
        let local = global % shard_rows;
        let shard_id = ng.shards[shard.min(ng.shards.len() - 1)] as usize;
        let tre = &w.dir.tensors()[shard_id];
        let shard_file = tre.shard as usize;
        let bytes = w.dir.data(tre)?;
        let at = nlen(local) * ROW_WORDS * 2;
        if at + ROW_WORDS * 2 > bytes.len() {
            return Err(Error::Format(format!("ngram row {global} leaves its shard")));
        }
        let bias = &ple_w.head_bias[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        decode_ngram_row(
            &bytes[at..at + ROW_WORDS * 2],
            ng.k,
            Some(bias),
            &mut out[h * HEAD_DIM..(h + 1) * HEAD_DIM],
        )?;
        if !touched.contains(&shard_file) {
            touched.push(shard_file);
        }
    }
    // Keep-out policy: the 10 GB table reads ~500 B/token at random; its
    // pages must never compete with the 6 GB expert tier for page cache, so
    // drop what this lookup touched (a repeat pays one 4 KiB read).
    for shard in touched {
        w.dir.drop_shard_pages(shard)?;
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
    clippy::too_many_lines,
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
    // 1. host decode of each row's window into the pinned staging block.
    let emb_bytes = rows * 2048 * 4;
    let mut block = ring.alloc(emb_bytes)?;
    let host = block.as_mut_slice();
    for r in 0..rows {
        let cur = rows_tokens[r];
        let mut prev = committed.to_vec();
        prev.extend_from_slice(&rows_tokens[..r]);
        let tail = prev[prev.len().saturating_sub(2)..].to_vec();
        let mut head_out = [0.0f32; N_HEADS * HEAD_DIM];
        let ctx_w = window(cur, &tail, ple_w.eos);
        embed(w, &ctx_w, &mut head_out)?;
        let mut row = [0.0f32; 2048];
        row.copy_from_slice(&head_out);
        host[r * 2048 * 4..(r + 1) * 2048 * 4].copy_from_slice(&float_bytes(&row));
    }
    let ple_emb = scratch.all("ple_emb");
    // The plane holds rows * 2048 f32. The sync bounds the transfer before
    // the ring rewinds: a later refill of the same pinned bytes must not
    // race the copy still in flight.
    sys::memcpy_async(
        ple_emb.as_ptr().cast(),
        block.ptr().cast(),
        emb_bytes,
        sys::MEMCPY_H2D,
        compute.raw(),
    )?;
    compute.synchronize()?;
    ring.reset();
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
    Ok(())
}

/// Little-endian f32 bytes of a slice.
#[must_use]
pub fn float_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}
