//! Row-table `MoE` waves for macro-block prefill.
//!
//! The routed rows of all pooled `dp4a` experts of a wave sit back to back in
//! one batch and every kernel finds its weights through per-row pointer tables,
//! so a batch costs three launches plus one per GEMM kernel variant in use,
//! however many experts it holds. A wave with more rows than the chunk scratch
//! holds runs as several batches.

use inkwell_core::{Error, Result};

use super::chunk::{i32_of, ChunkScratch, EMB};
use super::chunk_macro_dp4a::{
    build_pooled_pairs, gather_expert_x_h2d, h2d_bytes_ring, PooledPair,
};
use super::chunk_macro_io::{vram_sets, MacroChunkState};
use super::chunk_macro_vram::MacroVramAct;
use super::ffi_rows::{
    inkwell_prefill_rows_epilogue_q8, inkwell_prefill_rows_had_in_q8,
    inkwell_prefill_rows_had_out_wsum, inkwell_prefill_tiles_q8,
};
use super::weights::ExpertGeom;
use super::InklingEngine;

/// Rows per GEMM tile, the widest tile the kernels have.
const TILE_ROWS: usize = 128;
/// Rows of the narrow GEMM tile.
const NARROW_ROWS: usize = 64;
const ROW_BYTES: usize = EMB * 4;
/// Metadata bytes per batch row: eight pointers, a row index and a weight.
const META_ROW_BYTES: usize = 8 * 8 + 4 + 4;
/// Metadata bytes per distinct token (`TokenSpan`).
const META_TOKEN_BYTES: usize = 16;
/// Metadata bytes per tile of a run: gate, up and down descriptors.
const META_TILE_BYTES: usize = 3 * 48;
/// Distinct activation rows a host-backed batch uploads: 12 MiB, half of the
/// `up.ring` flush watermark.
const MAX_UPLOAD_ROWS: usize = (12 << 20) / ROW_BYTES;

/// Bytes of one Q8 row's `{scale, scale * sum}` pairs (one per 32 elements).
const fn scale_bytes(width: usize) -> usize {
    width / 32 * 8
}

/// Consecutive batch rows of one expert.
struct Run {
    expert: usize,
    first: usize,
    rows: usize,
}

/// Routed rows of one batch, in expert order.
struct RowBatch {
    c: usize,
    /// bytes `build_wave_meta` will need for the rows pushed so far
    meta_bytes: usize,
    runs: Vec<Run>,
    pairs: Vec<PooledPair>,
    /// index into `tokens` per row
    row_token: Vec<usize>,
    /// distinct `(chunk, tok)` in first-use order (`weight` is unused)
    tokens: Vec<PooledPair>,
    /// batch rows per token; ascending, hence in expert order
    token_rows: Vec<Vec<usize>>,
    /// `chunk * c + tok` to index into `tokens`
    seen: Vec<Option<usize>>,
}

impl RowBatch {
    fn new(n_chunks: usize, c: usize) -> Self {
        Self {
            c,
            meta_bytes: 0,
            runs: Vec::new(),
            pairs: Vec::new(),
            row_token: Vec::new(),
            tokens: Vec::new(),
            token_rows: Vec::new(),
            seen: vec![None; n_chunks * c],
        }
    }

    fn push(&mut self, expert: usize, pair: PooledPair) {
        let row = self.pairs.len();
        self.meta_bytes += META_ROW_BYTES;
        match self.runs.last_mut() {
            Some(run) if run.expert == expert => {
                if run.rows % TILE_ROWS == 0 {
                    self.meta_bytes += META_TILE_BYTES;
                }
                run.rows += 1;
            }
            _ => {
                self.meta_bytes += META_TILE_BYTES;
                self.runs.push(Run { expert, first: row, rows: 1 });
            }
        }
        let key = pair.chunk * self.c + pair.tok;
        let token = self.seen[key].unwrap_or(self.tokens.len());
        if token == self.tokens.len() {
            self.meta_bytes += META_TOKEN_BYTES;
            self.seen[key] = Some(token);
            self.tokens.push(pair);
            self.token_rows.push(Vec::with_capacity(8));
        }
        self.token_rows[token].push(row);
        self.row_token.push(token);
        self.pairs.push(pair);
    }
}

/// Descriptors of one grouped GEMM launch (`TileDesc` in `exl3_pf_fused.cuh`).
struct TileBin {
    /// tile height of the kernel, 64 or 128
    bm: i32,
    /// rate of the specialized kernel, or 0 to read rates from the descriptors
    ka: i32,
    count: i32,
    blob: Vec<u8>,
}

/// One grouped GEMM launch whose descriptors start at `off` in the metadata.
struct TileLaunch {
    off: usize,
    bm: i32,
    ka: i32,
    count: i32,
}

/// Tiles of one GEMM stage, binned by the cheapest kernel that can run them, so
/// one tall expert or odd rate does not put the whole batch on the 128-row or
/// the dynamic-rate kernel. Tiles write disjoint rows: bin order is irrelevant.
#[derive(Default)]
struct Tiles {
    bins: Vec<TileBin>,
}

impl Tiles {
    /// `ptrs` is `trel, xq, xs, out`; `rate` is `(ka, halfk)`.
    fn push(&mut self, ptrs: [u64; 4], rows: usize, rate: (u32, u32)) -> Result<()> {
        let bm = if rows > NARROW_ROWS { 128 } else { 64 };
        let ka = match rate {
            (2, 0) => 2,
            (3, 0) => 3,
            (4, 0) => 4,
            (5, 0) => 5,
            _ => 0,
        };
        let ix = self.bins.iter().position(|b| (b.bm, b.ka) == (bm, ka)).unwrap_or(self.bins.len());
        if ix == self.bins.len() {
            self.bins.push(TileBin { bm, ka, count: 0, blob: Vec::new() });
        }
        let bin = &mut self.bins[ix];
        for p in ptrs {
            bin.blob.extend_from_slice(&p.to_le_bytes());
        }
        bin.blob.extend_from_slice(&i32_of(rows)?.to_le_bytes());
        for v in [rate.0, rate.1, 0] {
            bin.blob.extend_from_slice(&v.to_le_bytes());
        }
        bin.count += 1;
        Ok(())
    }

    /// Append every bin's descriptors to `blob`.
    fn place(&self, blob: &mut Vec<u8>) -> Vec<TileLaunch> {
        self.bins
            .iter()
            .map(|b| TileLaunch { off: put_bytes(blob, &b.blob), bm: b.bm, ka: b.ka, count: b.count })
            .collect()
    }
}

/// Host-built tables of a batch; the fields are byte offsets into `blob`.
struct WaveMeta {
    blob: Vec<u8>,
    x: usize,
    suh_gu: usize,
    svh_g: usize,
    svh_u: usize,
    suh_d: usize,
    svh_d: usize,
    spans: usize,
    rows: usize,
    weights: usize,
    tiles_gu: Vec<TileLaunch>,
    tiles_dn: Vec<TileLaunch>,
}

fn put_u64s(blob: &mut Vec<u8>, vals: impl Iterator<Item = u64>) -> usize {
    let off = blob.len();
    for v in vals {
        blob.extend_from_slice(&v.to_le_bytes());
    }
    off
}

fn put_bytes(blob: &mut Vec<u8>, bytes: &[u8]) -> usize {
    let off = blob.len();
    blob.extend_from_slice(bytes);
    off
}

/// Tile descriptors for the gate/up and down GEMMs. With `r` batch rows, `xh`
/// holds `2r` gate-then-up Q8 rows (later `r` down rows) followed by their
/// scales, and `t` holds the matching GEMM outputs.
fn build_tiles(
    geom: &[ExpertGeom],
    batch: &RowBatch,
    bases: &[usize; 128],
    xh: u64,
    t: u64,
    n_mid: usize,
) -> Result<(Tiles, Tiles)> {
    let r = batch.pairs.len();
    let (mut gu, mut dn) = (Tiles::default(), Tiles::default());
    let tile = |trel: u64, row: usize, plane: usize, k: usize, n: usize| -> [u64; 4] {
        [
            trel,
            xh + (row * k) as u64,
            xh + (plane * k + row * scale_bytes(k)) as u64,
            t + (row * n * 4) as u64,
        ]
    };
    for run in &batch.runs {
        let g = &geom[run.expert];
        let trel = |ix: usize| bases[run.expert] as u64 + g.off[ix] as u64;
        for off in (0..run.rows).step_by(TILE_ROWS) {
            let rows = (run.rows - off).min(TILE_ROWS);
            let row = run.first + off;
            gu.push(
                tile(trel(0), row, 2 * r, EMB, n_mid), rows,
                (u32::from(g.gate.rate.ka), u32::from(g.gate.rate.halfk)),
            )?;
            gu.push(
                tile(trel(3), r + row, 2 * r, EMB, n_mid), rows,
                (u32::from(g.up.rate.ka), u32::from(g.up.rate.halfk)),
            )?;
            dn.push(
                tile(trel(6), row, r, n_mid, EMB), rows,
                (u32::from(g.down.rate.ka), u32::from(g.down.rate.halfk)),
            )?;
        }
    }
    Ok((gu, dn))
}

/// Assemble every table of a batch. `x_ptrs` has one address per token.
fn build_wave_meta(
    geom: &[ExpertGeom],
    batch: &RowBatch,
    bases: &[usize; 128],
    x_ptrs: &[u64],
    slab_ptrs: &[u64],
    (gu, dn): &(Tiles, Tiles),
) -> Result<WaveMeta> {
    let mut blob = Vec::with_capacity(batch.meta_bytes);
    let x_rows = || batch.row_token.iter().map(|&token| x_ptrs[token]);
    let vec_rows = |ix: usize| {
        batch.runs.iter().flat_map(move |run| {
            std::iter::repeat_n(bases[run.expert] as u64 + geom[run.expert].off[ix] as u64, run.rows)
        })
    };
    // The 8-byte tables come first, so all of them stay aligned.
    let x = put_u64s(&mut blob, x_rows().chain(x_rows()));
    let suh_gu = put_u64s(&mut blob, vec_rows(1).chain(vec_rows(4)));
    let svh_g = put_u64s(&mut blob, vec_rows(2));
    let svh_u = put_u64s(&mut blob, vec_rows(5));
    let suh_d = put_u64s(&mut blob, vec_rows(7));
    let svh_d = put_u64s(&mut blob, vec_rows(8));
    let tiles_gu = gu.place(&mut blob);
    let tiles_dn = dn.place(&mut blob);
    let spans = blob.len();
    let (mut rows_b, mut weights_b) = (Vec::new(), Vec::new());
    let mut first = 0usize;
    for (token, rows) in batch.tokens.iter().zip(&batch.token_rows) {
        let out = slab_ptrs[token.chunk] + (token.tok * ROW_BYTES) as u64;
        blob.extend_from_slice(&out.to_le_bytes());
        blob.extend_from_slice(&i32_of(first)?.to_le_bytes());
        blob.extend_from_slice(&i32_of(rows.len())?.to_le_bytes());
        for &row in rows {
            rows_b.extend_from_slice(&i32_of(row)?.to_le_bytes());
            weights_b.extend_from_slice(&batch.pairs[row].weight.to_le_bytes());
        }
        first += rows.len();
    }
    let rows = put_bytes(&mut blob, &rows_b);
    let weights = put_bytes(&mut blob, &weights_b);
    Ok(WaveMeta { blob, x, suh_gu, svh_g, svh_u, suh_d, svh_d, spans, rows, weights, tiles_gu, tiles_dn })
}

impl InklingEngine {
    /// Run `experts` pooled across all chunks and accumulate into the VRAM
    /// slabs, bitwise equal to `run_dp4a_expert_to_slabs` per expert in order.
    /// Requires `row_kernels_ready`.
    #[expect(clippy::too_many_arguments, reason = "pooled wave dispatch across VRAM slabs")]
    pub(super) fn run_rows_wave_to_slabs(
        &mut self,
        ch: &ChunkScratch,
        layer_ix: usize,
        experts: &[usize],
        bases: &[usize; 128],
        states: &[MacroChunkState],
        all_groups: &[Vec<Vec<usize>>],
        slab_ptrs: &[u64],
        up_used: &mut usize,
        vram_act: Option<&MacroVramAct>,
    ) -> Result<()> {
        let all_vram = vram_sets(states.len()) || vram_act.is_some_and(MacroVramAct::all_fcur_n_pinned);
        let max_tokens = if all_vram { usize::MAX } else { MAX_UPLOAD_ROWS };
        // Experts with a handful of rows need more descriptors per row than the
        // scratch was sized for, so the metadata bounds a batch as well.
        let max_meta = ch.meta.len().saturating_sub(META_ROW_BYTES + META_TOKEN_BYTES + META_TILE_BYTES);
        let mut batch = RowBatch::new(states.len(), ch.c);
        for &e in experts {
            for pair in build_pooled_pairs(e, states, all_groups) {
                if batch.pairs.len() >= ch.max_pad_rows
                    || batch.tokens.len() >= max_tokens
                    || batch.meta_bytes > max_meta
                {
                    self.launch_row_batch(ch, layer_ix, &batch, bases, None, states, slab_ptrs, up_used, vram_act)?;
                    batch = RowBatch::new(states.len(), ch.c);
                }
                batch.push(e, pair);
            }
        }
        self.launch_row_batch(ch, layer_ix, &batch, bases, None, states, slab_ptrs, up_used, vram_act)
    }

    /// Run `experts` for a single device-resident chunk (`chunk_moe`), reading
    /// activations directly from `ch.fcur_n` and accumulating into `ch.moe_out`.
    #[expect(clippy::too_many_arguments, reason = "single-chunk row-table wave dispatch")]
    pub(super) fn run_rows_single_chunk(
        &mut self,
        ch: &ChunkScratch,
        layer_ix: usize,
        experts: &[usize],
        bases: &[usize; 128],
        groups: &[Vec<usize>],
        route_out: &[f32],
        c: usize,
        up_used: &mut usize,
    ) -> Result<()> {
        let x_base = ch.fcur_n.as_const_ptr() as u64;
        let slab_ptrs = [ch.moe_out.as_const_ptr() as u64];
        let max_meta = ch.meta.len().saturating_sub(META_ROW_BYTES + META_TOKEN_BYTES + META_TILE_BYTES);
        let mut batch = RowBatch::new(1, c);
        for &e in experts {
            for &pair in &groups[e] {
                if batch.pairs.len() >= ch.max_pad_rows || batch.meta_bytes > max_meta {
                    self.launch_row_batch(ch, layer_ix, &batch, bases, Some(x_base), &[], &slab_ptrs, up_used, None)?;
                    batch = RowBatch::new(1, c);
                }
                let tok = pair / 8;
                batch.push(e, PooledPair { chunk: 0, tok, weight: route_out[tok * 16 + pair % 8] });
            }
        }
        self.launch_row_batch(ch, layer_ix, &batch, bases, Some(x_base), &[], &slab_ptrs, up_used, None)
    }

    #[expect(clippy::too_many_arguments, reason = "one batch's tables and launches")]
    fn launch_row_batch(
        &mut self,
        ch: &ChunkScratch,
        layer_ix: usize,
        batch: &RowBatch,
        bases: &[usize; 128],
        single_x_base: Option<u64>,
        states: &[MacroChunkState],
        slab_ptrs: &[u64],
        up_used: &mut usize,
        vram_act: Option<&MacroVramAct>,
    ) -> Result<()> {
        let Some(head) = batch.runs.first() else {
            return Ok(());
        };
        let geom: &[ExpertGeom] = &self.pool.geom[layer_ix];
        let n_mid = geom[head.expert].gate.n;
        let shapes_ok = batch.runs.iter().all(|run| {
            let g = &geom[run.expert];
            g.gate.k == EMB && g.up.k == EMB && g.down.n == EMB
                && g.gate.n == n_mid && g.up.n == n_mid && g.down.k == n_mid
        });
        // `t_rows` and `xh_rows` hold `EMB` f32s per row, enough for a gate and
        // an up row of at most `EMB / 2` each.
        if !shapes_ok || n_mid % 128 != 0 || 2 * n_mid > EMB {
            return Err(Error::Invalid("unexpected expert shape for row-table MoE".into()));
        }
        let r = batch.pairs.len();
        let x_ptrs: Vec<u64> = if let Some(base) = single_x_base {
            batch.tokens.iter().map(|p| base + (p.tok * ROW_BYTES) as u64).collect()
        } else if vram_sets(states.len()) {
            batch.tokens.iter()
                .map(|p| ch.set(p.chunk).fcur_n.as_const_ptr() as u64 + (p.tok * ROW_BYTES) as u64)
                .collect()
        } else if let Some(act) = vram_act.filter(|a| a.any_fcur_n_pinned()) {
            self.resolve_row_x_ptrs(ch, up_used, states, &batch.tokens, act)?
        } else {
            let x_s = ch.x_batch.range(0, batch.tokens.len() * ROW_BYTES);
            gather_expert_x_h2d(&mut self.up, &self.stream, up_used, &x_s, states, &batch.tokens)?;
            let base = x_s.as_const_ptr() as u64;
            (0..batch.tokens.len()).map(|i| base + (i * ROW_BYTES) as u64).collect()
        };
        let geom: &[ExpertGeom] = &self.pool.geom[layer_ix];
        let (xh, t) = (ch.xh_rows.as_const_ptr() as u64, ch.t_rows.as_const_ptr() as u64);
        let tiles = build_tiles(geom, batch, bases, xh, t, n_mid)?;
        let meta = build_wave_meta(geom, batch, bases, &x_ptrs, slab_ptrs, &tiles)?;
        if meta.blob.len() > ch.meta.len() {
            return Err(Error::Invalid("row-table MoE metadata exceeds chunk scratch".into()));
        }
        let meta_dst = ch.meta.range(0, meta.blob.len());
        h2d_bytes_ring(&mut self.up, &self.stream, up_used, &meta_dst, &meta.blob)?;

        let (r_i, n_i, emb_i) = (i32_of(r)?, i32_of(n_mid)?, i32_of(EMB)?);
        let (tk_mid, tk_emb) = (i32_of(n_mid / 16)?, i32_of(EMB / 16)?);
        let n_spans = i32_of(batch.tokens.len())?;
        let st = self.stream.raw();
        let tab = meta_dst.as_const_ptr();
        let q = ch.xh_rows.as_ptr();
        let t = ch.t_rows.as_f32();
        // SAFETY: the tables cover `r` rows (`2r` for gate/up), the batch is at
        // most `max_pad_rows` rows so planes, scales and outputs stay inside
        // `xh_rows`/`t_rows`, and expert pointers are live VRAM slots. Each
        // token has one span, so no two spans share an output row.
        unsafe {
            let u64s = |off: usize| tab.add(off).cast::<u64>();
            inkwell_prefill_rows_had_in_q8(
                u64s(meta.x), u64s(meta.suh_gu), q.cast::<i32>(),
                q.add(2 * r * EMB).cast::<f32>(), i32_of(2 * r)?, emb_i, st,
            );
            for l in &meta.tiles_gu {
                inkwell_prefill_tiles_q8(tab.add(l.off), l.count, tk_emb, tk_mid, l.bm, l.ka, st);
            }
            inkwell_prefill_rows_epilogue_q8(
                t, t.add(r * n_mid), u64s(meta.svh_g), u64s(meta.svh_u), u64s(meta.suh_d),
                q.cast::<i32>(), q.add(r * n_mid).cast::<f32>(), r_i, n_i,
                self.cfg.situ_beta, self.cfg.situ_linear_beta, st,
            );
            for l in &meta.tiles_dn {
                inkwell_prefill_tiles_q8(tab.add(l.off), l.count, tk_mid, tk_emb, l.bm, l.ka, st);
            }
            inkwell_prefill_rows_had_out_wsum(
                t, u64s(meta.svh_d), tab.add(meta.spans), tab.add(meta.rows).cast::<i32>(),
                tab.add(meta.weights).cast::<f32>(), n_spans, emb_i, st,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{PooledPair, RowBatch, Tiles};

    fn pair(chunk: usize, tok: usize) -> PooledPair {
        PooledPair { chunk, tok, weight: 1.0 }
    }

    #[test]
    fn batch_keeps_expert_order_per_token() {
        let mut b = RowBatch::new(2, 4);
        for (e, p) in [(7, pair(0, 1)), (7, pair(1, 1)), (3, pair(0, 1)), (3, pair(0, 2))] {
            b.push(e, p);
        }
        let runs: Vec<_> = b.runs.iter().map(|r| (r.expert, r.first, r.rows)).collect();
        assert_eq!(runs, [(7, 0, 2), (3, 2, 2)]);
        assert_eq!(b.row_token, [0, 1, 0, 2]);
        assert_eq!(b.token_rows, [vec![0, 2], vec![1], vec![3]]);
        assert_eq!(b.meta_bytes, 4 * 72 + 3 * 16 + 2 * 144);
    }

    #[test]
    fn single_chunk_row_batch_preserves_token_and_expert_order() {
        let mut b = RowBatch::new(1, 4);
        for (e, tok) in [(2, 3), (2, 1), (9, 3)] {
            b.push(e, PooledPair { chunk: 0, tok, weight: 0.25 });
        }
        let runs: Vec<_> = b.runs.iter().map(|r| (r.expert, r.first, r.rows)).collect();
        assert_eq!(runs, [(2, 0, 2), (9, 2, 1)]);
        assert_eq!(b.row_token, [0, 1, 0]);
        assert_eq!(b.token_rows, [vec![0, 2], vec![1]]);
    }

    #[test]
    fn tiles_are_binned_by_kernel() {
        let mut t = Tiles::default();
        for (rows, rate) in [(64, (3, 0)), (65, (3, 0)), (1, (3, 0)), (26, (3, 1))] {
            t.push([1, 2, 3, 4], rows, rate).expect("tile");
        }
        let mut blob = vec![0u8; 64];
        let launches: Vec<_> =
            t.place(&mut blob).iter().map(|l| (l.off, l.bm, l.ka, l.count)).collect();
        assert_eq!(launches, [(64, 64, 3, 2), (160, 128, 3, 1), (208, 64, 0, 1)]);
        assert_eq!(blob.len(), 64 + 4 * 48);
    }
}
