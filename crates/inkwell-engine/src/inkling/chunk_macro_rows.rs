//! Row-table `MoE` waves for macro-block prefill.
//!
//! The routed rows of all pooled `dp4a` experts of a wave sit back to back in
//! one batch and every kernel finds its weights through per-row pointer tables,
//! so a batch costs five launches however many experts it holds. A wave with
//! more rows than the chunk scratch holds runs as several batches.

use inkwell_core::{Error, Result};

use super::chunk::{i32_of, ChunkScratch, EMB};
use super::chunk_macro_dp4a::{
    build_pooled_pairs, gather_expert_x_h2d, h2d_bytes_ring, PooledPair,
};
use super::chunk_macro_io::{vram_sets, MacroChunkState};
use super::ffi_rows::{
    inkwell_prefill_rows_epilogue_q8, inkwell_prefill_rows_had_in_q8,
    inkwell_prefill_rows_had_out_wsum, inkwell_prefill_tiles_q8,
};
use super::weights::ExpertGeom;
use super::InklingEngine;

/// Rows per GEMM tile, the widest tile the kernels have.
const TILE_ROWS: usize = 128;
const ROW_BYTES: usize = EMB * 4;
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

/// Routed rows of one five-launch batch, in expert order.
struct RowBatch {
    c: usize,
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
        match self.runs.last_mut() {
            Some(run) if run.expert == expert => run.rows += 1,
            _ => self.runs.push(Run { expert, first: row, rows: 1 }),
        }
        let key = pair.chunk * self.c + pair.tok;
        let token = self.seen[key].unwrap_or(self.tokens.len());
        if token == self.tokens.len() {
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
#[derive(Default)]
struct Tiles {
    blob: Vec<u8>,
    count: usize,
    max_rows: usize,
    rates: Vec<(u32, u32)>,
}

impl Tiles {
    /// `ptrs` is `trel, xq, xs, out`; `rate` is `(ka, halfk)`.
    fn push(&mut self, ptrs: [u64; 4], rows: usize, rate: (u32, u32)) -> Result<()> {
        for p in ptrs {
            self.blob.extend_from_slice(&p.to_le_bytes());
        }
        self.blob.extend_from_slice(&i32_of(rows)?.to_le_bytes());
        for v in [rate.0, rate.1, 0] {
            self.blob.extend_from_slice(&v.to_le_bytes());
        }
        self.count += 1;
        self.max_rows = self.max_rows.max(rows);
        self.rates.push(rate);
        Ok(())
    }

    /// Tile height of the launch: the narrow kernel when every tile fits it.
    fn bm(&self) -> i32 {
        if self.max_rows > 64 { 128 } else { 64 }
    }

    /// Rate of the specialized kernel, or 0 to read rates from the descriptors.
    fn ka(&self) -> i32 {
        let uniform = |ka: u32| self.rates.iter().all(|&r| r == (ka, 0));
        [(2u32, 2i32), (3, 3), (4, 4), (5, 5)]
            .into_iter()
            .find(|&(ka, _)| uniform(ka))
            .map_or(0, |(_, ka)| ka)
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
    tiles_gu: usize,
    tiles_dn: usize,
    rows: usize,
    weights: usize,
    gu: Tiles,
    dn: Tiles,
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
    (gu, dn): (Tiles, Tiles),
) -> Result<WaveMeta> {
    let mut blob = Vec::new();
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
    let tiles_gu = put_bytes(&mut blob, &gu.blob);
    let tiles_dn = put_bytes(&mut blob, &dn.blob);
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
    Ok(WaveMeta { blob, x, suh_gu, svh_g, svh_u, suh_d, svh_d, spans, tiles_gu, tiles_dn, rows, weights, gu, dn })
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
    ) -> Result<()> {
        let max_tokens = if vram_sets(states.len()) { usize::MAX } else { MAX_UPLOAD_ROWS };
        let mut batch = RowBatch::new(states.len(), ch.c);
        for &e in experts {
            for pair in build_pooled_pairs(e, states, all_groups) {
                if batch.pairs.len() >= ch.max_pad_rows || batch.tokens.len() >= max_tokens {
                    self.launch_row_batch(ch, layer_ix, &batch, bases, states, slab_ptrs, up_used)?;
                    batch = RowBatch::new(states.len(), ch.c);
                }
                batch.push(e, pair);
            }
        }
        self.launch_row_batch(ch, layer_ix, &batch, bases, states, slab_ptrs, up_used)
    }

    #[expect(clippy::too_many_arguments, reason = "one batch's tables and launches")]
    fn launch_row_batch(
        &mut self,
        ch: &ChunkScratch,
        layer_ix: usize,
        batch: &RowBatch,
        bases: &[usize; 128],
        states: &[MacroChunkState],
        slab_ptrs: &[u64],
        up_used: &mut usize,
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
        let x_ptrs: Vec<u64> = if vram_sets(states.len()) {
            batch.tokens.iter()
                .map(|p| ch.set(p.chunk).fcur_n.as_const_ptr() as u64 + (p.tok * ROW_BYTES) as u64)
                .collect()
        } else {
            let x_s = ch.x_batch.range(0, batch.tokens.len() * ROW_BYTES);
            gather_expert_x_h2d(&mut self.up, &self.stream, up_used, &x_s, states, &batch.tokens)?;
            let base = x_s.as_const_ptr() as u64;
            (0..batch.tokens.len()).map(|i| base + (i * ROW_BYTES) as u64).collect()
        };
        let (xh, t) = (ch.xh_rows.as_const_ptr() as u64, ch.t_rows.as_const_ptr() as u64);
        let tiles = build_tiles(geom, batch, bases, xh, t, n_mid)?;
        let meta = build_wave_meta(geom, batch, bases, &x_ptrs, slab_ptrs, tiles)?;
        if meta.blob.len() > ch.meta.len() {
            return Err(Error::Invalid("row-table MoE metadata exceeds chunk scratch".into()));
        }
        let meta_dst = ch.meta.range(0, meta.blob.len());
        h2d_bytes_ring(&mut self.up, &self.stream, up_used, &meta_dst, &meta.blob)?;

        let (r_i, n_i, emb_i) = (i32_of(r)?, i32_of(n_mid)?, i32_of(EMB)?);
        let (tk_mid, tk_emb) = (i32_of(n_mid / 16)?, i32_of(EMB / 16)?);
        let (gu_count, dn_count) = (i32_of(meta.gu.count)?, i32_of(meta.dn.count)?);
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
            inkwell_prefill_tiles_q8(
                tab.add(meta.tiles_gu), gu_count, tk_emb, tk_mid, meta.gu.bm(), meta.gu.ka(), st,
            );
            inkwell_prefill_rows_epilogue_q8(
                t, t.add(r * n_mid), u64s(meta.svh_g), u64s(meta.svh_u), u64s(meta.suh_d),
                q.cast::<i32>(), q.add(r * n_mid).cast::<f32>(), r_i, n_i,
                self.cfg.situ_beta, self.cfg.situ_linear_beta, st,
            );
            inkwell_prefill_tiles_q8(
                tab.add(meta.tiles_dn), dn_count, tk_mid, tk_emb, meta.dn.bm(), meta.dn.ka(), st,
            );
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
    }

    #[test]
    fn tiles_match_the_kernel_descriptor() {
        let mut t = Tiles::default();
        t.push([1, 2, 3, 4], 64, (3, 0)).expect("tile");
        assert_eq!((t.blob.len(), t.bm(), t.ka()), (48, 64, 3));
        t.push([1, 2, 3, 4], 65, (3, 1)).expect("tile");
        assert_eq!((t.blob.len(), t.bm(), t.ka()), (96, 128, 0));
    }
}
