use inkwell_core::Result;
use inkwell_st::{ModelDir, TensorEntry};
use super::weights::ExpertGeom;
use crate::expert_fill::{copy_projection, ExpertIndex};

/// Number of experts copied before releasing their shard pages in streaming mode.
const STREAM_DROP_BATCH: usize = 8;

/// Whether `fill_layer` keeps shard page-cache pages or releases them in batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CacheDrop {
    Keep,
    Stream,
}

/// Copy every expert of layer `l` into its pinned blob `dst`, each projection
/// at the offsets of the expert's entry in `geom`. When `cache_drop` is
/// [`CacheDrop::Stream`], shard pages for copied experts are released every
/// [`STREAM_DROP_BATCH`] experts so startup page cache stays bounded.
pub(super) fn fill_layer(
    md: &ModelDir,
    experts: &ExpertIndex<'_>,
    l: usize,
    geom: &[ExpertGeom],
    dst: &mut [u8],
    cache_drop: CacheDrop,
) -> Result<()> {
    let stream_drop = cache_drop == CacheDrop::Stream;
    let mut batch: Vec<&TensorEntry> = if stream_drop {
        Vec::with_capacity(STREAM_DROP_BATCH * 9)
    } else {
        Vec::new()
    };
    for (x, g) in geom.iter().enumerate() {
        let e = experts.get(l, x)?;
        for (tensor, p, off) in [
            (&e.gate, &g.gate, g.off[0]),
            (&e.up, &g.up, g.off[3]),
            (&e.down, &g.down, g.off[6]),
        ] {
            let lens = [p.trel_bytes(), ExpertGeom::suh_bytes(p), ExpertGeom::svh_bytes(p)];
            copy_projection(md, tensor, dst, g.host_off + off, lens)?;
            if stream_drop {
                for id in [Some(tensor.trellis), tensor.suh, tensor.svh].into_iter().flatten() {
                    if let Some(entry) = md.tensors().get(id as usize) {
                        batch.push(entry);
                    }
                }
            }
        }
        if stream_drop && batch.len() >= STREAM_DROP_BATCH * 9 {
            md.advise_dontneed_tensors(batch.drain(..));
        }
    }
    if stream_drop && !batch.is_empty() {
        md.advise_dontneed_tensors(batch.drain(..));
    }
    Ok(())
}
