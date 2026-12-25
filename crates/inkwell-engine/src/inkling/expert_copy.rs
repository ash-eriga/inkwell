use inkwell_core::Result;
use inkwell_st::ModelDir;
use super::weights::ExpertGeom;
use crate::expert_fill::{copy_projection, ExpertIndex};

/// Copy every expert of layer `l` into its pinned blob `dst`, each projection
/// at the offsets of the expert's entry in `geom`.
pub(super) fn fill_layer(
    md: &ModelDir,
    experts: &ExpertIndex<'_>,
    l: usize,
    geom: &[ExpertGeom],
    dst: &mut [u8],
) -> Result<()> {
    for (x, g) in geom.iter().enumerate() {
        let e = experts.get(l, x)?;
        for (tensor, p, off) in [
            (&e.gate, &g.gate, g.off[0]),
            (&e.up, &g.up, g.off[3]),
            (&e.down, &g.down, g.off[6]),
        ] {
            let lens = [p.trel_bytes(), ExpertGeom::suh_bytes(p), ExpertGeom::svh_bytes(p)];
            copy_projection(md, tensor, dst, g.host_off + off, lens)?;
        }
    }
    Ok(())
}
