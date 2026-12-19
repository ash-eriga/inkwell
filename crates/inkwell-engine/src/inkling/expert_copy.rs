use inkwell_core::{Error, Result};
use inkwell_st::ModelDir;

/// The classified base name of expert `(l, x)`'s projection `p`
/// (0 gate, 1 up, 2 down).
pub(super) fn geom_proj_base(
    experts: &[inkwell_st::ExpertDesc],
    l: usize,
    x: usize,
    p: usize,
) -> Result<String> {
    let e = experts
        .iter()
        .find(|e| e.layer as usize == l && e.expert as usize == x)
        .ok_or_else(|| Error::Format(format!("expert {l}.{x} not classified")))?;
    Ok(match p {
        0 => e.gate.base.to_string(),
        1 => e.up.base.to_string(),
        _ => e.down.base.to_string(),
    })
}

/// Copy one expert projection's trellis+suh+svh into the pinned layer blob at
/// absolute offset `off`: trellis first, then suh, svh.
pub(super) fn copy_expert(
    md: &ModelDir,
    proj_base: &str,
    dst: *mut u8,
    off: usize,
    trel_b: usize,
) -> Result<()> {
    let trel = md
        .tensor(&format!("{proj_base}.trellis"))
        .ok_or_else(|| Error::Format(format!("missing tensor {proj_base}.trellis")))?;
    let suh = md
        .tensor(&format!("{proj_base}.suh"))
        .ok_or_else(|| Error::Format(format!("missing tensor {proj_base}.suh")))?;
    let svh = md
        .tensor(&format!("{proj_base}.svh"))
        .ok_or_else(|| Error::Format(format!("missing tensor {proj_base}.svh")))?;
    let tb = md.data(trel)?;
    if tb.len() != trel_b {
        return Err(Error::Format(format!("{proj_base}.trellis: {} bytes", tb.len())));
    }
    let sb = md.data(suh)?;
    let vb = md.data(svh)?;
    // SAFETY: dst is the pinned layer blob, sized to the layer's summed
    // expert bytes; the offsets come from the geometry pass and never
    // overlap.
    unsafe {
        let base = dst.add(off);
        std::ptr::copy_nonoverlapping(tb.as_ptr(), base, tb.len());
        std::ptr::copy_nonoverlapping(sb.as_ptr(), base.add(trel_b), sb.len());
        std::ptr::copy_nonoverlapping(vb.as_ptr(), base.add(trel_b + sb.len()), vb.len());
    }
    Ok(())
}
