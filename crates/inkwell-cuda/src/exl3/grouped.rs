use super::{CudaStream, DeviceSlice, Error, Result, dim, inkwell_exl3_grouped, inkwell_exl3_grouped_supported};

/// Slot-relative geometry for the grouped `MoE` projections.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GroupedProj {
    /// Trellis byte offset.
    pub trel: usize,
    /// Input scale byte offset.
    pub suh: usize,
    /// Output scale byte offset.
    pub svh: usize,
    /// Integer part of the EXL3 rate.
    pub ka: i32,
    /// Half-bit flag.
    pub hk: i32,
}

/// Shared expert slot layout for grouped prefill.
#[repr(C)]
#[derive(Debug)]
pub struct GroupedGeom {
    /// Gate, up, down in that order.
    pub proj: [GroupedProj; 3],
    /// Bank stride in bytes.
    pub slot_bytes: usize,
}



/// Whether grouped prefill can launch on the current CUDA device.
#[must_use]
pub fn grouped_supported() -> bool {
    // SAFETY: the query has no pointer arguments.
    unsafe { inkwell_exl3_grouped_supported() != 0 }
}

/// Enqueue the five grouped prefill stages.
///
/// # Safety
/// Descriptor slots and pair IDs must be in bounds and pair IDs must be unique.
/// Scratch must be disjoint and sized for all tiles. The caller keeps allocations
/// live and ordered on this stream.
/// # Errors
/// Invalid dimensions or a CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub unsafe fn grouped(
    x: &DeviceSlice, bank: &DeviceSlice, desc: &DeviceSlice, xh: &DeviceSlice,
    gu: &DeviceSlice, raw: &DeviceSlice, dn: &DeviceSlice, geom: &GroupedGeom,
    tiles: usize, n_use: usize, rows: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_grouped";
    if rows == 8 || rows == 32 {
        let all_k2 = geom.proj.iter().all(|p| p.ka == 2 && p.hk == 0);
        if !all_k2 {
            return Err(Error::Invalid(format!(
                "{ctx}: rows={rows} requires ka=2 hk=0 for all three projections"
            )));
        }
    }
    // SAFETY: the caller guarantees descriptor and scratch validity.
    unsafe {
        inkwell_exl3_grouped(x.as_f32(), bank.as_const_ptr().cast(), desc.as_const_ptr().cast(),
            xh.as_ptr().cast(), gu.as_f32(), raw.as_f32(), dn.as_f32(), geom,
            dim(ctx, "tiles", tiles)?, dim(ctx, "n_use", n_use)?, dim(ctx, "rows", rows)?, stream.raw());
    }
    crate::sys::check_launch(ctx)
}

#[test]
fn supported_rates_are_explicit() {
    use super::Rate;
    for ka in 0..=8 {
        for halfk in [false, true] {
            let rate = Rate { ka, halfk };
            assert_eq!(rate.valid(), [3, 4, 5, 6, 7, 8, 10, 12].contains(&(2 * ka + u8::from(halfk))));
        }
    }
}
