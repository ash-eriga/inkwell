use super::{CudaStream, DeviceSlice, Error, Result, check, inkwell_q4_dp_fill, inkwell_q4_dp_route};

/// Device-pager route for one layer visit: resolves a bank slot per deduped
/// item (LFU over the layer's region), dedupes the batch's draws into the
/// class-segmented item descriptor planes the fused kernels read, and marks
/// pending slots for [`dp_fill`]. All on the compute stream, in visit order.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn dp_route(
    ids: &DeviceSlice,
    tag: &DeviceSlice,
    cnt: &DeviceSlice,
    pctl: &DeviceSlice,
    islot: &DeviceSlice,
    ipairs: &DeviceSlice,
    inp: &DeviceSlice,
    iexp: &DeviceSlice,
    imiss: &DeviceSlice,
    seg: &DeviceSlice,
    d: usize,
    n_use: usize,
    nslots: usize,
    slot_base: usize,
    key_base: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "q4_dp_route";
    let i = |v: usize, name: &str| -> Result<i32> {
        i32::try_from(v).map_err(|_| Error::Invalid(format!("{ctx}: {name} {v}")))
    };
    // SAFETY: the ids plane holds `d` live draws and every pager/scratch
    // plane is a live device buffer sized for the pass (the launcher checks
    // `d <= rows * n_use <= 32`).
    unsafe {
        inkwell_q4_dp_route(
            ids.as_const_ptr().cast(),
            tag.as_const_ptr().cast(),
            cnt.as_const_ptr().cast(),
            pctl.as_const_ptr().cast(),
            islot.as_ptr().cast(),
            ipairs.as_ptr().cast(),
            inp.as_ptr().cast(),
            iexp.as_ptr().cast(),
            imiss.as_ptr().cast(),
            seg.as_ptr().cast(),
            i(d, "d")?,
            i(n_use, "n_use")?,
            i(nslots, "nslots")?,
            i(slot_base, "slot_base")?,
            i(key_base, "key_base")?,
            stream.raw(),
        );
    }
    check(ctx)
}

/// In-stream fill of the route's pending slots: copies each missed expert's
/// pinned host blob into its bank slot (narrow 4-byte loads, near-peak `PCIe`)
/// and publishes the slot's tag on the last part. Stream-ordered before the
/// fused launches that read the slot.
///
/// # Errors
/// [`Error::Cuda`] on launch failure.
#[allow(clippy::too_many_arguments, reason = "launch ABI mirrors the C signature")]
pub fn dp_fill(
    blob_tab: &DeviceSlice,
    iexp: &DeviceSlice,
    imiss: &DeviceSlice,
    inp: &DeviceSlice,
    islot: &DeviceSlice,
    tag: &DeviceSlice,
    pctl: &DeviceSlice,
    bank: &DeviceSlice,
    slot_bytes: usize,
    key_base: usize,
    parts: usize,
    d: usize,
    stream: &CudaStream,
) -> Result<()> {
    let ctx = "q4_dp_fill";
    let i = |v: usize, name: &str| -> Result<i32> {
        i32::try_from(v).map_err(|_| Error::Invalid(format!("{ctx}: {name} {v}")))
    };
    // SAFETY: the tables are live device buffers (route wrote them on the
    // same stream), the bank holds every slot, and the blob table's host
    // pointers are pinned pool regions of `slot_bytes` bytes.
    unsafe {
        inkwell_q4_dp_fill(
            blob_tab.as_const_ptr().cast(),
            iexp.as_const_ptr().cast(),
            imiss.as_const_ptr().cast(),
            inp.as_const_ptr().cast(),
            islot.as_const_ptr().cast(),
            tag.as_const_ptr().cast(),
            pctl.as_const_ptr().cast(),
            bank.as_const_ptr().cast(),
            i64::try_from(slot_bytes)
                .map_err(|_| Error::Invalid(format!("{ctx}: slot_bytes {slot_bytes}")))?,
            i(key_base, "key_base")?,
            i(parts, "parts")?,
            i(d, "d")?,
            stream.raw(),
        );
    }
    check(ctx)
}
