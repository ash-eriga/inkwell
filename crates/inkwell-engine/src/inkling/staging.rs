

/// Fixed pinned staging offsets (bytes). Per-visit host->device values are
/// written here before a segment graph launches; the graphs' memcpy nodes
/// read these fixed addresses, so captured work never bakes per-token
/// pointers. D2H outputs land here too. One staging set is safe: every
/// segment ends in a device->host copy and a stream sync, so the previous
/// segment's reads have drained before the next write.
pub(super) const ST_IN0: usize = 0;
pub(super) const ST_IN1: usize = ST_IN0 + 9216;
pub(super) const ST_IN2: usize = ST_IN1 + 9216;
pub(super) const ST_PACK1: usize = ST_IN2 + 9216;
pub(super) const ST_PACK2: usize = ST_PACK1 + 3 * 4608 * 4;
pub(super) const ST_TAU: usize = ST_PACK2 + 4608 * 4;
pub(super) const ST_NKV: usize = ST_TAU + 4;
pub(super) const ST_FCUR: usize = ST_NKV + 4;
pub(super) const ST_WO: usize = ST_FCUR + 9216;
pub(super) const ST_G3: usize = ST_WO + 9216;
pub(super) const ST_G3F: usize = ST_G3 + 3 * 4608 * 4;
pub(super) const ST_ROUTE: usize = ST_G3F + 4608 * 4;
pub(super) const ST_ARG: usize = ST_ROUTE + 64;
pub(super) const ST_HIN: usize = ST_ARG + 8;
pub(super) const ST_SLOTS: usize = ST_HIN + 9216;
pub(super) const ST_RATES: usize = ST_SLOTS + 576;
pub(super) const ST_KVOFF: usize = ST_RATES + 48;
// mix row tables for the full-visit graph: 2 x (9 pointers + count) per
// visit index. One slot per visit: the tables change from visit to visit,
// and the host runs ahead of the async H2D, so a shared slot would let
// visit v's copy read visit v+k's rows (ST_NKV/ST_TAU/ST_KVOFF are
// constant within a token and safe to share).
pub(super) const ST_MIX: usize = ST_KVOFF + 4;
pub(super) const ST_MIX_SLICE: usize = 168;
pub(super) const ST_SIZE: usize = ST_MIX + 48 * ST_MIX_SLICE;
// per-visit scalar slices for the whole-token graph (tau | nkv | kvoff |
// SWA append row): the token graph's 48 H2D scalar nodes all read pinned staging at
// execution, so they cannot share the single ST_TAU/ST_NKV/ST_KVOFF slots
// the per-visit graphs rewrite between launches
pub(super) const ST_VSCALAR: usize = ST_SIZE;
pub(super) const ST_VSLICE: usize = 16;
pub(super) const ST_TOTSIZE: usize = ST_VSCALAR + 48 * ST_VSLICE;

/// The fixed pinned staging buffer behind [`ST_SIZE`].
pub(super) struct Stage {
    pub(super) ptr: *mut u8,
}

impl Stage {
    /// # Safety
    /// `ptr` must be `ST_TOTSIZE` bytes of live pinned host memory.
    pub(super) unsafe fn new(ptr: *mut u8) -> Self {
        Self { ptr }
    }

    pub(super) fn write_f32(&self, off: usize, v: &[f32]) {
        // SAFETY: offsets are compile-time constants inside ST_SIZE; each
        // write's length matches the region reserved for it.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), self.ptr.add(off), v.len() * 4);
        }
    }

    pub(super) fn write_u32(&self, off: usize, v: u32) {
        // SAFETY: fixed offset inside ST_SIZE.
        unsafe {
            (self.ptr.add(off)).cast::<u32>().write_unaligned(v);
        }
    }

    /// Write the fused expert base pointers (`u64` per expert).
    pub(super) fn write_u64s(&self, off: usize, v: &[u64]) {
        // SAFETY: fixed offset inside ST_SIZE; the region is 8*v.len() bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), self.ptr.add(off), v.len() * 8);
        }
    }

    /// Write raw bytes (the fused per-row rate pairs).
    pub(super) fn write_bytes(&self, off: usize, v: &[u8]) {
        // SAFETY: fixed offset inside ST_SIZE; ST_RATES reserves v.len() bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), self.ptr.add(off), v.len());
        }
    }

    pub(super) fn read_f32(&self, off: usize, n: usize) -> Vec<f32> {
        // SAFETY: fixed offsets inside ST_SIZE, read after the segment sync.
        // The staging allocation is 256-byte aligned and every staging offset
        // is 4-byte aligned, so the f32 cast is well defined.
        #[allow(clippy::cast_ptr_alignment)]
        unsafe {
            std::slice::from_raw_parts(self.ptr.add(off).cast::<f32>(), n).to_vec()
        }
    }

    pub(super) fn src(&self, off: usize) -> *const u8 {
        // SAFETY: offset arithmetic within the pinned allocation.
        unsafe { self.ptr.add(off) }
    }

    pub(super) fn dst(&self, off: usize) -> *mut u8 {
        // SAFETY: offset arithmetic within the pinned allocation; the target
        // region is written by a D2H node of the owning segment.
        unsafe { self.ptr.add(off) }
    }
}

unsafe impl Send for Stage {}
