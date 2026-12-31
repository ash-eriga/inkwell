//! Page-locking of host ranges that something else allocated.

use std::ffi::{c_int, c_uint, c_void};
use std::sync::Arc;

use inkwell_core::Result;

use super::{PinnedBlock, PinnedChunk};
use crate::sys;

unsafe extern "C" {
    fn cudaHostRegister(ptr: *mut c_void, size: usize, flags: c_uint) -> c_int;
    fn cudaHostUnregister(ptr: *mut c_void) -> c_int;
    fn cudaGetLastError() -> c_int;
}

/// Clear the sticky per-thread error a recoverable failure leaves behind, so
/// the next `check_launch` does not blame an unrelated kernel for it.
fn clear_recoverable_error() {
    // SAFETY: takes no arguments and only resets the thread's error slot.
    unsafe { cudaGetLastError() };
}

/// Release a range page-locked by [`PinnedBlock::register_in_place`].
///
/// # Safety
/// `ptr` must be a registered base address that no queued copy still reads.
pub(super) unsafe fn unregister(ptr: *mut u8) {
    // SAFETY: forwarded from the caller's contract.
    if unsafe { cudaHostUnregister(ptr.cast()) } != 0 {
        clear_recoverable_error();
    }
}

impl PinnedBlock {
    /// Page-lock `len` bytes at `ptr` where they are, without copying them.
    /// Dropping the block unlocks the range and leaves its contents alone.
    ///
    /// # Errors
    /// [`inkwell_core::Error::Cuda`] when the driver refuses the range, or
    /// when an earlier launch error is still pending on this thread.
    ///
    /// # Safety
    /// `ptr..ptr + len` must be page-aligned, mapped host memory that overlaps
    /// no other registered range and stays mapped until the block is dropped.
    pub unsafe fn register_in_place(ptr: *mut u8, len: usize) -> Result<Self> {
        // Leave a pending launch error for its own checker: a failure here
        // would overwrite it and then clear it.
        sys::check_launch("before cudaHostRegister")?;
        // SAFETY: the caller guarantees a live, page-aligned, disjoint range.
        let code = unsafe { cudaHostRegister(ptr.cast(), len, 0) };
        if code != 0 {
            clear_recoverable_error();
        }
        sys::check(code, "cudaHostRegister")?;
        let chunk = Arc::new(PinnedChunk { ptr, len, registered: true });
        Ok(Self { chunk, off: 0, len })
    }
}
