//! Owned RAII wrappers for Inkling's device and pinned-host allocations.

use inkwell_core::Result;
use inkwell_cuda::{sys, DeviceSlice};

use super::scratch::{alloc_bytes, alloc_f32, alloc_i32};

/// Raw page-locked host allocation (uninitialized).
fn alloc_host(bytes: usize) -> Result<DeviceSlice> {
    let len = bytes.max(256);
    let ptr = sys::malloc_host(len)?;
    Ok(unsafe { DeviceSlice::from_raw(ptr.cast(), len) })
}

/// Owned set of the engine's one-shot allocations. Every device and pinned
/// host buffer registered here is freed when the set drops, so engine drop
/// and load-error unwind both release VRAM and page-locked RAM.
pub(super) struct OwnedAllocs {
    device: Vec<DeviceSlice>,
    pinned: Vec<DeviceSlice>,
    free_device: unsafe fn(*mut u8),
    free_pinned: unsafe fn(*mut u8),
}

unsafe fn free_device_default(ptr: *mut u8) {
    // SAFETY: the caller registered a whole allocation from `sys::malloc`.
    unsafe { sys::free(ptr.cast()) };
}

unsafe fn free_pinned_default(ptr: *mut u8) {
    // SAFETY: the caller registered a whole allocation from `sys::malloc_host`.
    unsafe { sys::free_host(ptr.cast()) };
}

impl OwnedAllocs {
    pub(super) fn new() -> Self {
        Self {
            device: Vec::new(),
            pinned: Vec::new(),
            free_device: free_device_default,
            free_pinned: free_pinned_default,
        }
    }

    pub(super) fn alloc_f32(&mut self, n: usize) -> Result<DeviceSlice> {
        let slice = alloc_f32(n)?;
        self.device.push(slice);
        Ok(slice)
    }

    pub(super) fn alloc_bytes(&mut self, n: usize) -> Result<DeviceSlice> {
        let slice = alloc_bytes(n)?;
        self.device.push(slice);
        Ok(slice)
    }

    pub(super) fn alloc_i32(&mut self, n: usize) -> Result<DeviceSlice> {
        let slice = alloc_i32(n)?;
        self.device.push(slice);
        Ok(slice)
    }

    pub(super) fn pin_host(&mut self, bytes: usize) -> Result<DeviceSlice> {
        let slice = alloc_host(bytes)?;
        self.pinned.push(slice);
        Ok(slice)
    }

    #[cfg(test)]
    pub(super) fn with_frees(free_device: unsafe fn(*mut u8), free_pinned: unsafe fn(*mut u8)) -> Self {
        Self { device: Vec::new(), pinned: Vec::new(), free_device, free_pinned }
    }

    #[cfg(test)]
    pub(super) fn adopt_device(&mut self, slice: DeviceSlice) {
        self.device.push(slice);
    }

    #[cfg(test)]
    pub(super) fn adopt_pinned(&mut self, slice: DeviceSlice) {
        self.pinned.push(slice);
    }
}

impl Drop for OwnedAllocs {
    fn drop(&mut self) {
        for slice in self.device.drain(..) {
            // SAFETY: each slice is one whole allocation registered in this set.
            unsafe { (self.free_device)(slice.as_ptr()) };
        }
        for slice in self.pinned.drain(..) {
            // SAFETY: each slice is one whole pinned allocation registered here.
            unsafe { (self.free_pinned)(slice.as_ptr()) };
        }
    }
}

/// One owned pinned host block, freed on drop (temporary seed pins).
pub(super) struct OwnedPinned {
    slice: DeviceSlice,
}

impl OwnedPinned {
    pub(super) fn new(bytes: usize) -> Result<Self> {
        Ok(Self { slice: alloc_host(bytes)? })
    }

    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.slice.as_ptr()
    }
}

impl Drop for OwnedPinned {
    fn drop(&mut self) {
        // SAFETY: allocated in `new`; freed once.
        unsafe { sys::free_host(self.slice.as_ptr().cast()) };
    }
}
