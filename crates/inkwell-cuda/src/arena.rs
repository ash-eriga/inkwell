//! Device memory: a strict bump arena over one `cudaMalloc` slab (decode-time
//! code never calls the driver allocator) and a bounded pinned-host ring for
//! `PCIe` staging.

use std::sync::Arc;

use inkwell_core::{Error, Result};

use crate::stream::CudaStream;
use crate::sys;

mod registered;

/// `MiB` in bytes.
pub const MIB: usize = 1024 * 1024;

/// Every sub-allocation is 256-byte aligned so `float4`/`int4` vector loads
/// are legal at the start of every object.
pub const ARENA_ALIGN: usize = 256;

/// Pinned ring allocation granularity.
pub const PINNED_ALIGN: usize = 256;

/// Hard pinned-memory budget: the ring refuses to pin more than this.
pub const MAX_PINNED_BYTES: usize = 256 * MIB;

/// A borrowed, typed-erased range of VRAM owned by a [`VramArena`].
#[derive(Clone, Copy, Debug)]
pub struct DeviceSlice {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for DeviceSlice {}

impl DeviceSlice {
    /// # Safety
    /// `ptr` must point into a live device allocation of at least `len` bytes.
    pub unsafe fn from_raw(ptr: *mut u8, len: usize) -> Self {
        Self { ptr, len }
    }

    /// Mutable device pointer.
    #[must_use]
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// Const device pointer.
    #[must_use]
    pub fn as_const_ptr(&self) -> *const u8 {
        self.ptr.cast_const()
    }

    /// The buffer as `f32*`. Allocations are 256-byte aligned
    /// ([`ARENA_ALIGN`]), so an f32 view is always aligned.
    #[must_use]
    #[allow(clippy::cast_ptr_alignment)]
    pub fn as_f32(&self) -> *mut f32 {
        self.ptr.cast::<f32>()
    }

    /// Length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always false: an arena slice is never empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Sub-range in bytes.
    ///
    /// # Panics
    /// Out-of-bounds ranges are programming errors, not input errors.
    #[must_use]
    pub fn range(&self, offset: usize, len: usize) -> DeviceSlice {
        assert!(offset + len <= self.len, "DeviceSlice::range out of bounds");
        DeviceSlice {
            // SAFETY: inside the original allocation.
            ptr: unsafe { self.ptr.add(offset) },
            len,
        }
    }

    /// Stream-ordered 2D D2D copy into this slice: `height` rows of `width`
    /// bytes with byte row pitches `dst_pitch` and `src_pitch`.
    ///
    /// # Errors
    /// [`Error::Invalid`] when a pitch is below `width` or a row extent
    /// exceeds its slice.
    pub fn copy_2d_d2d(
        &self,
        dst_pitch: usize,
        src: &DeviceSlice,
        src_pitch: usize,
        width: usize,
        height: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        copy_2d_extent(dst_pitch, width, height, self.len)?;
        copy_2d_extent(src_pitch, width, height, src.len)?;
        if width == 0 || height == 0 {
            return Ok(());
        }
        // SAFETY: both row extents were validated against the live slices.
        unsafe {
            sys::memcpy_2d_async(
                self.ptr.cast(),
                dst_pitch,
                src.ptr.cast_const().cast(),
                src_pitch,
                width,
                height,
                sys::MEMCPY_D2D,
                stream.raw(),
            )
        }
    }
}

/// Validate one side of a 2D copy: `height` rows of `width` bytes starting
/// at `pitch` intervals must stay within `len` bytes.
fn copy_2d_extent(pitch: usize, width: usize, height: usize, len: usize) -> Result<()> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    if pitch < width {
        return Err(Error::Invalid(format!("2D copy pitch {pitch} below width {width}")));
    }
    let extent = (height - 1)
        .checked_mul(pitch)
        .and_then(|rows| rows.checked_add(width))
        .ok_or_else(|| Error::Invalid("2D copy extent overflow".to_owned()))?;
    if extent > len {
        return Err(Error::Invalid(format!(
            "2D copy needs {extent} bytes, slice has {len}"
        )));
    }
    Ok(())
}

/// Strict bump VRAM arena.
///
/// The whole capacity is allocated once with a single `cudaMalloc`.
/// Sub-allocations are bump-only with 256-byte alignment; `reset` recycles
/// the arena between tokens/graphs once the streams have drained.
pub struct VramArena {
    base: *mut u8,
    cap: usize,
    used: usize,
    device: i32,
}

unsafe impl Send for VramArena {}

impl VramArena {
    /// Arena with an explicit byte cap.
    ///
    /// # Errors
    /// [`Error::Cuda`] if the allocation fails; [`Error::Invalid`] for a zero
    /// cap.
    pub fn with_capacity(device: i32, cap: usize) -> Result<Self> {
        sys::init(device)?;
        if cap == 0 {
            return Err(Error::Invalid("VRAM arena capacity must be > 0".to_owned()));
        }
        let base = sys::malloc(cap)?;
        Ok(Self {
            base: base.cast::<u8>(),
            cap,
            used: 0,
            device,
        })
    }

    /// Allocate `bytes`, 256-byte aligned.
    ///
    /// # Errors
    /// [`Error::Invalid`] when the arena is full.
    pub fn alloc(&mut self, bytes: usize) -> Result<DeviceSlice> {
        self.alloc_aligned(bytes, ARENA_ALIGN)
    }

    /// Allocate `bytes` at a custom (power-of-two) alignment.
    ///
    /// # Errors
    /// [`Error::Invalid`] when the arena is full or the alignment overflows.
    pub fn alloc_aligned(&mut self, bytes: usize, align: usize) -> Result<DeviceSlice> {
        let align = align.max(1).next_power_of_two();
        let start = self
            .used
            .checked_add(align - 1)
            .map(|v| v & !(align - 1))
            .ok_or_else(|| Error::Invalid(format!("arena offset overflow at {}", self.used)))?;
        let end = start
            .checked_add(bytes)
            .ok_or_else(|| Error::Invalid(format!("arena size overflow at {start}")))?;
        if end > self.cap {
            return Err(Error::Invalid(format!(
                "VRAM arena full: need {bytes} bytes at {start}, cap is {} MiB",
                self.cap / MIB
            )));
        }
        self.used = end;
        Ok(DeviceSlice {
            // SAFETY: `end <= cap`, so this stays inside the single allocation.
            ptr: unsafe { self.base.add(start) },
            len: bytes,
        })
    }

    /// Recycle the whole arena. Callers must ensure no in-flight work
    /// references it.
    pub fn reset(&mut self) {
        self.used = 0;
    }

    /// Capacity in bytes.
    #[must_use]
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Bytes allocated so far.
    #[must_use]
    pub fn used(&self) -> usize {
        self.used
    }

    /// Bytes still free.
    #[must_use]
    pub fn free(&self) -> usize {
        self.cap - self.used
    }

    /// Device the arena lives on.
    #[must_use]
    pub fn device(&self) -> i32 {
        self.device
    }
}

impl std::fmt::Debug for VramArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VramArena")
            .field("cap", &self.cap)
            .field("used", &self.used)
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

impl Drop for VramArena {
    fn drop(&mut self) {
        // SAFETY: allocated in `with_capacity`; slices borrow the arena.
        unsafe { sys::free(self.base.cast()) };
    }
}

struct PinnedChunk {
    ptr: *mut u8,
    len: usize,
    /// Page-locked in place, so dropping it unlocks instead of freeing.
    registered: bool,
}

unsafe impl Send for PinnedChunk {}
unsafe impl Sync for PinnedChunk {}

impl Drop for PinnedChunk {
    fn drop(&mut self) {
        // SAFETY: page-locked by `register_in_place`, or from cudaMallocHost.
        unsafe { if self.registered { registered::unregister(self.ptr) } else { sys::free_host(self.ptr.cast()) } };
    }
}

/// A slice of page-locked host memory. Keeps its chunk alive via `Arc`, so
/// dropping the ring first cannot free memory an in-flight copy still uses.
pub struct PinnedBlock {
    chunk: Arc<PinnedChunk>,
    off: usize,
    len: usize,
}

impl std::fmt::Debug for PinnedBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedBlock")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl PinnedBlock {
    /// Allocate disjoint fixed-size blocks backed by one CUDA host allocation.
    ///
    /// # Errors
    /// Invalid geometry or CUDA allocation failure.
    pub fn fixed_pool(slots: usize, stride: usize) -> Result<Vec<Self>> {
        let len = slots.checked_mul(stride).filter(|&n| n != 0 && isize::try_from(n).is_ok())
            .ok_or_else(|| Error::Invalid("invalid pinned pool size".into()))?;
        let mut blocks = Vec::new();
        blocks.try_reserve_exact(slots)
            .map_err(|_| Error::Invalid("pinned pool metadata allocation failed".into()))?;
        let chunk = Arc::new(PinnedChunk { ptr: sys::malloc_host(len)?.cast(), len, registered: false });
        blocks.extend((0..slots).map(|slot| Self {
            chunk: Arc::clone(&chunk), off: slot * stride, len: stride,
        }));
        Ok(blocks)
    }

    /// Host pointer.
    #[must_use]
    pub fn ptr(&self) -> *mut u8 {
        // SAFETY: off + len <= chunk.len by construction.
        unsafe { self.chunk.ptr.add(self.off) }
    }

    /// Length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always false: a pinned block is never empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Pinned memory as a byte slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: pinned memory is ordinary CPU memory owned exclusively here.
        unsafe { std::slice::from_raw_parts(self.ptr(), self.len) }
    }

    /// Pinned memory as a mutable byte slice.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above; `&mut self` guarantees exclusivity.
        unsafe { std::slice::from_raw_parts_mut(self.ptr(), self.len) }
    }
}

/// Bounded pinned-host ring: bump-allocates 256-byte aligned slabs out of
/// lazily created page-locked chunks, and refuses to pin more than `cap`
/// bytes in total. `reset` rewinds the ring; callers must have synchronized
/// the transfers first.
pub struct PinnedRing {
    cap: usize,
    chunk_bytes: usize,
    chunks: Vec<Arc<PinnedChunk>>,
    cur: usize,
    off: usize,
    allocated: usize,
    /// H2D stream whose copies can source from this ring (`None` disables the
    /// reset guard, e.g. for rings only used on the compute stream).
    h2d_guard: Option<usize>,
    /// A ring-backed H2D copy is un-fenced since the last reset/drain.
    h2d_dirty: bool,
    /// A stream wait covers every dirty ring-backed H2D copy.
    h2d_fenced: bool,
}

impl PinnedRing {
    /// Ring with a byte cap and a slab granularity.
    ///
    /// # Errors
    /// [`Error::Invalid`] for a zero chunk size or a cap over
    /// [`MAX_PINNED_BYTES`]; [`Error::Cuda`] if pinning fails.
    pub fn new(cap: usize, chunk_bytes: usize) -> Result<Self> {
        if cap == 0 || cap > MAX_PINNED_BYTES {
            return Err(Error::Invalid(format!(
                "pinned cap {cap} out of range (1..={} MiB)",
                MAX_PINNED_BYTES / MIB
            )));
        }
        if chunk_bytes == 0 {
            return Err(Error::Invalid("pinned chunk size must be > 0".to_owned()));
        }
        Ok(Self {
            cap,
            chunk_bytes,
            chunks: Vec::new(),
            cur: 0,
            off: 0,
            allocated: 0,
            h2d_guard: None,
            h2d_dirty: false,
            h2d_fenced: false,
        })
    }

    /// Ring with the engine layout: 256 MiB cap, 48 MiB slabs.
    ///
    /// # Errors
    /// See [`Self::new`].
    pub fn standard() -> Result<Self> {
        Self::new(MAX_PINNED_BYTES, 48 * MIB)
    }

    /// Bump-allocate an aligned pinned block.
    ///
    /// # Errors
    /// [`Error::Invalid`] when the cap would be exceeded.
    pub fn alloc_aligned(&mut self, len: usize, align: usize) -> Result<PinnedBlock> {
        let align = align.max(1).next_power_of_two();
        let want = (len + align - 1) & !(align - 1);
        if want > self.cap {
            return Err(Error::Invalid(format!(
                "pinned alloc {want} exceeds cap {} MiB",
                self.cap / MIB
            )));
        }
        loop {
            if self.cur < self.chunks.len() {
                let c = Arc::clone(&self.chunks[self.cur]);
                let start = (self.off + align - 1) & !(align - 1);
                if start + want <= c.len {
                    self.off = start + want;
                    return Ok(PinnedBlock {
                        chunk: c,
                        off: start,
                        len: want,
                    });
                }
                if self.cur + 1 < self.chunks.len() {
                    self.cur += 1;
                    self.off = 0;
                    continue;
                }
            }
            // Need a new chunk.
            let size = want.max(self.chunk_bytes);
            if self.allocated + size > self.cap {
                return Err(Error::Invalid(format!(
                    "pinned cap {} MiB exceeded at {} MiB",
                    self.cap / MIB,
                    self.allocated / MIB
                )));
            }
            let ptr = sys::malloc_host(size)?;
            self.chunks.push(Arc::new(PinnedChunk {
                ptr: ptr.cast::<u8>(),
                len: size,
                registered: false,
            }));
            self.allocated += size;
            self.cur = self.chunks.len() - 1;
            self.off = 0;
        }
    }

    /// Bump-allocate a 256-byte aligned pinned block.
    ///
    /// # Errors
    /// See [`Self::alloc_aligned`].
    pub fn alloc(&mut self, len: usize) -> Result<PinnedBlock> {
        self.alloc_aligned(len, PINNED_ALIGN)
    }


    /// Cap in bytes.
    #[must_use]
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Bytes actually pinned so far (chunks are allocated lazily).
    #[must_use]
    pub fn pinned_bytes(&self) -> usize {
        self.allocated
    }
}

impl std::fmt::Debug for PinnedRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedRing")
            .field("cap", &self.cap)
            .field("chunk_bytes", &self.chunk_bytes)
            .field("pinned_bytes", &self.allocated)
            .finish_non_exhaustive()
    }
}

/// `n` mebibytes in bytes.
#[must_use]
pub fn mib(n: usize) -> usize {
    n * MIB
}

mod pinned_guard;

#[cfg(test)]
mod tests;
