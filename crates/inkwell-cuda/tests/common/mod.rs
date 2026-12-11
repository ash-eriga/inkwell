//! Shared test context: one GPU context + arena for the whole test binary,
//! serialized so concurrent tests cannot exhaust the pinned budget.

#![allow(dead_code)]

use std::sync::{Mutex, OnceLock};

use inkwell_cuda::{DeviceSlice, GpuContext, PinnedRing, VramArena};

/// Dedicated download ring: separate from the upload ring so an async D2H
/// never rewinds a pinned upload block another test's H2D is still reading.
static PIN_RING: OnceLock<Mutex<PinnedRing>> = OnceLock::new();

pub struct Ctx {
    pub gpu: GpuContext,
    pub arena: VramArena,
    pub ring: PinnedRing,
}

impl Ctx {
    fn new() -> inkwell_core::Result<Self> {
        Ok(Self {
            gpu: GpuContext::open(0)?,
            arena: VramArena::with_capacity(0, 128 * 1024 * 1024)?,
            ring: PinnedRing::new(64 * 1024 * 1024, 16 * 1024 * 1024)?,
        })
    }

    /// Reset the bump arena between tests; the tests are serialized by the mutex.
    pub fn reset(&mut self) {
        self.arena.reset();
        self.ring.reset();
    }

    /// Upload raw bytes (trellis words, fp16 scales, i32 tables) and return
    /// the device slice.
    ///
    /// # Panics
    /// Allocation or copy failure: the test cannot continue meaningfully.
    pub fn upload_bytes(&mut self, data: &[u8]) -> DeviceSlice {
        let d = self.arena.alloc(data.len().max(1)).expect("arena alloc");
        if data.is_empty() {
            return d;
        }
        let mut pin = self.ring.alloc(data.len()).expect("pinned alloc");
        pin.as_mut_slice()[..data.len()].copy_from_slice(data);
        inkwell_cuda::sys::memcpy_async(
            d.as_ptr().cast(),
            pin.ptr().cast(),
            data.len(),
            inkwell_cuda::sys::MEMCPY_H2D,
            self.gpu.streams.compute.raw(),
        )
        .expect("h2d");
        d
    }

    /// Upload f32s and return the device slice.
    ///
    /// Copies go through the pinned ring with a stream-ordered
    /// `cudaMemcpyAsync`: a large pageable `cudaMemcpy` completes
    /// asynchronously on the NULL stream, which does not order against the
    /// compute stream, so a kernel launched right after would race the copy.
    ///
    /// # Panics
    /// Allocation or copy failure: the test cannot continue meaningfully.
    pub fn upload_f32(&mut self, data: &[f32]) -> DeviceSlice {
        let d = self.arena.alloc(data.len() * 4).expect("arena alloc");
        let bytes = data.len() * 4;
        let mut pin = self.ring.alloc(bytes).expect("pinned alloc");
        pin.as_mut_slice()[..bytes].copy_from_slice(unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast(), bytes)
        });
        inkwell_cuda::sys::memcpy_async(
            d.as_ptr().cast(),
            pin.ptr().cast(),
            bytes,
            inkwell_cuda::sys::MEMCPY_H2D,
            self.gpu.streams.compute.raw(),
        )
        .expect("h2d");
        d
    }

    /// Download `n` f32s from a device slice, stream-ordered through the
    /// pinned ring on the compute stream. The caller must have enqueued the
    /// producing work on the same stream.
    ///
    /// # Panics
    /// Copy failure: the test cannot continue meaningfully.
    // Kept as a method so test bodies read symmetrically with `upload_f32`.
    #[allow(clippy::unused_self)]
    pub fn download_f32(&self, d: DeviceSlice, n: usize, stream: &inkwell_cuda::CudaStream) -> Vec<f32> {
        let mut out = vec![0f32; n];
        let bytes = n * 4;
        let mut pin = PIN_RING
            .get_or_init(|| {
                Mutex::new(
                    inkwell_cuda::PinnedRing::new(16 * 1024 * 1024, 4 * 1024 * 1024)
                        .expect("pinned download ring"),
                )
            })
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let pin = pin.alloc(bytes).expect("pinned download alloc");
        inkwell_cuda::sys::memcpy_async(
            pin.ptr().cast(),
            d.as_ptr().cast(),
            bytes,
            inkwell_cuda::sys::MEMCPY_D2H,
            stream.raw(),
        )
        .expect("d2h");
        stream.synchronize().expect("d2h sync");
        let raw = pin.as_slice();
        let bytes_raw: &[u8] = &raw[..bytes];
        out.copy_from_slice(unsafe {
            std::slice::from_raw_parts(bytes_raw.as_ptr().cast(), n)
        });
        out
    }

    /// Download `n` raw 16-bit words from a device slice, stream-ordered
    /// through the pinned ring (fp16/bf16 bit-exact comparisons).
    ///
    /// # Panics
    /// Copy failure: the test cannot continue meaningfully.
    // Kept as a method so test bodies read symmetrically with `download_f32`.
    #[allow(clippy::unused_self)]
    pub fn download_u16(
        &self,
        d: DeviceSlice,
        n: usize,
        stream: &inkwell_cuda::CudaStream,
    ) -> Vec<u16> {
        let bytes = n * 2;
        assert!(bytes <= d.len(), "download_u16 overruns the device slice");
        let mut out = vec![0u16; n];
        let mut pin = PIN_RING
            .get_or_init(|| {
                Mutex::new(
                    inkwell_cuda::PinnedRing::new(16 * 1024 * 1024, 4 * 1024 * 1024)
                        .expect("pinned download ring"),
                )
            })
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let pin = pin.alloc(bytes).expect("pinned download alloc");
        inkwell_cuda::sys::memcpy_async(
            pin.ptr().cast(),
            d.as_ptr().cast(),
            bytes,
            inkwell_cuda::sys::MEMCPY_D2H,
            stream.raw(),
        )
        .expect("d2h");
        stream.synchronize().expect("d2h sync");
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = u16::from_le_bytes([pin.as_slice()[2 * i], pin.as_slice()[2 * i + 1]]);
        }
        out
    }
}

/// One GPU context + arena for the whole test binary, serialized by mutex.
pub fn with_ctx<F, R>(f: F) -> R
where
    F: FnOnce(&mut Ctx) -> R,
{
    static CTX: OnceLock<Mutex<Ctx>> = OnceLock::new();
    let mutex = CTX.get_or_init(|| {
        Mutex::new(Ctx::new().expect("CUDA context (tests need a visible GPU)"))
    });
    let mut guard = mutex.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // Drain every queued op before rewinding the arena and the pinned rings:
    // a test may return (or panic) with an H2D copy still queued, and a stale
    // copy that executes after the rewind reads recycled pin bytes and writes
    // them into recycled arena offsets, corrupting the next test's buffers.
    // `VramArena::reset` and `PinnedRing::reset` both require drained streams;
    // this is the one place the harness can enforce that contract.
    guard
        .gpu
        .streams
        .synchronize()
        .expect("stream drain at ctx boundary");
    guard.reset();
    // Every download synchronized before its test returned, so rewinding the
    // download ring here cannot strand an in-flight D2H.
    if let Some(ring) = PIN_RING.get() {
        ring.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .reset();
    }
    f(&mut guard)
}

/// Max absolute error normalised by the reference scale.
pub fn rel_err(reference: &[f32], test: &[f32]) -> f64 {
    assert_eq!(reference.len(), test.len());
    let mut max_err = 0f64;
    let mut scale = 0f64;
    for (&r, &t) in reference.iter().zip(test.iter()) {
        max_err = max_err.max((f64::from(r) - f64::from(t)).abs());
        scale = scale.max(f64::from(r).abs());
    }
    if scale == 0.0 { max_err } else { max_err / scale }
}

/// Cosine similarity and signal-to-quantization-noise ratio (dB).
pub fn cosine_sqnr(reference: &[f32], test: &[f32]) -> (f64, f64) {
    assert_eq!(reference.len(), test.len());
    let mut dot = 0f64;
    let mut nref = 0f64;
    let mut ntest = 0f64;
    let mut noise = 0f64;
    for (&r, &t) in reference.iter().zip(test.iter()) {
        let (r, t) = (f64::from(r), f64::from(t));
        dot += r * t;
        nref += r * r;
        ntest += t * t;
        noise += (r - t) * (r - t);
    }
    let cos = if nref > 0.0 && ntest > 0.0 {
        dot / (nref.sqrt() * ntest.sqrt())
    } else {
        1.0
    };
    let sqnr = if noise > 0.0 {
        10.0 * (nref / noise).log10()
    } else {
        f64::INFINITY
    };
    (cos, sqnr)
}

/// The DESIGN §6 gate: cosine >= 0.99999, SQNR >= 60 dB, and entry-wise
/// finiteness agreement between device and reference.
pub fn assert_parity(reference: &[f32], test: &[f32], what: &str) {
    assert_eq!(reference.len(), test.len(), "{what}: length mismatch");
    for (i, (&r, &t)) in reference.iter().zip(test.iter()).enumerate() {
        assert_eq!(r.is_finite(), t.is_finite(), "{what}: finiteness at {i}");
    }
    let (cos, sqnr) = cosine_sqnr(reference, test);
    assert!(
        cos >= 0.999_99,
        "{what}: cosine {cos} below 0.99999"
    );
    assert!(sqnr >= 60.0, "{what}: SQNR {sqnr} dB below 60");
}
