//! Streams and events: the three-stream execution model (compute /
//! high-priority h2d / aux) plus reusable events and GPU-side timing.

// Every `Result` here surfaces the wrapped CUDA call's error verbatim.
#![allow(clippy::missing_errors_doc)]

use inkwell_core::Result;

use crate::sys;

/// Owned non-blocking CUDA stream with a priority.
pub struct CudaStream {
    raw: sys::cudaStream_t,
}

impl CudaStream {
    /// Create a stream; `priority` follows CUDA semantics (lower = higher).
    pub fn with_priority(priority: i32) -> Result<Self> {
        Ok(Self {
            raw: sys::stream_create(priority)?,
        })
    }

    /// A default-priority stream.
    pub fn new() -> Result<Self> {
        Self::with_priority(0)
    }

    /// Raw handle for FFI launches.
    #[must_use]
    pub fn raw(&self) -> sys::cudaStream_t {
        self.raw
    }

    /// Block until the stream has drained.
    pub fn synchronize(&self) -> Result<()> {
        sys::stream_sync(self.raw)
    }

    /// Make this stream wait on `event`.
    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        sys::stream_wait_event(self.raw, event.raw)
    }
}

impl std::fmt::Debug for CudaStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaStream")
            .field("raw", &self.raw)
            .finish_non_exhaustive()
    }
}

impl Default for CudaStream {
    fn default() -> Self {
        Self::new().expect("cuda stream creation cannot fail on an initialized device")
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        crate::qwen4::release_attn_v8_stream(self.raw);
        crate::inkling::release_attn_v8_stream(self.raw);
        // SAFETY: the stream is owned; pending v8 scratch is retired via
        // completion event before destroying the handle.
        unsafe { sys::stream_destroy(self.raw) };
    }
}

// SAFETY: CUDA stream handles are device-global and safe to move between
// threads; the engine's scheduler defines ordering, not the owning thread.
unsafe impl Send for CudaStream {}

/// The three-stream execution model: `compute` (kernels), `h2d` (copy engine,
/// high priority so staging never queues behind kernels), `aux` (KV quant,
/// expert copies).
pub struct StreamPool {
    /// kernels
    pub compute: CudaStream,
    /// host-to-device staging, highest priority
    pub h2d: CudaStream,
    /// KV quant + expert copy scratch
    pub aux: CudaStream,
}

impl StreamPool {
    /// Open the pool: `h2d` at CUDA's highest priority, the others default.
    pub fn new() -> Result<Self> {
        // Device priorities on Pascal: -1 is high, 0 is default.
        Ok(Self {
            compute: CudaStream::new()?,
            h2d: CudaStream::with_priority(-1)?,
            aux: CudaStream::new()?,
        })
    }

    /// Block until every stream has drained. Teardown / test boundaries only;
    /// the decode loop never calls a device-wide sync.
    pub fn synchronize(&self) -> Result<()> {
        self.compute.synchronize()?;
        self.h2d.synchronize()?;
        self.aux.synchronize()
    }
}

impl std::fmt::Debug for StreamPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamPool")
            .field("compute", &self.compute)
            .field("h2d", &self.h2d)
            .field("aux", &self.aux)
            .finish()
    }
}

impl Default for StreamPool {
    fn default() -> Self {
        Self::new().expect("stream pool creation cannot fail on an initialized device")
    }
}

/// Reusable CUDA event for cross-stream dependencies and timing.
pub struct CudaEvent {
    raw: sys::cudaEvent_t,
}

impl CudaEvent {
    /// Event usable for `cudaEventElapsedTime`.
    pub fn timing() -> Result<Self> {
        Ok(Self {
            raw: sys::event_create(true)?,
        })
    }

    /// Cheaper event for pure dependency tracking (no timestamp).
    pub fn dependency() -> Result<Self> {
        Ok(Self {
            raw: sys::event_create(false)?,
        })
    }

    /// Raw handle.
    #[must_use]
    pub fn raw(&self) -> sys::cudaEvent_t {
        self.raw
    }

    /// Record the event on `stream`.
    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        sys::event_record(self.raw, stream.raw())
    }

    /// Block until the event completes.
    pub fn synchronize(&self) -> Result<()> {
        sys::event_sync(self.raw)
    }

    /// Non-blocking poll: `Ok(true)` once the event has completed.
    ///
    /// # Errors
    /// [`crate::Error::Cuda`] on a failed query.
    pub fn query(&self) -> Result<bool> {
        sys::event_query(self.raw)
    }

    /// Make a stream wait on this event.
    pub fn wait(&self, stream: &CudaStream) -> Result<()> {
        sys::stream_wait_event(stream.raw(), self.raw)
    }
}

impl std::fmt::Debug for CudaEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaEvent")
            .field("raw", &self.raw)
            .finish_non_exhaustive()
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        // SAFETY: owned handle; the driver drops it when complete.
        unsafe { sys::event_destroy(self.raw) };
    }
}

// SAFETY: event handles are device-global; they carry no thread affinity.
unsafe impl Send for CudaEvent {}

/// Time a closure that enqueues work on `stream`, using CUDA events (GPU
/// time, not host wall clock). The closure must enqueue at least one op.
pub fn time_stream<F>(stream: &CudaStream, mut f: F) -> Result<f32>
where
    F: FnMut() -> Result<()>,
{
    let start = CudaEvent::timing()?;
    let end = CudaEvent::timing()?;
    start.record(stream)?;
    f()?;
    end.record(stream)?;
    end.synchronize()?;
    let ms = sys::event_elapsed_ms(start.raw(), end.raw())?;
    Ok(ms)
}
