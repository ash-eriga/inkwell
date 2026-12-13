//! CUDA backend: clang per-TU cached kernels, runtime FFI, buffers, streams,
//! events, graphs, and the f64 refop parity harness.

pub mod arena;
pub mod exl3;
pub mod graph;
pub mod inkling;
pub mod kernels;
pub mod q4cubin;
pub mod qwen4;
pub mod refops;
pub mod stream;
pub mod sys;

pub use arena::{DeviceSlice, PinnedBlock, PinnedRing, VramArena, mib};
pub use graph::Graph;
pub use stream::{CudaEvent, CudaStream, StreamPool, time_stream};
pub use sys::DeviceInfo;

/// An initialized device with its three streams. One context per process.
#[derive(Debug)]
pub struct GpuContext {
    /// device ordinal
    pub device: i32,
    /// capability + memory info
    pub info: DeviceInfo,
    /// compute / high-priority h2d / aux
    pub streams: StreamPool,
}

impl GpuContext {
    /// Open device `device` and create the stream pool.
    ///
    /// # Errors
    /// [`inkwell_core::Error::Cuda`] on any init failure.
    pub fn open(device: i32) -> inkwell_core::Result<Self> {
        let info = sys::device_info(device)?;
        let streams = StreamPool::new()?;
        Ok(Self {
            device,
            info,
            streams,
        })
    }
}
