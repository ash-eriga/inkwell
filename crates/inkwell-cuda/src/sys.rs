//! Minimal hand-written bindings to the CUDA runtime (`libcudart`).
//!
//! Only the calls the engine actually issues are bound. No `cudarc`, no
//! bindgen: the whole surface is ~40 functions, which keeps clean builds in
//! the seconds.
#![allow(non_camel_case_types)]
// Every `Result` in this module is the wrapped call's own `cudaError_t`, and
// the `&mut` locals passed to the FFI are the documented out-parameters.
// Stream/event/graph handles are opaque tokens the driver dereferences, not
// memory the Rust side touches, so the pointer-arg lints do not apply.
#![allow(
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::borrow_as_ptr,
    clippy::not_unsafe_ptr_arg_deref,
    clippy::ptr_as_ptr,
    clippy::fn_params_excessive_bools
)]
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::Once;
use inkwell_core::{Error, Result};
/// Opaque `cudaStream_t` handle.
pub type cudaStream_t = *mut c_void;
/// Opaque `cudaEvent_t` handle.
pub type cudaEvent_t = *mut c_void;
/// Opaque captured-graph topology handle.
pub type cudaGraph_t = *mut c_void;
/// Opaque instantiated-graph handle.
pub type cudaGraphExec_t = *mut c_void;
/// `cudaMemcpyKind`: host to device.
pub const MEMCPY_H2D: c_int = 1;
/// `cudaMemcpyKind`: device to host.
pub const MEMCPY_D2H: c_int = 2;
/// `cudaMemcpyKind`: device to device.
pub const MEMCPY_D2D: c_int = 3;
/// `cudaStreamCreateWithFlags`: non-blocking stream.
pub const STREAM_NON_BLOCKING: u32 = 0x01;
/// `cudaEventCreateWithFlags`: event without timestamp support.
pub const EVENT_DISABLE_TIMING: u32 = 0x02;
/// `cudaDeviceGetAttribute` attribute ids used here.
pub mod attr {
    /// `cudaDevAttrMultiProcessorCount`
    pub const MULTIPROCESSOR_COUNT: i32 = 16;
}
/// `cudaGraphInstantiateFlagUseNodePriority` is optional; we instantiate with
/// no flags and let stream priority order the launch.
pub const GRAPH_INSTANTIATE_DEFAULT: u64 = 0;
unsafe extern "C" {
    fn cudaGetDeviceCount(count: *mut c_int) -> c_int;
    fn cudaSetDevice(device: c_int) -> c_int;
    fn cudaGetDeviceProperties(prop: *mut c_void, device: c_int) -> c_int;
    fn cudaDeviceGetAttribute(value: *mut c_int, attr: c_int, device: c_int) -> c_int;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> c_int;
    fn cudaFree(ptr: *mut c_void) -> c_int;
    fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> c_int;
    fn cudaEventQuery(event: cudaEvent_t) -> c_int;
    fn cudaFreeHost(ptr: *mut c_void) -> c_int;
    fn cudaStreamCreateWithPriority(stream: *mut cudaStream_t, flags: u32, priority: c_int) -> c_int;
    fn cudaStreamDestroy(stream: cudaStream_t) -> c_int;
    fn cudaStreamSynchronize(stream: cudaStream_t) -> c_int;
    fn cudaStreamWaitEvent(stream: cudaStream_t, event: cudaEvent_t, flags: u32) -> c_int;
    fn cudaStreamBeginCapture(stream: cudaStream_t, mode: c_int) -> c_int;
    fn cudaStreamEndCapture(stream: cudaStream_t, graph: *mut cudaGraph_t) -> c_int;
    fn cudaGraphInstantiate(exec: *mut cudaGraphExec_t, graph: cudaGraph_t, err_node: *mut *mut c_void, log: *mut c_char, size: usize) -> c_int;
    fn cudaGraphLaunch(exec: cudaGraphExec_t, stream: cudaStream_t) -> c_int;
    fn cudaGraphDestroy(graph: cudaGraph_t) -> c_int;
    fn cudaGraphExecDestroy(exec: cudaGraphExec_t) -> c_int;
    fn cudaEventCreateWithFlags(event: *mut cudaEvent_t, flags: u32) -> c_int;
    fn cudaEventRecord(event: cudaEvent_t, stream: cudaStream_t) -> c_int;
    fn cudaEventSynchronize(event: cudaEvent_t) -> c_int;
    fn cudaEventElapsedTime(ms: *mut f32, start: cudaEvent_t, end: cudaEvent_t) -> c_int;
    fn cudaEventDestroy(event: cudaEvent_t) -> c_int;
    fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, n: usize, kind: c_int, stream: cudaStream_t) -> c_int;
    fn cudaMemcpy2DAsync(dst: *mut c_void, dpitch: usize, src: *const c_void, spitch: usize, width: usize, height: usize, kind: c_int, stream: cudaStream_t) -> c_int;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, n: usize, kind: c_int) -> c_int;
    fn cudaMemsetAsync(ptr: *mut c_void, value: c_int, n: usize, stream: cudaStream_t) -> c_int;
    fn cudaGetErrorString(err: c_int) -> *const c_char;
    fn cudaPeekAtLastError() -> c_int;
}
/// `cudaStreamCaptureModeThreadLocal`
const CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
// Void launchers report through CUDA's non-clearing, per-thread error slot.
pub(crate) fn check_launch(context: &'static str) -> Result<()> {
    check(unsafe { cudaPeekAtLastError() }, context)
}
/// Map a CUDA return code to [`Error::Cuda`], resolving the message string.
pub fn check(code: c_int, context: &'static str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Cuda {
            code,
            context,
            message: error_string(code),
        })
    }
}
/// `cudaGetErrorString` with a safe fallback for unknown codes.
#[must_use]
pub fn error_string(code: i32) -> String {
    if code == 0 {
        return "success".to_string();
    }
    unsafe {
        let p = cudaGetErrorString(code);
        if p.is_null() {
            format!("cuda error {code}")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}
/// Free and total device memory in bytes (`cudaMemGetInfo`).
///
/// # Errors
/// [`Error::Cuda`] on the query failure.
pub fn mem_info() -> Result<(usize, usize)> {
    let mut free = 0usize;
    let mut total = 0usize;
    check(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
    Ok((free, total))
}
/// Process-wide CUDA context selection. The runtime API creates the primary
/// context on first use; doing it once at startup keeps later calls
/// allocation-free.
static INIT: Once = Once::new();
/// Select the device and create the primary context, once per process.
///
/// # Errors
/// [`Error::Cuda`] on any init failure; [`Error::Unsupported`] with no GPU.
pub fn init(device: i32) -> Result<()> {
    let mut result = i32::MIN;
    INIT.call_once(|| {
        unsafe {
            let mut count = 0;
            let mut rc = cudaGetDeviceCount(&mut count);
            if rc == 0 && count == 0 {
                rc = -1;
            }
            if rc == 0 {
                rc = cudaSetDevice(device);
            }
            result = rc;
        }
    });
    // A second caller after a failed init reuses the stored code via `check`
    // on the captured result; the OnceLock-style `Once` does not store it, so
    // remember the last code in a static instead.
    unsafe {
        if result == i32::MIN {
            // Someone already initialized; verify the device still responds.
            return check(cudaSetDevice(device), "cuda init");
        }
        if result == -1 {
            return Err(Error::Unsupported(
                "no CUDA device visible to libcudart".to_owned(),
            ));
        }
        check(result, "cuda init")
    }
}
mod arch;
pub use arch::ArchTier;

/// Static facts about one device, read at startup.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    /// `cudaDeviceProp.name`
    pub name: String,
    /// total VRAM in bytes
    pub total_mem: usize,
    /// free VRAM in bytes at query time
    pub free_mem: usize,
    /// streaming multiprocessor count
    pub sm_count: i32,
    /// `(major, minor)` compute capability
    pub compute_capability: (i32, i32),
}
#[repr(C, align(8))]
struct RawProps([u8; 4096]);

/// Query [`DeviceInfo`] for `device`.
///
/// # Errors
/// [`Error::Cuda`] on any query failure.
pub fn device_info(device: i32) -> Result<DeviceInfo> {
    init(device)?;
    // cudaDeviceProp begins with `char name[256]; size_t totalGlobalMem; ...`.
    // A 4 KiB zeroed buffer is large enough for any current cudaDeviceProp;
    // only the documented prefix is read back.
    let mut raw = RawProps([0u8; 4096]);
    check(
        unsafe { cudaGetDeviceProperties(raw.0.as_mut_ptr() as *mut c_void, device) },
        "cudaGetDeviceProperties",
    )?;
    let name = unsafe { CStr::from_ptr(raw.0.as_ptr() as *const c_char) }
        .to_string_lossy()
        .into_owned();
    let mut free = 0usize;
    let mut total_info = 0usize;
    check(
        unsafe { cudaMemGetInfo(&mut free, &mut total_info) },
        "cudaMemGetInfo",
    )?;
    let mut sm_count = 0;
    let (mut major, mut minor) = (0, 0);
    check(
        unsafe { cudaDeviceGetAttribute(&mut sm_count, attr::MULTIPROCESSOR_COUNT, device) },
        "cudaDeviceGetAttribute",
    )?;
    check(
        unsafe {
            cudaDeviceGetAttribute(
                &mut major,
                75, // cudaDevAttrComputeCapabilityMajor
                device,
            )
        },
        "compute capability major",
    )?;
    check(
        unsafe {
            cudaDeviceGetAttribute(
                &mut minor,
                76, // cudaDevAttrComputeCapabilityMinor
                device,
            )
        },
        "compute capability minor",
    )?;
    Ok(DeviceInfo {
        name,
        total_mem: total_info,
        free_mem: free,
        sm_count,
        compute_capability: (major, minor),
    })
}
/// Allocate device memory.
pub fn malloc(size: usize) -> Result<*mut c_void> {
    let mut ptr = std::ptr::null_mut();
    check(unsafe { cudaMalloc(&mut ptr, size) }, "cudaMalloc")?;
    Ok(ptr)
}
/// Free device memory.
///
/// # Safety
/// `ptr` must have come from [`malloc`] and must not be freed twice.
pub unsafe fn free(ptr: *mut c_void) {
    unsafe { cudaFree(ptr) };
}
/// Allocate pinned host memory (page-locked, DMA-able).
pub fn malloc_host(size: usize) -> Result<*mut c_void> {
    let mut ptr = std::ptr::null_mut();
    check(unsafe { cudaMallocHost(&mut ptr, size) }, "cudaMallocHost")?;
    Ok(ptr)
}
/// Non-blocking event poll: `Ok(true)` when the event has completed,
/// `Ok(false)` while it is still pending.
///
/// # Errors
/// [`Error::Cuda`] for anything other than success or not-ready.
pub fn event_query(event: cudaEvent_t) -> Result<bool> {
    // SAFETY: valid event handle.
    let rc = unsafe { cudaEventQuery(event) };
    match rc {
        0 => Ok(true),
        600 => Ok(false), // cudaErrorNotReady
        _ => Err(Error::Cuda {
            code: rc,
            context: "cudaEventQuery",
            message: String::new(),
        }),
    }
}
/// Free pinned host memory.
///
/// # Safety
/// `ptr` must have come from [`malloc_host`] and must not be freed twice.
pub unsafe fn free_host(ptr: *mut c_void) {
    unsafe { cudaFreeHost(ptr) };
}
/// Synchronous copy; used by tests and one-time setup.
///
/// # Errors
/// [`Error::Cuda`] on copy failure.
///
/// # Safety
/// `dst`/`src` must point to live host or device memory of at least `n`
/// bytes, matched to `kind`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn memcpy(dst: *mut c_void, src: *const c_void, n: usize, kind: c_int) -> Result<()> {
    check(unsafe { cudaMemcpy(dst, src, n, kind) }, "cudaMemcpy")
}
/// Stream-ordered copy; the decode loop's only copy primitive.
///
/// # Errors
/// [`Error::Cuda`] on copy failure.
///
/// # Safety
/// `dst`/`src` must point to live host or device memory of at least `n`
/// bytes, matched to `kind`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn memcpy_async(
    dst: *mut c_void,
    src: *const c_void,
    n: usize,
    kind: c_int,
    stream: cudaStream_t,
) -> Result<()> {
    check(
        unsafe { cudaMemcpyAsync(dst, src, n, kind, stream) },
        "cudaMemcpyAsync",
    )
}
/// Stream-ordered 2D async copy (strided rows).
///
/// # Errors
/// Returns [`Error::Cuda`] on driver failure.
///
/// # Safety
/// `dst`/`src` must point to live memory matching `kind`, with `height`
/// rows of `width` bytes at the supplied pitches that fit their allocations.
#[allow(clippy::too_many_arguments)]
pub unsafe fn memcpy_2d_async(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width: usize,
    height: usize,
    kind: c_int,
    stream: cudaStream_t,
) -> Result<()> {
    // SAFETY: the caller upholds the pointer, pitch, and extent contract.
    let code = unsafe { cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream) };
    check(code, "cudaMemcpy2DAsync")
}
/// Stream-ordered memset.
///
/// # Errors
/// [`Error::Cuda`] on failure.
///
/// # Safety
/// `ptr` must point to live device memory of at least `n` bytes.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn memset_async(ptr: *mut c_void, value: i32, n: usize, stream: cudaStream_t) -> Result<()> {
    check(
        unsafe { cudaMemsetAsync(ptr, value, n, stream) },
        "cudaMemsetAsync",
    )
}
/// Create a non-blocking stream; `priority` follows CUDA semantics
/// (lower number = higher priority).
pub fn stream_create(priority: c_int) -> Result<cudaStream_t> {
    let mut s = std::ptr::null_mut();
    check(
        unsafe { cudaStreamCreateWithPriority(&mut s, STREAM_NON_BLOCKING, priority) },
        "cudaStreamCreateWithPriority",
    )?;
    Ok(s)
}
/// Destroy a stream.
///
/// # Safety
/// `s` must be an owned, idle stream handle.
pub unsafe fn stream_destroy(s: cudaStream_t) {
    unsafe { cudaStreamDestroy(s) };
}
/// Block until `s` has drained.
///
/// # Errors
/// [`Error::Cuda`] on failure.
pub fn stream_sync(s: cudaStream_t) -> Result<()> {
    check(unsafe { cudaStreamSynchronize(s) }, "cudaStreamSynchronize")
}
/// Make `s` wait on `e`.
///
/// # Errors
/// [`Error::Cuda`] on failure.
pub fn stream_wait_event(s: cudaStream_t, e: cudaEvent_t) -> Result<()> {
    check(
        unsafe { cudaStreamWaitEvent(s, e, 0) },
        "cudaStreamWaitEvent",
    )
}
/// Create an event; `timing = false` skips the timestamp (cheaper).
///
/// # Errors
/// [`Error::Cuda`] on failure.
pub fn event_create(timing: bool) -> Result<cudaEvent_t> {
    let flags = if timing { 0 } else { EVENT_DISABLE_TIMING };
    let mut e = std::ptr::null_mut();
    check(
        unsafe { cudaEventCreateWithFlags(&mut e, flags) },
        "cudaEventCreateWithFlags",
    )?;
    Ok(e)
}
/// Destroy an event.
///
/// # Safety
/// `e` must be an owned event handle.
pub unsafe fn event_destroy(e: cudaEvent_t) {
    unsafe { cudaEventDestroy(e) };
}
/// Record `e` on `s`.
///
/// # Errors
/// [`Error::Cuda`] on failure.
pub fn event_record(e: cudaEvent_t, s: cudaStream_t) -> Result<()> {
    check(unsafe { cudaEventRecord(e, s) }, "cudaEventRecord")
}
/// Block until `e` completes.
///
/// # Errors
/// [`Error::Cuda`] on failure.
pub fn event_sync(e: cudaEvent_t) -> Result<()> {
    check(unsafe { cudaEventSynchronize(e) }, "cudaEventSynchronize")
}
/// Milliseconds between two timing events.
///
/// Both events must have completed (synchronize the stream's last marker
/// first): `cudaEventElapsedTime` fails on an event still in flight.
///
/// # Errors
/// [`Error::Cuda`] on failure.
pub fn event_elapsed_ms(start: cudaEvent_t, end: cudaEvent_t) -> Result<f32> {
    let mut ms = 0f32;
    check(
        unsafe { cudaEventElapsedTime(&mut ms, start, end) },
        "cudaEventElapsedTime",
    )?;
    Ok(ms)
}
/// Begin graph capture on a stream (thread-local capture mode, so other
/// threads' streams keep working).
pub fn graph_begin_capture(s: cudaStream_t) -> Result<()> {
    check(
        unsafe { cudaStreamBeginCapture(s, CAPTURE_MODE_THREAD_LOCAL) },
        "cudaStreamBeginCapture",
    )
}
/// End capture and return the owned graph.
pub fn graph_end_capture(s: cudaStream_t) -> Result<cudaGraph_t> {
    let mut g = std::ptr::null_mut();
    check(
        unsafe { cudaStreamEndCapture(s, &mut g) },
        "cudaStreamEndCapture",
    )?;
    Ok(g)
}
/// Instantiate a captured graph for launch.
pub fn graph_instantiate(g: cudaGraph_t) -> Result<cudaGraphExec_t> {
    let mut exec = std::ptr::null_mut();
    check(
        unsafe { cudaGraphInstantiate(&mut exec, g, std::ptr::null_mut(), std::ptr::null_mut(), 0) },
        "cudaGraphInstantiate",
    )?;
    Ok(exec)
}
/// Launch an instantiated graph.
pub fn graph_launch(exec: cudaGraphExec_t, s: cudaStream_t) -> Result<()> {
    check(unsafe { cudaGraphLaunch(exec, s) }, "cudaGraphLaunch")
}
/// Destroy a captured graph.
///
/// # Safety
/// `g` must be an owned graph handle.
pub unsafe fn graph_destroy(g: cudaGraph_t) {
    unsafe { cudaGraphDestroy(g) };
}
/// Destroy an instantiated graph.
///
/// # Safety
/// `exec` must be an owned instantiated graph.
pub unsafe fn graph_exec_destroy(exec: cudaGraphExec_t) {
    unsafe { cudaGraphExecDestroy(exec) };
}
