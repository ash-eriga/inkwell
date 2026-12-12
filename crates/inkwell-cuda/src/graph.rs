//! CUDA graph capture and launch: the decode path records its kernel chain
//! once per shape and replays it with one host call, which is what replaces
//! V0.1's ~2 ms per-token graph rebuild (DESIGN §2).

use inkwell_core::Result;

use crate::sys;

/// An owned, instantiated CUDA graph.
pub struct Graph {
    // The instantiated executable owns the topology; the raw graph is dropped
    // right after instantiate. Keeping only `exec` here is intentional.
    exec: sys::cudaGraphExec_t,
}

impl Graph {
    /// Capture a closure's stream work into a graph and instantiate it.
    ///
    /// The closure's launches are RECORDED, not executed: stream capture
    /// enqueues nothing. The caller must launch the returned graph to run
    /// the work (the cache helper captures and immediately launches, so the
    /// first use executes exactly once).
    ///
    /// Only work enqueued on `stream` (and streams that join it via events)
    /// is captured.
    ///
    /// # Errors
    /// [`inkwell_core::Error::Cuda`] on capture or instantiate failure.
    pub fn capture<F>(stream: &crate::stream::CudaStream, f: F) -> Result<Self>
    where
        F: FnOnce() -> Result<()>,
    {
        sys::graph_begin_capture(stream.raw())?;
        let result = f();
        let graph = sys::graph_end_capture(stream.raw())?;
        // If the body failed, destroy the topology and pass the error on.
        if let Err(e) = result {
            // SAFETY: `graph` is the owned topology just captured.
            unsafe { sys::graph_destroy(graph) };
            return Err(e);
        }
        let exec = sys::graph_instantiate(graph)?;
        // SAFETY: topology is owned by the instantiated executable now.
        unsafe { sys::graph_destroy(graph) };
        Ok(Graph { exec })
    }

    /// Replay the captured work on `stream`.
    ///
    /// # Errors
    /// [`inkwell_core::Error::Cuda`] on launch failure.
    pub fn launch(&self, stream: &crate::stream::CudaStream) -> Result<()> {
        sys::graph_launch(self.exec, stream.raw())
    }
}

impl std::fmt::Debug for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Graph")
            .field("exec", &self.exec)
            .finish_non_exhaustive()
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: owned executable.
        unsafe { sys::graph_exec_destroy(self.exec) };
    }
}

// SAFETY: graph executables are device-global handles; ordering is defined by
// the stream they are launched on, not the owning thread.
unsafe impl Send for Graph {}
