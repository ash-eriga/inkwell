use super::{PinnedRing, sys};
use crate::stream::CudaStream;

impl PinnedRing {
    /// Register the H2D stream whose copies can source from this ring. With a
    /// guard set, [`Self::mark_h2d`] records un-fenced H2D copies and
    /// [`Self::reset`] drains that stream before rewinding.
    pub fn set_h2d_guard(&mut self, stream: &CudaStream) {
        self.h2d_guard = Some(stream.raw() as usize);
        self.h2d_dirty = false;
        self.h2d_fenced = false;
    }

    /// Note that an asynchronous H2D copy sourced from a ring block was queued.
    pub fn mark_h2d(&mut self) {
        self.h2d_dirty = true;
        self.h2d_fenced = false;
    }

    /// Note that a stream wait covering all queued ring-backed H2D copies was
    /// enqueued; a later compute-stream synchronize drains them.
    pub fn mark_fenced(&mut self) {
        if self.h2d_dirty {
            self.h2d_fenced = true;
        }
    }

    /// Note that `stream` was just synchronized; clears the guard when it is
    /// the guarded H2D stream.
    pub fn note_stream_synced(&mut self, stream: &CudaStream) {
        self.note_synced_raw(stream.raw() as usize);
    }

    pub(super) fn note_synced_raw(&mut self, stream: usize) {
        if self.h2d_guard == Some(stream) {
            self.h2d_dirty = false;
            self.h2d_fenced = false;
        }
    }

    /// Rewind the bump cursor. All transfers using earlier blocks must be
    /// complete. When a ring-backed H2D copy is still un-fenced, this drains
    /// the guarded H2D stream first; if completion cannot be proven the cursor
    /// is left in place so later allocations cannot overwrite the source.
    pub fn reset(&mut self) {
        if self.h2d_dirty {
            if self.h2d_fenced {
                self.h2d_dirty = false;
                self.h2d_fenced = false;
            } else if let Some(stream) = self.h2d_guard {
                if sys::stream_sync(stream as sys::cudaStream_t).is_err() {
                    return;
                }
                self.h2d_dirty = false;
                self.h2d_fenced = false;
            } else {
                return;
            }
        }
        self.cur = 0;
        self.off = 0;
    }
}
