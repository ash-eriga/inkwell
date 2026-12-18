use std::ops::{Deref, DerefMut};

use inkwell_core::{Error, Result};

use super::B;

pub(in crate::qwen4) const HOST_TILE_ROWS: usize = 4096;

pub(in crate::qwen4) fn host_tile_end(end: usize, cap: usize) -> usize {
    end.div_ceil(HOST_TILE_ROWS).saturating_mul(HOST_TILE_ROWS).min(cap)
}

#[derive(Debug)]
pub(in crate::qwen4) struct Bytes(memmap2::MmapMut);

impl Bytes {
    pub(super) fn new(cap: usize) -> Result<Self> {
        let size = cap.checked_mul(B)
            .ok_or_else(|| Error::Invalid("NVFP4 RAM KV capacity overflow".into()))?;
        let mut bytes = Self(memmap2::MmapOptions::new().len(size).map_anon()?);
        if cap <= HOST_TILE_ROWS { bytes.commit(0, cap); }
        Ok(bytes)
    }

    pub(in crate::qwen4) fn commit(&mut self, from: usize, end: usize) {
        for page in self.0[from * B..end * B].chunks_mut(4096) {
            std::hint::black_box(page)[0] = 0;
        }
    }

    #[cfg(target_os = "linux")]
    pub(in crate::qwen4) fn release(&mut self) {
        // DMA writes into the pinned writeback blocks, never this mapping.
        // SAFETY: no references escape and the sequence has been discarded.
        let _ = unsafe { self.0.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
    }
}

impl Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] { &self.0 }
}

impl DerefMut for Bytes {
    fn deref_mut(&mut self) -> &mut [u8] { &mut self.0 }
}

#[test]
fn host_tile_caps_the_last_partial_tile() {
    assert_eq!(host_tile_end(0, 10_000), 0);
    assert_eq!(host_tile_end(4096, 10_000), 4096);
    assert_eq!(host_tile_end(4097, 10_000), 8192);
    assert_eq!(host_tile_end(9250, 10_000), 10_000);
}

#[test]
fn host_backing_growth_preserves_the_live_prefix() {
    let mut bytes = Bytes::new(16_000).unwrap();
    bytes.commit(0, 4096);
    bytes[..4096 * B].fill(42);
    bytes.commit(4096, 8192);
    assert!(bytes[..4096 * B].iter().all(|&x| x == 42));
    assert!(bytes[4096 * B..8192 * B].iter().all(|&x| x == 0));
}

#[cfg(target_os = "linux")]
#[test]
fn resetting_backing_discards_committed_pages() {
    let mut bytes = Bytes::new(16_000).unwrap();
    bytes.commit(0, 4096);
    bytes[..4096 * B].fill(42);
    bytes.release();
    assert!(bytes[..4096 * B].iter().all(|&x| x == 0));
}
