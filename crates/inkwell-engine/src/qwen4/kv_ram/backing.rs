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

#[cfg(all(test, target_os = "linux"))]
fn resident_host_pages(bytes: &Bytes) -> usize {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        fn getpagesize() -> c_int;
        fn mincore(addr: *mut c_void, length: usize, vec: *mut u8) -> c_int;
    }
    // SAFETY: getpagesize has no preconditions.
    let page = usize::try_from(unsafe { getpagesize() }).expect("positive page size");
    assert_eq!(page, 4096, "mincore test counts 4 KiB pages");
    let map: &[u8] = &bytes.0;
    let pages = map.len().div_ceil(page);
    let mut residency = vec![0_u8; pages];
    // SAFETY: the range covers this live mapping and `residency` holds one byte per page.
    let rc = unsafe { mincore(map.as_ptr().cast_mut().cast::<c_void>(), map.len(), residency.as_mut_ptr()) };
    assert_eq!(rc, 0, "mincore failed for KV host backing");
    residency.iter().filter(|&&byte| byte & 1 != 0).count()
}

#[cfg(target_os = "linux")]
#[test]
fn host_backing_mincore_tracks_commit_release_and_repeated_cycles() {
    let tile_pages = (4096 * B).div_ceil(4096);
    assert_eq!(4096 * B % 4096, 0);
    let mut bytes = Bytes::new(16_000).unwrap();
    assert_eq!(resident_host_pages(&bytes), 0, "large backing starts lazy");
    for cycle in 0..4 {
        for tile in 1..=3 {
            bytes.commit((tile - 1) * 4096, tile * 4096);
            assert_eq!(
                resident_host_pages(&bytes),
                tile * tile_pages,
                "cycle {cycle} tile {tile} commits exactly its pages"
            );
        }
        bytes.release();
        assert_eq!(resident_host_pages(&bytes), 0, "cycle {cycle} release drops every page");
        assert!(bytes[..4096 * B].iter().all(|&byte| byte == 0));
    }
    let mut small = Bytes::new(4096).unwrap();
    assert_eq!(resident_host_pages(&small), tile_pages, "small backing precommits one tile");
    small.release();
    assert_eq!(resident_host_pages(&small), 0);
}
