//! The trunk device pager's host side: a pinned copy of every routed
//! expert (the fill source), the device tables the pager kernels walk
//! (per-expert blob pointers, per-region slot tags, LFU counters, pending
//! counters), and the lifecycle around them.
//!
//! The pool makes the whole expert set device-readable at `PCIe` speed
//! regardless of the page cache: misses are filled in-stream by the
//! `q4_dp_fill` kernel straight from pinned memory, and the host pager's
//! staging path (prefill) DMAs from the pool too. In exchange the process
//! holds the pool unevictable (about 7.7 GiB), so the expert mmaps are
//! dropped page by page as the pool is filled — the cgroup stays inside
//! its cap and the fill re-reads come off disk exactly once.

use inkwell_core::{Error, Result};
use inkwell_cuda::arena::{DeviceSlice, VramArena};
use inkwell_cuda::stream::CudaStream;
use inkwell_cuda::sys;

use super::moe::{self, ExpertSources};
use super::weights::Weights;

/// Fill-kernel copy parts per miss (parallel blocks per blob).
const PARTS: usize = 8;

/// The device pager's host-side state. Held by the [`super::Engine`].
pub struct Dp {
    /// pinned pool base (`n_keys * slot_bytes`)
    host: *mut u8,
    /// device view over the pinned pool
    pool: DeviceSlice,
    /// device tables: blob pointers | tags | counters | pending counters
    dev: DeviceSlice,
    blob_off: usize,
    tags_off: usize,
    cnt_off: usize,
    pctl_off: usize,
    /// byte stride of one expert's pool region == one bank slot
    slot_bytes: usize,
    /// trunk bank slots in total
    n_slots: usize,
    /// slots per layer region (the resolve searches one layer's region only)
    per_layer: usize,
    n_layers: usize,
    n_expert: usize,
}

// SAFETY: the pool is exclusively owned by the engine; the raw pointer is
// only dereferenced through `pool`'s slice accessors and freed once in Drop.
unsafe impl Send for Dp {}

impl std::fmt::Debug for Dp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dp")
            .field("slot_bytes", &self.slot_bytes)
            .field("n_slots", &self.n_slots)
            .field("per_layer", &self.per_layer)
            .finish_non_exhaustive()
    }
}

impl Drop for Dp {
    fn drop(&mut self) {
        // SAFETY: allocated by `sys::malloc_host` in [`Dp::build`]; dropped once.
        unsafe { sys::free_host(self.host.cast()) };
    }
}

fn host_ram_fits(pool: usize, available: usize, reserve_mib: usize, preload: Option<&str>, cap: Option<&str>) -> bool {
    preload != Some("0") && !matches!(cap, Some("0" | "off"))
        && available.checked_sub(reserve_mib.saturating_mul(1 << 20))
            .and_then(|remaining| remaining.checked_sub(2 << 30))
            .is_some_and(|remaining| remaining >= pool)
}

fn dp_host_ram_allows(pool_bytes: usize) -> bool {
    !inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().residency_policy.no_dp) && host_ram_fits(
        pool_bytes, moe::mem_available(),
        inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_RESERVE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(3072),
        inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_PRELOAD").ok().as_deref(),
        inkwell_core::runtime_config::startup_var("INKWELL_Q4_HOST_RAM_MB").ok().as_deref(),
    )
}

#[test]
fn pinned_pool_requires_explicit_headroom() {
    let pool = 8 << 30;
    assert!(!host_ram_fits(pool, 4 << 30, 3072, None, None));
    assert!(!host_ram_fits(pool, 32 << 30, 3072, Some("0"), None));
    for cap in ["0", "off"] {
        assert!(!host_ram_fits(pool, 32 << 30, 3072, Some("1"), Some(cap)));
    }
    assert!(host_ram_fits(pool, 32 << 30, 3072, Some("1"), Some("all")));
}

#[test]
#[ignore = "native CUDA parity; run on the GPU validation queue"]
fn upload_tables_starts_tags_free_and_counters_zero() {
    let mut c = crate::test_device::TestDevice::open();
    let host = sys::malloc_host(512).unwrap().cast::<u8>();
    let dev = c.upload(&[0x5a; 40]);
    // SAFETY: the pinned allocation is live for 512 bytes and freed by Dp.
    let pool = unsafe { DeviceSlice::from_raw(host, 512) };
    let dp = Dp {
        host, pool, dev, blob_off: 0, tags_off: 16, cnt_off: 24, pctl_off: 32,
        slot_bytes: 256, n_slots: 2, per_layer: 2, n_layers: 1, n_expert: 2,
    };
    dp.upload_tables().unwrap();
    let mut bits = |slice| c.read_f32(slice).into_iter().map(f32::to_bits).collect::<Vec<_>>();
    assert_eq!(bits(dp.tag_region(0)), [u32::MAX; 2]);
    assert_eq!(bits(dp.cnt()), [0; 2]);
    assert_eq!(bits(dp.dev.range(dp.pctl_off, 8)), [0; 2]);
}

impl Dp {
    /// Build the pager host side for a trunk bank budget of `bank_bytes`:
    /// allocate the device tables out of `perm` first and return the bank
    /// budget the tables left (call before the bank's own allocation).
    /// Returns `(None, bank_bytes)` — host-pager path everywhere — when the
    /// pager does not apply or `INKWELL_Q4_NO_DP` is set.
    ///
    /// Falls back when host headroom or either allocation is unavailable.
    pub fn build(
        perm: &mut VramArena,
        n_layers: usize,
        n_expert: usize,
        slot_bytes: usize,
        bank_bytes: usize,
    ) -> (Option<Self>, usize) {
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().residency_policy.no_dp) {
            return (None, bank_bytes);
        }
        let n_keys = n_layers * n_expert;
        let pool_bytes = n_keys * slot_bytes;
        if !dp_host_ram_allows(pool_bytes) {
            return (None, bank_bytes);
        }
        let n_slots = bank_bytes / slot_bytes;
        let per_layer = n_slots / n_layers;
        if per_layer == 0 || per_layer > 2048 {
            return (None, bank_bytes);
        }
        let blob_off = 0usize;
        let tags_off = blob_off + n_keys * 8;
        let cnt_off = tags_off + n_slots * 4;
        let pctl_off = cnt_off + n_keys * 4;
        let dev_bytes = pctl_off + n_slots * 4;
        let free_before = perm.free();
        let Ok(host) = sys::malloc_host(pool_bytes) else {
            return (None, bank_bytes);
        };
        let Ok(dev) = perm.alloc(dev_bytes) else {
            // SAFETY: the pinned pool was just allocated and is not in use.
            unsafe { sys::free_host(host) };
            return (None, bank_bytes);
        };
        let dev_spent = free_before - perm.free();
        if inkwell_core::runtime_config::RuntimeConfig::global().is_ok_and(|cfg| cfg.qwen4().telemetry_policy.memdbg) {
            eprintln!(
                "dpdbg: bank_bytes {bank_bytes} n_slots {n_slots} per_layer {per_layer} \
                 dev_bytes {dev_bytes} dev_spent {dev_spent} ret {}",
                bank_bytes.saturating_sub(dev_spent),
            );
        }
        let host = host.cast::<u8>();
        // SAFETY: `host` is a live pinned allocation of `pool_bytes` bytes,
        // exclusively owned by this struct.
        let pool = unsafe { DeviceSlice::from_raw(host, pool_bytes) };
        (
            Some(Self {
                host,
                pool,
                dev,
                blob_off,
                tags_off,
                cnt_off,
                pctl_off,
                slot_bytes,
                n_slots,
                per_layer,
                n_layers,
                n_expert,
            }),
            // the bank takes the budget minus the arena bytes just spent,
            // rounded up to the arena's 256-byte alignment
            bank_bytes.saturating_sub(dev_spent.div_ceil(256) * 256),
        )
    }

    /// Copy every routed expert's nine pieces into its pool region (slot
    /// layout, one region per `(layer, expert)`), dropping each source
    /// range's pages as it goes.
    ///
    /// # Errors
    /// [`Error::Format`] when a piece overflows its region.
    pub fn fill_pool(&self, w: &Weights, sources: &ExpertSources) -> Result<()> {
        for l in 0..w.config.n_layer {
            let geom = &w.expert_geom[l as usize];
            for e in 0..self.n_expert {
                let eu = u32::try_from(e)
                    .map_err(|_| Error::Invalid("device pager: expert index".to_owned()))?;
                let key = l as usize * self.n_expert + e;
                // SAFETY: the region is a live pinned allocation slice,
                // exclusively owned here (single-threaded setup).
                let region = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.host.add(key * self.slot_bytes),
                        self.slot_bytes,
                    )
                };
                moe::fill_block(&w.dir, sources, geom, l, eu, region)?;
                for piece in sources.get(l, eu) {
                    let _ = w.dir.drop_tensor_pages(piece);
                }
            }
        }
        Ok(())
    }

    /// Upload the device tables: per-key pool pointers, free tags, zeroed
    /// LFU counters and pending counters. One pinned seed image, one sync.
    ///
    /// # Errors
    /// [`Error::Cuda`] on copy failure.
    pub fn upload_tables(&self) -> Result<()> {
        let n_keys = self.n_layers * self.n_expert;
        let bytes = self.dev.len();
        let pin = sys::malloc_host(bytes)?;
        // SAFETY: this function owns all bytes and initializes them before
        // creating a byte slice, including both counter regions.
        let host = unsafe {
            pin.cast::<u8>().write_bytes(0, bytes);
            std::slice::from_raw_parts_mut(pin.cast::<u8>(), bytes)
        };
        for (i, at) in (0..n_keys)
            .map(|k| self.blob_off + k * 8)
            .enumerate()
        {
            let ptr = self.host as usize + i * self.slot_bytes;
            host[at..at + 8].copy_from_slice(&(ptr as u64).to_le_bytes());
        }
        for at in (0..self.n_slots).map(|s| self.tags_off + s * 4) {
            host[at..at + 4].copy_from_slice(&(-1i32).to_le_bytes());
        }
        // SAFETY: device tables are live; the pinned source outlives the
        // synchronous copy.
        unsafe {
            let result = sys::memcpy(
                self.dev.as_ptr().add(self.blob_off).cast(),
                pin.cast(),
                bytes - self.blob_off,
                sys::MEMCPY_H2D,
            );
            sys::free_host(pin);
            result
        }
    }

    /// Invalidate every tag and pending counter (the host pager path may
    /// have refilled bank slots the device pager believed it owned). Cheap
    /// memsets on the compute stream; the next visit re-fills from the pool.
    pub fn invalidate(&self, compute: &CudaStream) -> Result<()> {
        // SAFETY: live device table ranges; 0xFF bytes == tag -1 (free).
        unsafe {
            sys::memset_async(
                self.dev.as_ptr().add(self.tags_off).cast(),
                -1,
                self.n_slots * 4,
                compute.raw(),
            )?;
            sys::memset_async(
                self.dev.as_ptr().add(self.pctl_off).cast(),
                0,
                self.n_slots * 4,
                compute.raw(),
            )?;
        }
        Ok(())
    }

    /// The routed layer's tag region (device slice, `per_layer` tags).
    pub fn tag_region(&self, layer: u32) -> DeviceSlice {
        let at = self.tags_off + layer as usize * self.per_layer * 4;
        self.dev.range(at, self.per_layer * 4)
    }

    /// The global per-key LFU counters.
    pub fn cnt(&self) -> DeviceSlice {
        self.dev.range(self.cnt_off, self.n_layers * self.n_expert * 4)
    }

    /// The global per-slot pending-fill counters.
    pub fn pctl(&self) -> DeviceSlice {
        self.dev.range(self.pctl_off, self.n_slots * 4)
    }

    /// The whole tag array (the fill kernel indexes it by absolute slot).
    pub fn tags(&self) -> DeviceSlice {
        self.dev.range(self.tags_off, self.n_slots * 4)
    }

    /// Experts per layer (the pager key stride).
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    /// The per-key pool pointer table.
    pub fn blob_tab(&self) -> DeviceSlice {
        self.dev
            .range(self.blob_off, self.n_layers * self.n_expert * 8)
    }

    /// Slots per layer region.
    pub fn per_layer(&self) -> usize {
        self.per_layer
    }

    /// One expert's pool region byte stride.
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// The pinned pool as a device slice (the host path's fill source).
    pub fn pool(&self) -> &DeviceSlice {
        &self.pool
    }

    /// Copy one expert's pool region into a pinned staging block (the host
    /// path's fill source: the pool is pinned, always resident, and in slot
    /// layout, so this replaces the mmap piece-copies).
    ///
    /// # Errors
    /// [`Error::Invalid`] when the key or region is out of range.
    pub fn pool_region(&self, layer: u32, expert: u32) -> Result<DeviceSlice> {
        let key = layer as usize * self.n_expert + expert as usize;
        if key >= self.n_layers * self.n_expert {
            return Err(Error::Invalid(format!(
                "device pager: key {key} out of range"
            )));
        }
        Ok(self.pool.range(key * self.slot_bytes, self.slot_bytes))
    }

    /// The fill kernel's copy parts per miss.
    pub fn parts() -> usize {
        PARTS
    }
}
