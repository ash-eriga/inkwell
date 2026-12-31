//! Permanently VRAM-resident `down.suh` sign/scale vectors for host-paged
//! Inkling decode (`24 * 128 * 1152 * 2 = 6.75 MiB`).
//!
//! Keeping all `down.suh` vectors resident lets the fused `gate+up` epilogue
//! (`spec_moe_ragged_epilogue_gu_had_in_range`) run for resident experts
//! immediately — without waiting for any `down` H2D copy — and lets missing
//! experts run their epilogue as soon as their `gate+up` bytes arrive.

use inkwell_core::{Error, Result};
use inkwell_cuda::{sys, CudaStream, DeviceSlice};
use inkwell_st::ModelDir;

use super::scratch::{OwnedAllocs, OwnedPinned};
use super::weights::ExpertGeom;
use crate::expert_fill::expert_tensor_entries;

/// Contiguous VRAM slab storing every expert's `down.suh` vector.
pub(super) struct ResidentDownSuh {
    dev: DeviceSlice,
    offs: Box<[u32]>,
}

impl ResidentDownSuh {
    /// Load every `(layer, expert)` `down.suh` vector from `md` into VRAM.
    pub(super) fn load(
        md: &ModelDir,
        geom: &[Box<[ExpertGeom]>],
        mem: &mut OwnedAllocs,
        stream: &CudaStream,
    ) -> Result<Self> {
        let n_layers = geom.len();
        let n_total = n_layers * 128;
        let mut offs = vec![0u32; n_total].into_boxed_slice();
        let mut total = 0usize;
        for (l, lgeom) in geom.iter().enumerate() {
            for (x, g) in lgeom.iter().enumerate() {
                let off = total.next_multiple_of(16);
                offs[l * 128 + x] = u32::try_from(off)
                    .map_err(|_| Error::Format("down.suh table exceeds u32 offset".into()))?;
                total = off.saturating_add(ExpertGeom::suh_bytes(&g.down));
            }
        }
        let dev = mem.alloc_bytes(total.max(16))?;
        let pin = OwnedPinned::new(total.max(16))?;
        // SAFETY: `pin` is exclusively owned and holds `total` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(pin.as_ptr(), total) };
        let mut seen = vec![false; n_total];
        for desc in &md.experts {
            let l = usize::try_from(desc.layer).map_err(|_| Error::Format("expert layer".into()))?;
            let x = usize::try_from(desc.expert).map_err(|_| Error::Format("expert index".into()))?;
            if l >= n_layers || x >= 128 {
                return Err(Error::Format(format!("expert {l}.{x} out of range")));
            }
            let flat = l * 128 + x;
            let entries = expert_tensor_entries(md, desc)?;
            let src = md.data(&entries[7])?;
            let want = ExpertGeom::suh_bytes(&geom[l][x].down);
            if src.len() != want {
                return Err(Error::Format(format!(
                    "{}: expected {want} bytes, got {}",
                    entries[7].name,
                    src.len()
                )));
            }
            let off = offs[flat] as usize;
            dst[off..off + want].copy_from_slice(src);
            seen[flat] = true;
        }
        if let Some(missing) = seen.iter().position(|&ok| !ok) {
            return Err(Error::Format(format!(
                "expert {}.{} missing for down.suh",
                missing / 128,
                missing % 128
            )));
        }
        let upload = sys::memcpy_async(
            dev.as_ptr().cast(),
            pin.as_ptr().cast(),
            total,
            sys::MEMCPY_H2D,
            stream.raw(),
        );
        let sync = stream.synchronize();
        drop(pin);
        upload?;
        sync?;
        Ok(Self { dev, offs })
    }

    #[inline]
    pub(super) fn ptr(&self, layer: usize, expert: usize) -> u64 {
        self.ptr_flat(layer * 128 + expert)
    }

    #[inline]
    pub(super) fn ptr_flat(&self, flat: usize) -> u64 {
        (self.dev.as_ptr() as u64).wrapping_add(u64::from(self.offs[flat]))
    }
}
