use super::{ModelDir, PinnedRing, VramArena, CudaStream, DeviceSlice, Result, sys, TensorEntry, Error, Exl3Tensor, Exl3W, nlen, rate_of, Rate, F16W, StDType, f16_to_f32, F32W, ExpertGeom, LayerW, lname, GlobalW, PleW, MtpW};
use crate::lora::{LoraAttach, LoraW};

/// Pinned budget recycled per flush: the ring is capped at 256 MiB, so the
/// loader syncs + rewinds it once this many staged bytes are in flight.
pub(super) const FLUSH_BYTES: usize = 160 * 1024 * 1024;

pub(super) struct Uploader<'a> {
    pub(super) md: &'a ModelDir,
    pub(super) ring: &'a mut PinnedRing,
    pub(super) arena: &'a mut VramArena,
    pub(super) h2d: &'a CudaStream,
    /// unflushed H2D bytes; the ring is recycled past a budget
    pub(super) pending: usize,
    /// the configured adapter, claimed pair by pair as weights upload
    pub(super) lora: LoraAttach,
}

impl Uploader<'_> {
    /// Copy `src` into the device slice, through pinned staging, recycling
    /// the ring when the in-flight budget is hit.
    fn upload(&mut self, src: &[u8], dst: &DeviceSlice) -> Result<()> {
        const CHUNK: usize = 16 * 1024 * 1024;
        debug_assert_eq!(src.len(), dst.len(), "upload length mismatch");
        let mut at = 0;
        while at < src.len() {
            let n = (src.len() - at).min(CHUNK);
            let mut block = self.ring.alloc(n)?;
            block.as_mut_slice()[..n].copy_from_slice(&src[at..at + n]);
            // SAFETY: `dst` is a live device allocation of at least src.len()
            // bytes; the pinned block outlives the async copy until the next
            // flush syncs the stream and rewinds the ring.
            unsafe {
                sys::memcpy_async(
                    dst.as_ptr().add(at).cast(),
                    block.ptr().cast(),
                    n,
                    sys::MEMCPY_H2D,
                    self.h2d.raw(),
                )?;
            }
            at += n;
            self.pending += n;
            if self.pending >= FLUSH_BYTES {
                self.flush()?;
            }
        }
        Ok(())
    }

    /// Sync the staging stream and rewind the ring.
    fn flush(&mut self) -> Result<()> {
        self.h2d.synchronize()?;
        self.ring.reset();
        self.pending = 0;
        Ok(())
    }

    /// Final flush: everything the engine touches afterwards must be resident.
    pub(super) fn finish(&mut self) -> Result<()> {
        self.flush()
    }

    fn tensor(&self, name: &str) -> Result<TensorEntry> {
        self.md
            .tensor(name)
            .cloned()
            .ok_or_else(|| Error::Format(format!("missing tensor {name}")))
    }

    /// Upload the adapter pair for the EXL3 group `base`, if there is one.
    fn attach_lora(&mut self, base: &str, k: usize, n: usize) -> Result<Option<LoraW>> {
        let Some(pair) = self.lora.claim(base, k, n)? else {
            return Ok(None);
        };
        let down = self.f32_up(&pair.a)?.w;
        let up = self.f32_up(&pair.b)?.w;
        Ok(Some(pair.on_device(down, up)))
    }

    /// Upload an EXL3 group (trellis + scales).
    fn exl3(&mut self, t: &Exl3Tensor) -> Result<Exl3W> {
        let md = self.md;
        let tre = &md.tensors()[t.trellis as usize];
        let tre = tre.clone();
        let trel = self.arena.alloc(nlen(tre.len))?;
        self.upload(md.data(&tre)?, &trel)?;
        let suh = match t.suh {
            Some(id) => {
                let e = md.tensors()[id as usize].clone();
                let s = self.arena.alloc(nlen(e.len))?;
                self.upload(md.data(&e)?, &s)?;
                s
            }
            None => {
                // SAFETY: the empty scale pair is never dereferenced (k or n
                // is 0 for a suh-less tensor, and every caller guards).
                unsafe { DeviceSlice::from_raw(std::ptr::null_mut(), 0) }
            }
        };
        let svh = match t.svh {
            Some(id) => {
                let e = self.md.tensors()[id as usize].clone();
                let s = self.arena.alloc(nlen(e.len))?;
                self.upload(self.md.data(&e)?, &s)?;
                s
            }
            None => {
                // SAFETY: as above; never dereferenced.
                unsafe { DeviceSlice::from_raw(std::ptr::null_mut(), 0) }
            }
        };
        Ok(Exl3W {
            trel,
            suh,
            svh,
            rate: rate_of(t.k),
            k: t.rows as usize,
            n: t.cols as usize,
            lora: self.attach_lora(&t.base, t.rows as usize, t.cols as usize)?,
        })
    }

    /// One EXL3 tensor outside the classified rate set (K6), assembled by
    /// raw tensor names: `{base}.trellis` / `.suh` / `.svh`. The rate comes
    /// from the trellis's tile word count (`16 * ka`, `+8` for half-K).
    fn exl3_raw(&mut self, base: &str) -> Result<Exl3W> {
        let tre = self.tensor(&format!("{base}.trellis"))?.clone();
        let su = self.tensor(&format!("{base}.suh"))?.clone();
        let sv = self.tensor(&format!("{base}.svh"))?.clone();
        let md = self.md;
        let k = usize::try_from(su.shape[0]).unwrap_or(0);
        let n = usize::try_from(sv.shape[0]).unwrap_or(0);
        let tk = k / 16;
        let tn = n / 16;
        let tile_bytes = tk * tn * 4;
        if tk == 0 || tn == 0 || tre.len % u64::try_from(tile_bytes).unwrap_or(1) != 0 {
            return Err(Error::Format(format!("{base}: trellis does not tile")));
        }
        // Device u32 words per tile: `8 * ka`, `+4` for a half-K rate.
        let words = usize::try_from(tre.len / u64::try_from(tile_bytes).unwrap_or(1))
            .unwrap_or(0);
        let (ka, halfk) = match words {
            w if w % 8 == 0 && w / 8 >= 1 => (w / 8, false),
            w if w % 8 == 4 && (w - 4) / 8 >= 1 => ((w - 4) / 8, true),
            _ => return Err(Error::Format(format!("{base}: trellis words {words}"))),
        };
        let rate = Rate {
            ka: u8::try_from(ka).unwrap_or(0),
            halfk,
        };
        if !rate.valid() {
            return Err(Error::Format(format!(
                "{base}: trellis words {words} is no shipped rate"
            )));
        }
        let trel = self.arena.alloc(nlen(tre.len))?;
        self.upload(md.data(&tre)?, &trel)?;
        let suh = self.arena.alloc(nlen(su.len))?;
        self.upload(md.data(&su)?, &suh)?;
        let svh = self.arena.alloc(nlen(sv.len))?;
        self.upload(md.data(&sv)?, &svh)?;
        Ok(Exl3W {
            trel,
            suh,
            svh,
            rate,
            k,
            n,
            lora: self.attach_lora(base, k, n)?,
        })
    }

    /// Upload an F16 matrix as-is.
    fn f16(&mut self, name: &str, n: usize, k: usize) -> Result<F16W> {
        let e = self.tensor(name)?;
        let expect = n * k * 2;
        if nlen(e.len) != expect {
            return Err(Error::Format(format!(
                "{name}: stored {} bytes, expected {expect}",
                e.len
            )));
        }
        let w = self.arena.alloc(expect)?;
        let md = self.md;
        // The mapped bytes go straight to pinned staging: one host copy.
        self.upload(md.data(&e)?, &w)?;
        Ok(F16W {
            w,
            n,
            k,
            src: e,
            concat: None,
        })
    }

    /// Host-side F32 conversion of a stored vector (used where the engine
    /// needs the values, e.g. `A_log`).
    fn norm_host(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let e = self.tensor(name)?;
        let src = self.md.data(&e)?;
        let expect = n * nlen(e.dtype.size());
        if src.len() != expect {
            return Err(Error::Format(format!(
                "{name}: stored {} bytes, expected {expect}",
                src.len()
            )));
        }
        match e.dtype {
            StDType::F16 => Ok(src
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect()),
            StDType::Bf16 => Ok(src
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                .collect()),
            StDType::F32 => Ok(src
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()),
            other => Err(Error::Format(format!(
                "{name}: unsupported norm dtype {other:?}"
            ))),
        }
    }

    /// Upload a host F32 vector.
    fn f32_up(&mut self, vals: &[f32]) -> Result<F32W> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let w = self.arena.alloc(bytes.len())?;
        self.upload(&bytes, &w)?;
        Ok(F32W {
            w,
            n: vals.len(),
        })
    }

    /// Convert + upload a stored vector to F32.
    fn norm(&mut self, name: &str, n: usize) -> Result<F32W> {
        let vals = self.norm_host(name, n)?;
        self.f32_up(&vals)
    }

    /// Convert + upload a stored gamma, restoring the `(1 + w)` fold: the
    /// GGUF converter stores `1 + w` while the safetensors keep the raw
    /// learned value (bit-exact against `output_hc_norm` and the layer gammas).
    fn norm_folded(&mut self, name: &str, n: usize) -> Result<F32W> {
        let vals = self.norm_host_folded(name, n)?;
        self.f32_up(&vals)
    }

    /// Host twin of [`Self::norm_folded`].
    fn norm_host_folded(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let mut vals = self.norm_host(name, n)?;
        for v in &mut vals {
            *v += 1.0;
        }
        Ok(vals)
    }

    /// Read a small integer vector as `u64`s.
    fn i64s(&self, name: &str, n: usize) -> Result<Vec<u64>> {
        let e = self.tensor(name)?;
        let src = self.md.data(&e)?;
        if src.len() != n * 8 {
            return Err(Error::Format(format!("{name}: expected {n} i64 values")));
        }
        Ok(src
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect())
    }

    /// Read a small F16 vector as `u16` bits.
    fn f16_bits(&self, name: &str, n: usize) -> Result<Vec<u16>> {
        let e = self.tensor(name)?;
        let src = self.md.data(&e)?;
        if src.len() != n * 2 {
            return Err(Error::Format(format!("{name}: expected {n} f16 values")));
        }
        Ok(src
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect())
    }

    fn exl3_by_name(&self, base: &str) -> Result<Exl3Tensor> {
        exl3_group(self.md, base)
            .cloned()
            .ok_or_else(|| Error::Format(format!("missing EXL3 group {base}")))
    }

}

/// The EXL3 group named `base`, without scanning the ~31.5K groups.
///
/// `ModelDir::exl3` ascends by trellis tensor id, so the directory's hashed
/// name index leads straight to the group. Duplicate shard copies of one name
/// are adjacent; the first classified copy wins, as in a front-to-back scan.
fn exl3_group<'m>(md: &'m ModelDir, base: &str) -> Option<&'m Exl3Tensor> {
    let last = std::ptr::from_ref(md.tensor(&format!("{base}.trellis"))?);
    let end = md
        .exl3
        .partition_point(|t| std::ptr::from_ref(&md.tensors()[t.trellis as usize]) <= last);
    md.exl3[..end]
        .iter()
        .rev()
        .take_while(|t| t.base.as_ref() == base)
        .last()
}

mod model;
#[cfg(test)]
mod tests;
