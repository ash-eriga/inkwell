use super::chunk::{ChunkDevice, ChunkScratch};
use super::staging::{ST_MIX, ST_MIX_SLICE, ST_VSCALAR, ST_VSLICE, ST_TOTSIZE};
use super::helpers::shared_swa_input;
use inkwell_core::{Error, Result};
use inkwell_cuda::DeviceSlice;

#[test]
fn shared_swa_requires_unmodified_inputs_with_equal_weights() {
    assert!(shared_swa_input(Some([1; 3])));
    assert!(!shared_swa_input(None));
    assert!(!shared_swa_input(None));
    assert!(!shared_swa_input(Some([1, 2, 1])));
    assert!(!shared_swa_input(Some([1, 1, 2])));
}

#[test]
fn token_staging_covers_each_visit_without_overlap() {
    let arena = std::hint::black_box(ST_TOTSIZE);
    let mix = ST_MIX..ST_MIX + 48 * ST_MIX_SLICE;
    let scalars = ST_VSCALAR..ST_VSCALAR + 48 * ST_VSLICE;
    assert_eq!(mix.end, scalars.start);
    assert_eq!(scalars.end, arena);
    for v in 0..48 {
        assert!(mix.contains(&(mix.start + v * ST_MIX_SLICE)));
        assert!(scalars.contains(&(scalars.start + v * ST_VSLICE)));
    }
}

struct BudgetDevice {
    budget: usize,
    used: usize,
    live: Vec<(usize, usize)>,
    next: usize,
}

impl BudgetDevice {
    fn new(budget: usize) -> Self {
        Self { budget, used: 0, live: Vec::new(), next: 0 }
    }

    fn bump(&mut self, bytes: usize) -> Result<DeviceSlice> {
        if self.used + bytes > self.budget {
            return Err(Error::Cuda {
                code: 2,
                context: "cudaMalloc",
                message: "out of memory".to_owned(),
            });
        }
        self.used += bytes;
        let ptr = std::ptr::without_provenance_mut::<u8>(0x1000 + self.next * 0x1000);
        self.next += 1;
        self.live.push((ptr as usize, bytes));
        // SAFETY: the synthetic pointer is only an allocation id for this
        // device; no kernel dereferences it.
        Ok(unsafe { DeviceSlice::from_raw(ptr, bytes) })
    }
}

impl ChunkDevice for BudgetDevice {
    fn alloc_f32(&mut self, n: usize) -> Result<DeviceSlice> {
        self.bump(n.max(1) * 4)
    }

    fn alloc_bytes(&mut self, n: usize) -> Result<DeviceSlice> {
        self.bump(n.max(256))
    }

    fn free(&mut self, slice: DeviceSlice) {
        let key = slice.as_ptr() as usize;
        let pos = self.live.iter().position(|&(p, _)| p == key).expect("foreign slice");
        let (_, bytes) = self.live.remove(pos);
        assert_eq!(bytes, slice.len());
        self.used -= bytes;
    }
}

#[test]
fn chunk_scratch_oom_releases_partials_and_falls_back_to_serial() {
    let mut full = BudgetDevice::new(usize::MAX / 2);
    let chunk = ChunkScratch::try_alloc_with(8, true, &mut full).expect("generous budget fits");
    let chunk_bytes = chunk.bytes();
    assert_eq!(chunk_bytes, full.used);
    // Synthetic pointers are not CUDA allocations; skip ChunkScratch::drop.
    std::mem::forget(chunk);

    for budget in [0, chunk_bytes / 2, chunk_bytes - 1] {
        let mut constrained = BudgetDevice::new(budget);
        let chunk: Option<ChunkScratch> = ChunkScratch::try_alloc_with(8, true, &mut constrained);
        assert!(chunk.is_none(), "budget {budget}");
        assert_eq!(constrained.used, 0, "budget {budget}");
        assert!(constrained.live.is_empty(), "budget {budget}");
        if budget >= 4096 {
            // The rolled-back budget stays available to the serial fallback.
            let serial = constrained.alloc_f32(1024).expect("serial path fits");
            assert_eq!(serial.len(), 4096);
            constrained.free(serial);
            assert_eq!(constrained.used, 0);
        }
    }
}
