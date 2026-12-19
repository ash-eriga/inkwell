use inkwell_cuda::{DeviceSlice, GpuContext, PinnedRing, VramArena, sys};

pub(crate) struct TestDevice {
    pub gpu: GpuContext,
    pub arena: VramArena,
    ring: PinnedRing,
}

impl TestDevice {
    pub fn open() -> Self {
        Self {
            gpu: GpuContext::open(0).expect("native CUDA fixture"),
            arena: VramArena::with_capacity(0, 4 << 20).unwrap(),
            ring: PinnedRing::new(4 << 20, 2 << 20).unwrap(),
        }
    }

    pub fn upload(&mut self, bytes: &[u8]) -> DeviceSlice {
        let device = self.arena.alloc(bytes.len()).unwrap();
        let mut host = self.ring.alloc(bytes.len()).unwrap();
        host.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        let stream = &self.gpu.streams.compute;
        sys::memcpy_async(device.as_ptr().cast(), host.ptr().cast(), bytes.len(), sys::MEMCPY_H2D, stream.raw()).unwrap();
        stream.synchronize().unwrap();
        self.ring.reset();
        device
    }

    pub fn upload_f32(&mut self, values: &[f32]) -> DeviceSlice {
        self.upload(&values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
    }

    pub fn read_f32(&mut self, device: DeviceSlice) -> Vec<f32> {
        let host = self.ring.alloc(device.len()).unwrap();
        let stream = &self.gpu.streams.compute;
        sys::memcpy_async(host.ptr().cast(), device.as_const_ptr().cast(), device.len(), sys::MEMCPY_D2H, stream.raw()).unwrap();
        stream.synchronize().unwrap();
        let values = host.as_slice()[..device.len()].chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())).collect();
        self.ring.reset();
        values
    }
}
