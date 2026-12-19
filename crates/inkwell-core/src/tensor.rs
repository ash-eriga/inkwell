//! Tensor descriptors: the shape/format rows the loader and the engine share.
//! The pager's VRAM budget table and the st shard map both speak in these.

use crate::dtypes::DType;

/// One weight (or state) tensor: name, shape, element format.
///
/// Shapes are the logical row-major extents; packed formats (EXL3) store
/// fewer bytes than `shape.product() * dtype.size()` and the loader computes
/// the packed extent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDesc {
    /// checkpoint tensor name (`ExLlamaV3` / safetensors spelling)
    pub name: String,
    /// row-major extents
    pub shape: Vec<u32>,
    /// stored element format
    pub dtype: DType,
}

impl TensorDesc {
    /// Number of logical elements; saturates instead of overflowing.
    #[must_use]
    pub fn numel(&self) -> u64 {
        self.shape
            .iter()
            .fold(1u64, |acc, &d| acc.saturating_mul(u64::from(d)))
    }

    /// Unpacked byte size (`numel * dtype.size`).
    #[must_use]
    pub fn byte_size(&self) -> u64 {
        self.numel().saturating_mul(u64::from(self.dtype.size()))
    }
}

impl DType {
    /// Bytes per element of the unpacked form; 0 for packed formats where the
    /// size depends on the trellis rate.
    #[must_use]
    pub fn size(self) -> u32 {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::E4M3 => 1,
            // Packed formats: byte size depends on the packed extent.
            DType::Q8_0 | DType::Exl3(_) => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desc_sizes() {
        let d = TensorDesc {
            name: "blk.0.attn_q".to_owned(),
            shape: vec![2304, 3072],
            dtype: DType::F32,
        };
        assert_eq!(d.numel(), 7_077_888);
        assert_eq!(d.byte_size(), 28_311_552);
        let packed = TensorDesc {
            name: "blk.3.mlp.exl3".to_owned(),
            shape: vec![1152, 2304],
            dtype: DType::Exl3(crate::Exl3K::K2),
        };
        assert_eq!(packed.numel(), 2_654_208);
    }
}
