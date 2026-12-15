//! Safetensors loader for Inkwell V0.2: zero-copy `mmap` shards, a parallel
//! header index, the fused one-walk EXL3 tensor classification, and the
//! host-side `mul1` row decoder for the Qwen4 Engram/PLE ngram table.

use std::collections::HashMap;
use std::path::PathBuf;

use memmap2::Mmap;
use inkwell_core::Exl3K;

mod classify;
mod model;
mod shard;
mod trellis;

pub use trellis::{decode_ngram_row, exl3_k, mul1_codebook, mul1_value};

/// Element type of a stored tensor, in safetensors spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StDType {
    /// IEEE binary32
    F32,
    /// IEEE binary16
    F16,
    /// brain float 16
    Bf16,
    /// float8 E4M3
    E4M3,
    /// signed 64-bit
    I64,
    /// signed 32-bit
    I32,
    /// signed 16-bit (trellis)
    I16,
    /// signed 8-bit
    I8,
    /// unsigned 8-bit
    U8,
    /// IEEE binary64
    F64,
}

impl StDType {
    /// Parse a safetensors dtype keyword from raw header bytes.
    #[must_use]
    pub fn from_keyword(kw: &[u8]) -> Option<Self> {
        Some(match kw {
            b"F32" => Self::F32,
            b"F16" => Self::F16,
            b"BF16" => Self::Bf16,
            b"F8_E4M3" => Self::E4M3,
            b"I64" => Self::I64,
            b"I32" => Self::I32,
            b"I16" => Self::I16,
            b"I8" => Self::I8,
            b"U8" => Self::U8,
            b"F64" => Self::F64,
            _ => return None,
        })
    }

    /// Bytes per element.
    #[must_use]
    pub fn size(self) -> u64 {
        match self {
            StDType::F64 | StDType::I64 => 8,
            StDType::F32 | StDType::I32 => 4,
            StDType::F16 | StDType::Bf16 | StDType::I16 => 2,
            StDType::E4M3 | StDType::I8 | StDType::U8 => 1,
        }
    }
}

/// One tensor of one shard, resolved against the mapped file.
#[derive(Debug, Clone)]
pub struct TensorEntry {
    /// checkpoint tensor name
    pub name: Box<str>,
    /// stored element format
    pub dtype: StDType,
    /// row-major extents
    pub shape: Vec<u32>,
    /// byte offset from the start of the shard's data block
    pub offset: u64,
    /// stored byte length
    pub len: u64,
    /// index into [`ModelDir::shard_paths`]
    pub shard: u32,
}

impl TensorEntry {
    /// Logical element count; saturates instead of overflowing.
    #[must_use]
    pub fn numel(&self) -> u64 {
        self.shape
            .iter()
            .fold(1u64, |acc, &d| acc.saturating_mul(u64::from(d)))
    }
}


/// One shard file mapped read-only.
#[derive(Debug)]
pub struct Shard {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    file: std::fs::File,
    /// shard file path
    pub path: PathBuf,
    mmap: Mmap,
    /// byte offset where tensor data starts (after the JSON header)
    data_start: u64,
}

/// A loaded model directory: every `*.safetensors` file mapped and indexed.
#[derive(Debug)]
pub struct ModelDir {
    shards: Vec<Shard>,
    /// name hashes parallel to `tensors` (sort key + binary search)
    hashes: Vec<u64>,
/// all tensors of all shards, sorted by name (duplicates keep the last  shard, so `rexl3-*` quantized copies shadow `model-*` plain copies)
    tensors: Vec<TensorEntry>,
    /// merged `__metadata__` of all shards (last writer wins)
    pub metadata: HashMap<String, String>,
    /// EXL3 tensor groups from the one classification walk
    pub exl3: Vec<Exl3Tensor>,
    /// routed-expert descriptors, `experts.layer.expert` order
    pub experts: Vec<ExpertDesc>,
    /// the Engram/PLE ngram table, when the model ships one
    pub ngram: Option<NgramTable>,
}

/// One EXL3 tensor group: a trellis plus its scale vectors.
#[derive(Debug, Clone)]
pub struct Exl3Tensor {
    /// tensor name without the piece suffix (`.trellis` etc.)
    pub base: Box<str>,
    /// trellis bit rate
    pub k: Exl3K,
    /// logical row count (`trellis.shape[0] * 16`)
    pub rows: u32,
    /// logical column count (`trellis.shape[1] * 16`)
    pub cols: u32,
    /// global id of the `.trellis` tensor
    pub trellis: u32,
    /// global id of the `.suh` row scales, when stored
    pub suh: Option<u32>,
    /// global id of the `.svh` column scales, when stored
    pub svh: Option<u32>,
}

/// One routed expert of one layer: the three `EXL3` pieces the `MoE` draws.
#[derive(Debug, Clone)]
pub struct ExpertDesc {
    /// layer index
    pub layer: u32,
    /// expert index within the layer
    pub expert: u32,
    /// `gate_proj` group
    pub gate: Exl3Tensor,
    /// `up_proj` group
    pub up: Exl3Tensor,
    /// `down_proj` group
    pub down: Exl3Tensor,
}

/// The Engram/PLE ngram table: per-row EXL3 rings across many shards.
#[derive(Debug, Clone)]
pub struct NgramTable {
    /// bits per weight (`K` from the shard metadata)
    pub k: u32,
    /// weights per ring row (`row_dim`)
    pub row_dim: u32,
    /// total ring rows across all shards (`rows`)
    pub rows: u64,
    /// ring rows per shard (`shard_rows`)
    pub shard_rows: u32,
    /// global ids of the `shard_N.trellis` tensors, in shard order
    pub shards: Vec<u32>,
    /// global id of the per-head bias vector (`[heads, row_dim]` F16)
    pub head_bias: Option<u32>,
    /// global id of the per-head row offsets (`[heads]` I64)
    pub head_offsets: Option<u32>,
    /// global id of the per-head vocab sizes (`[heads]` I64)
    pub head_vocab_sizes: Option<u32>,
}

/// `FxHasher` digest of a tensor name — the sort/search key.
#[must_use]
fn name_hash(name: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = rustc_hash::FxHasher::default();
    name.hash(&mut h);
    h.finish()
}

/// A parsed shard header: tensors plus optional metadata.
struct ParsedShard {
    metadata: HashMap<String, String>,
    tensors: Vec<(String, ParsedTensor)>,
}

struct ParsedTensor {
    dtype: StDType,
    shape: Vec<u32>,
    offset: u64,
    len: u64,
}

#[cfg(test)]
mod tests;
