//! Safetensors loader: zero-copy mmap, `ExLlamaV3` `index.json` shard map, and
//! the fused one-walk EXL3 tensor classification (DESIGN §4). P0 ships the
//! surface; the parallel shard header index lands with the loader phase.

use inkwell_core::{Result, TensorDesc};

/// One safetensors shard already mapped read-only.
#[derive(Debug)]
pub struct Shard {
    /// shard file path
    pub path: std::path::PathBuf,
    /// tensors this shard holds, indexed once at open
    pub tensors: Vec<TensorDesc>,
}

/// The loaded model directory: shard map plus global metadata.
#[derive(Debug)]
pub struct ModelDir {
    /// all shards, in `index.json` weight-map order
    pub shards: Vec<Shard>,
    /// per-tensor byte offsets resolved across shards
    pub tensors: Vec<TensorDesc>,
}

impl ModelDir {
    /// Open a checkpoint directory. P0 placeholder.
    ///
    /// # Errors
    /// [`inkwell_core::Error::Unsupported`] until the loader phase lands.
    pub fn open(_dir: &std::path::Path) -> Result<Self> {
        Err(inkwell_core::Error::Unsupported(
            "safetensors loader lands with the P2 loader phase".to_owned(),
        ))
    }
}
