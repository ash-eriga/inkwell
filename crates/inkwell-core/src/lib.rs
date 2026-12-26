//! Inkwell core: everything the rest of the engine shares and nothing it
//! schedules. Model configs, dtypes, errors, tensor descriptors and the
//! unified debug flags live here; kernels, KV, paging and driving live in
//! the crates above this one in the dependency spine.

mod config;
mod debug;
mod dtypes;
mod error;
pub mod official_sampling;
pub mod runtime_config;
mod tensor;

pub use config::{
    InklingConfig, ModelKind, Qwen4Config, inkling_kv_bytes, inkling_kv_bytes_k8v4, inkling_swa_cap,
};
pub use debug::DebugFlags;
pub use dtypes::{DType, Exl3K, KvFormat};
pub use error::{ConfigError, Error, Result};
pub use tensor::TensorDesc;
