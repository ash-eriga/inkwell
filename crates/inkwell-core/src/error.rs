//! Errors shared by the workspace. Every crate maps its failures into
//! [`Error`] at its boundary so `inkwell-engine` and `inkwell-cli` handle one
//! error type; crate-specific detail rides in the variants.

use thiserror::Error;

/// A config that parsed but describes a model we refuse to run.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum ConfigError {
    /// a required metadata key is absent
    #[error("missing config key {0}")]
    MissingKey(String),
    /// a metadata key has an unexpected value type
    #[error("config key {0} has wrong type: expected {1}")]
    WrongType(String, &'static str),
    /// a config field parsed fine but its value is out of range
    #[error("invalid config: {0}")]
    Invalid(String),
}

/// The workspace-wide error.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum Error {
    /// a model config is missing, mistyped, or out of range
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// a CUDA call failed
    #[error("CUDA error {code} in {context}: {message}")]
    Cuda {
        /// the raw `cudaError_t` code
        code: i32,
        /// which call failed
        context: &'static str,
        /// `cudaGetErrorString` for the code
        message: String,
    },
    /// a loaded file does not match what the engine expects
    #[error("invalid model file: {0}")]
    Format(String),
    /// an argument the caller controls is out of range
    #[error("{0}")]
    Invalid(String),
    /// the caller cancelled the operation before completion
    #[error("operation cancelled")]
    Cancelled,
    /// the operation needs a GPU and none is usable
    #[error("{0}")]
    Unsupported(String),
    /// the host hit an I/O error
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Workspace-wide result alias.
pub type Result<T> = std::result::Result<T, Error>;
