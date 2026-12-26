#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub(super) use cuda::Direct;
#[cfg(feature = "cuda")]
pub(crate) use cuda::Lease;

#[cfg(not(feature = "cuda"))]
mod cpu;
#[cfg(not(feature = "cuda"))]
pub(super) use cpu::Direct;
