//! The binary's build script: one job, give the linked CUDA runtime an rpath.
//!
//! `inkwell-cuda`'s build script emits `cargo:rustc-link-arg=-Wl,-rpath,...`,
//! but a dependency's link args never reach this binary's final link, so a
//! freshly built `target/release/inkwell` failed to load with
//! `libcudart.so.12: cannot open shared object file` unless the caller set
//! `LD_LIBRARY_PATH`. Emitting the rpath here puts it where it sticks.
//! The discovery mirrors `inkwell-cuda/build.rs`: `CUDA_HOME`, else the
//! toolkit the workspace pins.

use std::path::PathBuf;

/// Toolkit the workspace builds against when `CUDA_HOME` is unset
/// (mirrors `inkwell-cuda/build.rs`).
const DEFAULT_CUDA_HOME: &str = "/home/ash/lfm-gtx1060-bench/cuda-12.6";

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let cuda_home = std::env::var_os("CUDA_HOME")
        .map_or_else(|| PathBuf::from(DEFAULT_CUDA_HOME), PathBuf::from);
    let cuda_lib = cuda_home.join("targets/x86_64-linux/lib");
    if cuda_lib.join("libcudart.so").exists() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib.display());
    }
}
