//! Put the CUDA runtime rpath on the final binary, not only the dependency.

#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
fn main() {
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        let lib = std::env::var("DEP_INKWELL_CUDA_LIB_DIR").expect("CUDA crate supplies toolkit lib directory");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");
    }
}
