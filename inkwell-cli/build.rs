//! Put the CUDA runtime rpath on the final binary, not only the dependency.

#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
fn main() {
    let git = |args: &[&str]| {
        let result = std::process::Command::new("git").args(args).output().ok()?;
        result.status.success().then(|| String::from_utf8_lossy(&result.stdout).trim().to_owned())
    };
    println!("cargo:rerun-if-changed=build.rs");
    for name in ["HEAD", "index", "packed-refs"] {
        if let Some(path) = git(&["rev-parse", "--git-path", name]) {
            if std::path::Path::new(&path).exists() {
                println!("cargo:rerun-if-changed={path}");
            }
        }
    }
    if let Some(reference) = git(&["symbolic-ref", "-q", "HEAD"])
        .and_then(|reference| git(&["rev-parse", "--git-path", &reference]))
    {
        println!("cargo:rerun-if-changed={reference}");
    }
    if let Some(root) = git(&["rev-parse", "--show-toplevel"]) {
        if let Some(files) = git(&["-C", &root, "ls-files", "-z"]) {
            for file in files.split('\0').filter(|file| !file.is_empty()) {
                println!("cargo:rerun-if-changed={root}/{file}");
            }
        }
    }
    let commit = git(&["rev-parse", "--verify", "HEAD"])
        .and_then(|sha| sha.get(..12).map(str::to_owned));
    let dirty = git(&["status", "--porcelain"]).map_or("unknown", |status| {
        if status.is_empty() { "0" } else { "1" }
    });
    println!("cargo:rustc-env=INKWELL_BUILD_COMMIT={}", commit.as_deref().unwrap_or("unknown"));
    println!("cargo:rustc-env=INKWELL_BUILD_DIRTY={dirty}");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        let lib = std::env::var("DEP_INKWELL_CUDA_LIB_DIR").expect("CUDA crate supplies toolkit lib directory");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib:{lib}");
    }
}
