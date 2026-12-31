//! Put the CUDA runtime rpath on the final binary, not only the dependency,
//! and stamp it with the commit and whether its sources were modified.

/// Everything that can change the binary. Docs, `eval/` and `scripts/` cannot,
/// so editing them must not cost a relink or mark the build dirty.
const BUILD_INPUTS: &[&str] = &["crates", "inkwell-cli", "Cargo.toml", "Cargo.lock", ".cargo", ":(exclude,glob)**/*.md"];

#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
fn main() {
    let git = |args: &[&str]| {
        let result = std::process::Command::new("git").args(args).output().ok()?;
        result.status.success().then(|| String::from_utf8_lossy(&result.stdout).trim().to_owned())
    };
    println!("cargo:rerun-if-changed=build.rs");
    // Not "index": `git add` and even `git status` rewrite it.
    for name in ["HEAD", "packed-refs"] {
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
    let root = git(&["rev-parse", "--show-toplevel"]);
    let on_inputs = |command: &[&str]| {
        let args = [&["-C", root.as_deref()?][..], command, &["--"], BUILD_INPUTS].concat();
        git(&args)
    };
    if let Some(root) = &root {
        if let Some(files) = on_inputs(&["ls-files", "-z"]) {
            for file in files.split('\0').filter(|file| !file.is_empty()) {
                println!("cargo:rerun-if-changed={root}/{file}");
            }
        }
    }
    let commit = git(&["rev-parse", "--verify", "HEAD"])
        .and_then(|sha| sha.get(..12).map(str::to_owned));
    let dirty = on_inputs(&["status", "--porcelain"]).map_or("unknown", |status| {
        if status.is_empty() { "0" } else { "1" }
    });
    println!("cargo:rustc-env=INKWELL_BUILD_COMMIT={}", commit.as_deref().unwrap_or("unknown"));
    println!("cargo:rustc-env=INKWELL_BUILD_DIRTY={dirty}");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        let lib = std::env::var("DEP_INKWELL_CUDA_LIB_DIR").expect("CUDA crate supplies toolkit lib directory");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib:{lib}");
    }
}
