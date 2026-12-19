use super::{env, fs, Path, fingerprint, nvcc_compile};

#[test]
fn new_cuda_source_has_a_watched_parent() {
    let root = env::temp_dir().join(format!("inkwell-cuda-dirs-{}", std::process::id()));
    let kernels = root.join("kernels");
    let qwen4 = kernels.join("qwen4");
    let cubin = root.join("cubin");
    let nested = cubin.join("arch/sm61");
    fs::create_dir_all(&qwen4).unwrap();
    fs::create_dir_all(&nested).unwrap();
    let watched: Vec<_> = super::collect_dirs(&kernels).into_iter().chain(super::collect_dirs(&cubin)).collect();
    assert_eq!(watched, [kernels, qwen4.clone(), cubin.clone(), cubin.join("arch"), nested.clone()]);
    for file in [qwen4.join("qwen4_topk.cu"), nested.join("new.cu")] {
        assert!(!file.exists());
        fs::write(&file, "").unwrap();
        assert!(watched.iter().any(|dir| Some(dir.as_path()) == file.parent()));
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn sdk_updates_at_the_same_path_change_the_clang_key() {
    let sdk = env::temp_dir().join(format!("inkwell-sdk-test-{}", std::process::id()));
    fs::create_dir_all(sdk.join("include")).expect("SDK fixture directory");
    let header = sdk.join("include/cuda.h");
    let version = sdk.join("version.json");
    fs::write(&header, "#define CUDA_VERSION 12060").expect("fixture header");
    fs::write(&version, "12.6.0").expect("fixture version");
    let key = || fingerprint(&[], &["sm_61"], super::cache::sdk_fingerprint(&sdk));
    let baseline = key();
    assert_eq!(baseline, key());
    fs::write(&version, "12.6.1").expect("same-path SDK update");
    let updated = key();
    assert_ne!(baseline, updated);
    fs::write(&header, "#define CUDA_VERSION 12070").expect("same-path header update");
    assert_ne!(updated, key());
    fs::remove_dir_all(sdk).expect("remove SDK fixture");
}
use super::cache::mtime;
use super::cubin::replace_mirror;
use std::os::unix::fs::PermissionsExt;

#[test]
fn host_cxx_resolves_executables_on_path_and_explicit_paths() {
    let root = env::temp_dir().join(format!("inkwell-cxx-test-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let compiler = root.join("g++");
    fs::write(&compiler, "").unwrap();
    assert!(super::resolve_host_cxx("g++".as_ref(), Some(root.as_os_str())).is_none());
    fs::set_permissions(&compiler, fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(super::resolve_host_cxx("g++".as_ref(), Some(root.as_os_str())), Some(compiler.clone()));
    assert_eq!(super::resolve_host_cxx(compiler.as_os_str(), None), Some(compiler));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn optional_artifact_invalidates_on_content_and_tool_path() {
    let root = env::temp_dir().join(format!("inkwell-nvcc-test-{}", std::process::id()));
    fs::create_dir(&root).expect("create fixture");
    let src = root.join("unit.cu");
    let other = root.join("other.cu");
    fs::write(&other, "// independent TU").expect("independent fixture");
    let outer = root.join("outer.h");
    let inner = root.join("inner.h");
    fs::write(&src, "#include \"outer.h\"").expect("source fixture");
    fs::write(&outer, "#include \"inner.h\"").expect("outer header fixture");
    fs::write(&inner, "123").expect("inner header fixture");
    let modified = mtime(&inner).expect("header mtime");
    let count = root.join("compiled");
    let script = format!(
        "#!/bin/sh\nwhile [ \"$#\" -gt 0 ]; do\ncase \"$1\" in\n-M) printf 'unit.o: %s %s %s\\n' '{}' '{}' '{}'; exit;;\n-o) shift; printf x >> '{}'; printf artifact > \"$1\"; exit;;\nesac\nshift\ndone\nexit 1\n",
        src.display(), outer.display(), inner.display(), count.display(),
    );
    let nvcc = root.join("nvcc");
    let gxx_a = root.join("gxx-a");
    let gxx_b = root.join("gxx-b");
    fs::write(&nvcc, script).expect("compiler fixture");
    fs::set_permissions(&nvcc, fs::Permissions::from_mode(0o700)).expect("make fixture executable");
    fs::write(&gxx_a, "identical host compiler").expect("host compiler fixture");
    fs::copy(&gxx_a, &gxx_b).expect("second host compiler fixture");
    let obj = root.join("unit.o");
    let run = |gxx: &Path, mode: &str| {
        nvcc_compile(&root, &nvcc, gxx, &src, mode, &obj, &[], fingerprint(&[&nvcc, gxx], &[], 0));
        fs::metadata(&count).expect("compilation count").len()
    };
    assert_eq!(run(&gxx_a, "-c"), 1);
    assert_eq!(run(&gxx_a, "-c"), 1);
    fs::write(&inner, "456").expect("modify only the transitive header");
    fs::File::options().write(true).open(&inner).expect("open header").set_modified(modified).expect("restore mtime");
    assert_eq!(mtime(&inner), Some(modified));
    assert_eq!(run(&gxx_a, "-c"), 2);
    assert_eq!(run(&gxx_b, "-c"), 3);
    assert_eq!(run(&gxx_b, "-cubin"), 4);
    let other_obj = root.join("other.o");
    let run_other = || nvcc_compile(&root, &nvcc, &gxx_b, &other, "-c", &other_obj, &[], fingerprint(&[&nvcc, &gxx_b], &[], 0));
    run_other();
    let bytes = fs::read(&other_obj).expect("artifact bytes");
    assert_eq!(bytes, b"artifact");
    fs::write(&src, "// changed TU").expect("change source");
    assert_eq!(run(&gxx_b, "-cubin"), 6);
    fs::remove_file(&other_obj).expect("remove staged object only");
    run_other();
    assert_eq!(fs::metadata(&count).expect("compile count").len(), 6);
    assert_eq!(fs::read(&other_obj).expect("cached bytes"), bytes);

    let mirror_src = root.join("headers");
    let mirror_dst = root.join("mirror");
    fs::create_dir(&mirror_src).expect("create header source");
    fs::write(mirror_src.join("removed.h"), "").expect("create obsolete header");
    replace_mirror(&mirror_src, &mirror_dst);
    assert!(mirror_dst.join("removed.h").is_file());
    fs::remove_file(mirror_src.join("removed.h")).expect("remove obsolete header");
    replace_mirror(&mirror_src, &mirror_dst);
    assert!(!mirror_dst.join("removed.h").exists());
    fs::remove_dir_all(root).expect("remove fixture");
}
