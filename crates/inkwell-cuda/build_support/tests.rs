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
use super::compile::parse_arches;
use super::cubin::gencode_flags;
use std::os::unix::fs::PermissionsExt;

#[test]
fn cuda_arch_parses_single_and_comma_lists() {
    assert_eq!(parse_arches("sm_61").unwrap(), ["sm_61"]);
    assert_eq!(parse_arches(" sm_61 , sm_75 ").unwrap(), ["sm_61", "sm_75"]);
    assert_eq!(parse_arches("sm_86,sm_61,sm_86").unwrap(), ["sm_86", "sm_61"]);
    for invalid in ["", "61", "sm_", "sm_abc", "sm_61,", "compute_61", "sm_61,sm_xx"] {
        assert!(parse_arches(invalid).is_err(), "{invalid:?} must be rejected");
    }
}

#[test]
fn nvcc_gencode_emits_sass_and_ptx_for_each_arch() {
    let arches = parse_arches("sm_61,sm_75").unwrap();
    assert_eq!(
        gencode_flags(&arches),
        [
            "-gencode", "arch=compute_61,code=sm_61",
            "-gencode", "arch=compute_61,code=compute_61",
            "-gencode", "arch=compute_75,code=sm_75",
            "-gencode", "arch=compute_75,code=compute_75",
        ]
    );
}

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
    let arches = parse_arches("sm_61").unwrap();
    let run = |gxx: &Path, mode: &str| {
        nvcc_compile(&root, &nvcc, gxx, &src, mode, &obj, &[], fingerprint(&[&nvcc, gxx], &[], 0), &arches);
        fs::metadata(&count).expect("compilation count").len()
    };
    assert_eq!(run(&gxx_a, "-c"), 1);
    assert_eq!(run(&gxx_a, "-c"), 1);
    fs::write(&inner, "456").expect("modify only the transitive header");
    fs::File::options().write(true).open(&inner).expect("open header").set_modified(modified).expect("restore mtime");
    assert_eq!(mtime(&inner), Some(modified));
    assert_eq!(run(&gxx_a, "-c"), 2);
    assert_eq!(run(&gxx_b, "-c"), 3);
    assert_eq!(run(&gxx_b, "-fatbin"), 4);
    let other_obj = root.join("other.o");
    let run_other = || nvcc_compile(&root, &nvcc, &gxx_b, &other, "-c", &other_obj, &[], fingerprint(&[&nvcc, &gxx_b], &[], 0), &arches);
    run_other();
    let bytes = fs::read(&other_obj).expect("artifact bytes");
    assert_eq!(bytes, b"artifact");
    fs::write(&src, "// changed TU").expect("change source");
    assert_eq!(run(&gxx_b, "-fatbin"), 6);
    fs::remove_file(&other_obj).expect("remove staged object only");
    run_other();
    assert_eq!(fs::metadata(&count).expect("compile count").len(), 6);
    assert_eq!(fs::read(&other_obj).expect("cached bytes"), bytes);
    fs::remove_dir_all(root).expect("remove fixture");
}

#[test]
fn checkouts_share_artifacts_only_for_identical_sources() {
    let base = env::temp_dir().join(format!("inkwell-shared-cache-test-{}", std::process::id()));
    let cache = base.join("cache");
    let count = base.join("compiled");
    let nvcc = base.join("nvcc");
    fs::create_dir_all(&cache).expect("create shared cache");
    fs::write(&nvcc, format!(
        "#!/bin/sh\nwhile [ \"$#\" -gt 0 ]; do\ncase \"$1\" in\n-o) shift; printf x >> '{}'; printf artifact > \"$1\"; exit;;\nesac\nshift\ndone\nexit 1\n",
        count.display(),
    )).expect("compiler fixture");
    fs::set_permissions(&nvcc, fs::Permissions::from_mode(0o700)).expect("make fixture executable");
    let tools = fingerprint(&[&nvcc], &[], 0);
    let arches = parse_arches("sm_61").unwrap();
    let checkout = |name: &str| {
        let root = base.join(name);
        fs::create_dir_all(root.join("cubin")).expect("cubin directory");
        fs::create_dir_all(root.join("kernels/include")).expect("include directory");
        fs::write(root.join("kernels/include/shared.h"), "123").expect("header fixture");
        fs::write(root.join("cubin/unit.cu"), "#include \"shared.h\"").expect("source fixture");
        root
    };
    let build = |root: &Path, src: &str| {
        let includes = [root.join("kernels/include")];
        nvcc_compile(&cache, &nvcc, &nvcc, &root.join(src), "-c", &root.join("unit.o"), &includes, tools, &arches);
        fs::metadata(&count).expect("compilation count").len()
    };
    let (a, b) = (checkout("a"), checkout("b"));
    assert_eq!(build(&a, "cubin/unit.cu"), 1);
    assert_eq!(build(&b, "cubin/unit.cu"), 1, "identical checkout reuses the artifact");
    fs::write(b.join("kernels/include/shared.h"), "456").expect("change a header in one checkout");
    assert_eq!(build(&b, "cubin/unit.cu"), 2, "a changed header recompiles");
    assert_eq!(build(&a, "cubin/unit.cu"), 2, "the other checkout keeps its artifact");
    fs::rename(a.join("cubin/unit.cu"), a.join("cubin/moved.cu")).expect("rename source");
    assert_eq!(build(&a, "cubin/moved.cu"), 3, "a renamed source recompiles");
    fs::remove_dir_all(base).expect("remove fixture");
}
