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
use super::compile::{parse_arches, parse_nvcc_version, validate_arches_for_cuda};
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
fn nvcc_gencode_emits_sass_for_each_arch_and_single_highest_ptx() {
    let single = parse_arches("sm_61").unwrap();
    assert_eq!(
        gencode_flags(&single),
        [
            "-gencode", "arch=compute_61,code=sm_61",
            "-gencode", "arch=compute_61,code=compute_61",
        ]
    );
    let multi = parse_arches("sm_61,sm_75,sm_86,sm_89").unwrap();
    assert_eq!(
        gencode_flags(&multi),
        [
            "-gencode", "arch=compute_61,code=sm_61",
            "-gencode", "arch=compute_75,code=sm_75",
            "-gencode", "arch=compute_86,code=sm_86",
            "-gencode", "arch=compute_89,code=sm_89",
            "-gencode", "arch=compute_89,code=compute_89",
        ]
    );
    let unsorted = parse_arches("sm_120,sm_89,sm_61").unwrap();
    assert_eq!(
        gencode_flags(&unsorted),
        [
            "-gencode", "arch=compute_120,code=sm_120",
            "-gencode", "arch=compute_89,code=sm_89",
            "-gencode", "arch=compute_61,code=sm_61",
            "-gencode", "arch=compute_120,code=compute_120",
        ]
    );
}

#[test]
fn nvcc_version_parser_and_arch_gate_work() {
    assert_eq!(
        parse_nvcc_version("Cuda compilation tools, release 12.6, V12.6.77\n"),
        Some((12, 6))
    );
    assert_eq!(
        parse_nvcc_version("Cuda compilation tools, release 12.8.1, V12.8.1\n"),
        Some((12, 8))
    );
    assert_eq!(parse_nvcc_version("no version here"), None);
    assert!(validate_arches_for_cuda(&parse_arches("sm_61,sm_75,sm_80,sm_86,sm_89,sm_90").unwrap(), (12, 6)).is_ok());
    let err = validate_arches_for_cuda(&parse_arches("sm_61,sm_120").unwrap(), (12, 6)).unwrap_err();
    assert!(err.contains("sm_120") && err.contains("12.8") && err.contains("12.6"), "{err}");
    assert!(validate_arches_for_cuda(&parse_arches("sm_120").unwrap(), (12, 8)).is_ok());
    let err = validate_arches_for_cuda(&parse_arches("sm_100").unwrap(), (12, 6)).unwrap_err();
    assert!(err.contains("sm_100") && err.contains("12.8") && err.contains("12.6"), "{err}");
    assert!(validate_arches_for_cuda(&parse_arches("sm_100").unwrap(), (12, 8)).is_ok());
    assert!(validate_arches_for_cuda(&parse_arches("sm_90").unwrap(), (11, 8)).is_ok());
    assert!(validate_arches_for_cuda(&parse_arches("sm_90").unwrap(), (11, 7)).is_err());
    assert!(validate_arches_for_cuda(&parse_arches("sm_89").unwrap(), (11, 7)).is_err());
    assert!(validate_arches_for_cuda(&parse_arches("sm_86").unwrap(), (11, 0)).is_err());
    assert!(validate_arches_for_cuda(&parse_arches("sm_80").unwrap(), (10, 2)).is_err());
    assert!(validate_arches_for_cuda(&parse_arches("sm_75").unwrap(), (9, 2)).is_err());
    assert!(validate_arches_for_cuda(&parse_arches("sm_61").unwrap(), (9, 0)).is_ok());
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

#[test]
fn host_compiler_identity_follows_the_wrapped_compiler_not_path_order() {
    let root = env::temp_dir().join(format!("inkwell-host-cxx-test-{}", std::process::id()));
    fs::create_dir_all(&root).expect("create fixture");
    let backend = root.join("cc1plus");
    let gxx = root.join("g++");
    let executable = |path: &Path, text: &str| {
        fs::write(path, text).expect("write fixture");
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).expect("make fixture executable");
    };
    executable(&backend, "one");
    executable(&gxx, &format!("#!/bin/sh\ncase \"$1\" in\n--version) echo 'g++ 13';;\n*) echo '{}';;\nesac\n", backend.display()));
    let before = super::host_compiler_identity(&gxx);
    assert_eq!(before, super::host_compiler_identity(&gxx));
    assert!(!super::NVCC_ENV.contains(&"PATH"), "a PATH edit alone must not change the nvcc key");
    executable(&backend, "another compiler behind the same wrapper");
    assert_ne!(before, super::host_compiler_identity(&gxx));
    fs::remove_dir_all(root).expect("remove fixture");
}

#[test]
fn nopless_reruns_for_every_generator_input_and_never_caches_failure() {
    let root = env::temp_dir().join(format!("inkwell-nopless-test-{}", std::process::id()));
    let (cache, ch2, cuasm) = (root.join("cache"), root.join("ch2"), root.join("cuasm"));
    for dir in [&cache, &ch2, &cuasm] {
        fs::create_dir_all(dir).expect("create fixture");
    }
    let git = |args: &[&str]| {
        let output = std::process::Command::new("git").arg("-C").arg(&cuasm)
            .args(["-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false"]).args(args).output().expect("run git");
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    };
    fs::write(cuasm.join("parser.py"), "pinned").expect("assembler fixture");
    git(&["init", "-q"]);
    git(&["add", "."]);
    git(&["commit", "-qm", "pin"]);
    fs::write(ch2.join("build_nopless.py"), "main").expect("generator fixture");
    fs::write(ch2.join("helper.py"), "helper").expect("helper fixture");
    let obj = root.join("kernels.o");
    fs::write(&obj, "object").expect("object fixture");
    let (count, fail, python) = (root.join("runs"), root.join("fail"), root.join("python"));
    fs::write(&python, format!(
        "#!/bin/sh\nprintf x >> '{}'\nif [ -e '{}' ]; then echo broken; exit 2; fi\nprintf cubin > \"$3\"\n",
        count.display(), fail.display(),
    )).expect("interpreter fixture");
    fs::set_permissions(&python, fs::Permissions::from_mode(0o700)).expect("make fixture executable");
    let run = |payload: &str| {
        let key = super::nopless::key(&ch2, &obj, &cuasm, &python, 0);
        assert!(key.is_some());
        let result = super::nopless::generate(&cache, key, &python, &ch2, &obj, "cuda".as_ref(), &root.join(payload));
        (fs::read(&count).expect("run count").len(), result)
    };
    fs::write(&fail, "").expect("make the generator fail");
    assert_eq!(run("a"), (1, Err("broken".to_owned())));
    fs::remove_file(&fail).expect("repair the generator");
    assert_eq!(run("a"), (2, Ok(())), "a failure is retried");
    assert_eq!(run("b"), (2, Ok(())), "another checkout reuses the payload");
    assert_eq!(fs::read(root.join("b")).expect("payload"), b"cubin");
    for (runs, changed) in [ch2.join("helper.py"), obj.clone(), cuasm.join("parser.py")].iter().enumerate() {
        fs::write(changed, "changed").expect("change one input");
        assert_eq!(run("a"), (runs + 3, Ok(())), "{} must rerun the generator", changed.display());
    }
    fs::remove_dir_all(root).expect("remove fixture");
}

#[test]
fn replacing_a_payload_never_changes_the_linked_cache_entry() {
    let root = env::temp_dir().join(format!("inkwell-replace-test-{}", std::process::id()));
    fs::create_dir_all(&root).expect("create fixture");
    let (artifact, payload) = (root.join("artifact"), root.join("ch2nopless.payload"));
    fs::write(&artifact, "cubin").expect("cache entry");
    assert!(super::cache::materialize(&artifact, &payload));
    // An interrupted build can leave a staged link behind too.
    fs::hard_link(&artifact, payload.with_extension("replace-tmp")).expect("leftover link");
    super::cache::replace(&payload, b"");
    assert_eq!(fs::read(&payload).expect("payload"), b"");
    assert_eq!(fs::read(&artifact).expect("cache entry"), b"cubin");
    fs::remove_dir_all(root).expect("remove fixture");
}

#[test]
fn every_search_variable_changes_the_compiler_key() {
    use super::compile::{SEARCH_ENV, env_identity};
    let key = |set: Option<(&str, &str)>| {
        let identity = env_identity(SEARCH_ENV, |name| set.filter(|(n, _)| *n == name).map(|(_, value)| value.into()));
        fingerprint(&[], &[&identity], 0).expect("hash environment")
    };
    let mut keys = std::collections::HashSet::from([key(None)]);
    assert!(SEARCH_ENV.contains(&"CPATH"));
    for name in SEARCH_ENV {
        for value in ["", "/a", "/b"] {
            assert!(keys.insert(key(Some((name, value)))), "{name}={value:?} must change the key");
        }
    }
}

#[test]
fn nvcc_jobs_never_share_an_output() {
    let outputs = super::NVCC_JOBS.iter().map(|job| job.2).collect::<std::collections::HashSet<_>>();
    assert_eq!(outputs.len(), super::NVCC_JOBS.len());
}

#[cfg(target_os = "linux")]
#[test]
fn jobserver_falls_back_to_inherited_slot_and_returns_tokens() {
    use super::{AtomicUsize, Ordering};
    use super::cubin::{Jobserver, parallel_with_jobserver};

    const F_GETFL: i32 = 3;
    const POLLIN: i16 = 0x1;

    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }

    extern "C" {
        fn pipe(fds: *mut i32) -> i32;
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
        fn write(fd: i32, buf: *const std::ffi::c_void, count: usize) -> isize;
        fn read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
        fn close(fd: i32) -> i32;
    }

    struct BoundedBarrier {
        state: std::sync::Mutex<usize>,
        cvar: std::sync::Condvar,
        target: usize,
    }
    impl BoundedBarrier {
        fn new(target: usize) -> Self {
            Self { state: std::sync::Mutex::new(0), cvar: std::sync::Condvar::new(), target }
        }
        fn wait(&self, timeout: std::time::Duration) -> bool {
            let deadline = std::time::Instant::now() + timeout;
            let mut arrived = self.state.lock().unwrap_or_else(|e| e.into_inner());
            *arrived += 1;
            if *arrived >= self.target {
                self.cvar.notify_all();
                return true;
            }
            while *arrived < self.target {
                let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
                    return false;
                };
                let (next, _) = self.cvar.wait_timeout(arrived, remaining).unwrap_or_else(|e| e.into_inner());
                arrived = next;
            }
            true
        }
    }

    struct Pipe([i32; 2]);
    impl Pipe {
        fn new() -> Self {
            let mut fds = [0i32; 2];
            assert_eq!(unsafe { pipe(fds.as_mut_ptr()) }, 0);
            Self(fds)
        }
        fn makeflags(&self) -> String {
            format!("-j --jobserver-auth={},{}", self.0[0], self.0[1])
        }
        fn flags(&self) -> (i32, i32) {
            unsafe { (fcntl(self.0[0], F_GETFL), fcntl(self.0[1], F_GETFL)) }
        }
        fn put(&self, bytes: &[u8]) {
            assert_eq!(unsafe { write(self.0[1], bytes.as_ptr().cast(), bytes.len()) }, bytes.len() as isize);
        }
        fn take_within(&self, timeout_ms: i32) -> u8 {
            let mut pfd = PollFd { fd: self.0[0], events: POLLIN, revents: 0 };
            let rc = unsafe { poll(&mut pfd, 1, timeout_ms) };
            assert!(rc > 0 && (pfd.revents & POLLIN) != 0, "expected token byte in pipe");
            let mut byte = 0u8;
            assert_eq!(unsafe { read(self.0[0], (&mut byte as *mut u8).cast(), 1) }, 1);
            byte
        }
        fn drain_available(&self, client: &Jobserver) -> usize {
            let mut count = 0;
            let mut held = Vec::new();
            while let Some(tok) = client.try_acquire() {
                count += 1;
                held.push(tok);
            }
            drop(held);
            count
        }
    }
    impl Drop for Pipe {
        fn drop(&mut self) {
            unsafe {
                close(self.0[0]);
                close(self.0[1]);
            }
        }
    }

    // Case 1: all other tokens are occupied (empty pipe). Must progress serially on the inherited slot.
    let p = Pipe::new();
    let orig_flags = p.flags();
    let client = Jobserver::from_makeflags(&p.makeflags()).expect("valid jobserver pipe");
    let (running, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let runs = [const { AtomicUsize::new(0) }; 4];
    parallel_with_jobserver(&runs, 4, Some(&client), |run| {
        peak.fetch_max(running.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(5));
        run.fetch_add(1, Ordering::SeqCst);
        running.fetch_sub(1, Ordering::SeqCst);
    });
    assert!(runs.iter().all(|r| r.load(Ordering::SeqCst) == 1));
    assert_eq!(peak.load(Ordering::SeqCst), 1, "must stay serial when no extra tokens are free");
    assert_eq!(p.flags(), orig_flags);

    // Case 2: 1 extra token free (plus 1 inherited slot => exactly 2 workers even with max_workers=4).
    p.put(b"t");
    let (running2, peak2, entered2) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let barrier2 = BoundedBarrier::new(2);
    let runs2 = [const { AtomicUsize::new(0) }; 8];
    parallel_with_jobserver(&runs2, 4, Some(&client), |run| {
        let now = running2.fetch_add(1, Ordering::SeqCst) + 1;
        peak2.fetch_max(now, Ordering::SeqCst);
        if entered2.fetch_add(1, Ordering::SeqCst) < 2 {
            assert!(barrier2.wait(std::time::Duration::from_secs(2)), "expected 2 concurrent workers");
        }
        run.fetch_add(1, Ordering::SeqCst);
        running2.fetch_sub(1, Ordering::SeqCst);
    });
    assert!(runs2.iter().all(|r| r.load(Ordering::SeqCst) == 1));
    assert_eq!(peak2.load(Ordering::SeqCst), 2, "must run with inherited slot + 1 token");
    assert_eq!(p.drain_available(&client), 1, "acquired token must be returned after completion");
    assert_eq!(p.take_within(1000), b't', "exact token byte must be preserved");
    assert_eq!(p.flags(), orig_flags);

    // Case 3: token must still be returned if a job panics.
    p.put(b"p");
    let panicked = std::panic::catch_unwind(|| {
        parallel_with_jobserver(&[1, 2, 3, 4], 4, Some(&client), |&job| {
            assert_ne!(job, 2, "simulated nvcc failure");
        });
    });
    assert!(panicked.is_err());
    assert_eq!(p.drain_available(&client), 1, "acquired token must be returned on panic");
    assert_eq!(p.take_within(1000), b'p');

    // Case 4: no jobserver falls back to serial inherited slot even with max_workers=4.
    let (running4, peak4) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let runs4 = [const { AtomicUsize::new(0) }; 3];
    parallel_with_jobserver(&runs4, 4, None, |run| {
        peak4.fetch_max(running4.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
        run.fetch_add(1, Ordering::SeqCst);
        running4.fetch_sub(1, Ordering::SeqCst);
    });
    assert!(runs4.iter().all(|r| r.load(Ordering::SeqCst) == 1));
    assert_eq!(peak4.load(Ordering::SeqCst), 1);

    // Case 5: disabled / malformed makeflags return None.
    assert!(Jobserver::from_makeflags("").is_none());
    assert!(Jobserver::from_makeflags("-j --jobserver-auth=-1,-1").is_none());
    assert!(Jobserver::from_makeflags("--jobserver-auth=3,4 --jobserver-auth=-1,-1").is_none());
}

#[cfg(target_os = "linux")]
#[test]
fn jobserver_competing_readers_never_mutate_pipe_flags() {
    use super::cubin::Jobserver;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const F_GETFL: i32 = 3;
    const O_NONBLOCK: i32 = 0o4000;
    const POLLIN: i16 = 0x1;

    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }

    extern "C" {
        fn pipe(fds: *mut i32) -> i32;
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
        fn write(fd: i32, buf: *const std::ffi::c_void, count: usize) -> isize;
        fn read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
        fn close(fd: i32) -> i32;
    }

    let mut fds = [0i32; 2];
    assert_eq!(unsafe { pipe(fds.as_mut_ptr()) }, 0);
    let orig_r = unsafe { fcntl(fds[0], F_GETFL) };
    let orig_w = unsafe { fcntl(fds[1], F_GETFL) };
    assert_eq!(orig_r & O_NONBLOCK, 0, "fixture pipe must start blocking");
    assert_eq!(unsafe { write(fds[1], b"z".as_ptr().cast(), 1) }, 1);

    let makeflags = format!("-j --jobserver-auth={},{}", fds[0], fds[1]);
    let reader_a = Jobserver::from_makeflags(&makeflags).expect("reader A");
    let reader_b = Jobserver::from_makeflags(&makeflags).expect("reader B");
    let stop = AtomicBool::new(false);
    let flag_changed = AtomicBool::new(false);
    let total_acquired = AtomicUsize::new(0);

    std::thread::scope(|scope| {
        let watcher = scope.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                let r = unsafe { fcntl(fds[0], F_GETFL) };
                let w = unsafe { fcntl(fds[1], F_GETFL) };
                if r != orig_r || w != orig_w {
                    flag_changed.store(true, Ordering::Relaxed);
                }
                std::thread::yield_now();
            }
        });
        let r1 = scope.spawn(|| {
            for _ in 0..40 {
                if let Some(_tok) = reader_a.try_acquire() {
                    total_acquired.fetch_add(1, Ordering::Relaxed);
                    std::thread::yield_now();
                }
            }
        });
        let r2 = scope.spawn(|| {
            for _ in 0..40 {
                if let Some(_tok) = reader_b.try_acquire() {
                    total_acquired.fetch_add(1, Ordering::Relaxed);
                    std::thread::yield_now();
                }
            }
        });
        r1.join().expect("reader A");
        r2.join().expect("reader B");
        stop.store(true, Ordering::Relaxed);
        watcher.join().expect("flag watcher");
    });

    assert!(!flag_changed.load(Ordering::Relaxed), "pipe F_GETFL flags must never change");
    assert_eq!(unsafe { fcntl(fds[0], F_GETFL) }, orig_r);
    assert_eq!(unsafe { fcntl(fds[1], F_GETFL) }, orig_w);
    assert!(total_acquired.load(Ordering::Relaxed) >= 1, "at least one reader must acquire the token");

    let mut pfd = PollFd { fd: fds[0], events: POLLIN, revents: 0 };
    let rc = unsafe { poll(&mut pfd, 1, 1000) };
    assert!(rc > 0 && (pfd.revents & POLLIN) != 0, "competing readers must not leak the token");
    let mut byte = 0u8;
    assert_eq!(unsafe { read(fds[0], (&mut byte as *mut u8).cast(), 1) }, 1);
    assert_eq!(byte, b'z', "exact token byte must remain in pipe");
    unsafe {
        close(fds[0]);
        close(fds[1]);
    }
}
