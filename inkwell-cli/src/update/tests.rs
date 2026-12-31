use std::fs;
use std::path::PathBuf;
use std::process::Command;
use super::verify::{validate_tag, sh_quote};
use super::install::{wrapper_script, refresh_wrapper_to};

    #[test]
    fn validate_tag_rejects_path_separators() {
        assert!(validate_tag("v0.1.0").is_ok());
        assert!(validate_tag("../v0.1.0").is_err());
        assert!(validate_tag("v0.1.0/evil").is_err());
        assert!(validate_tag("").is_err());
        assert!(validate_tag(".").is_err());
        assert!(validate_tag("..").is_err());
    }

    #[test]
    fn verifies_checksum_and_rejects_mismatch() {
        let base = std::env::temp_dir().join(format!("inkwell-sha-test-{}", std::process::id()));
        fs::create_dir(&base).expect("create fixture");
        let asset = base.join("asset");
        let sums = base.join("SHA256SUMS");
        fs::write(&asset, b"abc").expect("write asset");
        fs::write(&sums, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad *asset\n").expect("write checksum");
        assert!(super::verify_sha256(&asset, &sums, "asset").is_ok());
        fs::write(&asset, b"changed").expect("change asset");
        assert!(super::verify_sha256(&asset, &sums, "asset").unwrap_err().contains("mismatch"));
        assert!(super::verify_sha256(&asset, &sums, "missing").is_err());
        fs::remove_dir_all(base).expect("clean fixture");
    }

    #[cfg(unix)]
    #[test]
    fn rollback_ignores_symlinks_and_restores_current_on_wrapper_error() {
        let root = std::env::temp_dir().join(format!("inkwell-rollback-test-{}", std::process::id()));
        fs::create_dir(&root).expect("create fixture");
        for tag in ["v1", "v2"] {
            let dir = root.join("versions").join(tag);
            fs::create_dir_all(&dir).expect("create version");
            fs::write(dir.join("inkwell"), b"fixture").expect("write binary fixture");
        }
        std::os::unix::fs::symlink("v1", root.join("versions/v3")).expect("create alias");
        super::install::atomic_swap_current(&root, std::path::Path::new("versions/v2")).expect("activate");
        assert!(super::install::rollback_to(&root, &root.join("versions")).is_err());
        assert_eq!(fs::read_link(root.join("current")).unwrap(), PathBuf::from("versions/v2"));
        super::install::rollback_to(&root, &root.join("wrapper")).expect("roll back");
        assert_eq!(fs::read_link(root.join("current")).unwrap(), PathBuf::from("versions/v1"));
        fs::remove_dir_all(root).expect("clean fixture");
    }

    #[test]
    fn shell_quote_escapes_single_quotes() {
        assert_eq!(sh_quote("/plain/path"), "'/plain/path'");
        assert_eq!(sh_quote("/a'b/c"), "'/a'\\''b/c'");
    }

    #[cfg(unix)]
    #[test]
    fn wrapper_resolves_cuda_lib_and_env_defaults() {
        use std::os::unix::fs::PermissionsExt;

        let base = std::env::temp_dir().join(format!(
            "inkwell-wrapper-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let root = base.join("data");
        let current = root.join("current");
        let cuda_space = base.join("cuda with space");
        let cuda_lib = cuda_space.join("lib64");
        let direct_lib = base.join("direct-cuda-lib");
        fs::create_dir_all(&current).expect("create current dir");
        fs::create_dir_all(&cuda_lib).expect("create cuda lib dir");
        fs::create_dir_all(&direct_lib).expect("create direct cuda lib dir");
        fs::write(cuda_lib.join("libcudart.so.12"), b"").expect("touch fake libcudart");
        fs::write(direct_lib.join("libcudart.so.12"), b"").expect("touch direct libcudart");

        let stub = current.join("inkwell");
        fs::write(
            &stub,
            "#!/usr/bin/env sh\nprintf 'LD=%s\\nCHUNK=%s\\nGRAPHS=%s\\nARGS=%s\\n' \"$LD_LIBRARY_PATH\" \"$INKWELL_PREFILL_CHUNK\" \"$GGML_PASCAL_GRAPHS\" \"$*\"\n",
        )
        .expect("write stub binary");
        fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).expect("chmod stub");

        let wrapper = base.join("inkwell");
        fs::write(&wrapper, wrapper_script(&root)).expect("write wrapper");
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755)).expect("chmod wrapper");

        // 1. INKWELL_CUDA_HOME with spaces resolves to <dir>/lib64.
        let out = Command::new(&wrapper)
            .arg("--version")
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("INKWELL_CUDA_HOME", &cuda_space)
            .output()
            .expect("run wrapper with spaced INKWELL_CUDA_HOME");
        assert!(
            out.status.success(),
            "wrapper failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let expected_ld = format!(
            "LD={}:{}",
            current.join("lib").display(),
            cuda_lib.display()
        );
        assert!(stdout.contains(&expected_ld), "unexpected stdout: {stdout}");
        assert!(stdout.contains("CHUNK=\n"), "unexpected stdout: {stdout}");
        assert!(stdout.contains("GRAPHS=\n"), "unexpected stdout: {stdout}");
        assert!(stdout.contains("ARGS=--version\n"), "unexpected stdout: {stdout}");

        // 2. CUDA_HOME pointing directly at a directory containing libcudart.so.12 works.
        let out2 = Command::new(&wrapper)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("CUDA_HOME", &direct_lib)
            .env("INKWELL_PREFILL_CHUNK", "512")
            .output()
            .expect("run wrapper with direct CUDA_HOME");
        assert!(
            out2.status.success(),
            "wrapper failed: {}",
            String::from_utf8_lossy(&out2.stderr)
        );
        let stdout2 = String::from_utf8_lossy(&out2.stdout);
        let expected_ld2 = format!(
            "LD={}:{}",
            current.join("lib").display(),
            direct_lib.display()
        );
        assert!(stdout2.contains(&expected_ld2), "unexpected stdout: {stdout2}");
        assert!(stdout2.contains("CHUNK=512\n"), "unexpected stdout: {stdout2}");

        // 3. Unset INKWELL_CUDA_HOME / CUDA_HOME / HOME never picks /lib64.
        let out3 = Command::new(&wrapper)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .output()
            .expect("run wrapper with empty env");
        assert!(
            out3.status.success(),
            "wrapper failed with empty env: {}",
            String::from_utf8_lossy(&out3.stderr)
        );
        let stdout3 = String::from_utf8_lossy(&out3.stdout);
        assert!(
            !stdout3.contains(":/lib64"),
            "wrapper must never fall back to /lib64: {stdout3}"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn wrapper_script_never_probes_empty_prefix_lib64() {
        let script = wrapper_script(&PathBuf::from("/opt/inkwell"));
        assert!(!script.contains("\"${INKWELL_CUDA_HOME:-}/lib64\""));
        assert!(!script.contains("\"${CUDA_HOME:-}/lib64\""));
        assert!(script.contains("/usr/local/cuda-12*/lib64"));
    }

    #[cfg(unix)]
    #[test]
    fn refresh_wrapper_delegates_to_installed_binary_and_falls_back() {
        use std::os::unix::fs::PermissionsExt;

        let base = std::env::temp_dir().join(format!(
            "inkwell-refresh-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let root = base.join("data");
        let current = root.join("current");
        let wrapper = base.join("bin").join("inkwell");
        fs::create_dir_all(&current).expect("create current dir");

        // 1. Installed binary supports `--refresh-wrapper` -> its output wins.
        let bin = current.join("inkwell");
        fs::write(
            &bin,
            format!(
                "#!/usr/bin/env sh\nmkdir -p {}\nprintf '# new-binary-wrapper %s\\n' \"$*\" > {}\n",
                sh_quote(&wrapper.parent().expect("parent").to_string_lossy()),
                sh_quote(&wrapper.to_string_lossy()),
            ),
        )
        .expect("write delegating stub");
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).expect("chmod stub");

        refresh_wrapper_to(&root, &wrapper).expect("delegate refresh");
        let content = fs::read_to_string(&wrapper).expect("read delegated wrapper");
        assert_eq!(content, "# new-binary-wrapper update --refresh-wrapper\n");

        // 2. Installed binary rejects `--refresh-wrapper` (old release) -> falls back to local template.
        fs::write(&bin, "#!/usr/bin/env sh\nexit 2\n").expect("write failing stub");
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).expect("chmod failing stub");

        refresh_wrapper_to(&root, &wrapper).expect("fallback refresh");
        let fallback = fs::read_to_string(&wrapper).expect("read fallback wrapper");
        assert!(
            fallback.contains("try_cuda_dir"),
            "expected fallback wrapper template, got: {fallback}"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn tool_path_prefers_system_binaries() {
        let tar = super::verify::tool_path("tar");
        if std::path::Path::new("/usr/bin/tar").exists() {
            assert_eq!(tar, PathBuf::from("/usr/bin/tar"));
        } else if std::path::Path::new("/bin/tar").exists() {
            assert_eq!(tar, PathBuf::from("/bin/tar"));
        } else {
            assert_eq!(tar, PathBuf::from("tar"));
        }
        assert_eq!(
            super::verify::tool_path("inkwell-no-such-tool"),
            PathBuf::from("inkwell-no-such-tool")
        );
    }

    #[test]
    fn staging_guard_removes_directory_on_drop_unless_disarmed() {
        let base = std::env::temp_dir().join(format!("inkwell-guard-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).expect("create base");
        let armed = base.join("armed");
        fs::create_dir(&armed).expect("create armed dir");
        {
            let _guard = super::DirCleanup::new(armed.clone());
            assert!(armed.is_dir());
        }
        assert!(!armed.exists(), "armed guard must remove its directory on drop");

        let kept = base.join("kept");
        fs::create_dir(&kept).expect("create kept dir");
        {
            let mut guard = super::DirCleanup::new(kept.clone());
            guard.disarm();
            assert!(kept.is_dir());
        }
        assert!(kept.exists(), "disarmed guard must leave its directory");
        fs::remove_dir_all(&base).expect("clean fixture");
    }

    fn tar_fixture_root(name: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!("inkwell-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).expect("create fixture root");
        base
    }

    fn run_tar(args: &[&str]) {
        let status = Command::new(super::verify::tool_path("tar"))
            .args(args)
            .status()
            .expect("run tar");
        assert!(status.success(), "tar {args:?} failed");
    }

    fn write_release_stage(stage: &std::path::Path) {
        fs::create_dir_all(stage.join("lib")).expect("create lib dir");
        fs::write(stage.join("inkwell"), b"binary").expect("write binary");
        fs::write(stage.join("lib/libcudart.so.12"), b"cuda").expect("write libcudart");
        fs::write(stage.join("lib/CUDA_EULA_NOTICE.txt"), b"notice").expect("write notice");
    }

    fn pack_stage(stage: &std::path::Path, archive: &std::path::Path) {
        run_tar(&[
            "-C",
            stage.to_str().expect("stage path"),
            "-czf",
            archive.to_str().expect("archive path"),
            ".",
        ]);
    }

    #[test]
    fn tar_manifest_accepts_release_bundle_layout() {
        let base = tar_fixture_root("manifest-ok");
        let stage = base.join("stage");
        write_release_stage(&stage);
        let archive = base.join("release.tar.gz");
        pack_stage(&stage, &archive);
        assert_eq!(super::verify::validate_tar_manifest(&archive), Ok(()));
        fs::remove_dir_all(&base).expect("clean fixture");
    }

    #[test]
    fn tar_manifest_rejects_unexpected_entries_and_missing_binary() {
        let base = tar_fixture_root("manifest-extra");
        let stage = base.join("stage");
        write_release_stage(&stage);
        fs::write(stage.join("extra.txt"), b"extra").expect("write extra");
        let archive = base.join("release.tar.gz");
        pack_stage(&stage, &archive);
        let err = super::verify::validate_tar_manifest(&archive).unwrap_err();
        assert!(err.contains("unexpected entry"), "{err}");

        let stage2 = base.join("stage2");
        fs::create_dir_all(stage2.join("lib")).expect("create lib dir");
        fs::write(stage2.join("lib/libcudart.so.12"), b"cuda").expect("write libcudart");
        let archive2 = base.join("release2.tar.gz");
        pack_stage(&stage2, &archive2);
        let err = super::verify::validate_tar_manifest(&archive2).unwrap_err();
        assert!(err.contains("missing inkwell binary"), "{err}");
        fs::remove_dir_all(&base).expect("clean fixture");
    }

    #[test]
    fn tar_manifest_rejects_traversal_and_absolute_paths() {
        let base = tar_fixture_root("manifest-traversal");
        let stage = base.join("stage");
        write_release_stage(&stage);
        fs::write(stage.join("evil"), b"evil").expect("write evil");
        let archive = base.join("traversal.tar.gz");
        run_tar(&[
            "-C",
            stage.to_str().expect("stage path"),
            "-czf",
            archive.to_str().expect("archive path"),
            "--transform",
            "s|^|../|",
            ".",
        ]);
        let err = super::verify::validate_tar_manifest(&archive).unwrap_err();
        assert!(
            err.contains("outside the bundle layout") || err.contains("unexpected entry"),
            "{err}"
        );

        let outside = base.join("outside");
        fs::write(&outside, b"outside").expect("write outside");
        let absolute = base.join("absolute.tar.gz");
        run_tar(&[
            "-P",
            "-czf",
            absolute.to_str().expect("archive path"),
            outside.to_str().expect("outside path"),
        ]);
        let err = super::verify::validate_tar_manifest(&absolute).unwrap_err();
        assert!(err.contains("outside the bundle layout"), "{err}");
        fs::remove_dir_all(&base).expect("clean fixture");
    }

    #[cfg(unix)]
    #[test]
    fn tar_manifest_rejects_symlinks() {
        use std::os::unix::fs::symlink;
        let base = tar_fixture_root("manifest-links");
        let stage = base.join("stage");
        write_release_stage(&stage);
        fs::remove_file(stage.join("inkwell")).expect("remove binary");
        symlink("/etc/passwd", stage.join("inkwell")).expect("create symlink");
        let archive = base.join("symlink.tar.gz");
        pack_stage(&stage, &archive);
        let err = super::verify::validate_tar_manifest(&archive).unwrap_err();
        assert!(err.contains("symlink"), "{err}");
        assert!(err.contains("v0.2.0") && err.contains("manually"), "{err}");
        fs::remove_dir_all(&base).expect("clean fixture");
    }

    #[cfg(unix)]
    #[test]
    fn tar_manifest_rejects_legacy_v0_1_bundle_layout() {
        use std::os::unix::fs::symlink;
        let base = tar_fixture_root("manifest-legacy");
        let stage = base.join("stage");
        write_release_stage(&stage);
        // v0.1.x bundles copied `cp -a` library trees, so tar entries include
        // symlinks such as these under lib/.
        fs::write(stage.join("lib/libggml.so.0"), b"ggml").expect("write libggml");
        symlink("libggml.so.0", stage.join("lib/libggml.so")).expect("symlink libggml");
        fs::remove_file(stage.join("lib/libcudart.so.12")).expect("remove libcudart");
        fs::write(stage.join("lib/libcudart.so.12.4.127"), b"cuda").expect("write real libcudart");
        symlink("libcudart.so.12.4.127", stage.join("lib/libcudart.so.12"))
            .expect("symlink libcudart");
        let archive = base.join("legacy.tar.gz");
        pack_stage(&stage, &archive);
        let err = super::verify::validate_tar_manifest(&archive).unwrap_err();
        assert!(err.contains("symlink"), "{err}");
        assert!(
            err.contains("v0.2.0 and newer") && err.contains("must be installed manually"),
            "{err}"
        );
        fs::remove_dir_all(&base).expect("clean fixture");
    }

    #[test]
    fn staging_guards_are_scoped_to_one_attempt() {
        let base = std::env::temp_dir().join(format!("inkwell-staging-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let first_path = super::staging_dir(&base, "v0.2.6");
        let second_path = super::staging_dir(&base, "v0.2.6");
        assert_ne!(first_path, second_path, "attempts for the same tag need distinct staging dirs");
        fs::create_dir_all(&first_path).expect("create first staging");
        fs::create_dir_all(&second_path).expect("create second staging");
        fs::write(first_path.join("first"), b"a").expect("write first file");
        fs::write(second_path.join("second"), b"b").expect("write second file");

        let first_guard = super::DirCleanup::new(first_path.clone());
        let second_guard = super::DirCleanup::new(second_path.clone());
        drop(first_guard);
        assert!(!first_path.exists(), "dropped attempt's staging dir is removed");
        assert_eq!(
            fs::read(second_path.join("second")).expect("second attempt keeps its files"),
            b"b"
        );
        drop(second_guard);
        assert!(!second_path.exists(), "second attempt cleans up when its guard drops");
        fs::remove_dir_all(&base).expect("clean fixture");
    }

    #[test]
    fn tar_command_sets_trusted_child_path() {
        let cmd = super::verify::tar_command();
        let envs: Vec<_> = cmd.get_envs().collect();
        assert!(
            envs.iter().any(|(key, value)| {
                *key == "PATH" && *value == Some(std::ffi::OsStr::new("/usr/bin:/bin"))
            }),
            "tar must run with a trusted child PATH, got {envs:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    #[expect(clippy::disallowed_methods, reason = "child-process handoff for the poisoned PATH test")]
    fn tar_commands_ignore_poisoned_parent_path() {
        use std::os::unix::fs::PermissionsExt;
        if let Some(archive) = std::env::var_os("INKWELL_POISONED_TAR_ARCHIVE") {
            let archive = PathBuf::from(archive);
            super::verify::validate_tar_manifest(&archive)
                .expect("manifest with poisoned parent PATH");
            let dest = PathBuf::from(
                std::env::var_os("INKWELL_POISONED_TAR_DEST").expect("child dest"),
            );
            let status = super::verify::tar_command()
                .args(["-xzf"])
                .arg(&archive)
                .args(["-C"])
                .arg(&dest)
                .status()
                .expect("run extraction");
            assert!(status.success(), "extraction with poisoned parent PATH failed");
            assert!(dest.join("inkwell").is_file());
            return;
        }
        let base = tar_fixture_root("manifest-poisoned-path");
        let stage = base.join("stage");
        write_release_stage(&stage);
        let archive = base.join("release.tar.gz");
        pack_stage(&stage, &archive);
        let poison = base.join("poison-bin");
        fs::create_dir(&poison).expect("create poison dir");
        let fake_gzip = poison.join("gzip");
        fs::write(&fake_gzip, "#!/bin/sh\nexit 97\n").expect("write fake gzip");
        fs::set_permissions(&fake_gzip, fs::Permissions::from_mode(0o755)).expect("chmod fake gzip");
        let dest = base.join("extracted");
        fs::create_dir(&dest).expect("create extract dir");

        let status = Command::new(std::env::current_exe().expect("current test binary"))
            .args([
                "--exact",
                "update::tests::tar_commands_ignore_poisoned_parent_path",
                "--nocapture",
            ])
            .env("PATH", &poison)
            .env("INKWELL_POISONED_TAR_ARCHIVE", &archive)
            .env("INKWELL_POISONED_TAR_DEST", &dest)
            .status()
            .expect("run child test");
        assert!(status.success(), "tar commands must not resolve gzip from the caller's PATH");
        assert!(dest.join("inkwell").is_file());
        fs::remove_dir_all(&base).expect("clean fixture");
    }
