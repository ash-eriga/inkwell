use std::fs;
use std::net::TcpStream;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{json, Value};

use super::{pi, Installed, Kind};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "inkwell-harness-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn executable(path: &Path, script: &str) {
    fs::write(path, script).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}

fn load(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn detection_rejects_missing_unexecutable_and_unrelated_pi() {
    let scratch = Scratch::new();
    let path = scratch.0.join("pi");
    let find = || Installed::find_in(Kind::Pi, scratch.0.as_os_str());
    assert!(find().is_none());
    fs::write(&path, "#!/bin/sh\nexit 0\n").unwrap();
    assert!(find().is_none());
    executable(&path, "#!/bin/sh\nprintf '%s\\n' 'Pi calculator'\n");
    assert!(find().is_none());
    executable(
        &path,
        "#!/bin/sh\nprintf '%s\\n' 'pi - AI coding assistant' '--model --list-models --thinking'\n",
    );
    assert_eq!(find().unwrap().path, path);
}

#[test]
fn pi_sync_keeps_unrelated_entries_and_private_backups() {
    let scratch = Scratch::new();
    let models = scratch.0.join("models.json");
    let settings = scratch.0.join("settings.json");
    let original = br#"{"other":15,"providers":{"openai":{"baseUrl":"https://example.com"},"inkwell":{"custom":true,"models":[{"id":"keep","contextWindow":4096},{"id":"example","name":"Custom name","baseUrl":"http://stale","compat":{"supportsStore":false},"thinkingLevelMap":{"minimal":null}}]}}}"#;
    let original_settings = br#"{"enabledModels":["other/model"],"theme":"dark"}"#;
    fs::write(&models, original).unwrap();
    fs::write(&settings, original_settings).unwrap();
    let mut previous = original.to_vec();
    for (ctx, port, max_tokens) in [
        (8192, 49152, 4096),
        (32768, 49153, 16384),
        (64000, 49154, 16384),
    ] {
        pi::sync(&scratch.0, "example", ctx, port).unwrap();
        let value = load(&models);
        assert_eq!(value["other"], 15);
        assert_eq!(
            value["providers"]["openai"],
            json!({"baseUrl":"https://example.com"})
        );
        let provider = &value["providers"]["inkwell"];
        let url = format!("http://127.0.0.1:{port}/v1");
        assert_eq!(provider["baseUrl"], url);
        assert_eq!(provider["custom"], true);
        assert_eq!(
            provider["models"][0],
            json!({"id":"keep","contextWindow":4096})
        );
        let model = &provider["models"][1];
        assert_eq!(model["name"], "Custom name");
        assert_eq!(model["baseUrl"], url);
        assert_eq!(model["contextWindow"], ctx);
        assert_eq!(model["maxTokens"], max_tokens);
        assert_eq!(model["reasoning"], true);
        assert_eq!(
            model["compat"],
            json!({"supportsStore":false,"supportsReasoningEffort":true,"thinkingFormat":"openai"})
        );
        assert_eq!(
            model["thinkingLevelMap"],
            json!({"off":"none","minimal":null,"xhigh":"xhigh","max":"max"})
        );
        assert_eq!(
            load(&settings),
            json!({"enabledModels":["other/model","inkwell/example"],"theme":"dark"})
        );
        for (path, expected) in [
            (&models, previous.as_slice()),
            (&settings, original_settings.as_slice()),
        ] {
            let backup = path.with_extension("json.bak");
            assert_eq!(fs::read(&backup).unwrap(), expected);
            assert_eq!(
                fs::metadata(backup).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        previous = fs::read(&models).unwrap();
    }
    pi::sync(&scratch.0, "example", 64000, 49154).unwrap();
    assert_ne!(
        fs::read(models.with_extension("json.bak")).unwrap(),
        previous
    );
}

#[test]
fn pi_sync_leaves_unscoped_and_malformed_settings_alone() {
    let scratch = Scratch::new();
    let settings = scratch.0.join("settings.json");
    let models = scratch.0.join("models.json");
    pi::sync(&scratch.0, "example", 8192, 49152).unwrap();
    assert!(!settings.exists());
    assert!(!models.with_extension("json.bak").exists());
    let unscoped = br#"{"enabledModels":[],"theme":"dark"}"#;
    fs::write(&settings, unscoped).unwrap();
    pi::sync(&scratch.0, "example", 32768, 49153).unwrap();
    assert_eq!(fs::read(&settings).unwrap(), unscoped);
    assert!(!settings.with_extension("json.bak").exists());
    let before = fs::read(&models).unwrap();
    fs::write(&settings, b"{").unwrap();
    assert!(pi::sync(&scratch.0, "example", 64000, 49154).is_err());
    assert_eq!(fs::read(&models).unwrap(), before);
    assert_eq!(fs::read(&settings).unwrap(), b"{");
}

#[test]
#[expect(clippy::disallowed_methods, reason = "test subprocess mode")]
fn managed_launch_waits_for_http_syncs_then_stops_server() {
    const CHILD: &str = "INKWELL_TEST_HARNESS_SERVER_CHILD";
    const CTX: usize = 32768;
    if std::env::var_os(CHILD).is_some() {
        let opts = crate::server::ServeOpts {
            model: "mock".into(),
            host: "127.0.0.1".into(),
            port: 0,
            ctx: CTX,
            default_effort: "none".into(),
            strict_eval: false,
            announce_port: true,
        };
        let backend = crate::backend::MockBackend::new().with_context(CTX);
        crate::server::run_server(&opts, Box::new(backend)).unwrap();
        return;
    }

    let scratch = Scratch::new();
    let agent_dir = scratch.0.join("agent");
    let pi = scratch.0.join("pi");
    executable(
        &pi,
        r#"#!/bin/sh
set -eu
test "$#" = 2
test "$1" = --model
test "$2" = inkwell/inkling-2-mini-mock
test -s "$PI_CODING_AGENT_DIR/models.json"
printf 'Pi started for %s\n' "$2"
"#,
    );
    let installed = Installed {
        path: pi,
        kind: Kind::Pi,
    };
    let child_command = || {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "harness::tests::managed_launch_waits_for_http_syncs_then_stops_server",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("HOME", &scratch.0)
            .env("PI_CODING_AGENT_DIR", &agent_dir);
        command
    };
    if std::env::var_os("INKWELL_TEST_HARNESS_TUI").is_some() {
        assert!(
            crate::theme::interactive(),
            "the TUI smoke test requires a PTY"
        );
        assert!(super::offer_server_with(&[installed], CTX, || Ok(child_command())).unwrap());
        return;
    }
    installed
        .launch_with(&mut child_command(), &agent_dir, CTX)
        .unwrap();
    let model = &load(&agent_dir.join("models.json"))["providers"]["inkwell"]["models"][0];
    assert_eq!(model["contextWindow"], CTX);
    let url = model["baseUrl"].as_str().unwrap();
    let addr = url
        .strip_prefix("http://")
        .unwrap()
        .strip_suffix("/v1")
        .unwrap();
    assert!(
        TcpStream::connect(addr).is_err(),
        "managed server must no longer be listening"
    );

    let err = installed
        .launch_with(&mut child_command(), &agent_dir, CTX + 1)
        .unwrap_err();
    assert!(err.to_string().contains("expected 32769"), "{err}");
    assert_eq!(
        load(&agent_dir.join("models.json"))["providers"]["inkwell"]["models"][0],
        *model
    );
}

#[test]
#[ignore = "requires the installed /usr/bin/pi binary"]
fn installed_pi_lists_rust_synced_model() {
    let scratch = Scratch::new();
    let agent_dir = scratch.0.join("agent");
    for (ctx, expected, max) in [
        (8192, "8.2K", "4.1K"),
        (32768, "32.8K", "16.4K"),
        (64000, "64K", "16.4K"),
    ] {
        pi::sync(&agent_dir, "inkwell-task12-context", ctx, 49155).unwrap();
        let result = Command::new("/usr/bin/pi")
            .current_dir(&scratch.0)
            .env("HOME", &scratch.0)
            .env("PI_CODING_AGENT_DIR", &agent_dir)
            .args(["--offline", "--list-models", "inkwell"])
            .output()
            .unwrap();
        let stdout = String::from_utf8(result.stdout).unwrap();
        let stderr = String::from_utf8(result.stderr).unwrap();
        assert!(result.status.success(), "{stdout}\n{stderr}");
        let row = stdout
            .lines()
            .find(|line| line.contains("inkwell-task12-context"))
            .unwrap_or_else(|| panic!("{stdout}\n{stderr}"));
        println!("{ctx}: {row}");
        assert_eq!(
            row.split_whitespace().take(5).collect::<Vec<_>>(),
            ["inkwell", "inkwell-task12-context", expected, max, "yes"]
        );
    }
}
