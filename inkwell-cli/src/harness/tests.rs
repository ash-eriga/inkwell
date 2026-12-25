use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::{pi, Installed, Kind};

pub(super) struct Scratch(pub(super) PathBuf);

impl Scratch {
    pub(super) fn new() -> Self {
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
fn run_in_offers_pi_first_and_keeps_terminal_and_server_choices() {
    let pi = Installed { kind: Kind::Pi, path: PathBuf::from("pi") };
    let items = super::run_in_items(&[pi]);
    assert_eq!(items.iter().map(|(label, _)| label.as_str()).collect::<Vec<_>>(),
        ["Pi", "Terminal chat", "Start local server"]);
    assert!(!super::offer_run_in_with(&[], 4096, || panic!("must not start a server")).unwrap());
}

#[test]
fn detection_finds_executable_pi_without_starting_it() {
    let scratch = Scratch::new();
    let path = scratch.0.join("pi");
    let find = || Installed::find_in(Kind::Pi, scratch.0.as_os_str());
    assert!(find().is_none());
    fs::write(&path, "#!/bin/sh\nexit 0\n").unwrap();
    assert!(find().is_none());
    let probe = scratch.0.join("probe");
    executable(&path, &format!("#!/bin/sh\n: > '{}'\nexit 1\n", probe.display()));
    assert_eq!(find().unwrap().path, path);
    assert!(!probe.exists());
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
            allow_prefix_reuse: false,
            accept_any_model: false,
            served_model_name: None,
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
test "$#" = 4
test "$1" = --model
test "$2" = inkwell/inkling-2-mini-mock
test "$3" = -e
test -s "$4"
test -S "$INKWELL_PI_WARM_SOCKET"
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
    if let Ok(mode) = std::env::var("INKWELL_TEST_HARNESS_TUI") {
        assert!(
            crate::theme::interactive(),
            "the TUI smoke test requires a PTY"
        );
        let server_starts = std::cell::Cell::new(0);
        assert_eq!(super::offer_run_in_with(&[installed], CTX, || {
            server_starts.set(server_starts.get() + 1);
            Ok(child_command())
        }).unwrap(), mode != "terminal");
        assert_eq!(server_starts.get(), usize::from(!matches!(mode.as_str(), "terminal" | "cancel-run")));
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

#[test]
fn pi_warmup_extension_is_private_and_removed_after_launch() {
    let warmup = super::pi_warmup::Warmup::install(49152).unwrap();
    let path = warmup.path();
    assert_eq!(
        fs::metadata(path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let dir = path.parent().unwrap().to_path_buf();
    assert_eq!(
        fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
        0o700
    );
    let source = fs::read_to_string(path).unwrap();
    assert!(source.contains("session_start"));
    assert!(source.contains("INKWELL_PI_WARM_SOCKET"));
    let mut command = Command::new("pi");
    warmup.apply(&mut command);
    let args: Vec<_> = command.get_args().map(|arg| arg.to_str().unwrap()).collect();
    assert_eq!(args, ["-e", path.to_str().unwrap()]);
    let socket = command.get_envs().find_map(|(key, value)| {
        if key == "INKWELL_PI_WARM_SOCKET" {
            value.map(Path::new)
        } else {
            None
        }
    });
    assert_eq!(socket, Some(dir.join("warm.sock").as_path()));
    drop(warmup);
    assert!(!dir.exists());
}

#[derive(Default)]
struct RecorderState {
    bodies: Vec<(String, String)>,
    release_warm: bool,
}

struct Recorder {
    addr: SocketAddr,
    state: Arc<(Mutex<RecorderState>, Condvar)>,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Recorder {
    fn start() -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::new((Mutex::new(RecorderState::default()), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let accept_state = Arc::clone(&state);
        let accept_stop = Arc::clone(&stop);
        let thread = thread::spawn(move || {
            while !accept_stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let state = Arc::clone(&accept_state);
                        thread::spawn(move || serve_capture(stream, &state));
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            addr,
            state,
            stop,
            thread: Some(thread),
        }
    }

    fn port(&self) -> u16 {
        self.addr.port()
    }

    fn wait_bodies(&self) -> Vec<(String, String)> {
        let deadline = Instant::now() + Duration::from_secs(10);
        let (lock, cv) = &*self.state;
        let mut guard = lock.lock().unwrap();
        loop {
            let have_warm = guard.bodies.iter().any(|(path, _)| path == "/v1/prefix/warm");
            let have_chat = guard
                .bodies
                .iter()
                .any(|(path, _)| path == "/v1/chat/completions");
            if have_warm && have_chat {
                return guard.bodies.clone();
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out waiting for warm/chat capture; paths: {:?}",
                guard.bodies.iter().map(|(path, _)| path).collect::<Vec<_>>()
            );
            let (next, _) = cv.wait_timeout(guard, remaining).unwrap();
            guard = next;
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        let (lock, cv) = &*self.state;
        lock.lock().unwrap().release_warm = true;
        cv.notify_all();
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn serve_capture(mut stream: TcpStream, state: &Arc<(Mutex<RecorderState>, Condvar)>) {
    let Some((path, body)) = read_capture_request(&mut stream) else {
        return;
    };
    let (lock, cv) = &**state;
    if path == "/v1/prefix/warm" {
        let mut guard = lock.lock().unwrap();
        guard.bodies.push((path, body));
        cv.notify_all();
        // Pi must finish its turn before this recorder releases the warm response.
        while !guard.release_warm {
            guard = cv.wait(guard).unwrap();
        }
        drop(guard);
        respond(
            &mut stream,
            "application/json",
            r#"{"prompt_tokens":10,"cached_prompt_tokens":0,"checkpoint_tokens":0}"#,
        );
        return;
    }
    {
        let mut guard = lock.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while !guard.bodies.iter().any(|(path, _)| path == "/v1/prefix/warm") {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let (next, _) = cv.wait_timeout(guard, remaining).unwrap();
            guard = next;
        }
        guard.bodies.push((path, body.clone()));
    }
    cv.notify_all();
    let model = serde_json::from_str::<Value>(&body)
        .ok()
        .and_then(|value| value["model"].as_str().map(str::to_owned))
        .unwrap_or_else(|| "inkwell-warm-test".into());
    let chunk = json!({
        "id":"chatcmpl-test","object":"chat.completion.chunk","created":1,"model":&model,
        "choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":null}],
    });
    let done = json!({
        "id":"chatcmpl-test","object":"chat.completion.chunk","created":1,"model":&model,
        "choices":[{"index":0,"delta":{},"finish_reason":"stop"}],
        "usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11},
    });
    respond(
        &mut stream,
        "text/event-stream",
        &format!("data: {chunk}\n\ndata: {done}\n\ndata: [DONE]\n\n"),
    );
}

fn read_capture_request(stream: &mut TcpStream) -> Option<(String, String)> {
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .ok()?;
    let mut data = Vec::new();
    let mut buf = [0u8; 4096];
    let header_end = loop {
        let read = stream.read(&mut buf).ok()?;
        if read == 0 || data.len() > 1024 * 1024 {
            return None;
        }
        data.extend_from_slice(&buf[..read]);
        if let Some(pos) = data.windows(4).position(|window| window == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let head = std::str::from_utf8(&data[..header_end - 4]).ok()?;
    let path = head.lines().next()?.split_whitespace().nth(1)?.to_owned();
    let length = head
        .lines()
        .skip(1)
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    while data.len() < header_end + length {
        let read = stream.read(&mut buf).ok()?;
        if read == 0 {
            return None;
        }
        data.extend_from_slice(&buf[..read]);
    }
    let body = std::str::from_utf8(&data[header_end..header_end + length])
        .ok()?
        .to_owned();
    Some((path, body))
}

fn respond(stream: &mut TcpStream, content_type: &str, body: &str) {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn raw_field<'a>(body: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\":");
    let start = body.find(&needle).expect("field present") + needle.len();
    let bytes = body.as_bytes();
    let mut index = start;
    while bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    let value_start = index;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    while index < bytes.len() {
        let byte = bytes[index];
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
        } else {
            match byte {
                b'"' => in_string = true,
                b'[' | b'{' => depth += 1,
                b']' | b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return &body[value_start..=index];
                    }
                }
                _ => {}
            }
        }
        index += 1;
    }
    panic!("unterminated JSON field {key}");
}

fn first_array_element(array: &str) -> &str {
    let bytes = array.as_bytes();
    assert_eq!(bytes.first(), Some(&b'['), "not an array: {array}");
    let start = bytes
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, byte)| !byte.is_ascii_whitespace())
        .map(|(index, _)| index)
        .expect("array is not empty");
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (index, &byte) in bytes.iter().enumerate().skip(start) {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'[' | b'{' => depth += 1,
            b']' | b'}' => {
                if depth == 0 {
                    return array[start..index].trim();
                }
                depth -= 1;
                if depth == 0 {
                    return array[start..=index].trim();
                }
            }
            b',' if depth == 0 => return array[start..index].trim(),
            _ => {}
        }
    }
    panic!("unterminated JSON array");
}

#[test]
#[ignore = "requires the installed /usr/bin/pi binary"]
fn installed_pi_warmup_matches_its_first_turn_system_and_tools_bytes() {
    capture_pi_warmup(PiContext::Default);
    capture_pi_warmup(PiContext::Extended);
}

#[derive(Clone, Copy)]
enum PiContext {
    Default,
    Extended,
}

fn prepare_pi_project(agent_dir: &Path, project: &Path, context: PiContext) -> Option<PathBuf> {
    fs::create_dir_all(agent_dir).unwrap();
    fs::create_dir_all(project).unwrap();
    fs::write(
        project.join("AGENTS.md"),
        "# Demo project\n\nFollow demo instructions.\n",
    )
    .unwrap();
    if matches!(context, PiContext::Extended) {
        use std::fmt::Write as _;
        let mut instructions = String::from("# Workspace component guidance\n");
        for component in 0..84 {
            writeln!(instructions, "For component {component}, run the scoped unit tests from its workspace, inspect changes to public interfaces, and update the corresponding support notes before submitting a change. Preserve generated artifacts and do not change neighboring configuration.").unwrap();
        }
        fs::write(agent_dir.join("AGENTS.md"), instructions).unwrap();
        let skill = project.join("SKILL.md");
        fs::write(&skill, "---\nname: fixture\ndescription: The isolated wire test fixture skill.\n---\n# Fixture skill\n").unwrap();
        Some(skill)
    } else {
        None
    }
}

#[expect(clippy::disallowed_methods, reason = "the opt-in test accepts a local tokenizer fixture")]
fn capture_pi_warmup(context: PiContext) {
    let recorder = Recorder::start();
    let scratch = Scratch::new();
    let agent_dir = scratch.0.join("agent");
    let project = scratch.0.join("project");
    let skill = prepare_pi_project(&agent_dir, &project, context);
    pi::sync(&agent_dir, "inkwell-warm-test", 8192, recorder.port()).unwrap();
    let warmup = super::pi_warmup::Warmup::install(recorder.port()).unwrap();
    let stdout_path = scratch.0.join("pi.stdout");
    let stderr_path = scratch.0.join("pi.stderr");
    let mut command = Command::new("/usr/bin/pi");
    command
        .env_clear()
        .current_dir(&project)
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", &scratch.0)
        .env("PI_CODING_AGENT_DIR", &agent_dir)
        .env("PI_SKIP_VERSION_CHECK", "1")
        .env("PI_OFFLINE", "1")
        .env("XDG_CACHE_HOME", scratch.0.join(".cache"))
        .env("XDG_CONFIG_HOME", scratch.0.join(".config"))
        .args([
            "--offline",
            "--no-approve",
            "--mode",
            "json",
            "-p",
            "--model",
            "inkwell/inkwell-warm-test",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::from(fs::File::create(&stdout_path).unwrap()))
        .stderr(Stdio::from(fs::File::create(&stderr_path).unwrap()));
    warmup.apply(&mut command);
    if let Some(skill) = &skill {
        command.arg("--skill").arg(skill);
    }
    command.args(["--", "Reply with ok."]);
    let mut child = command.spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("Pi capture timed out");
        }
        thread::sleep(Duration::from_millis(10));
    };
    let stdout = fs::read_to_string(&stdout_path).unwrap();
    let stderr = fs::read_to_string(&stderr_path).unwrap();
    assert!(
        status.success(),
        "Pi failed: {status}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    drop(warmup);
    let bodies = recorder.wait_bodies();
    let warm_raw = bodies
        .iter()
        .find(|(path, _)| path == "/v1/prefix/warm")
        .map(|(_, body)| body.as_str())
        .unwrap();
    let chat_raw = bodies
        .iter()
        .find(|(path, _)| path == "/v1/chat/completions")
        .map(|(_, body)| body.as_str())
        .unwrap();
    let warm: Value = serde_json::from_str(warm_raw).unwrap();
    let chat: Value = serde_json::from_str(chat_raw).unwrap();
    assert_eq!(warm["model"], chat["model"]);
    assert_eq!(warm["messages"], json!([chat["messages"][0]]));
    assert_eq!(warm["tools"], chat["tools"]);
    assert_eq!(warm["reasoning_effort"], chat["reasoning_effort"]);
    let system = warm["messages"][0]["content"].as_str().unwrap();
    assert!(system.contains("# Demo project"), "{system}");
    assert!(system.contains(&project.display().to_string()), "{system}");
    if matches!(context, PiContext::Extended) {
        assert!(system.contains("# Workspace component guidance"));
        assert!(system.contains("isolated wire test fixture skill"));
    }
    assert_eq!(
        first_array_element(raw_field(warm_raw, "messages")),
        first_array_element(raw_field(chat_raw, "messages"))
    );
    assert_eq!(
        raw_field(warm_raw, "tools"),
        raw_field(chat_raw, "tools")
    );
    if let Some(path) = std::env::var_os("INKWELL_TEST_QWEN4_TOKENIZER") {
        let checkpoint = crate::server::assert_pi_warm_token_prefix(warm_raw, chat_raw, Path::new(&path));
        if matches!(context, PiContext::Extended) {
            assert!(checkpoint >= 4096, "extended fixture covers only {checkpoint} reusable tokens");
        }
    }
}
