use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpStream};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use super::{Server, Signals};

const TEST: &str = "harness::managed::tests::managed_server_stops_on_signals_and_parent_death";
const ROLE: &str = "INKWELL_TEST_MANAGED_CHILD_ROLE";

#[test]
#[expect(clippy::disallowed_methods, reason = "test subprocess selects its role by environment")]
fn managed_server_logs_stay_off_client_stdio() {
    const TEST: &str = "harness::managed::tests::managed_server_logs_stay_off_client_stdio";
    const ROLE: &str = "INKWELL_TEST_MANAGED_LOG_ROLE";
    const PORT: &str = "INKWELL_TEST_MANAGED_LOG_PORT";
    const CTX: usize = 4096;
    let run_self = |role| {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command.args(["--exact", TEST, "--nocapture"]).env(ROLE, role);
        command
    };
    match std::env::var(ROLE).as_deref() {
        Ok("server") => {
            println!("server stdout marker");
            let opts = crate::server::ServeOpts {
                model: "mock".into(), host: "127.0.0.1".into(), port: 0, ctx: CTX,
                default_effort: "none".into(), strict_eval: false, announce_port: true,
                allow_prefix_reuse: false, accept_any_model: false, served_model_name: None,
            };
            crate::server::run_server(&opts, Box::new(crate::backend::MockBackend::new())).unwrap();
        }
        Ok("broken") => {
            eprintln!("{}", "early noise ".repeat(16_384));
            eprintln!("checkpoint failed to load");
            std::process::exit(42);
        }
        Ok("client") => {
            let port: u16 = std::env::var(PORT).unwrap().parse().unwrap();
            let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let body = r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":1}"#;
            write!(stream, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            assert!(response.starts_with("HTTP/1.1 200 "), "{response}");
            println!("client completed request");
        }
        Ok("launcher") => {
            let (mut server, ready) = Server::start(&mut run_self("server"), CTX).unwrap();
            let status = Signals::run_client(run_self("client").env(PORT, ready.port.to_string())).unwrap();
            assert!(status.success());
            server.stop().unwrap();
        }
        Ok("failure") => {
            let Err(error) = Server::start(&mut run_self("broken"), CTX) else {
                panic!("broken server became ready");
            };
            assert!(error.to_string().contains("checkpoint failed to load"), "{error}");
            eprintln!("{error}");
        }
        _ => {
            let output = run_self("launcher").output().unwrap();
            let stdout = String::from_utf8(output.stdout).unwrap();
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(output.status.success(), "{stdout}\n{stderr}");
            assert!(stdout.contains("client completed request"), "{stdout}");
            assert!(!stdout.contains("server stdout marker"), "{stdout}");
            assert_eq!(stderr.trim(), "Loading model on local server…");

            let failure = run_self("failure").output().unwrap();
            let stderr = String::from_utf8(failure.stderr).unwrap();
            assert!(failure.status.success(), "{stderr}");
            assert!(stderr.contains("checkpoint failed to load"), "{stderr}");
            assert!(stderr.len() < 32 * 1024, "unbounded startup diagnostics");
        }
    }
}

#[test]
#[expect(clippy::disallowed_methods, reason = "test subprocess selects its role by environment")]
fn managed_server_stops_on_signals_and_parent_death() {
    const CTX: usize = 4096;
    let run_self = |role| {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command.args(["--exact", TEST, "--nocapture"]).env(ROLE, role);
        command
    };
    match std::env::var(ROLE).as_deref() {
        Ok("server") => {
            let opts = crate::server::ServeOpts {
                model: "mock".into(), host: "127.0.0.1".into(), port: 0, ctx: CTX,
                default_effort: "none".into(), strict_eval: false, announce_port: true,
                allow_prefix_reuse: false, accept_any_model: false, served_model_name: None,
            };
            crate::server::run_server(&opts, Box::new(crate::backend::MockBackend::new())).unwrap();
            return;
        }
        Ok("launcher") => {
            let _signals = Signals::install().unwrap();
            let (mut server, ready) = Server::start(&mut run_self("server"), CTX).unwrap();
            println!("managed {} {}", server.0.id(), ready.port);
            server.wait_for_interrupt().unwrap();
            server.stop().unwrap();
            return;
        }
        _ => {}
    }
    let scratch = crate::harness::tests::Scratch::new();
    for sig in [libc::SIGHUP, libc::SIGINT, libc::SIGTERM, libc::SIGKILL] {
        let mut launcher = run_self("launcher")
            .env("HOME", &scratch.0).env("PI_CODING_AGENT_DIR", &scratch.0)
            .stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let stdout = launcher.stdout.take().unwrap();
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if let Some(line) = line.strip_prefix("managed ") {
                    let _ = tx.send(line.to_owned());
                }
            }
        });
        let ready = rx.recv_timeout(Duration::from_secs(3));
        if ready.is_err() {
            let _ = launcher.kill();
            let _ = launcher.wait();
        }
        if ready.is_err() { reader.join().unwrap(); panic!("launcher did not become ready"); }
        let ready = ready.unwrap();
        let (pid, port) = ready.split_once(' ').unwrap();
        let pid: i32 = pid.parse().unwrap();
        let addr = (Ipv4Addr::LOCALHOST, port.parse::<u16>().unwrap());
        assert!(TcpStream::connect(addr).is_ok());
        // SAFETY: both PIDs are owned test children and the launcher is still live.
        assert_eq!(unsafe { libc::kill(i32::try_from(launcher.id()).unwrap(), sig) }, 0);
        let deadline = Instant::now() + Duration::from_secs(3);
        let status = loop {
            if let Some(status) = launcher.try_wait().unwrap() { break Some(status); }
            if Instant::now() >= deadline { break None; }
            std::thread::sleep(Duration::from_millis(5));
        };
        if status.is_none() {
            let _ = launcher.kill();
            let _ = launcher.wait();
        }
        reader.join().unwrap();
        while TcpStream::connect(addr).is_ok() {
            if Instant::now() >= deadline {
                // SAFETY: this is the PID of the isolated mock server still listening.
                unsafe { libc::kill(pid, libc::SIGKILL); }
                panic!("managed server still listening after signal {sig}");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let status = status.expect("launcher must exit promptly");
        if sig != libc::SIGKILL {
            assert!(status.success(), "launcher returned {status} after signal {sig}");
            // SAFETY: signal zero only checks for the PID's existence.
            assert_ne!(unsafe { libc::kill(pid, 0) }, 0, "launcher did not reap its child");
        }
    }
}
