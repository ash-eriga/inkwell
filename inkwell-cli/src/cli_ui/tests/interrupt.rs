use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use super::{run_chat, CliRunOpts, MockBackend};

#[test]
#[expect(clippy::disallowed_methods, reason = "test subprocess selects its role by environment")]
fn ctrl_c_cancels_generation_but_exits_at_the_prompt() {
    const CHILD: &str = "INKWELL_TEST_REPL_INTERRUPT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let mut backend = MockBackend::new();
        backend.before_reply = Some(|cancel| {
            println!("generation active");
            let deadline = Instant::now() + Duration::from_secs(4);
            while !cancel.load(Ordering::Relaxed) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(cancel.load(Ordering::Relaxed));
            println!("generation cancelled");
        });
        run_chat(&CliRunOpts::default(), &mut backend).unwrap();
        return;
    }
    let (mut master, mut slave) = (-1, -1);
    // SAFETY: openpty writes two uniquely owned descriptors.
    assert_eq!(unsafe {
        libc::openpty(&raw mut master, &raw mut slave, std::ptr::null_mut(),
            std::ptr::null(), std::ptr::null())
    }, 0);
    let (mut tty, slave) = unsafe { (File::from_raw_fd(master), File::from_raw_fd(slave)) };
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cli_ui::tests::interrupt::ctrl_c_cancels_generation_but_exits_at_the_prompt", "--nocapture"])
        .env(CHILD, "1")
        .stdin(Stdio::from(slave.try_clone().unwrap()))
        .stdout(Stdio::from(slave.try_clone().unwrap()))
        .stderr(Stdio::from(slave))
        .spawn().unwrap();
    let result = (|| {
        wait_for(&mut tty, "\x1b[?2004h")?;
        tty.write_all(b"hello\r").ok()?;
        wait_for(&mut tty, "generation active")?;
        // SAFETY: the target is the test subprocess, still owned and unreaped.
        let status = unsafe { libc::kill(i32::try_from(child.id()).ok()?, libc::SIGINT) };
        if status != 0 { return None; }
        wait_for(&mut tty, "generation cancelled\x0d\x0a")?;
        wait_for(&mut tty, "\x1b[?2004h")?;
        tty.write_all(b"\x03").ok()?;
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if let Some(status) = child.try_wait().ok()? {
                return Some(status.success());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        None
    })();
    if result.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    assert_eq!(result, Some(true), "expected cancellation to return to chat and idle Ctrl+C to exit");
}

fn wait_for(tty: &mut File, expected: &str) -> Option<()> {
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut data = Vec::new();
    while Instant::now() < deadline {
        let mut fd = libc::pollfd { fd: tty.as_raw_fd(), events: libc::POLLIN, revents: 0 };
        // SAFETY: poll reads and writes one valid pollfd.
        if unsafe { libc::poll(&raw mut fd, 1, 25) } <= 0 { continue; }
        let mut byte = [0];
        tty.read_exact(&mut byte).ok()?;
        data.push(byte[0]);
        if data.ends_with(expected.as_bytes()) { return Some(()); }
    }
    None
}
