use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use serde::Deserialize;

const POLL: Duration = Duration::from_millis(50);
const STARTUP_TIMEOUT: Duration = Duration::from_secs(600);

#[cfg(all(test, target_os = "linux", feature = "server"))]
mod tests;

pub(super) fn probe_output(command: &mut Command, timeout: Duration) -> io::Result<String> {
    let mut child = command.stdout(Stdio::piped()).spawn()?;
    let stdout = child.stdout.take().expect("piped probe stdout");
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut text = String::new();
        let _ = tx.send(
            stdout
                .take(128 * 1024)
                .read_to_string(&mut text)
                .map(|_| text),
        );
    });
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(status) = child.try_wait()? {
            if !status.success() {
                return Err(io::Error::other(format!("probe exited with {status}")));
            }
            return rx
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .map_err(|_| io::Error::other("probe did not close its output"))?;
        }
        thread::sleep(POLL);
    }
    child.kill()?;
    child.wait()?;
    Err(io::Error::new(
        io::ErrorKind::TimedOut,
        "harness probe timed out",
    ))
}

pub(super) struct Server(Child);

pub(super) struct Ready {
    pub(super) port: u16,
    pub(super) model: String,
    pub(super) ctx: usize,
}

#[derive(Deserialize)]
struct Health {
    status: String,
    model: String,
    max_ctx: usize,
}

impl Server {
    pub(super) fn start(command: &mut Command, ctx: usize) -> io::Result<(Self, Ready)> {
        #[cfg(target_os = "linux")]
        terminate_when_parent_dies(command);
        let mut server = Self(
            command
                .process_group(0)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .spawn()?,
        );
        let stdout = server.0.stdout.take().expect("piped server stdout");
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut tx = Some(tx);
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if let Some(port) = line.strip_prefix("inkwell-ready ") {
                    if let Some(tx) = tx.take() {
                        let _ = tx.send(port.parse::<u16>().ok().filter(|port| *port != 0));
                    }
                }
            }
        });
        let deadline = Instant::now() + STARTUP_TIMEOUT;
        let port = loop {
            server.check_startup(deadline)?;
            match rx.recv_timeout(POLL) {
                Ok(Some(port)) => break port,
                Ok(None) => return Err(io::Error::other("inkwell serve reported an invalid port")),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(io::Error::other(
                        "inkwell serve closed its output before announcing its port",
                    ));
                }
            }
        };
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
        loop {
            server.check_startup(deadline)?;
            if let Ok(health) = health(addr) {
                if health.status != "ok" || health.model.is_empty() || health.max_ctx != ctx {
                    return Err(io::Error::other(format!(
                        "unexpected inkwell /health response (model {:?}, context {}, expected {ctx})",
                        health.model, health.max_ctx
                    )));
                }
                server.check_startup(deadline)?;
                return Ok((
                    server,
                    Ready {
                        port,
                        model: health.model,
                        ctx,
                    },
                ));
            }
            thread::sleep(POLL);
        }
    }

    fn check_startup(&mut self, deadline: Instant) -> io::Result<()> {
        if INTERRUPT.load(Ordering::Relaxed) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "harness launch interrupted",
            ));
        }
        if let Some(status) = self.0.try_wait()? {
            return Err(io::Error::other(format!(
                "inkwell serve exited before /health was ready ({status})"
            )));
        }
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "inkwell serve did not become ready",
            ));
        }
        Ok(())
    }

    pub(super) fn stop(&mut self) -> io::Result<()> {
        let signal = INTERRUPT.load(Ordering::Relaxed);
        stop(&mut self.0, if signal == 0 { libc::SIGTERM } else { signal })
    }

    pub(super) fn wait_for_interrupt(&mut self) -> io::Result<()> {
        while INTERRUPT.load(Ordering::Relaxed) == 0 {
            if let Some(status) = self.0.try_wait()? {
                return if status.success() {
                    Ok(())
                } else {
                    Err(io::Error::other(format!(
                        "inkwell serve exited with {status}"
                    )))
                };
            }
            thread::sleep(POLL);
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn terminate_when_parent_dies(command: &mut Command) {
    // SAFETY: getpid has no preconditions. The fork hook uses only libc and
    // allocation-free error construction before exec.
    unsafe {
        let parent = libc::getpid();
        command.pre_exec(move || {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = libc::SIG_DFL;
            if libc::sigemptyset(&raw mut action.sa_mask) != 0
                || libc::sigaction(libc::SIGTERM, &raw const action, std::ptr::null_mut()) != 0
            {
                return Err(io::Error::last_os_error());
            }
            let mut mask: libc::sigset_t = std::mem::zeroed();
            if libc::sigemptyset(&raw mut mask) != 0
                || libc::sigaddset(&raw mut mask, libc::SIGTERM) != 0
                || libc::sigprocmask(libc::SIG_UNBLOCK, &raw const mask, std::ptr::null_mut()) != 0
                || libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM as libc::c_ulong, 0, 0, 0) != 0
            {
                return Err(io::Error::last_os_error());
            }
            if libc::getppid() != parent {
                return Err(io::Error::from_raw_os_error(libc::ESRCH));
            }
            Ok(())
        });
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Err(error) = self.stop() {
            eprintln!("inkwell: cannot stop the managed server: {error}");
        }
    }
}

fn health(addr: SocketAddr) -> io::Result<Health> {
    let timeout = Duration::from_secs(1);
    let mut conn = TcpStream::connect_timeout(&addr, timeout)?;
    conn.set_read_timeout(Some(timeout))?;
    conn.set_write_timeout(Some(timeout))?;
    conn.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")?;
    let mut response = String::new();
    conn.take(8192).read_to_string(&mut response)?;
    let (head, body) = response
        .split_once("\r\n\r\n")
        .ok_or_else(|| io::Error::other("invalid /health response"))?;
    if !head.starts_with("HTTP/1.1 200 ") {
        return Err(io::Error::other("non-200 /health response"));
    }
    Ok(serde_json::from_str(body)?)
}

fn stop(child: &mut Child, signal: libc::c_int) -> io::Result<()> {
    if child.try_wait()?.is_some() {
        return Ok(());
    }
    let pid = i32::try_from(child.id()).map_err(io::Error::other)?;
    // SAFETY: the PID belongs to our unreaped child and cannot have been reused.
    if unsafe { libc::kill(pid, signal) } != 0 {
        let error = io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::ESRCH) {
            return Err(error);
        }
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if child.try_wait()?.is_some() {
            return Ok(());
        }
        thread::sleep(POLL);
    }
    child.kill()?;
    child.wait()?;
    Ok(())
}

static INTERRUPT: AtomicI32 = AtomicI32::new(0);

extern "C" fn interrupt(signal: libc::c_int) {
    let _ = INTERRUPT.compare_exchange(0, signal, Ordering::Relaxed, Ordering::Relaxed);
}

pub(super) struct Signals(Vec<(libc::c_int, libc::sigaction)>);

impl Signals {
    pub(super) fn interrupted(&self) -> bool {
        INTERRUPT.load(Ordering::Relaxed) != 0
    }

    pub(super) fn install() -> io::Result<Self> {
        INTERRUPT.store(0, Ordering::Relaxed);
        let mut signals = Self(Vec::with_capacity(3));
        for signal in [libc::SIGHUP, libc::SIGINT, libc::SIGTERM] {
            // SAFETY: zero initializes the action; sigemptyset initializes its mask.
            let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
            action.sa_sigaction = interrupt as *const () as libc::sighandler_t;
            action.sa_flags = libc::SA_RESTART;
            let mut previous = std::mem::MaybeUninit::uninit();
            // SAFETY: both actions are valid and sigaction initializes previous on success.
            unsafe {
                libc::sigemptyset(&mut action.sa_mask);
                if libc::sigaction(signal, &raw const action, previous.as_mut_ptr()) != 0 {
                    return Err(io::Error::last_os_error());
                }
                signals.0.push((signal, previous.assume_init()));
            }
        }
        Ok(signals)
    }

    pub(super) fn run_client(&self, command: &mut Command) -> io::Result<ExitStatus> {
        if self.interrupted() {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "harness launch interrupted",
            ));
        }
        let mut child = command.spawn()?;
        loop {
            if let Some(status) = child.try_wait()? {
                return Ok(status);
            }
            let signal = INTERRUPT.load(Ordering::Relaxed);
            if signal != 0 {
                stop(&mut child, signal)?;
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "harness launch terminated",
                ));
            }
            thread::sleep(POLL);
        }
    }
}

impl Drop for Signals {
    fn drop(&mut self) {
        for (signal, previous) in self.0.drain(..).rev() {
            // SAFETY: this is the previously installed action for the signal.
            unsafe { libc::sigaction(signal, &raw const previous, std::ptr::null_mut()) };
        }
    }
}
