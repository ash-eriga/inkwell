use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

const EXTENSION: &str = include_str!("pi_warmup.js");
const SOCKET_ENV: &str = "INKWELL_PI_WARM_SOCKET";
const MAX_BODY: u64 = 16 * 1024 * 1024;

/// The launcher-owned Pi extension that sends the server the exact first-turn
/// system prompt and tools Pi itself built, without copying or approximating
/// Pi's config, context-file, skill, or extension discovery.
#[derive(Debug)]
pub(super) struct Warmup {
    dir: PathBuf,
    path: PathBuf,
    socket: PathBuf,
    closed: Arc<AtomicBool>,
}

impl Warmup {
    pub(super) fn install(port: u16) -> io::Result<Self> {
        let dir = private_dir()?;
        let path = dir.join("inkwell-warmup.js");
        let socket = dir.join("warm.sock");
        let closed = Arc::new(AtomicBool::new(false));
        let result = (|| -> io::Result<()> {
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .open(&path)?;
            file.write_all(EXTENSION.as_bytes())?;
            let listener = UnixListener::bind(&socket)?;
            listener.set_nonblocking(true)?;
            let closed = Arc::clone(&closed);
            thread::Builder::new().name("pi-prefix-warm".into()).spawn(move || {
                if let Some(payload) = receive(&listener, &closed) {
                    let _ = post(port, payload);
                }
            })?;
            Ok(())
        })();
        if let Err(error) = result {
            let _ = fs::remove_dir_all(&dir);
            return Err(error);
        }
        Ok(Self { dir, path, socket, closed })
    }

    pub(super) fn apply(&self, command: &mut Command) {
        command.env(SOCKET_ENV, &self.socket);
        command.arg("-e").arg(self.path());
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for Warmup {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Relaxed);
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn receive(listener: &UnixListener, closed: &AtomicBool) -> Option<UnixStream> {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !closed.load(Ordering::Relaxed) && Instant::now() < deadline {
        match listener.accept() {
            Ok((stream, _)) => return Some(stream),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(2)),
            Err(_) => return None,
        }
    }
    None
}

fn post(port: u16, payload: UnixStream) -> io::Result<()> {
    let timeout = Duration::from_secs(1);
    payload.set_read_timeout(Some(timeout))?;
    let mut body = Vec::new();
    payload.take(MAX_BODY + 1).read_to_end(&mut body)?;
    if body.is_empty() || u64::try_from(body.len()).unwrap_or(u64::MAX) > MAX_BODY {
        return Ok(());
    }
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let mut stream = TcpStream::connect_timeout(&addr, timeout)?;
    stream.set_write_timeout(Some(timeout))?;
    stream.set_read_timeout(Some(Duration::from_secs(600)))?;
    write!(stream, "POST /v1/prefix/warm HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len())?;
    stream.write_all(&body)?;
    io::copy(&mut stream, &mut io::sink())?;
    Ok(())
}

fn private_dir() -> io::Result<PathBuf> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir();
    for _ in 0..64 {
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = root.join(format!("inkwell-pi-warmup-{}-{seq}", std::process::id()));
        match DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => return Ok(dir),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::other(
        "cannot create a temporary directory for the Pi warmup extension",
    ))
}
