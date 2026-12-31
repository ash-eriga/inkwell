//! Advisory POSIX file locking for cross-process prefix-cache coordination.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::Path;

use inkwell_core::{Error, Result};

use super::blob;

#[cfg(unix)]
const LOCK_EX: std::ffi::c_int = 2;
#[cfg(unix)]
const LOCK_NB: std::ffi::c_int = 4;
#[cfg(unix)]
const LOCK_UN: std::ffi::c_int = 8;

#[cfg(unix)]
extern "C" {
    fn flock(fd: std::ffi::c_int, operation: std::ffi::c_int) -> std::ffi::c_int;
}

/// RAII exclusive advisory lock guard released explicitly on drop.
#[derive(Debug)]
pub(super) struct FileLock {
    file: File,
}

impl FileLock {
    pub(super) const fn file(&self) -> &File {
        &self.file
    }
}

#[cfg(unix)]
impl Drop for FileLock {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        // SAFETY: `self.file` owns a valid open descriptor until after this call.
        let _ = unsafe { flock(self.file.as_raw_fd(), LOCK_UN) };
    }
}

/// Acquire an exclusive blocking lock on `<dir>/.cache.lock` (mode `0600`).
pub(super) fn lock_cache_dir(dir: &Path) -> Result<FileLock> {
    let lock_path = dir.join(".cache.lock");
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(&lock_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    lock_blocking(file).map_err(Error::Io)
}

/// Create a private temp file and acquire an exclusive non-blocking lock on it.
/// Callers should hold the cache directory lock across this call so orphan
/// reconciliation cannot observe an unlocked newly created temp file.
pub(super) fn create_locked_tmp(path: &Path) -> Result<FileLock> {
    let file = blob::create_private_file(path)?;
    #[cfg(unix)]
    {
        match try_lock_exclusive(file) {
            Ok(Some(guard)) => Ok(guard),
            Ok(None) => {
                let _ = fs::remove_file(path);
                Err(Error::Io(io::Error::from(io::ErrorKind::WouldBlock)))
            }
            Err(err) => {
                let _ = fs::remove_file(path);
                Err(Error::Io(err))
            }
        }
    }
    #[cfg(not(unix))]
    {
        Ok(FileLock { file })
    }
}

/// Remove an abandoned `.tmp-*.inkpfx` file only if we can immediately acquire
/// an exclusive advisory lock on it. Returns `false` if locked by an active
/// writer or if locking/removal fails (fail-closed).
pub(super) fn try_remove_abandoned_tmp(path: &Path) -> bool {
    #[cfg(unix)]
    {
        let Ok(file) = File::open(path) else {
            return false;
        };
        let Ok(Some(_guard)) = try_lock_exclusive(file) else {
            return false;
        };
        // Unlink while holding the exclusive lock so no concurrent writer can race.
        fs::remove_file(path).is_ok()
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        false
    }
}

#[cfg(unix)]
pub(super) fn try_lock_exclusive(file: File) -> io::Result<Option<FileLock>> {
    use std::os::fd::AsRawFd;
    loop {
        // SAFETY: `file` owns a valid open descriptor for the duration of the call.
        if unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) } == 0 {
            return Ok(Some(FileLock { file }));
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        if err.kind() == io::ErrorKind::WouldBlock {
            return Ok(None);
        }
        return Err(err);
    }
}

#[cfg(unix)]
fn lock_blocking(file: File) -> io::Result<FileLock> {
    use std::os::fd::AsRawFd;
    loop {
        // SAFETY: `file` owns a valid open descriptor for the duration of the call.
        if unsafe { flock(file.as_raw_fd(), LOCK_EX) } == 0 {
            return Ok(FileLock { file });
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

#[cfg(not(unix))]
fn lock_blocking(file: File) -> io::Result<FileLock> {
    Ok(FileLock { file })
}
