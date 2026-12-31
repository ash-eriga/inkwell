//! Binary blob codec (`INKPFX01`), streaming SHA-256 writer, and model fingerprinting.

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::ops::Range;
use std::path::Path;

use inkwell_core::{Error, Result};

use super::sha256::{Sha256, to_hex};
use super::{CacheHit, MAGIC, ModelKey};

/// Reusable streaming buffer size for full-shard SHA-256 fingerprinting (1 MiB).
const HASH_BUF_BYTES: usize = 1024 * 1024;

pub(super) fn create_private_dir(dir: &Path) -> Result<()> {
    let mut builder = DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        builder.mode(0o700);
        builder.create(dir)?;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    }
    #[cfg(not(unix))]
    {
        builder.create(dir)?;
    }
    Ok(())
}

pub(super) fn create_private_file(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

pub(super) fn header_len(key: &ModelKey, token_count: usize) -> usize {
    MAGIC.len()
        + 4 // format_version
        + 4 + key.family.len()
        + 4 + key.fingerprint.len()
        + 4 + key.compat_tag.len()
        + 4 // block_len
        + 4 // token_count
        + token_count * 4
        + 8 // payload_len
}

pub(super) fn write_blob(
    file: &File,
    key: &ModelKey,
    tokens: &[u32],
    payload_len: usize,
    write_payload: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<()> {
    let mut hw = HashWriter {
        inner: BufWriter::with_capacity(256 * 1024, file),
        hasher: Sha256::new(),
        written: 0,
    };
    write_header(&mut hw, key, tokens, payload_len as u64)?;
    let after_header = hw.written;
    write_payload(&mut hw)?;
    if hw.written.saturating_sub(after_header) != payload_len as u64 {
        return Err(Error::Invalid("prefix payload length mismatch".into()));
    }
    let digest = hw.hasher.finalize();
    hw.inner.write_all(&digest)?;
    hw.inner.flush()?;
    let inner = hw.inner.into_inner().map_err(|e| Error::Io(e.into_error()))?;
    inner.sync_all()?;
    Ok(())
}

fn write_header(
    w: &mut impl Write,
    key: &ModelKey,
    tokens: &[u32],
    payload_len: u64,
) -> Result<()> {
    let len_u32 = |n: usize| u32::try_from(n).map_err(|_| Error::Invalid("field overflow".into()));
    w.write_all(MAGIC)?;
    w.write_all(&key.format_version.to_le_bytes())?;
    write_str(w, &key.family)?;
    write_str(w, &key.fingerprint)?;
    write_str(w, &key.compat_tag)?;
    w.write_all(&len_u32(key.block_len)?.to_le_bytes())?;
    w.write_all(&len_u32(tokens.len())?.to_le_bytes())?;
    for &tok in tokens {
        w.write_all(&tok.to_le_bytes())?;
    }
    w.write_all(&payload_len.to_le_bytes())?;
    Ok(())
}

pub(super) fn read_and_verify(
    path: &Path,
    key: &ModelKey,
    expected_len: usize,
    incoming: &[u32],
) -> std::result::Result<Option<CacheHit>, ()> {
    let buf = fs::read(path).map_err(|_| ())?;
    if buf.len() < MAGIC.len() + 32 {
        return Err(());
    }
    let body_end = buf.len() - 32;
    let body = &buf[..body_end];
    let mut cur = Cursor::new(body);
    if cur.take(MAGIC.len()).ok_or(())? != MAGIC {
        return Err(());
    }
    if cur.u32().ok_or(())? != key.format_version {
        return Err(());
    }
    let family = cur.str().ok_or(())?;
    let fingerprint = cur.str().ok_or(())?;
    let compat_tag = cur.str().ok_or(())?;
    let block_len = usize::try_from(cur.u32().ok_or(())?).map_err(|_| ())?;
    if family != key.family
        || fingerprint != key.fingerprint
        || compat_tag != key.compat_tag
        || block_len != key.block_len
    {
        return Err(());
    }
    let token_count = usize::try_from(cur.u32().ok_or(())?).map_err(|_| ())?;
    if token_count != expected_len || token_count >= incoming.len() {
        return Err(());
    }
    let tok_bytes = cur.take(token_count.checked_mul(4).ok_or(())?).ok_or(())?;
    for (chunk, &want) in tok_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .zip(&incoming[..token_count])
    {
        if u32::from_le_bytes(*chunk) != want {
            return Ok(None);
        }
    }
    let payload_len = usize::try_from(cur.u64().ok_or(())?).map_err(|_| ())?;
    let payload_start = cur.pos();
    let payload_end = payload_start.checked_add(payload_len).ok_or(())?;
    if payload_end != body_end {
        return Err(());
    }
    let actual = Sha256::digest(body);
    if actual.as_slice() != &buf[body_end..] {
        return Err(());
    }
    Ok(Some(CacheHit {
        boundary: token_count,
        buf,
        payload: Range {
            start: payload_start,
            end: payload_end,
        },
    }))
}

/// Model fingerprint binding cached prefixes to `config.json` plus full streaming
/// SHA-256 digests of every `.safetensors` shard's name, size, and contents.
pub(crate) fn model_fingerprint(model_dir: &Path) -> Result<String> {
    let mut shards = Vec::new();
    for entry in fs::read_dir(model_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.ends_with(".safetensors") {
            let size = entry.metadata()?.len();
            shards.push((name_str.into_owned(), entry.path(), size));
        }
    }
    shards.sort_by(|a, b| a.0.cmp(&b.0));
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_BUF_BYTES];
    hasher.update(b"safetensors-v3\0");
    for (name, path, size) in shards {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(&size.to_le_bytes());
        hash_shard_content(&mut hasher, &path, size, &mut buf)?;
    }
    hasher.update(b"config.json\0");
    let cfg_path = model_dir.join("config.json");
    match fs::read(&cfg_path) {
        Ok(bytes) => {
            hasher.update(&[1u8]);
            hasher.update(&(bytes.len() as u64).to_le_bytes());
            hasher.update(&bytes);
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => hasher.update(&[0u8]),
        Err(err) => return Err(Error::Io(err)),
    }
    let digest = hasher.finalize();
    Ok(to_hex(&digest[..16]))
}

fn hash_shard_content(hasher: &mut Sha256, path: &Path, expected_size: u64, buf: &mut [u8]) -> Result<()> {
    let mut file = File::open(path)?;
    let mut total = 0u64;
    loop {
        let n = match file.read(buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(Error::Io(err)),
        };
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }
    if total != expected_size {
        return Err(Error::Invalid(format!(
            "shard {} changed while hashing (expected {expected_size} bytes, read {total})",
            path.display()
        )));
    }
    Ok(())
}

fn write_str(w: &mut impl Write, s: &str) -> Result<()> {
    let len = u32::try_from(s.len()).map_err(|_| Error::Invalid("string too long".into()))?;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

struct HashWriter<W> {
    inner: W,
    hasher: Sha256,
    written: u64,
}

impl<W: Write> Write for HashWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.written = self.written.saturating_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Bounds-checked little-endian cursor for prefix headers and checkpoint payloads.
pub(crate) struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub(crate) const fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) const fn is_exhausted(&self) -> bool {
        self.pos == self.bytes.len()
    }

    pub(crate) fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    pub(crate) fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    pub(crate) fn u32(&mut self) -> Option<u32> {
        let b: [u8; 4] = self.take(4)?.try_into().ok()?;
        Some(u32::from_le_bytes(b))
    }

    pub(crate) fn u64(&mut self) -> Option<u64> {
        let b: [u8; 8] = self.take(8)?.try_into().ok()?;
        Some(u64::from_le_bytes(b))
    }

    pub(crate) fn usize(&mut self) -> Option<usize> {
        usize::try_from(self.u64()?).ok()
    }

    pub(crate) fn blob(&mut self) -> Option<&'a [u8]> {
        let n = self.usize()?;
        self.take(n)
    }

    pub(crate) fn str(&mut self) -> Option<&'a str> {
        let len = usize::try_from(self.u32()?).ok()?;
        std::str::from_utf8(self.take(len)?).ok()
    }
}
