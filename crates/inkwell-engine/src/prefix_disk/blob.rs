//! Binary blob codec (`INKPFX01`), streaming SHA-256 writer, and model fingerprinting.

use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;

use inkwell_core::{Error, Result};

use super::sha256::{Sha256, to_hex};
use super::{CacheHit, MAGIC, ModelKey};

/// Maximum safetensors JSON header length hashed in full (16 MiB).
const MAX_HEADER_BYTES: u64 = 16 * 1024 * 1024;
/// Chunk size for shard content sampling (64 KiB).
const SAMPLE_CHUNK: usize = 64 * 1024;
/// Odd sample count so head, exact midpoint, and tail are always covered (~4.06 MiB/shard).
const SAMPLE_COUNT: usize = 65;
/// Shards with payload at or below this size are hashed in full (~4.06 MiB).
const FULL_BODY_LIMIT: u64 = (SAMPLE_CHUNK * SAMPLE_COUNT) as u64;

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
    tmp_path: &Path,
    key: &ModelKey,
    tokens: &[u32],
    payload_len: usize,
    write_payload: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<()> {
    let file = File::create(tmp_path)?;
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
    if cur.take(MAGIC.len())? != MAGIC {
        return Err(());
    }
    if cur.u32()? != key.format_version {
        return Err(());
    }
    let family = cur.str()?;
    let fingerprint = cur.str()?;
    let compat_tag = cur.str()?;
    let block_len = usize::try_from(cur.u32()?).map_err(|_| ())?;
    if family != key.family
        || fingerprint != key.fingerprint
        || compat_tag != key.compat_tag
        || block_len != key.block_len
    {
        return Err(());
    }
    let token_count = usize::try_from(cur.u32()?).map_err(|_| ())?;
    if token_count != expected_len || token_count >= incoming.len() {
        return Err(());
    }
    let tok_bytes = cur.take(token_count.checked_mul(4).ok_or(())?)?;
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
    let payload_len = usize::try_from(cur.u64()?).map_err(|_| ())?;
    let payload_start = cur.pos;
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

/// Model fingerprint binding cached prefixes to `config.json` plus `.safetensors`
/// shard names, sizes, full JSON headers, and content bytes (full digest for small
/// shards, evenly spaced head/mid/tail sampling for large shards).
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
    hasher.update(b"safetensors-v2\0");
    for (name, path, size) in shards {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(&size.to_le_bytes());
        hash_shard_content(&mut hasher, &path, size)?;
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

fn hash_shard_content(hasher: &mut Sha256, path: &Path, size: u64) -> Result<()> {
    if size == 0 {
        hasher.update(b"E");
        return Ok(());
    }
    let mut file = File::open(path)?;
    let mut buf = vec![0u8; SAMPLE_CHUNK];
    if size <= FULL_BODY_LIMIT {
        hasher.update(b"F");
        return hash_range(&mut file, hasher, size, &mut buf);
    }
    // Hash safetensors header length + JSON header when present and within cap.
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let hdr_len = u64::from_le_bytes(len_buf);
    let body_start = if hdr_len <= MAX_HEADER_BYTES && 8u64.saturating_add(hdr_len) <= size {
        hasher.update(b"H");
        hasher.update(&len_buf);
        hash_range(&mut file, hasher, hdr_len, &mut buf)?;
        8 + hdr_len
    } else {
        hasher.update(b"R");
        0
    };
    let span = size - body_start;
    if span <= FULL_BODY_LIMIT {
        if body_start == 0 {
            file.seek(SeekFrom::Start(0))?;
        }
        hasher.update(b"F");
        return hash_range(&mut file, hasher, span, &mut buf);
    }
    // Sample evenly spaced chunks across [body_start, size), covering exact head, mid, and tail.
    hasher.update(b"S");
    hasher.update(&(SAMPLE_COUNT as u64).to_le_bytes());
    hasher.update(&(SAMPLE_CHUNK as u64).to_le_bytes());
    let chunk_u64 = SAMPLE_CHUNK as u64;
    let max_off = span - chunk_u64;
    let denom = u128::try_from(SAMPLE_COUNT - 1).expect("sample count > 1");
    for i in 0..SAMPLE_COUNT {
        let idx = u128::try_from(i).expect("index fits u128");
        let rel = u64::try_from(u128::from(max_off) * idx / denom).expect("offset fits u64");
        let abs = body_start + rel;
        file.seek(SeekFrom::Start(abs))?;
        file.read_exact(&mut buf)?;
        hasher.update(&abs.to_le_bytes());
        hasher.update(&buf);
    }
    Ok(())
}

fn hash_range(
    file: &mut File,
    hasher: &mut Sha256,
    mut remaining: u64,
    buf: &mut [u8],
) -> Result<()> {
    while remaining > 0 {
        let want = usize::try_from(remaining.min(buf.len() as u64)).unwrap_or(buf.len());
        file.read_exact(&mut buf[..want])?;
        hasher.update(&buf[..want]);
        remaining -= want as u64;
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

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> std::result::Result<&'a [u8], ()> {
        let end = self.pos.checked_add(n).ok_or(())?;
        let slice = self.bytes.get(self.pos..end).ok_or(())?;
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> std::result::Result<u32, ()> {
        let b: [u8; 4] = self.take(4)?.try_into().map_err(|_| ())?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> std::result::Result<u64, ()> {
        let b: [u8; 8] = self.take(8)?.try_into().map_err(|_| ())?;
        Ok(u64::from_le_bytes(b))
    }

    fn str(&mut self) -> std::result::Result<&'a str, ()> {
        let len = usize::try_from(self.u32()?).map_err(|_| ())?;
        std::str::from_utf8(self.take(len)?).map_err(|_| ())
    }
}
