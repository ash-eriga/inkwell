use std::{collections::HashMap, path::Path};

use inkwell_core::{Error, Result};
use memmap2::Mmap;

use super::{ParsedShard, ParsedTensor, Shard, StDType};

/// One tensor header entry as stored in the JSON map. The shape stays  inline (EXL3 ranks are <= 6-D) so a 128k-entry header allocates only its
/// name strings.
#[derive(Debug)]
struct HeaderTensor {
    dtype: StDType,
    shape: [u64; 8],
    n_shape: usize,
    data_offsets: (u64, u64),
}

/// A parsed shard header: tensors plus optional metadata.
#[derive(Debug)]
struct Header {
    metadata: Option<HashMap<String, String>>,
    tensors: Vec<(String, HeaderTensor)>,
}

/// Byte-level scanner for the safetensors header JSON. The format is a flat  map of `name -> {dtype, shape, data_offsets}` plus an optional
/// `__metadata__` object; a dedicated scan runs several times faster than a  general JSON deserializer on the 10-20 MB headers of EXL3 shards.
struct HeaderScanner<'a> {
    b: &'a [u8],
    at: usize,
}

impl HeaderScanner<'_> {
    fn err(&self, what: &str) -> Error {
        Error::Format(format!("{what} at byte {}", self.at))
    }

    fn skip_ws(&mut self) {
        while self.at < self.b.len() && matches!(self.b[self.at], b' ' | b'\t' | b'\n' | b'\r') {
            self.at += 1;
        }
    }

    fn expect(&mut self, c: u8, what: &str) -> Result<()> {
        self.skip_ws();
        if self.b.get(self.at) == Some(&c) {
            self.at += 1;
            Ok(())
        } else {
            Err(self.err(what))
        }
    }

/// A JSON string with escape handling; tensor names in practice are  plain ASCII, but the scanner must not corrupt escaped ones.
    fn string(&mut self) -> Result<String> {
        self.expect(b'"', "expected string")?;
        let mut out = String::new();
        loop {
            // Fast path: bulk-copy the plain run up to the next quote or
            // escape; per-byte pushes are ~10x slower on multi-MB headers.
            let start = self.at;
            let stop = self.b[start..]
                .iter()
                .position(|&b| b == b'"' || b == b'\\' || b >= 0x80)
                .unwrap_or(self.b.len() - start);
            if stop > 0 {
                let run = self
                    .b
                    .get(start..start + stop)
                    .ok_or_else(|| self.err("unterminated string"))?;
                out.push_str(std::str::from_utf8(run).map_err(|_| self.err("invalid utf-8"))?);
                self.at += stop;
            }
            let Some(&b) = self.b.get(self.at) else {
                return Err(self.err("unterminated string"));
            };
            match b {
                b'"' => {
                    self.at += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.at += 1;
                    let esc = self.b.get(self.at).copied().ok_or_else(|| self.err("bad escape"))?;
                    self.at += 1;
                    match esc {
                        b'"' | b'\\' | b'/' => out.push(esc as char),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self
                                .b
                                .get(self.at..self.at + 4)
                                .ok_or_else(|| self.err("short unicode escape"))?;
                            let v = u32::from_str_radix(std::str::from_utf8(hex).map_err(|_| self.err("bad hex"))?, 16)
                                .map_err(|_| self.err("bad hex"))?;
                            self.at += 4;
                            let c = char::from_u32(v).ok_or_else(|| self.err("bad code point"))?;
                            out.push(c);
                        }
                        _ => return Err(self.err("unknown escape")),
                    }
                }
                _ => {
                    // Copy the whole UTF-8 sequence.
                    let len = match b {
                        0x00..=0x7f => 1usize,
                        0xc0..=0xdf => 2,
                        0xe0..=0xef => 3,
                        0xf0..=0xf7 => 4,
                        _ => return Err(self.err("invalid utf-8 lead byte")),
                    };
                    let seq = self
                        .b
                        .get(self.at..self.at + len)
                        .ok_or_else(|| self.err("truncated utf-8"))?;
                    let c = std::str::from_utf8(seq).map_err(|_| self.err("invalid utf-8"))?;
                    out.push_str(c);
                    self.at += len;
                }
            }
        }
    }

    fn u64(&mut self) -> Result<u64> {
        self.skip_ws();
        let start = self.at;
        while self.b.get(self.at).is_some_and(u8::is_ascii_digit) {
            self.at += 1;
        }
        if self.at == start {
            return Err(self.err("expected number"));
        }
        std::str::from_utf8(&self.b[start..self.at])
            .map_err(|_| self.err("bad number"))?
            .parse()
            .map_err(|_| self.err("number too large"))
    }

    /// A dtype keyword, matched from the raw string bytes (no allocation).
    fn dtype(&mut self) -> Result<StDType> {
        self.expect(b'"', "expected dtype")?;
        let start = self.at;
        while self.b.get(self.at).is_some_and(|&b| b != b'"') {
            self.at += 1;
        }
        let kw = self
            .b
            .get(start..self.at)
            .ok_or_else(|| self.err("unterminated dtype"))?;
        self.expect(b'"', "expected dtype close")?;
        StDType::from_keyword(kw).ok_or_else(|| {
            self.err(&format!(
                "unknown dtype {}",
                String::from_utf8_lossy(kw)
            ))
        })
    }

    /// `[u64, ...]` into a fixed 8-slot array.
    fn shape(&mut self) -> Result<([u64; 8], usize)> {
        self.expect(b'[', "expected shape")?;
        let mut out = [0u64; 8];
        let mut n = 0usize;
        self.skip_ws();
        if self.b.get(self.at) == Some(&b']') {
            self.at += 1;
            return Ok((out, n));
        }
        loop {
            let v = self.u64()?;
            let slot = out.get_mut(n).ok_or_else(|| self.err("shape past 8 dims"))?;
            *slot = v;
            n += 1;
            self.skip_ws();
            match self.b.get(self.at) {
                Some(&b',') => self.at += 1,
                Some(&b']') => {
                    self.at += 1;
                    return Ok((out, n));
                }
                _ => return Err(self.err("expected , or ]")),
            }
        }
    }

    /// `[u64, u64, ...]`
    fn offsets(&mut self) -> Result<(u64, u64)> {
        self.expect(b'[', "expected array")?;
        let mut first = [0; 2];
        let mut count = 0;
        self.skip_ws();
        if self.b.get(self.at) == Some(&b']') {
            self.at += 1;
            return Err(self.err("empty data_offsets"));
        }
        loop {
            let v = self.u64()?;
            if let Some(slot) = first.get_mut(count) {
                *slot = v;
                count += 1;
            }
            self.skip_ws();
            match self.b.get(self.at) {
                Some(&b',') => self.at += 1,
                Some(&b']') => {
                    self.at += 1;
                    return if count == 2 { Ok((first[0], first[1])) } else { Err(self.err("short data_offsets")) };
                }
                _ => return Err(self.err("expected , or ]")),
            }
        }
    }

    /// Any JSON value, discarded (unknown future fields).
    fn skip_value(&mut self) -> Result<()> {
        self.skip_ws();
        match self.b.get(self.at) {
            Some(b'"') => self.string().map(|_| ()),
            Some(b'{') => {
                self.at += 1;
                self.skip_ws();
                if self.b.get(self.at) == Some(&b'}') {
                    self.at += 1;
                    return Ok(());
                }
                loop {
                    self.string()?;
                    self.expect(b':', "expected :")?;
                    self.skip_value()?;
                    self.skip_ws();
                    match self.b.get(self.at) {
                        Some(&b',') => self.at += 1,
                        Some(&b'}') => {
                            self.at += 1;
                            return Ok(());
                        }
                        _ => return Err(self.err("expected , or }")),
                    }
                }
            }
            Some(b'[') => {
                self.at += 1;
                self.skip_ws();
                if self.b.get(self.at) == Some(&b']') {
                    self.at += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    self.skip_ws();
                    match self.b.get(self.at) {
                        Some(&b',') => self.at += 1,
                        Some(&b']') => {
                            self.at += 1;
                            return Ok(());
                        }
                        _ => return Err(self.err("expected , or ]")),
                    }
                }
            }
            Some(b't' | b'f' | b'n') => {
                while self.b.get(self.at).is_some_and(u8::is_ascii_alphabetic) {
                    self.at += 1;
                }
                Ok(())
            }
            Some(b'-' | b'0'..=b'9') => self.u64().map(|_| ()),
            _ => Err(self.err("expected a JSON value")),
        }
    }

    fn object<F>(&mut self, mut entry: F) -> Result<()>
    where
        F: FnMut(&mut Self, &str) -> Result<()>,
    {
        self.expect(b'{', "expected object")?;
        self.skip_ws();
        if self.b.get(self.at) == Some(&b'}') {
            self.at += 1;
            return Ok(());
        }
        loop {
            let key = self.string()?;
            self.expect(b':', "expected :")?;
            entry(self, &key)?;
            self.skip_ws();
            match self.b.get(self.at) {
                Some(&b',') => self.at += 1,
                Some(&b'}') => {
                    self.at += 1;
                    return Ok(());
                }
                _ => return Err(self.err("expected , or }")),
            }
        }
    }
}

/// Parse the safetensors header JSON.
fn parse_header(bytes: &[u8]) -> Result<Header> {
    let mut p = HeaderScanner { b: bytes, at: 0 };
    let mut header = Header {
        metadata: None,
        tensors: Vec::new(),
    };
    p.object(|p, key| {
        if key == "__metadata__" {
            let mut meta = HashMap::new();
            p.object(|p, k| {
                let v = p.string()?;
                meta.insert(k.to_owned(), v);
                Ok(())
            })?;
            header.metadata = Some(meta);
        } else {
            let mut dtype = StDType::F32;
            let mut shape = [0u64; 8];
            let mut n_shape = 0usize;
            let mut data_offsets = (0u64, 0u64);
            p.object(|p, field| match field {
                "dtype" => {
                    dtype = p.dtype()?;
                    Ok(())
                }
                "shape" => {
                    (shape, n_shape) = p.shape()?;
                    Ok(())
                }
                "data_offsets" => {
                    data_offsets = p.offsets()?;
                    Ok(())
                }
                _ => p.skip_value(),
            })?;
            header.tensors.push((
                key.to_owned(),
                HeaderTensor {
                    dtype,
                    shape,
                    n_shape,
                    data_offsets,
                },
            ));
        }
        Ok(())
    })?;
    Ok(header)
}

/// Map one shard file and parse its header.
pub(super) fn parse_shard(path: &Path) -> Result<(Shard, ParsedShard)> {
    let file = std::fs::File::open(path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    if mmap.len() < 8 {
        return Err(Error::Format(format!("shard {} is too small", path.display())));
    }
    let header_len = u64::from_le_bytes(mmap[..8].try_into().expect("8 bytes"));
    let header_len = usize::try_from(header_len)
        .map_err(|_| Error::Format(format!("shard {} header too large", path.display())))?;
    let end = 8usize
        .saturating_add(header_len)
        .min(mmap.len());
    let header = parse_header(&mmap[8..end])
        .map_err(|e| Error::Format(format!("shard {} header: {e}", path.display())))?;
    let file_len = mmap.len() as u64;
    let data_start = end as u64;
    let mut tensors = Vec::with_capacity(header.tensors.len());
    for (name, h) in header.tensors {
        let (offset, stop) = h.data_offsets;
        let dtype = h.dtype;
        if stop < offset || stop > file_len.saturating_sub(data_start) {
            return Err(Error::Format(format!(
                "shard {} tensor {name} has an out-of-file range",
                path.display()
            )));
        }
        if h.shape[..h.n_shape].iter().any(|&d| d > u64::from(u32::MAX)) {
            return Err(Error::Format(format!(
                "shard {} tensor {name} has a dim past u32",
                path.display()
            )));
        }
        let numel: u64 = h.shape[..h.n_shape].iter().fold(1u64, |a, &d| a.saturating_mul(d));
        let bytes = numel.saturating_mul(dtype.size());
        if bytes > stop - offset {
            return Err(Error::Format(format!(
                "shard {} tensor {name} stores less than its shape",
                path.display()
            )));
        }
        tensors.push((
            name,
            ParsedTensor {
                dtype,
                            #[expect(clippy::cast_possible_truncation, reason = "dims checked against u32::MAX above")]
                shape: h.shape[..h.n_shape].iter().map(|&d| d as u32).collect(),
                offset,
                len: stop - offset,
            },
        ));
    }
    Ok((
        Shard {
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            file,
            path: path.to_owned(),
            mmap,
            data_start,
        },
        ParsedShard {
            metadata: header.metadata.unwrap_or_default(),
            tensors,
        },
    ))
}
