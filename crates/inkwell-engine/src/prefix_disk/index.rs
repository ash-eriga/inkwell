//! Rolling-window index and zero-dependency strict JSON codec for `index.json`.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use super::StoreLimits;
use super::lock;
use super::sha256::Sha256;

/// Number of recent session prompts retained for the 3-of-5 wear guard.
pub(super) const WINDOW_SIZE: usize = 5;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct IndexEntry {
    pub(super) file: String,
    pub(super) len: usize,
    pub(super) prefix_hash: u64,
    pub(super) bytes: u64,
    pub(super) last_used: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Index {
    pub(super) version: u32,
    pub(super) block_len: usize,
    pub(super) next_seq: u64,
    pub(super) window: Vec<Vec<u64>>,
    pub(super) entries: Vec<IndexEntry>,
}

impl Index {
    pub(super) fn new(version: u32, block_len: usize) -> Self {
        Self {
            version,
            block_len,
            next_seq: 1,
            window: Vec::new(),
            entries: Vec::new(),
        }
    }

    pub(super) fn total_bytes(&self) -> u64 {
        self.entries.iter().fold(0u64, |acc, e| acc.saturating_add(e.bytes))
    }

    pub(super) fn bump_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        seq
    }

    pub(super) fn has_exact(&self, len: usize, prefix_hash: u64) -> bool {
        self.entries.iter().any(|e| e.len == len && e.prefix_hash == prefix_hash)
    }

    /// Return `true` if any indexed entry matches a strict block-aligned prefix
    /// of `token_len` using only `index.json` metadata (no blob I/O).
    pub(super) fn has_prefix_match(&self, block_hashes: &[u64], token_len: usize) -> bool {
        self.entries.iter().any(|e| {
            e.len >= self.block_len
                && e.len < token_len
                && e.len.is_multiple_of(self.block_len)
                && block_hashes.get((e.len / self.block_len) - 1).copied() == Some(e.prefix_hash)
        })
    }

    /// Record a missed prompt's chained block hashes into the 5-entry rolling
    /// window and return the longest block-aligned prefix (`>= block_len`)
    /// appearing in at least `min_hits` entries.
    pub(super) fn record_miss(&mut self, block_hashes: &[u64], min_hits: usize) -> Option<usize> {
        if self.window.len() >= WINDOW_SIZE {
            let drop_n = self.window.len() - (WINDOW_SIZE - 1);
            self.window.drain(..drop_n);
        }
        self.window.push(block_hashes.to_vec());
        let mut matched_blocks = 0usize;
        for (idx, &hash) in block_hashes.iter().enumerate() {
            let hits = self
                .window
                .iter()
                .filter(|w| w.get(idx).copied() == Some(hash))
                .count();
            if hits >= min_hits {
                matched_blocks = idx + 1;
            } else {
                break;
            }
        }
        (matched_blocks > 0).then_some(matched_blocks * self.block_len)
    }

    pub(super) fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        let _ = write!(
            out,
            "{{\"version\":{},\"block_len\":{},\"next_seq\":{},\"window\":[",
            self.version, self.block_len, self.next_seq
        );
        for (wi, hashes) in self.window.iter().enumerate() {
            if wi > 0 {
                out.push(',');
            }
            out.push('[');
            for (hi, h) in hashes.iter().enumerate() {
                if hi > 0 {
                    out.push(',');
                }
                let _ = write!(out, "\"{h:016x}\"");
            }
            out.push(']');
        }
        out.push_str("],\"entries\":[");
        for (ei, entry) in self.entries.iter().enumerate() {
            if ei > 0 {
                out.push(',');
            }
            out.push_str("{\"file\":\"");
            push_escaped(&mut out, &entry.file);
            let _ = write!(
                out,
                "\",\"len\":{},\"prefix_hash\":\"{:016x}\",\"bytes\":{},\"last_used\":{}}}",
                entry.len, entry.prefix_hash, entry.bytes, entry.last_used
            );
        }
        out.push_str("]}");
        out
    }

    pub(super) fn from_json(input: &str) -> Option<Self> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let mut version = None;
        let mut block_len = None;
        let mut next_seq = 1u64;
        let mut window = Vec::new();
        let mut entries = Vec::new();
        p.expect(b'{')?;
        p.ws();
        if p.peek() == Some(b'}') {
            return None;
        }
        loop {
            let key = p.string()?;
            p.expect(b':')?;
            match key.as_str() {
                "version" => version = Some(u32::try_from(p.uint()?).ok()?),
                "block_len" => block_len = Some(usize::try_from(p.uint()?).ok()?),
                "next_seq" => next_seq = p.uint()?,
                "window" => window = p.window()?,
                "entries" => entries = p.entries()?,
                _ => return None,
            }
            p.ws();
            match p.next()? {
                b',' => {}
                b'}' => break,
                _ => return None,
            }
        }
        p.ws();
        if p.pos != p.bytes.len() {
            return None;
        }
        let version = version?;
        let block_len = block_len?;
        if block_len == 0 || window.len() > WINDOW_SIZE {
            return None;
        }
        Some(Self {
            version,
            block_len,
            next_seq,
            window,
            entries,
        })
    }
}

/// Reconcile orphaned blobs and abandoned temp files inside `dir` against `idx`.
pub(super) fn reconcile_orphans(dir: &Path, idx: &mut Index, own_tmp: Option<&str>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let indexed: HashSet<&str> = idx.entries.iter().map(|e| e.file.as_str()).collect();
    let mut on_disk = HashSet::new();
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if name.starts_with(".tmp-") && name.ends_with(".inkpfx") {
            if own_tmp != Some(name.as_str()) {
                let _ = lock::try_remove_abandoned_tmp(&entry.path());
            }
            continue;
        }
        // Skip other hidden/in-progress files (`.cache.lock`, `.index-*.tmp`).
        if name.starts_with('.') || !name.ends_with(".inkpfx") {
            continue;
        }
        if indexed.contains(name.as_str()) {
            on_disk.insert(name);
        } else {
            let _ = fs::remove_file(entry.path());
        }
    }
    idx.entries.retain(|e| on_disk.contains(e.file.as_str()));
}

/// Evict oldest FIFO entries from `idx` and `dir` to make room for `new_bytes`.
pub(super) fn evict_for(
    dir: &Path,
    idx: &mut Index,
    replacing: &str,
    new_bytes: u64,
    limits: &StoreLimits,
) {
    if let Some(pos) = idx.entries.iter().position(|e| e.file == replacing) {
        let old = idx.entries.remove(pos);
        let _ = fs::remove_file(dir.join(old.file));
    }
    idx.entries.sort_by_key(|e| e.last_used);
    while !idx.entries.is_empty()
        && (idx.entries.len() >= limits.max_entries
            || idx.total_bytes().saturating_add(new_bytes) > limits.max_bytes)
    {
        let evicted = idx.entries.remove(0);
        let _ = fs::remove_file(dir.join(evicted.file));
    }
}

/// Compute chained 64-bit block hashes for every complete `block_len` chunk of `tokens`.
pub(super) fn block_hashes(tokens: &[u32], block_len: usize) -> Vec<u64> {
    if block_len == 0 || tokens.len() < block_len {
        return Vec::new();
    }
    let mut seed = Sha256::new();
    seed.update(b"INKPFX-BLK-V1\0");
    seed.update(&(block_len as u64).to_le_bytes());
    let mut chain = seed.finalize();
    let count = tokens.len() / block_len;
    let mut out = Vec::with_capacity(count);
    for chunk in tokens.chunks_exact(block_len) {
        let mut h = Sha256::new();
        h.update(&chain);
        for &tok in chunk {
            h.update(&tok.to_le_bytes());
        }
        chain = h.finalize();
        let low: [u8; 8] = chain[..8].try_into().expect("8-byte prefix");
        out.push(u64::from_le_bytes(low));
    }
    out
}

fn push_escaped(out: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn expect(&mut self, ch: u8) -> Option<()> {
        self.ws();
        (self.next()? == ch).then_some(())
    }

    fn uint(&mut self) -> Option<u64> {
        self.ws();
        let start = self.pos;
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        std::str::from_utf8(&self.bytes[start..self.pos]).ok()?.parse::<u64>().ok()
    }

    fn hex_u64(&mut self) -> Option<u64> {
        let s = self.string()?;
        if s.len() != 16 {
            return None;
        }
        u64::from_str_radix(&s, 16).ok()
    }

    fn string(&mut self) -> Option<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.next() {
            match b {
                b'"' => return Some(out),
                b'\\' => match self.next()? {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    _ => return None,
                },
                c if c.is_ascii() && !c.is_ascii_control() => out.push(char::from(c)),
                _ => return None,
            }
        }
        None
    }

    fn window(&mut self) -> Option<Vec<Vec<u64>>> {
        self.expect(b'[')?;
        let mut rows = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(rows);
        }
        loop {
            self.expect(b'[')?;
            let mut row = Vec::new();
            self.ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
            } else {
                loop {
                    row.push(self.hex_u64()?);
                    self.ws();
                    match self.next()? {
                        b',' => {}
                        b']' => break,
                        _ => return None,
                    }
                }
            }
            rows.push(row);
            self.ws();
            match self.next()? {
                b',' => {}
                b']' => return Some(rows),
                _ => return None,
            }
        }
    }

    fn entries(&mut self) -> Option<Vec<IndexEntry>> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(items);
        }
        loop {
            items.push(self.entry()?);
            self.ws();
            match self.next()? {
                b',' => {}
                b']' => return Some(items),
                _ => return None,
            }
        }
    }

    fn entry(&mut self) -> Option<IndexEntry> {
        let mut file = None;
        let mut len = None;
        let mut prefix_hash = None;
        let mut bytes = None;
        let mut last_used = None;
        self.expect(b'{')?;
        loop {
            let key = self.string()?;
            self.expect(b':')?;
            match key.as_str() {
                "file" => file = Some(self.string()?),
                "len" => len = Some(usize::try_from(self.uint()?).ok()?),
                "prefix_hash" => prefix_hash = Some(self.hex_u64()?),
                "bytes" => bytes = Some(self.uint()?),
                "last_used" => last_used = Some(self.uint()?),
                _ => return None,
            }
            self.ws();
            match self.next()? {
                b',' => {}
                b'}' => break,
                _ => return None,
            }
        }
        let file = file?;
        if file.is_empty() || file.contains('/') || file.contains('\\') || file.contains("..") {
            return None;
        }
        Some(IndexEntry {
            file,
            len: len?,
            prefix_hash: prefix_hash?,
            bytes: bytes?,
            last_used: last_used?,
        })
    }
}
