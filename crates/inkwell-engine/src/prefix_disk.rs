//! Persistent SSD system-prompt KV cache with 3-of-5 wear protection and LCP.

use std::collections::HashSet;
use std::fs;
use std::io::{self, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use inkwell_core::runtime_config::{RuntimeConfig, RuntimeSetting};
use inkwell_core::{Error, Result};

mod blob;
mod index;
mod lock;
mod sha256;

#[cfg(test)]
pub(crate) use blob::model_fingerprint;
use index::{Index, IndexEntry, block_hashes};

/// Magic header for every serialized prefix blob.
pub(crate) const MAGIC: &[u8; 8] = b"INKPFX01";
/// On-disk format version; bumping invalidates older checkpoints cleanly.
pub(crate) const FORMAT_VERSION: u32 = 1;
/// Hard entry cap per `(model_fingerprint, compat_tag)` directory.
pub(crate) const MAX_ENTRIES: usize = 3;
/// Hard byte cap per `(model_fingerprint, compat_tag)` directory (512 MiB).
pub(crate) const MAX_TOTAL_BYTES: u64 = 512 * 1024 * 1024;
/// Default promotion threshold within the 5-entry rolling window.
pub(crate) const DEFAULT_MIN_HITS: usize = 3;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Key uniquely scoping cached prefix blobs to one model and runtime layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModelKey {
    pub(crate) family: String,
    pub(crate) format_version: u32,
    pub(crate) fingerprint: String,
    pub(crate) compat_tag: String,
    pub(crate) block_len: usize,
}

impl ModelKey {
    pub(crate) fn new(
        family: &str,
        format_version: u32,
        fingerprint: &str,
        compat_tag: &str,
        block_len: usize,
    ) -> Self {
        Self {
            family: sanitize_tag(family),
            format_version,
            fingerprint: sanitize_tag(fingerprint),
            compat_tag: sanitize_tag(compat_tag),
            block_len,
        }
    }

    pub(crate) fn subdir_name(&self) -> String {
        format!(
            "{}-v{}-{}-{}",
            self.family, self.format_version, self.fingerprint, self.compat_tag
        )
    }
}

/// Limits and wear-guard settings for a [`DiskStore`].
#[derive(Debug, Clone)]
pub(crate) struct StoreLimits {
    pub(crate) min_hits: usize,
    pub(crate) max_entries: usize,
    pub(crate) max_bytes: u64,
}

impl Default for StoreLimits {
    fn default() -> Self {
        Self {
            min_hits: DEFAULT_MIN_HITS,
            max_entries: MAX_ENTRIES,
            max_bytes: MAX_TOTAL_BYTES,
        }
    }
}

/// Validated prefix cache hit loaded from disk without copying the payload.
#[derive(Debug)]
pub(crate) struct CacheHit {
    pub(crate) boundary: usize,
    buf: Vec<u8>,
    payload: Range<usize>,
}

impl CacheHit {
    pub(crate) fn payload(&self) -> &[u8] {
        &self.buf[self.payload.clone()]
    }
}

/// Outcome of a read-only lookup plus optional miss-window update.
#[derive(Debug)]
pub(crate) enum Lookup {
    /// Valid cached prefix found on disk (zero disk writes performed).
    Hit(CacheHit),
    /// Cold miss; the rolling window hit `min_hits` at this block-aligned prefix length.
    Promote(usize),
    /// Cold miss below the promotion threshold (or already stored at that prefix).
    Miss,
}

/// Persistent prefix store for one `(model_fingerprint, compat_tag)` pair.
#[derive(Debug)]
pub(crate) struct DiskStore {
    dir: PathBuf,
    key: ModelKey,
    limits: StoreLimits,
    warned_corrupt: AtomicBool,
    writes: AtomicU64,
}

impl DiskStore {
    pub(crate) fn is_enabled(cfg: &RuntimeConfig) -> bool {
        match cfg.setting("INKWELL_PREFIX_DISK_CACHE") {
            Some(RuntimeSetting::Switch(v)) => *v,
            _ => matches!(cfg.setting("INKWELL_PREFIX_CACHE_DIR"), Some(RuntimeSetting::Path(p)) if !p.as_os_str().is_empty()),
        }
    }

    /// Open a store using the global runtime config, returning `None` when disabled
    /// or when no cache directory / model fingerprint is available.
    pub(crate) fn open_for_model(
        model_dir: &Path,
        family: &str,
        compat_tag: &str,
        block_len: usize,
    ) -> Option<Self> {
        let cfg = RuntimeConfig::global().ok()?;
        if !Self::is_enabled(cfg) || block_len == 0 {
            return None;
        }
        let min_hits = match cfg.setting("INKWELL_PREFIX_CACHE_MIN_HITS") {
            Some(RuntimeSetting::Count(v)) => (*v).clamp(1, 5),
            _ => DEFAULT_MIN_HITS,
        };
        let root = cfg.prefix_cache_dir()?;
        let fingerprint = match blob::model_fingerprint(model_dir) {
            Ok(fp) => fp,
            Err(err) => {
                eprintln!("prefix-cache: disabled for {}: {err}", model_dir.display());
                return None;
            }
        };
        let key = ModelKey::new(family, FORMAT_VERSION, &fingerprint, compat_tag, block_len);
        let limits = StoreLimits {
            min_hits,
            ..StoreLimits::default()
        };
        Some(Self::open_with_limits(root, key, limits))
    }

    pub(crate) fn open_with_limits(root: &Path, key: ModelKey, limits: StoreLimits) -> Self {
        let dir = root.join(key.subdir_name());
        Self {
            dir,
            key,
            limits,
            warned_corrupt: AtomicBool::new(false),
            writes: AtomicU64::new(0),
        }
    }

    pub(crate) fn block_len(&self) -> usize {
        self.key.block_len
    }

    #[cfg(test)]
    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    #[cfg(test)]
    pub(crate) fn write_count(&self) -> u64 {
        self.writes.load(Ordering::Relaxed)
    }

    /// Read-only on healthy hits: returns the longest valid cached prefix strictly
    /// shorter than `tokens.len()` without writing anything to disk. Any missing or
    /// corrupt blobs encountered along the way are invalidated from `index.json` so
    /// future requests can promote and rebuild them.
    #[cfg(test)]
    pub(crate) fn lookup(&self, tokens: &[u32]) -> Option<CacheHit> {
        let (hit, invalid) = self.lookup_inner(tokens);
        if !invalid.is_empty() {
            self.invalidate_entries(&invalid);
        }
        hit
    }

    fn lookup_inner(&self, tokens: &[u32]) -> (Option<CacheHit>, Vec<(String, u64)>) {
        if tokens.len() <= self.key.block_len {
            return (None, Vec::new());
        }
        let Some(idx) = self.load_index_readonly() else {
            return (None, Vec::new());
        };
        let mut candidates: Vec<&IndexEntry> = idx
            .entries
            .iter()
            .filter(|e| e.len >= self.key.block_len && e.len < tokens.len())
            .collect();
        candidates.sort_by_key(|a| std::cmp::Reverse(a.len));
        let mut invalid = Vec::new();
        for entry in candidates {
            let path = self.dir.join(&entry.file);
            match blob::read_and_verify(&path, &self.key, entry.len, tokens) {
                Ok(Some(hit)) => return (Some(hit), invalid),
                Ok(None) => {}
                Err(()) => {
                    self.warn_corrupt(&path, "invalid or truncated blob");
                    invalid.push((entry.file.clone(), entry.last_used));
                }
            }
        }
        (None, invalid)
    }

    /// Perform a zero-write lookup on healthy hits; on a miss, invalidate any
    /// missing/corrupt blobs, update the 5-entry rolling window atomically, and
    /// report whether the prompt reached `min_hits` for promotion.
    pub(crate) fn lookup_or_promote(&self, tokens: &[u32]) -> Lookup {
        let (hit, invalid) = self.lookup_inner(tokens);
        if let Some(hit) = hit {
            if !invalid.is_empty() {
                self.invalidate_entries(&invalid);
            }
            return Lookup::Hit(hit);
        }
        self.record_miss_with_invalid(tokens, &invalid)
            .map_or(Lookup::Miss, Lookup::Promote)
    }

    /// Append a missed prompt's block hashes to `index.json` atomically and return
    /// the longest block-aligned LCP reaching `min_hits` (if not already cached).
    #[cfg(test)]
    pub(crate) fn record_miss(&self, tokens: &[u32]) -> Option<usize> {
        self.record_miss_with_invalid(tokens, &[])
    }

    fn record_miss_with_invalid(&self, tokens: &[u32], invalid: &[(String, u64)]) -> Option<usize> {
        let hashes = block_hashes(tokens, self.key.block_len);
        if hashes.is_empty() && invalid.is_empty() {
            return None;
        }
        let _lock = self.acquire_lock()?;
        let mut idx = self
            .load_index_readonly()
            .unwrap_or_else(|| Index::new(self.key.format_version, self.key.block_len));
        self.remove_invalid_files(&mut idx, invalid);
        let promote = (!hashes.is_empty())
            .then(|| idx.record_miss(&hashes, self.limits.min_hits))
            .flatten();
        if let Err(err) = self.write_index_atomic(&idx) {
            self.warn_corrupt(&self.dir.join("index.json"), &err.to_string());
            return None;
        }
        let target = promote?;
        let prefix_hash = hashes.get((target / self.key.block_len).checked_sub(1)?)?;
        (!idx.has_exact(target, *prefix_hash)).then_some(target)
    }

    fn invalidate_entries(&self, invalid: &[(String, u64)]) {
        if invalid.is_empty() {
            return;
        }
        let Some(_lock) = self.acquire_existing_lock() else { return };
        let Some(mut idx) = self.load_index_readonly() else { return };
        if self.remove_invalid_files(&mut idx, invalid) {
            if let Err(err) = self.write_index_atomic(&idx) {
                self.warn_corrupt(&self.dir.join("index.json"), &err.to_string());
            }
        }
    }

    fn acquire_lock(&self) -> Option<lock::FileLock> {
        if let Err(err) = blob::create_private_dir(&self.dir) {
            self.warn_corrupt(&self.dir, &err.to_string());
            return None;
        }
        self.acquire_existing_lock()
    }

    fn acquire_existing_lock(&self) -> Option<lock::FileLock> {
        if !self.dir.exists() {
            return None;
        }
        lock::lock_cache_dir(&self.dir)
            .map_err(|err| self.warn_corrupt(&self.dir.join(".cache.lock"), &err.to_string()))
            .ok()
    }

    fn remove_invalid_files(&self, idx: &mut Index, invalid: &[(String, u64)]) -> bool {
        let mut changed = false;
        for (file, last_used) in invalid {
            if let Some(pos) = idx.entries.iter().position(|e| e.file == *file && e.last_used == *last_used) {
                idx.entries.remove(pos);
                let _ = fs::remove_file(self.dir.join(file));
                changed = true;
            }
        }
        changed
    }

    /// Save a prefix blob atomically via `tmp + rename`, enforcing hard FIFO caps
    /// (evicting oldest insertion order so cache hits perform zero disk writes).
    /// Returns `Ok(true)` if saved, `Ok(false)` if skipped due to size/caps/empty.
    pub(crate) fn save_streaming(
        &self,
        tokens: &[u32],
        payload_len: usize,
        write_payload: impl FnOnce(&mut dyn Write) -> Result<()>,
    ) -> Result<bool> {
        if tokens.is_empty() || !tokens.len().is_multiple_of(self.key.block_len) {
            return Ok(false);
        }
        let hashes = block_hashes(tokens, self.key.block_len);
        let Some(&prefix_hash) = hashes.last() else {
            return Ok(false);
        };
        let header_len = blob::header_len(&self.key, tokens.len());
        let total_len = u64::try_from(header_len)
            .ok()
            .and_then(|h| h.checked_add(u64::try_from(payload_len).ok()?))
            .and_then(|n| n.checked_add(32))
            .ok_or_else(|| Error::Invalid("prefix blob size overflow".into()))?;
        if total_len > self.limits.max_bytes {
            return Ok(false);
        }
        blob::create_private_dir(&self.dir)?;
        let tmp_name = format!(".tmp-{}-{}.inkpfx", std::process::id(), TMP_SEQ.fetch_add(1, Ordering::Relaxed));
        let tmp_path = self.dir.join(&tmp_name);
        let tmp_lock = {
            let _dir_lock = lock::lock_cache_dir(&self.dir)?;
            lock::create_locked_tmp(&tmp_path)?
        };
        if let Err(err) =
            blob::write_blob(tmp_lock.file(), &self.key, tokens, payload_len, write_payload)
        {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        let file_name = format!("pfx-{prefix_hash:016x}-{}.inkpfx", tokens.len());
        let final_path = self.dir.join(&file_name);
        let _dir_lock = lock::lock_cache_dir(&self.dir)?;
        let mut idx = self
            .load_index_readonly()
            .unwrap_or_else(|| Index::new(self.key.format_version, self.key.block_len));
        self.reconcile_orphans(&mut idx, Some(&tmp_name));
        self.evict_for(&mut idx, &file_name, total_len);
        if let Err(err) = fs::rename(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(Error::Io(err));
        }
        self.writes.fetch_add(1, Ordering::Relaxed);
        let seq = idx.bump_seq();
        idx.entries.retain(|e| e.file != file_name);
        idx.entries.push(IndexEntry {
            file: file_name,
            len: tokens.len(),
            prefix_hash,
            bytes: total_len,
            last_used: seq,
        });
        self.write_index_atomic(&idx)?;
        Ok(true)
    }

    #[cfg(test)]
    pub(crate) fn save(&self, tokens: &[u32], payload: &[u8]) -> Result<bool> {
        self.save_streaming(tokens, payload.len(), |w| {
            w.write_all(payload)?;
            Ok(())
        })
    }

    pub(crate) fn warn_corrupt(&self, path: &Path, reason: &str) {
        if !self.warned_corrupt.swap(true, Ordering::Relaxed) {
            eprintln!("prefix-cache: ignoring {}: {reason}", path.display());
        }
    }

    fn reconcile_orphans(&self, idx: &mut Index, own_tmp: Option<&str>) {
        let Ok(entries) = fs::read_dir(&self.dir) else {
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

    fn evict_for(&self, idx: &mut Index, replacing: &str, new_bytes: u64) {
        if let Some(pos) = idx.entries.iter().position(|e| e.file == replacing) {
            let old = idx.entries.remove(pos);
            let _ = fs::remove_file(self.dir.join(old.file));
        }
        idx.entries.sort_by_key(|e| e.last_used);
        while !idx.entries.is_empty()
            && (idx.entries.len() >= self.limits.max_entries
                || idx.total_bytes().saturating_add(new_bytes) > self.limits.max_bytes)
        {
            let evicted = idx.entries.remove(0);
            let _ = fs::remove_file(self.dir.join(evicted.file));
        }
    }

    fn load_index_readonly(&self) -> Option<Index> {
        let path = self.dir.join("index.json");
        let text = match fs::read_to_string(&path) {
            Ok(t) => t,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return None,
            Err(err) => {
                self.warn_corrupt(&path, &err.to_string());
                return None;
            }
        };
        let Some(idx) = Index::from_json(&text) else {
            self.warn_corrupt(&path, "corrupt index.json");
            return None;
        };
        if idx.version != self.key.format_version || idx.block_len != self.key.block_len {
            self.warn_corrupt(&path, "index version or block_len mismatch");
            return None;
        }
        Some(idx)
    }

    fn write_index_atomic(&self, idx: &Index) -> Result<()> {
        blob::create_private_dir(&self.dir)?;
        let tmp_name = format!(".index-{}-{}.tmp", std::process::id(), TMP_SEQ.fetch_add(1, Ordering::Relaxed));
        let tmp_path = self.dir.join(tmp_name);
        let final_path = self.dir.join("index.json");
        let json = idx.to_json();
        let res = (|| -> Result<()> {
            let mut file = blob::create_private_file(&tmp_path)?;
            file.write_all(json.as_bytes())?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(err) = res {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        if let Err(err) = fs::rename(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(Error::Io(err));
        }
        self.writes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

fn sanitize_tag(raw: &str) -> String {
    raw.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
                char::from(b.to_ascii_lowercase())
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
