use std::collections::HashMap;
use std::path::{Path, PathBuf};

use inkwell_core::{Error, Result};
use memmap2::Advice;

use super::{ModelDir, ParsedShard, Shard, TensorEntry, name_hash};
use super::shard::parse_shard;

#[cfg(target_os = "linux")]
#[test]
fn offset_advice_crosses_pages_and_stops_at_tensor_end() {
    let root = std::env::temp_dir().join(format!("inkwell-advice-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let mut header = br#"{"row":{"dtype":"U8","shape":[4097],"data_offsets":[0,4097]}}"#.to_vec();
    header.resize(4088, b' ');
    let mut file = 4088_u64.to_le_bytes().to_vec();
    file.extend(header);
    file.resize(8193, 0x37);
    std::fs::write(root.join("test.safetensors"), file).unwrap();
    let model = ModelDir::open(&root).unwrap();
    let tensor = &model.tensors()[0];
    for (off, len, expected) in [(0, 4096, (4096, 4096)), (4095, 32, (8191, 2))] {
        assert_eq!(model.advice_offset(tensor, off, len).unwrap(), expected);
        model.advise_willneed_offset(tensor, off, len).unwrap();
        model.advise_dontneed_offset(tensor, off, len).unwrap();
    }
    assert!(model.advise_willneed_offset(tensor, 4097, 1).is_err());
    assert!(model.advise_dontneed_offset(tensor, 4097, 1).is_err());
    assert_eq!(model.data(tensor).unwrap(), &[0x37; 4097]);
    drop(model);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[test]
fn releasing_tensor_pages_preserves_data_on_refault() {
    let root = std::env::temp_dir().join(format!("inkwell-release-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let mut header = br#"{"row":{"dtype":"U8","shape":[8193],"data_offsets":[0,8193]}}"#.to_vec();
    header.resize(4088, b' ');
    let mut file = 4088_u64.to_le_bytes().to_vec();
    file.extend(header);
    file.resize(4096 + 8193, 0x5a);
    std::fs::write(root.join("test.safetensors"), file).unwrap();
    let model = ModelDir::open(&root).unwrap();
    let tensor = &model.tensors()[0];
    let before = model.data(tensor).unwrap().to_vec();
    assert_eq!(before.len(), 8193);
    assert!(before.iter().all(|&b| b == 0x5a));
    model.advise_dontneed_tensors([tensor]);
    assert_eq!(model.data(tensor).unwrap(), before.as_slice());
    model.advise_dontneed_tensors([tensor]);
    assert_eq!(model.data(tensor).unwrap(), before.as_slice());
    drop(model);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(super) fn whole_pages(start: u64, end: u64, page: u64) -> Option<(i64, i64)> {
    if !page.is_power_of_two() {
        return None;
    }
    let start = start.checked_add(page - 1)? & !(page - 1);
    let end = end & !(page - 1);
    (start < end).then_some(())?;
    i64::try_from(end).ok()?;
    Some((i64::try_from(start).ok()?, i64::try_from(end - start).ok()?))
}

#[cfg(target_os = "linux")]
fn coalesced_spans<T: Ord + Copy>(mut spans: Vec<(u32, T, T)>) -> impl Iterator<Item = (u32, T, T)> {
    spans.sort_unstable();
    let mut spans = spans.into_iter().peekable();
    std::iter::from_fn(move || {
        let (shard, start, mut end) = spans.next()?;
        while let Some((_, _, next_end)) = spans.next_if(|&(s, a, _)| s == shard && a <= end) {
            end = end.max(next_end);
        }
        Some((shard, start, end))
    })
}

#[cfg(target_os = "linux")]
#[test]
fn prefetch_coalesces_touching_pages_not_gaps_or_shards() {
    let unit = 4096;
    let spans = vec![(0, 4 * unit, 5 * unit), (0, unit, 3 * unit),
        (1, 0, unit), (0, 0, 2 * unit), (0, unit, 2 * unit)];
    assert_eq!(coalesced_spans(spans).collect::<Vec<_>>(),
        [(0, 0, 3 * unit), (0, 4 * unit, 5 * unit), (1, 0, unit)]);
}

impl ModelDir {
/// Open a checkpoint directory: map every `*.safetensors` file, parse all  headers in parallel, and classify the EXL3 tensors in one walk.
///  # Errors
/// [`Error::Io`] when the directory cannot be read, [`Error::Format`]  when a shard header is malformed or names collide.
///  # Panics
    /// Never.
    pub fn open(dir: &Path) -> Result<Self> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(Error::Format(format!(
                "no safetensors files in {}",
                dir.display()
            )));
        }
        // Parallel header parse: mmap + JSON decode per shard on its thread.
        let parsed: Vec<Result<(Shard, ParsedShard)>> = std::thread::scope(|scope| {
            let jobs: Vec<_> = paths
                .iter()
                .map(|p| scope.spawn(move || parse_shard(p)))
                .collect();
            jobs.into_iter().map(|j| j.join().expect("shard parser panicked")).collect()
        });
        let mut shards = Vec::with_capacity(parsed.len());
        let mut metadata = HashMap::new();
        let mut tensors = Vec::new();

        for (si, result) in parsed.into_iter().enumerate() {
            let (shard, parsed) = result?;
            metadata.extend(parsed.metadata);
            tensors.reserve(parsed.tensors.len());
            for (name, h) in parsed.tensors {
                tensors.push(TensorEntry {
                    name: name.into_boxed_str(),
                    dtype: h.dtype,
                    shape: h.shape,
                    offset: h.offset,
                    len: h.len,
                    shard: u32::try_from(si).expect("shard count bounded by u32"),
                });
            }
            shards.push(shard);
        }
        // One sort replaces a 128k-entry hash index: load-time lookups are
        // binary searches, and equal names from duplicate shards resolve to
        // the last (highest-shard) copy, so `rexl3-*` shadows `model-*`.
        // Sort by contiguous (name-hash, shard) keys: u64 compares instead of
        // string compares on 100k+ entries; equal names order by shard id so
        // the rexl3 duplicate copies shadow the model-* originals.
        #[expect(clippy::cast_possible_truncation, reason = "tensor count fits u32")]
        let mut keys: Vec<(u64, u32, u32)> = tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (name_hash(&t.name), t.shard, i as u32))
            .collect();
        keys.sort_unstable();
        if keys.windows(2).any(|w| (w[0].0, w[0].1) == (w[1].0, w[1].1)) {
            // Preserve the original tie order for collisions within a shard.
            tensors.sort_unstable_by(|a, b| a.name.cmp(&b.name));
            for (i, t) in tensors.iter().enumerate() {
                keys[i] = (name_hash(&t.name), t.shard, u32::try_from(i).expect("tensor ids fit u32"));
            }
            keys.sort_unstable();
        }
        let hashes: Vec<u64> = keys.iter().map(|k| k.0).collect();
        let mut destinations = vec![0usize; keys.len()];
        for (dest, (_, _, source)) in keys.into_iter().enumerate() {
            destinations[source as usize] = dest;
        }
        for i in 0..tensors.len() {
            while destinations[i] != i {
                let dest = destinations[i];
                tensors.swap(i, dest);
                destinations.swap(i, dest);
            }
        }
        let mut dir = Self {
            shards,
            hashes,
            tensors,
            metadata,
            exl3: Vec::new(),
            experts: Vec::new(),
            ngram: None,
        };
        dir.classify();
        Ok(dir)
    }

    /// Tensor entry by checkpoint name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorEntry> {
        let h = name_hash(name);
        let at = self.hashes.binary_search(&h).ok()?;
        // The hash-equal run is contiguous; the last exact match wins so a
        // duplicate shard copy shadows the earlier one.
        let mut lo = at;
        while lo > 0 && self.hashes[lo - 1] == h {
            lo -= 1;
        }
        let mut found = None;
        for i in lo..self.hashes.len() {
            if self.hashes[i] != h {
                break;
            }
            if self.tensors[i].name.as_ref() == name {
                found = Some(i);
            }
        }
        found.map(|i| &self.tensors[i])
    }

    /// All tensors, sorted by name.
    #[must_use]
    pub fn tensors(&self) -> &[TensorEntry] {
        &self.tensors
    }

    /// Number of mapped safetensors shards in this checkpoint.
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Total mapped byte length across all safetensors shards.
    #[must_use]
    pub fn shard_bytes(&self) -> usize {
        self.shards
            .iter()
            .fold(0usize, |acc, s| acc.saturating_add(s.mmap.len()))
    }

    /// The mapped bytes of one tensor.
///  # Errors
    /// [`Error::Format`] when the stored range leaves the shard.
    pub fn data(&self, t: &TensorEntry) -> Result<&[u8]> {
        let shard = &self.shards[t.shard as usize];
        let start = usize::try_from(shard.data_start.saturating_add(t.offset))
            .map_err(|_| Error::Format("tensor offset past address space".to_owned()))?;
        let end = start.saturating_add(usize::try_from(t.len).unwrap_or(usize::MAX));
        if end > shard.mmap.len() {
            return Err(Error::Format(format!(
                "tensor {} range {start}..{end} leaves shard {}",
                t.name,
                shard.path.display()
            )));
        }
        Ok(&shard.mmap[start..end])
    }

    /// Best-effort eviction advice for full pages wholly inside a copied tensor.
    pub fn advise_dontneed_range(&self, t: &TensorEntry) {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            use std::os::fd::AsRawFd;
            extern "C" {
                fn getpagesize() -> std::ffi::c_int;
                fn posix_fadvise(fd: std::ffi::c_int, offset: i64, len: i64, advice: std::ffi::c_int) -> std::ffi::c_int;
            }
            let Some(shard) = self.shards.get(t.shard as usize) else { return; };
            let Some(start) = shard.data_start.checked_add(t.offset) else { return; };
            let Some(end) = start.checked_add(t.len) else { return; };
            if end > shard.mmap.len() as u64 { return; }
            // SAFETY: getpagesize has no preconditions.
            let Ok(page) = u64::try_from(unsafe { getpagesize() }) else { return; };
            if let Some((off, len)) = whole_pages(start, end, page) {
                // SAFETY: live fd, validated file-relative range; advice is nonbinding.
                let _ = unsafe { posix_fadvise(shard.file.as_raw_fd(), off, len, 4) };
            }
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let _ = t;
    }

    /// The mapped bytes of a tensor by name.
///  # Errors
    /// [`Error::Format`] when the name is unknown or the range is bad.
    pub fn data_by_name(&self, name: &str) -> Result<&[u8]> {
        let t = self
            .tensor(name)
            .ok_or_else(|| Error::Format(format!("unknown tensor {name}")))?;
        self.data(t)
    }

    /// `madvise` one shard's whole mapping (a table's keep-out policy: the
    /// Engram shards drop their pages after every read so a 10 GB random
    /// table never competes with the expert tier for page cache).
    ///
    /// # Errors
    /// [`Error::Io`] when the `madvise` call fails; [`Error::Format`] when
    /// the shard id is out of range.
    pub fn advise_shard(&self, shard: usize, advice: Advice) -> Result<()> {
        let s = self
            .shards
            .get(shard)
            .ok_or_else(|| Error::Format(format!("shard {shard} out of range")))?;
        s.mmap.advise(advice)
            .map_err(|e| Error::Io(std::io::Error::other(e)))
    }

    /// Drop one shard's cached pages (`MADV_DONTNEED` over the whole
    /// mapping: only touched pages exist, so this is cheap and keeps a
    /// huge sparse-read table out of the page cache).
    ///
    /// # Safety
    /// `MADV_DONTNEED` is unchecked advice (a private dirty mapping would
    /// lose writes); the shard maps are read-only and file-backed, so
    /// dropped pages re-fault from the file with no loss.
    ///
    /// # Errors
    /// As [`advise_shard`](Self::advise_shard).
    pub fn drop_shard_pages(&self, shard: usize) -> Result<()> {
        let s = self
            .shards
            .get(shard)
            .ok_or_else(|| Error::Format(format!("shard {shard} out of range")))?;
        // SAFETY: read-only file-backed mapping; see the doc comment.
        unsafe { s.mmap.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) }
            .map_err(|e| Error::Io(std::io::Error::other(e)))
    }

    /// `madvise` one tensor's shard range (e.g. `WILLNEED` to prefault the
    /// expert tier after load).
    ///
    /// # Errors
    /// [`Error::Format`] when the tensor's range leaves its shard;
    /// [`Error::Io`] when the `madvise` call fails.
    pub fn advise_tensor(&self, t: &TensorEntry, advice: Advice) -> Result<()> {
        let shard = &self.shards[t.shard as usize];
        let start = usize::try_from(shard.data_start.saturating_add(t.offset))
            .map_err(|_| Error::Format("tensor offset past address space".to_owned()))?;
        let len = usize::try_from(t.len).unwrap_or(usize::MAX);
        shard
            .mmap
            .advise_range(advice, start, len)
            .map_err(|e| Error::Io(std::io::Error::other(e)))
    }

    /// Prefetch the mapped pages intersecting a tensor byte range.
    ///
    /// # Errors
    /// Returns an error for invalid ranges or failed advice.
    pub fn advise_willneed_offset(&self, t: &TensorEntry, off: usize, len: usize) -> Result<()> {
        let (start, len) = self.advice_offset(t, off, len)?;
        self.shards[t.shard as usize].mmap.advise_range(Advice::WillNeed, start, len)
            .map_err(|e| Error::Io(std::io::Error::other(e)))
    }

    /// Best-effort prefetch of just the pages intersecting the supplied tensors.
    #[cfg(target_os = "linux")]
    pub fn prefetch_tensors<'a>(&self, tensors: impl IntoIterator<Item = &'a TensorEntry>) {
        extern "C" { fn getpagesize() -> std::ffi::c_int; }
        // SAFETY: getpagesize has no preconditions.
        let Ok(page) = usize::try_from(unsafe { getpagesize() }) else { return; };
        if page == 0 { return; }
        let spans = tensors.into_iter().filter_map(|t| {
            let map = self.shards.get(t.shard as usize)?;
            let start = usize::try_from(map.data_start.checked_add(t.offset)?).ok()?;
            let len = usize::try_from(t.len).ok()?;
            let end = start.checked_add(len)?;
            if len == 0 || end > map.mmap.len() { return None; }
            Some((t.shard, start / page * page, end.checked_next_multiple_of(page)?.min(map.mmap.len())))
        }).collect();
        for (shard, start, end) in coalesced_spans(spans) {
            let _ = self.shards[shard as usize].mmap.advise_range(Advice::WillNeed, start, end - start);
        }
    }

    /// Best-effort release of the full file pages wholly inside the supplied
    /// tensors: `MADV_DONTNEED` on the immutable mapping clears our PTEs, then
    /// `POSIX_FADV_DONTNEED` drops the clean page cache for the same spans.
    pub fn advise_dontneed_tensors<'a>(&self, tensors: impl IntoIterator<Item = &'a TensorEntry>) {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            use std::os::fd::AsRawFd;
            extern "C" {
                fn getpagesize() -> std::ffi::c_int;
                fn posix_fadvise(fd: std::ffi::c_int, offset: i64, len: i64, advice: std::ffi::c_int) -> std::ffi::c_int;
            }
            // SAFETY: getpagesize has no preconditions.
            let Ok(page) = u64::try_from(unsafe { getpagesize() }) else { return; };
            if page == 0 { return; }
            let spans = tensors.into_iter().filter_map(|t| {
                let shard = self.shards.get(t.shard as usize)?;
                let start = shard.data_start.checked_add(t.offset)?;
                let end = start.checked_add(t.len)?;
                if t.len == 0 || end > shard.mmap.len() as u64 { return None; }
                let (start, len) = whole_pages(start, end, page)?;
                Some((t.shard, start, start.checked_add(len)?))
            }).collect();
            for (shard, start, end) in coalesced_spans(spans) {
                let Some(map) = self.shards.get(shard as usize) else { continue; };
                let Ok(off) = usize::try_from(start) else { continue; };
                let Ok(len) = usize::try_from(end - start) else { continue; };
                // SAFETY: immutable file-backed mapping; whole pages inside the mapped file.
                let _ = unsafe { map.mmap.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, off, len) };
                // SAFETY: live fd, validated file-relative range; advice is nonbinding.
                let _ = unsafe { posix_fadvise(map.file.as_raw_fd(), start, end - start, 4) };
            }
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let _ = tensors;
    }

    /// Drop the mapped pages intersecting a tensor byte range.
    ///
    /// # Errors
    /// Returns an error for invalid ranges or failed advice.
    pub fn advise_dontneed_offset(&self, t: &TensorEntry, off: usize, len: usize) -> Result<()> {
        let (start, len) = self.advice_offset(t, off, len)?;
        // SAFETY: immutable file-backed mapping; see drop_shard_pages.
        unsafe { self.shards[t.shard as usize].mmap.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, start, len) }
            .map_err(|e| Error::Io(std::io::Error::other(e)))
    }

    fn advice_offset(&self, t: &TensorEntry, off: usize, len: usize) -> Result<(usize, usize)> {
        let data = self.data(t)?;
        if len == 0 || off >= data.len() {
            return Err(Error::Format("tensor advice range out of bounds".into()));
        }
        let shard = &self.shards[t.shard as usize];
        let start = usize::try_from(shard.data_start.saturating_add(t.offset))
            .map_err(|_| Error::Format("tensor offset past address space".into()))?;
        // memmap2 rounds the address down and extends the length by the page offset.
        Ok((start + off, len.min(data.len() - off)))
    }

    /// Drop one tensor's cached pages (its shard range). After the loader
    /// has copied the device-resident weights to VRAM, their host pages are
    /// dead weight against the cgroup's memory cap; the expert tier and the
    /// embedding table are the only host ranges re-read at decode time.
    ///
    /// # Safety
    /// As [`drop_shard_pages`](Self::drop_shard_pages).
    ///
    /// # Errors
    /// [`Error::Format`] when the tensor's range leaves its shard.
    pub fn drop_tensor_pages(&self, t: &TensorEntry) -> Result<()> {
        let shard = &self.shards[t.shard as usize];
        let start = usize::try_from(shard.data_start.saturating_add(t.offset))
            .map_err(|_| Error::Format("tensor offset past address space".to_owned()))?;
        let len = usize::try_from(t.len).unwrap_or(usize::MAX);
        // SAFETY: read-only file-backed mapping; see drop_shard_pages.
        unsafe {
            shard
                .mmap
                .unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, start, len)
        }
        .map_err(|e| Error::Io(std::io::Error::other(e)))
    }
}
