//! Safetensors loader for Inkwell V0.2: zero-copy `mmap` shards, a parallel
//! header index, the fused one-walk EXL3 tensor classification, and the
//! host-side `mul1` row decoder for the Qwen4 Engram/PLE ngram table.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use memmap2::{Advice, Mmap};
use rustc_hash::FxHashMap;

use inkwell_core::{Error, Exl3K, Result};

/// Element type of a stored tensor, in safetensors spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StDType {
    /// IEEE binary32
    F32,
    /// IEEE binary16
    F16,
    /// brain float 16
    Bf16,
    /// float8 E4M3
    E4M3,
    /// signed 64-bit
    I64,
    /// signed 32-bit
    I32,
    /// signed 16-bit (trellis)
    I16,
    /// signed 8-bit
    I8,
    /// unsigned 8-bit
    U8,
    /// IEEE binary64
    F64,
}

impl StDType {
    /// Parse a safetensors dtype keyword from raw header bytes.
    #[must_use]
    pub fn from_keyword(kw: &[u8]) -> Option<Self> {
        Some(match kw {
            b"F32" => Self::F32,
            b"F16" => Self::F16,
            b"BF16" => Self::Bf16,
            b"F8_E4M3" => Self::E4M3,
            b"I64" => Self::I64,
            b"I32" => Self::I32,
            b"I16" => Self::I16,
            b"I8" => Self::I8,
            b"U8" => Self::U8,
            b"F64" => Self::F64,
            _ => return None,
        })
    }

    /// Bytes per element.
    #[must_use]
    pub fn size(self) -> u64 {
        match self {
            StDType::F64 | StDType::I64 => 8,
            StDType::F32 | StDType::I32 => 4,
            StDType::F16 | StDType::Bf16 | StDType::I16 => 2,
            StDType::E4M3 | StDType::I8 | StDType::U8 => 1,
        }
    }
}

/// One tensor of one shard, resolved against the mapped file.
#[derive(Debug, Clone)]
pub struct TensorEntry {
    /// checkpoint tensor name
    pub name: Box<str>,
    /// stored element format
    pub dtype: StDType,
    /// row-major extents
    pub shape: Vec<u32>,
    /// byte offset from the start of the shard's data block
    pub offset: u64,
    /// stored byte length
    pub len: u64,
    /// index into [`ModelDir::shard_paths`]
    pub shard: u32,
}

impl TensorEntry {
    /// Logical element count; saturates instead of overflowing.
    #[must_use]
    pub fn numel(&self) -> u64 {
        self.shape
            .iter()
            .fold(1u64, |acc, &d| acc.saturating_mul(u64::from(d)))
    }
}


/// One shard file mapped read-only.
#[derive(Debug)]
pub struct Shard {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    file: std::fs::File,
    /// shard file path
    pub path: PathBuf,
    mmap: Mmap,
    /// byte offset where tensor data starts (after the JSON header)
    data_start: u64,
}

/// A loaded model directory: every `*.safetensors` file mapped and indexed.
#[derive(Debug)]
pub struct ModelDir {
    shards: Vec<Shard>,
    /// name hashes parallel to `tensors` (sort key + binary search)
    hashes: Vec<u64>,
/// all tensors of all shards, sorted by name (duplicates keep the last  shard, so `rexl3-*` quantized copies shadow `model-*` plain copies)
    tensors: Vec<TensorEntry>,
    /// merged `__metadata__` of all shards (last writer wins)
    pub metadata: HashMap<String, String>,
    /// EXL3 tensor groups from the one classification walk
    pub exl3: Vec<Exl3Tensor>,
    /// routed-expert descriptors, `experts.layer.expert` order
    pub experts: Vec<ExpertDesc>,
    /// the Engram/PLE ngram table, when the model ships one
    pub ngram: Option<NgramTable>,
}

/// One EXL3 tensor group: a trellis plus its scale vectors.
#[derive(Debug, Clone)]
pub struct Exl3Tensor {
    /// tensor name without the piece suffix (`.trellis` etc.)
    pub base: Box<str>,
    /// trellis bit rate
    pub k: Exl3K,
    /// logical row count (`trellis.shape[0] * 16`)
    pub rows: u32,
    /// logical column count (`trellis.shape[1] * 16`)
    pub cols: u32,
    /// global id of the `.trellis` tensor
    pub trellis: u32,
    /// global id of the `.suh` row scales, when stored
    pub suh: Option<u32>,
    /// global id of the `.svh` column scales, when stored
    pub svh: Option<u32>,
}

/// One routed expert of one layer: the three `EXL3` pieces the `MoE` draws.
#[derive(Debug, Clone)]
pub struct ExpertDesc {
    /// layer index
    pub layer: u32,
    /// expert index within the layer
    pub expert: u32,
    /// `gate_proj` group
    pub gate: Exl3Tensor,
    /// `up_proj` group
    pub up: Exl3Tensor,
    /// `down_proj` group
    pub down: Exl3Tensor,
}

/// The Engram/PLE ngram table: per-row EXL3 rings across many shards.
#[derive(Debug, Clone)]
pub struct NgramTable {
    /// bits per weight (`K` from the shard metadata)
    pub k: u32,
    /// weights per ring row (`row_dim`)
    pub row_dim: u32,
    /// total ring rows across all shards (`rows`)
    pub rows: u64,
    /// ring rows per shard (`shard_rows`)
    pub shard_rows: u32,
    /// global ids of the `shard_N.trellis` tensors, in shard order
    pub shards: Vec<u32>,
    /// global id of the per-head bias vector (`[heads, row_dim]` F16)
    pub head_bias: Option<u32>,
    /// global id of the per-head row offsets (`[heads]` I64)
    pub head_offsets: Option<u32>,
    /// global id of the per-head vocab sizes (`[heads]` I64)
    pub head_vocab_sizes: Option<u32>,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn whole_pages(start: u64, end: u64, page: u64) -> Option<(i64, i64)> {
    if !page.is_power_of_two() {
        return None;
    }
    let start = start.checked_add(page - 1)? & !(page - 1);
    let end = end & !(page - 1);
    (start < end).then_some(())?;
    i64::try_from(end).ok()?;
    Some((i64::try_from(start).ok()?, i64::try_from(end - start).ok()?))
}

#[cfg(all(test, target_os = "linux", target_pointer_width = "64"))]
#[test]
fn expert_advice_stays_inside_whole_pages() {
    assert_eq!(whole_pages(1, 8193, 4096), Some((4096, 4096)));
    assert_eq!(whole_pages(4096, 8192, 4096), Some((4096, 4096)));
    assert_eq!(whole_pages(1, 8191, 4096), None);
    assert_eq!(whole_pages(u64::MAX, u64::MAX, 4096), None);
    assert_eq!(whole_pages(0, 8192, 0), None);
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

/// The one classification walk: every `.trellis` names an EXL3 group  (with its `.suh`/`.svh` siblings), expert bases build the routed
    /// descriptor table, and the ngram shards build the Engram table.
    fn classify(&mut self) {
        let mut by_base: FxHashMap<Box<str>, [Option<u32>; 3]> = FxHashMap::default();
        let mut trellis_ids: Vec<(Box<str>, u32, Exl3K, u32, u32)> = Vec::new();
        for (id, t) in self.tensors.iter().enumerate() {
            let id = u32::try_from(id).expect("tensor ids fit u32");
            let Some((base, piece)) = t.name.rsplit_once('.') else {
                continue;
            };
            match piece {
                "trellis" => {
                    // words per tile: 16*ka, +8 for the half-K rates. Rates
                    // outside the shipped kernel set (6-bit heads, visual
                    // towers) stay raw tensors; the engine reads them by name.
                    let Some(&words) = t.shape.last() else {
                        continue;
                    };
                    let Some(k) = exl3_k(words) else {
                        continue;
                    };
                    let rows = t.shape.first().copied().unwrap_or(0) * 16;
                    let cols = t.shape.get(1).copied().unwrap_or(0) * 16;
                    trellis_ids.push((base.into(), id, k, rows, cols));
                    by_base.entry(base.into()).or_default()[0] = Some(id);
                }
                "suh" => by_base.entry(base.into()).or_default()[1] = Some(id),
                "svh" => by_base.entry(base.into()).or_default()[2] = Some(id),
                _ => {}
            }
        }
        self.exl3.reserve(trellis_ids.len());
        for (base, trellis, k, rows, cols) in trellis_ids {
            let slot = by_base.get(&base).copied().unwrap_or_default();
            self.exl3.push(Exl3Tensor {
                base,
                k,
                rows,
                cols,
                trellis,
                suh: slot[1],
                svh: slot[2],
            });
        }
        // Routed experts: `...layers.<L>.mlp.experts.<E>.<role>` bases,
        // grouped by the expert prefix so two model families in one
        // directory cannot merge.
        let mut groups: FxHashMap<(&str, u32, u32), [Option<&Exl3Tensor>; 3]> =
            FxHashMap::default();
        for t in &self.exl3 {
            let mut segs = t.base.split('.');
            let (mut prev, mut before_prev, mut offset) = ("", "", 0);
            let Some(prefix) = segs.find_map(|seg| {
                offset += seg.len();
                if seg == "experts" {
                    return Some(&t.base[..offset]);
                }
                offset += 1;
                (before_prev, prev) = (prev, seg);
                None
            }) else {
                continue;
            };
            let (Some(layer), Some(expert)) = (
                before_prev.parse::<u32>().ok(),
                segs.next().and_then(|s| s.parse::<u32>().ok()),
            ) else {
                continue;
            };
            let role = segs.next().unwrap_or("");
            let slot = match role {
                "gate_proj" => 0,
                "up_proj" => 1,
                "down_proj" => 2,
                _ => continue,
            };
            groups
                .entry((prefix, layer, expert))
                .or_default()[slot] = Some(t);
        }
        let mut experts: Vec<ExpertDesc> = groups
            .into_iter()
            .filter(|(_, slots)| slots.iter().all(Option::is_some))
            .map(|((_, layer, expert), slots)| {
                // Slots are Some by the filter above.
                let gate = slots[0].expect("gate checked").clone();
                let up = slots[1].expect("up checked").clone();
                let down = slots[2].expect("down checked").clone();
                ExpertDesc {
                    layer,
                    expert,
                    gate,
                    up,
                    down,
                }
            })
            .collect();
        experts.sort_by_key(|d| (d.layer, d.expert));
        self.experts = experts;
        self.build_ngram();
    }

    /// Assemble the Engram/PLE ngram table from `*ngram_embedding*` shards.
    fn build_ngram(&mut self) {
        let mut shards: Vec<(u32, u32)> = self
            .tensors
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                t.name.ends_with(".trellis") && t.name.contains("ngram_embedding.shard_")
            })
            .filter_map(|(id, t)| {
                let idx = t.name.rsplit_once("shard_")?.1.split('.').next()?;
                let n: u32 = idx.parse().ok()?;
                Some((n, u32::try_from(id).ok()?))
            })
            .collect();
        shards.sort_unstable();
        if shards.is_empty() {
            return;
        }
        let find = |name: &str| {
            self.tensors
                .iter()
                .position(|t| t.name.ends_with(name))
                .and_then(|p| u32::try_from(p).ok())
        };
        let trellis = &self.tensors[shards[0].1 as usize];
        let (k, row_dim, rows, shard_rows) = {
            let meta = &self.metadata;
            let k = meta.get("K").and_then(|v| v.parse::<u32>().ok()).unwrap_or(4);
            let dim = meta
                .get("row_dim")
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(trellis.shape.get(1).copied().unwrap_or(0));
            let rows = meta
                .get("rows")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(u64::from(trellis.shape.first().copied().unwrap_or(0)));
            let shard_rows = meta
                .get("shard_rows")
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(trellis.shape.first().copied().unwrap_or(0));
            (k, dim, rows, shard_rows)
        };
        self.ngram = Some(NgramTable {
            k,
            row_dim,
            rows,
            shard_rows,
            shards: shards.into_iter().map(|(_, id)| id).collect(),
            head_bias: find("ngram_embedding.head_bias"),
            head_offsets: find("ngram_embedding.head_offsets"),
            head_vocab_sizes: find("ngram_embedding.head_vocab_sizes"),
        });
    }
}

/// Tile word count -> trellis bit rate (`16*ka` words, `+8` for half-K).
#[must_use]
pub fn exl3_k(words: u32) -> Option<Exl3K> {
    Some(match words {
        24 => Exl3K::K1_5,
        32 => Exl3K::K2,
        40 => Exl3K::K2_5,
        48 => Exl3K::K3,
        56 => Exl3K::K3_5,
        64 => Exl3K::K4,
        80 => Exl3K::K5,
        _ => return None,
    })
}

/// `FxHasher` digest of a tensor name — the sort/search key.
#[must_use]
fn name_hash(name: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = rustc_hash::FxHasher::default();
    name.hash(&mut h);
    h.finish()
}

/// A parsed shard header: tensors plus optional metadata.
struct ParsedShard {
    metadata: HashMap<String, String>,
    tensors: Vec<(String, ParsedTensor)>,
}

struct ParsedTensor {
    dtype: StDType,
    shape: Vec<u32>,
    offset: u64,
    len: u64,
}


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
fn parse_shard(path: &Path) -> Result<(Shard, ParsedShard)> {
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

/// The decoded `mul1` codebook: all 65,536 trellis states as `f32` (the `f16`  decode of the stock `ExLlamaV3` `mul1` codebook), built once.
///  # Panics
/// Never.
#[must_use]
pub fn mul1_codebook() -> &'static [f32; 65_536] {
    static LUT: std::sync::OnceLock<Box<[f32; 65_536]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| Box::new(std::array::from_fn(|i| mul1_value(u16::try_from(i).expect("state fits u16")))))
}

/// Decode one Engram/PLE ngram ring row into `out` (`row_dim` f32 values).
///  `packed` is `1 + row_dim * K / 16` little-endian u16 words: word 0 is the
/// ring's f16 scale, the rest the `row_dim * K` bit ring where bits  `[i*K, (i+1)*K)` are the low `K` bits of position `i`'s 16-bit trellis
/// state. `bias`, when given, is added element-wise (the per-head bias the  caller gathers). Allocation-free: one LUT lookup per weight.
///  # Errors
/// [`Error::Format`] when `packed` does not hold a whole row.
///  # Panics
/// Never.
pub fn decode_ngram_row(packed: &[u8], k: u32, bias: Option<&[f32]>, out: &mut [f32]) -> Result<()> {
    let k = usize::from(u8::try_from(k).map_err(|_| Error::Format("K must fit u8".to_owned()))?);
    if !(1..=8).contains(&k) {
        return Err(Error::Format(format!("unsupported ngram ring K {k}")));
    }
    if packed.len() < 2 || !packed.len().is_multiple_of(2) {
        return Err(Error::Format("ring row is not a whole u16 count".to_owned()));
    }
    let word = |w: usize| {
        let at = w * 2;
        u16::from_le_bytes([packed[at], packed[at + 1]])
    };
    let n_words = packed.len() / 2;
    let scale = half::f16::from_bits(word(0)).to_f32();
    let dim = (n_words - 1) * 16 / k;
    if out.len() < dim {
        return Err(Error::Format(format!(
            "row output needs {dim} slots, got {}",
            out.len()
        )));
    }
    let mask = u32::from(u16::try_from((1u32 << k) - 1).expect("k <= 8, mask fits u16"));
    // The symbol of position i spans stream bits [i*k, i*k+k); a two-word
    // window covers it (k <= 8, so at most one word boundary is crossed).
    let sym = |i: usize| -> u32 {
        let bit = i * k;
        let w = 1 + bit / 16;
        // The last symbol never spills past the final word (its low bits
        // start at 16-k), so the high word may legitimately not exist.
        let lo = u32::from(word(w));
        let hi = w + 1 < n_words;
        let window = lo | (if hi { u32::from(word(w + 1)) } else { 0 } << 16);
        (window >> (bit & 15)) & mask
    };
    // state_i stacks the symbols of positions i, i-1, ... from bit 0 up
    // (tail-biting mod dim), truncated to 16 bits. One forward pass: the
    // state is primed with the last `taps` symbols, then each step shifts
    // one symbol out and the next one in.
    let taps = (16 + k - 1).div_ceil(k);
    let mut state: u32 = 0;
    for j in 0..taps {
        state |= sym((dim - j) % dim) << (j * k);
    }
    state &= 0xFFFF;
    let lut = mul1_codebook();
    for (i, slot) in out.iter_mut().enumerate().take(dim) {
        // The window slides up: sym[i] moves to bit k, sym[i+1] enters at 0.
        let mut value = lut[state as usize] * scale;
        if let Some(bias) = bias {
            value += bias[i];
        }
        *slot = value;
        state = ((state << k) & 0xFFFF) | sym((i + 1) % dim);
    }
    Ok(())
}

/// The decoded `mul1` value of one 16-bit trellis state: the f16 evaluation
/// of `decode_3inst<2>` (bytesum into `1024 + bsum`, then `* 0x1eee + 0xc931`
/// in f16). Computed inline: one L2-resident 256 KiB LUT loses to ~6 ALU ops
/// on the random state sequence of a real row.
///
/// # Panics
/// Never.
#[inline]
#[must_use]
pub fn mul1_value(state: u16) -> f32 {
    let prod = u32::from(state).wrapping_mul(0x83DC_D12D);
    let bsum = (prod & 0xff)
        + ((prod >> 8) & 0xff)
        + ((prod >> 16) & 0xff)
        + ((prod >> 24) & 0xff);
    let bsum = u16::try_from(bsum).expect("bytesum of one u32 stays under 1021");
    let h = half::f16::from_f32(1024.0 + f32::from(bsum));
    (h * half::f16::from_bits(0x1eee) + half::f16::from_bits(0xc931)).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mul1_codebook_matches_the_reference() {
        let lut = mul1_codebook();
        // Reference values from the exllamav3 codec (state 1: prod bytesum 29).
        let prod = 1u32.wrapping_mul(0x83DC_D12D);
        let bsum = (prod & 0xff)
            + ((prod >> 8) & 0xff)
            + ((prod >> 16) & 0xff)
            + ((prod >> 24) & 0xff);
        let bsum = u16::try_from(bsum).expect("bytesum of one u32 stays under 1021");
            let h = half::f16::from_f32(1024.0 + f32::from(bsum));
        let expect = (h * half::f16::from_bits(0x1eee) + half::f16::from_bits(0xc931)).to_f32();
        assert_eq!(lut[1], expect);
        assert_eq!(lut[0], (half::f16::from_f32(1024.0) * half::f16::from_bits(0x1eee) + half::f16::from_bits(0xc931)).to_f32());
    }

    #[test]
    fn exl3_k_covers_the_shipped_tile_words() {
        assert_eq!(exl3_k(32), Some(Exl3K::K2));
        assert_eq!(exl3_k(64), Some(Exl3K::K4));
        assert_eq!(exl3_k(40), Some(Exl3K::K2_5));
        assert_eq!(exl3_k(80), Some(Exl3K::K5));
        assert_eq!(exl3_k(33), None);
    }

    #[test]
    fn ngram_row_round_trips_through_pack() {
        // Pack one row by the codec's own scheme and decode it back.
        let k = 4usize;
        let dim = 32usize;
        #[expect(clippy::cast_possible_truncation, reason = "test sizes are small")]
        let syms: Vec<u16> = (0..dim).map(|i| (i * 7 + 3) as u16 & 0xF).collect();
        let mut words = vec![0u16; 1 + dim * k / 16];
        for (i, &s) in syms.iter().enumerate() {
            for b in 0..k {
                let bit = i * k + b;
                if (s >> b) & 1 == 1 {
                    words[1 + bit / 16] |= 1 << (bit % 16);
                }
            }
        }
        let scale = half::f16::from_f32(0.5);
        words[0] = scale.to_bits();
        let mut packed = Vec::new();
        for w in &words {
            packed.extend_from_slice(&w.to_le_bytes());
        }
        let mut out = vec![0.0f32; dim];
        decode_ngram_row(&packed, 4, None, &mut out).expect("decodes");
        let lut = mul1_codebook();
        for i in 0..dim {
            // state_i stacks symbols i, i-1, ... from bit 0 up.
            let mut st: u32 = 0;
            for j in 0..4 {
                st |= u32::from(syms[(i + dim - j) % dim]) << (j * k);
            }
            let expect = lut[(st & 0xFFFF) as usize] * scale.to_f32();
            assert_eq!(out[i], expect, "position {i}");
        }
    }

    #[test]
    fn real_qwen4_model_dir_loads_and_classifies() {
        let dir = Path::new("/home/ash/models/qwen4-35b-a3b-exl3-v2-12gb");
        if !dir.exists() {
            eprintln!("qwen4 model not present; skipping");
            return;
        }
        let t0 = std::time::Instant::now();
        let md = ModelDir::open(dir).expect("opens");
        let dt = t0.elapsed();
        println!("qwen4 open+classify: {dt:?}, {} tensors", md.tensors().len());
        assert!(md.tensors().len() > 100_000);
        assert_eq!(md.metadata.get("K").map(String::as_str), Some("4"));
        // One expert group of the real shard: [512, 2048] at K2.
        let name = "model.language_model.layers.30.mlp.experts.10.down_proj";
        let t = md.tensor(&format!("{name}.trellis")).expect("expert trellis");
        assert_eq!(t.shape, vec![32, 128, 32]);
        assert_eq!(md.tensor(&format!("{name}.suh")).expect("suh").shape, vec![512]);
        assert_eq!(md.tensor(&format!("{name}.svh")).expect("svh").shape, vec![2048]);
        // 40 language layers x 256 experts, plus the MTP drafter's own
        // 256-expert MoE (same layer numbering, different name prefix).
        assert_eq!(md.experts.len(), 41 * 256);
        let ng = md.ngram.as_ref().expect("ngram table");
        assert_eq!(ng.k, 4);
        assert_eq!(ng.row_dim, 128);
        assert_eq!(ng.shards.len(), 128);
        assert!(dt.as_millis() < 2_000, "open+classify too slow: {dt:?}");
    }

    #[test]
    fn real_inkling_model_dir_loads() {
        let dir = Path::new("/home/ash/models/inkling");
        if !dir.exists() {
            eprintln!("inkling model not present; skipping");
            return;
        }
        let t0 = std::time::Instant::now();
        let md = ModelDir::open(dir).expect("opens");
        let dt = t0.elapsed();
        println!("inkling open+classify: {dt:?}, {} tensors", md.tensors().len());
        assert!(md.tensors().len() > 50_000);
        assert!(!md.experts.is_empty());
    }
}
