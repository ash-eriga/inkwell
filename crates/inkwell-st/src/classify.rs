use inkwell_core::Exl3K;
use rustc_hash::FxHashMap;

use super::{ExpertDesc, Exl3Tensor, ModelDir, NgramTable, exl3_k};

impl ModelDir {
/// The one classification walk: every `.trellis` names an EXL3 group  (with its `.suh`/`.svh` siblings), expert bases build the routed
    /// descriptor table, and the ngram shards build the Engram table.
    pub(super) fn classify(&mut self) {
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
