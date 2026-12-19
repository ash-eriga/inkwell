use std::{cmp::Reverse, collections::BinaryHeap};

use inkwell_core::Error;

use super::{Tokenizer, pretok};

impl Tokenizer {
    /// Encode text to token ids, recognizing special tokens verbatim.
    #[must_use]
    pub fn encode_with_special(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 4 + 8);
        self.encode_special_into(text, &mut out);
        out
    }

    /// Batch-encode plain texts (no special-token scan).
    #[must_use]
    pub fn encode_batch(&self, texts: &[&str]) -> Vec<u32> {
        let mut out = Vec::with_capacity(texts.iter().map(|t| t.len()).sum::<usize>() / 4 + 8);
        for text in texts {
            self.encode_into(text, &mut out);
        }
        out
    }

    /// Encode text to token ids (no special-token scan, no BOS).
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_batch(std::slice::from_ref(&text))
    }

/// Encode plain text, appending to `out`. `split_end` reproduces the  reference regex: matches always advance and never leave a gap.
    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        out.reserve(text.len() / 4 + 8);
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut mapped = String::new();
        while let Some(end) = pretok::split_end(self.pretok, text, pos) {
            let piece = &bytes[pos..end];
            pos = end;
            if !self.direct_ids.is_empty() && piece.len() > 1 {
                mapped.clear();
                for &byte in piece {
                    mapped.push_str(&self.vocab.tokens[self.byte_token[usize::from(byte)] as usize]);
                }
                if let Some(id) = self.vocab.find(&mapped).filter(|&id| self.direct_ids[id as usize]) {
                    out.push(id);
                    continue;
                }
            }
            self.bpe_word_into(piece, out);
        }
    }

/// Encode text with the special-token scan, appending to `out`. The scan  consults only candidates sharing the current first byte.
    pub fn encode_special_into(&self, text: &str, out: &mut Vec<u32>) {
        if self.specials.is_empty() {
            self.encode_into(text, out);
            return;
        }
        let mut rest = text;
        'scan: while !rest.is_empty() {
            for (at, &b) in rest.as_bytes().iter().enumerate() {
                let Some(cands) = self.special_first.get(&b) else { continue };
                for &id in cands {
                    if rest[at..].starts_with(self.vocab.tokens[id as usize].as_ref()) {
                        if at > 0 {
                            self.encode_into(&rest[..at], out);
                        }
                        out.push(id);
                        rest = &rest[at + self.vocab.tokens[id as usize].len()..];
                        continue 'scan;
                    }
                }
            }
            self.encode_into(rest, out);
            return;
        }
    }

    /// BPE-merge one pre-token's bytes directly into `out`.
    fn bpe_word_into(&self, bytes: &[u8], out: &mut Vec<u32>) {
        const STACK: usize = 64;
        if bytes.len() == 1 {
            out.push(self.byte_token[usize::from(bytes[0])]);
            return;
        }
        if bytes.len() <= STACK {
            let mut buf = [0u32; STACK];
            for (dst, &b) in buf.iter_mut().zip(bytes) {
                *dst = self.byte_token[usize::from(b)];
            }
            self.bpe_symbols(&mut buf[..bytes.len()], out);
        } else {
            let mut buf: Vec<u32> = bytes
                .iter()
                .map(|&b| self.byte_token[usize::from(b)])
                .collect();
            self.bpe_symbols(&mut buf, out);
        }
    }

/// Merge a symbol buffer in place and append the final token ids: a  rescan loop for short words, a linked list + heap for long runs.
    #[expect(clippy::cast_possible_truncation, reason = "token ids are u32 by construction")]
    fn bpe_symbols(&self, syms: &mut [u32], out: &mut Vec<u32>) {
        const SCAN_LIMIT: usize = 16;
        if syms.len() > SCAN_LIMIT {
            self.bpe_symbols_heap(syms, out);
            return;
        }
        let mut len = syms.len();
        while len > 1 {
            let mut best: Option<(usize, u32, u32)> = None;
            for i in 0..len - 1 {
                if let Some(&val) =
                    self.merges.get(&(u64::from(syms[i]) << 32 | u64::from(syms[i + 1])))
                {
                    if best.is_none_or(|(_, br, _)| (val >> 32) < u64::from(br)) {
                        let (rank, merged) = ((val >> 32) as u32, val as u32);
                        best = Some((i, rank, merged));
                    }
                }
            }
            let Some((i, _, merged)) = best else { break };
            syms[i] = merged;
            syms.copy_within(i + 2..len, i + 1);
            len -= 1;
        }
        out.extend_from_slice(&syms[..len]);
    }

/// `O(n log n)` merge for long symbol runs. Heap order reproduces the  reference exactly: smallest rank wins, ties break by the leftmost
    /// pair. Entries are validated on pop instead of deleted eagerly.
    #[expect(clippy::cast_possible_truncation, reason = "token ids are u32 by construction")]
    fn bpe_symbols_heap(&self, syms: &[u32], out: &mut Vec<u32>) {
        const END: usize = usize::MAX;
        let n = syms.len();
        // (token, prev, next) per symbol.
        let mut nodes: Vec<(u32, usize, usize)> = Vec::with_capacity(n);
        for (i, &tok) in syms.iter().enumerate() {
            nodes.push((tok, i.wrapping_sub(1), if i + 1 < n { i + 1 } else { END }));
        }
        let mut heap = BinaryHeap::with_capacity(2 * n);
        for i in 0..n - 1 {
            if let Some(val) = self
                .merges
                .get(&(u64::from(syms[i]) << 32 | u64::from(syms[i + 1])))
            {
                heap.push(Reverse(((val >> 32) as u32, i)));
            }
        }
        while let Some(Reverse((rank, l))) = heap.pop() {
            let (_, _, r) = nodes[l];
            if r == END {
                continue;
            }
            // Stale-entry check: the pair must still exist at this rank.
            let Some(&val) = self
                .merges
                .get(&(u64::from(nodes[l].0) << 32 | u64::from(nodes[r].0)))
            else {
                continue;
            };
            if (val >> 32) != u64::from(rank) {
                continue;
            }
            let merged = val as u32;
            let rn = nodes[r].2;
            nodes[r].2 = END;
            nodes[l].0 = merged;
            nodes[l].2 = rn;
            if rn != END {
                nodes[rn].1 = l;
            }
            let p = nodes[l].1;
            if p != END {
                if let Some(v) = self
                    .merges
                    .get(&(u64::from(nodes[p].0) << 32 | u64::from(nodes[l].0)))
                {
                    heap.push(Reverse(((v >> 32) as u32, p)));
                }
            }
            if rn != END {
                if let Some(v) = self
                    .merges
                    .get(&(u64::from(nodes[l].0) << 32 | u64::from(nodes[rn].0)))
                {
                    heap.push(Reverse(((v >> 32) as u32, l)));
                }
            }
        }
        let mut i = 0usize;
        while i != END {
            out.push(nodes[i].0);
            i = nodes[i].2;
        }
    }

    /// Decode token ids back to text (lossy on invalid UTF-8).
    ///
    /// # Errors
    /// [`Error::Invalid`] when an id is out of range.
    pub fn decode(&self, ids: &[u32]) -> Result<String, Error> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            self.decode_bytes_into(id, &mut bytes)?;
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Append one token's decoded bytes to `out`, reusing its capacity.
    ///
    /// # Errors
    /// [`Error::Invalid`] when `id` is out of range.
    pub fn decode_bytes_into(&self, id: u32, out: &mut Vec<u8>) -> Result<(), Error> {
        let i = usize::try_from(id)
            .ok()
            .filter(|&i| i + 1 < self.decoded_idx.len())
            .ok_or_else(|| Error::Invalid(format!("token id {id} out of range")))?;
        let bytes = &self.decoded_bytes[self.decoded_idx[i]..self.decoded_idx[i + 1]];
        out.extend_from_slice(bytes);
        Ok(())
    }
}
