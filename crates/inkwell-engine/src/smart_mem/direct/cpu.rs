use std::collections::HashMap;

#[derive(Debug, Default)]
pub(in crate::smart_mem) struct Direct {
    slots: HashMap<usize, Vec<u8>>,
    free: Vec<Vec<u8>>,
    stride: usize,
}

impl Direct {
    pub(in crate::smart_mem) fn free_slots(&self) -> usize { self.free.len() }
    pub(in crate::smart_mem) fn resident_slots(&self) -> usize { self.slots.len() }
    pub(in crate::smart_mem) fn cap(&self) -> usize { self.slots.len() + self.free.len() }
    pub(in crate::smart_mem) fn max_len(&self) -> usize { self.stride }
    pub(in crate::smart_mem) fn has_free(&self) -> bool { !self.free.is_empty() }
    pub(in crate::smart_mem) fn is_pinned(&self, slot: usize) -> bool { self.slots.contains_key(&slot) }
    pub(in crate::smart_mem) fn is_direct(&self, slot: usize) -> bool { self.is_pinned(slot) }

    pub(in crate::smart_mem) fn configure(&mut self, slots: usize, stride: usize) {
        self.slots.clear();
        if slots == 0 {
            self.free.clear();
            return;
        }
        self.free = (0..slots).map(|_| vec![0; stride]).collect();
        self.stride = stride;
    }

    pub(in crate::smart_mem) fn bytes(&self, slot: usize, len: usize) -> Option<&[u8]> {
        self.slots.get(&slot).map(|bytes| &bytes[..len])
    }

    #[expect(clippy::unused_self, reason = "matches the CUDA backend Direct interface")]
    pub(in crate::smart_mem) fn leased(&self, _slot: usize) -> bool { false }

    pub(in crate::smart_mem) fn release(&mut self, slot: usize) {
        if let Some(bytes) = self.slots.remove(&slot) {
            self.free.push(bytes);
        }
    }

    pub(in crate::smart_mem) fn admit(&mut self, slot: usize, src: &[u8], _reserve: usize) -> bool {
        if src.len() > self.stride { return false; }
        let Some(mut bytes) = self.free.pop() else { return false; };
        bytes[..src.len()].copy_from_slice(src);
        self.slots.insert(slot, bytes);
        true
    }

    pub(in crate::smart_mem) fn swap_pin(
        &mut self,
        hot_slot: usize,
        hot_src: &[u8],
        victim_slot: usize,
        vic_len: usize,
        mut write_victim: impl FnMut(&[u8]),
    ) -> bool {
        if self.leased(victim_slot) {
            return false;
        }
        if self.slots.get(&victim_slot).is_none_or(|v| hot_src.len() > v.len()) {
            return false;
        }
        let Some(mut bytes) = self.slots.remove(&victim_slot) else {
            return false;
        };
        let out_len = vic_len.min(bytes.len());
        write_victim(&bytes[..out_len]);
        bytes[..hot_src.len()].copy_from_slice(hot_src);
        self.slots.insert(hot_slot, bytes);
        true
    }

    pub(in crate::smart_mem) fn replace_pin(&mut self, hot_slot: usize, hot_src: &[u8], victim_slot: usize) -> bool {
        if self.leased(victim_slot) || self.slots.get(&victim_slot).is_none_or(|v| hot_src.len() > v.len()) {
            return false;
        }
        let Some(mut bytes) = self.slots.remove(&victim_slot) else { return false; };
        bytes[..hot_src.len()].copy_from_slice(hot_src);
        self.slots.insert(hot_slot, bytes);
        true
    }
}
