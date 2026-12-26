#[cfg(test)]
use std::collections::BTreeSet;

#[derive(Debug)]
pub(super) struct Seats {
    pub(super) cell_to_slot: Vec<i32>,
    pub(super) slot_owner: Vec<i32>,
    slot_stamp: Vec<u32>,
    #[cfg(test)]
    pub(super) free_list: Vec<u32>,
    #[cfg(not(test))]
    free_list: Vec<u32>,
    lru_prev: Vec<i32>,
    lru_next: Vec<i32>,
    lru_head: i32,
    lru_tail: i32,
    identity_len: usize,
    stamp: u32,
    misses: Vec<i32>,
}

impl Seats {
    pub(super) fn new(cap: usize, seats: usize) -> Self {
        Self {
            cell_to_slot: vec![-1; cap],
            slot_owner: vec![-1; seats],
            slot_stamp: vec![0; seats],
            free_list: (0..u32::try_from(seats).expect("seat count fits u32")).rev().collect(),
            lru_prev: vec![-1; seats],
            lru_next: vec![-1; seats],
            lru_head: -1,
            lru_tail: -1,
            identity_len: 0,
            stamp: 0,
            misses: Vec::new(),
        }
    }

    fn lru_unlink(&mut self, s: usize) {
        let p = self.lru_prev[s];
        let n = self.lru_next[s];
        if p < 0 {
            self.lru_head = n;
        } else {
            self.lru_next[usize::try_from(p).expect("live lru prev")] = n;
        }
        if n < 0 {
            self.lru_tail = p;
        } else {
            self.lru_prev[usize::try_from(n).expect("live lru next")] = p;
        }
        self.lru_prev[s] = -1;
        self.lru_next[s] = -1;
    }

    fn lru_link_tail(&mut self, s: usize) {
        let si = i32::try_from(s).expect("slot index fits i32");
        self.lru_prev[s] = self.lru_tail;
        self.lru_next[s] = -1;
        if self.lru_tail < 0 {
            self.lru_head = si;
        } else {
            self.lru_next[usize::try_from(self.lru_tail).expect("live lru tail")] = si;
        }
        self.lru_tail = si;
    }

    pub(super) fn is_identity_prefix(&self) -> bool {
        self.free_list.len() == self.slot_owner.len() - self.identity_len
    }

    pub(super) fn is_identity(&self, pos: usize, rows: usize) -> bool {
        let end = pos + rows;
        let ok = end <= self.slot_owner.len()
            && self.identity_len == pos
            && self.free_list.len() == self.slot_owner.len() - pos;
        debug_assert_eq!(
            ok,
            end <= self.slot_owner.len()
                && self.slot_owner[..pos].iter().enumerate().all(|(i, &c)| usize::try_from(c) == Ok(i))
                && self.free_list.iter().rev().take(rows).map(|&i| i as usize).eq(pos..end)
        );
        ok
    }

    pub(super) fn invalidate(&mut self, end: usize) {
        let was_identity = self.free_list.len() == self.slot_owner.len() - self.identity_len;
        self.free_list.clear();
        for s in (0..self.slot_owner.len()).rev() {
            let owner = self.slot_owner[s];
            if owner >= 0 && usize::try_from(owner).expect("live owner is nonnegative") >= end {
                self.cell_to_slot[usize::try_from(owner).expect("live owner is nonnegative")] = -1;
                self.slot_owner[s] = -1;
                self.lru_unlink(s);
            }
            if self.slot_owner[s] < 0 {
                self.free_list.push(u32::try_from(s).expect("slot index fits u32"));
            }
        }
        if was_identity {
            self.identity_len = self.identity_len.min(end);
        } else if self.free_list.len() == self.slot_owner.len() {
            self.identity_len = 0;
        }
        debug_assert!(self.free_list.windows(2).all(|w| w[0] > w[1]));
    }

    pub(super) fn restore_identity(&mut self, len: usize) {
        if len > self.slot_owner.len() {
            self.invalidate(0);
            return;
        }
        self.cell_to_slot.fill(-1);
        self.slot_owner.fill(-1);
        self.slot_stamp.fill(0);
        self.lru_prev.fill(-1);
        self.lru_next.fill(-1);
        self.free_list.clear();
        self.stamp = 0;
        for c in 0..len {
            let ci = i32::try_from(c).expect("identity cell fits i32");
            self.cell_to_slot[c] = ci;
            self.slot_owner[c] = ci;
            self.lru_prev[c] = if c == 0 { -1 } else { ci - 1 };
            self.lru_next[c] = if c + 1 == len { -1 } else { ci + 1 };
        }
        for s in (len..self.slot_owner.len()).rev() {
            self.free_list.push(u32::try_from(s).expect("slot index fits u32"));
        }
        self.lru_head = if len == 0 { -1 } else { 0 };
        self.lru_tail = if len == 0 {
            -1
        } else {
            i32::try_from(len - 1).expect("tail fits i32")
        };
        self.identity_len = len;
        debug_assert!(self.free_list.windows(2).all(|w| w[0] > w[1]));
    }

    #[cfg(test)]
    pub(super) fn plan_wave(&mut self, needed: &BTreeSet<i32>) -> Vec<(usize, i32)> {
        self.plan_sorted(needed.len(), needed.iter().copied())
    }

    pub(super) fn plan_sorted(&mut self, count: usize, needed: impl Iterator<Item = i32>) -> Vec<(usize, i32)> {
        let mut out = Vec::new();
        self.plan_sorted_into(count, needed, &mut out);
        out
    }

    pub(super) fn plan_sorted_into(
        &mut self,
        count: usize,
        needed: impl Iterator<Item = i32>,
        out: &mut Vec<(usize, i32)>,
    ) {
        assert!(count <= self.slot_owner.len());
        out.clear();
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.slot_stamp.fill(0);
            self.stamp = 1;
        }
        let stamp = self.stamp;
        self.misses.clear();
        for c in needed {
            let s = self.cell_to_slot[usize::try_from(c).expect("cell index is nonnegative")];
            if s < 0 {
                self.misses.push(c);
            } else {
                let su = usize::try_from(s).expect("live slot is nonnegative");
                self.slot_stamp[su] = stamp;
                if self.lru_tail != s {
                    self.lru_unlink(su);
                    self.lru_link_tail(su);
                }
            }
        }
        let mut identity = self.free_list.len() == self.slot_owner.len() - self.identity_len;
        let mut cur = self.lru_head;
        out.reserve(self.misses.len());
        for i in 0..self.misses.len() {
            let c = self.misses[i];
            let s = if let Some(fs) = self.free_list.pop() {
                usize::try_from(fs).expect("slot index fits usize")
            } else {
                let v = loop {
                    let vu = usize::try_from(cur).expect("wave fits");
                    cur = self.lru_next[vu];
                    if self.slot_stamp[vu] != stamp {
                        break vu;
                    }
                };
                identity = false;
                let old = self.slot_owner[v];
                debug_assert!(old >= 0);
                self.cell_to_slot[usize::try_from(old).expect("live owner is nonnegative")] = -1;
                self.lru_unlink(v);
                v
            };
            let c_u = usize::try_from(c).expect("cell index is nonnegative");
            if identity && c_u == self.identity_len && s == self.identity_len {
                self.identity_len += 1;
            } else {
                identity = false;
                self.identity_len = 0;
            }
            self.slot_owner[s] = c;
            self.slot_stamp[s] = stamp;
            self.cell_to_slot[c_u] = i32::try_from(s).expect("slot index fits i32");
            self.lru_link_tail(s);
            out.push((c_u, i32::try_from(s).expect("slot index fits i32")));
        }
    }
}
