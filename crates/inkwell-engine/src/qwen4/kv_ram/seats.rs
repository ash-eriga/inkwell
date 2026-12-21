#[cfg(test)]
use std::collections::BTreeSet;

#[derive(Debug)]
pub(super) struct Seats {
    pub(super) cell_to_slot: Vec<i32>,
    pub(super) slot_owner: Vec<i32>,
    slot_stamp: Vec<u64>,
    #[cfg(test)]
    pub(super) free_list: Vec<u32>,
    #[cfg(not(test))]
    free_list: Vec<u32>,
    victims: Vec<usize>,
    identity_len: usize,
    stamp: u64,
}

impl Seats {
    pub(super) fn new(cap: usize, seats: usize) -> Self {
        Self {
            cell_to_slot: vec![-1; cap],
            slot_owner: vec![-1; seats],
            slot_stamp: vec![0; seats],
            free_list: (0..u32::try_from(seats).expect("seat count fits u32")).rev().collect(),
            victims: Vec::new(),
            identity_len: 0,
            stamp: 0,
        }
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
        for (s, owner) in self.slot_owner.iter_mut().enumerate().rev() {
            if *owner >= 0 && usize::try_from(*owner).expect("live owner is nonnegative") >= end {
                self.cell_to_slot[usize::try_from(*owner).expect("live owner is nonnegative")] = -1;
                *owner = -1;
                self.free_list.push(u32::try_from(s).expect("slot index fits u32"));
            }
        }
        if was_identity {
            self.identity_len = self.identity_len.min(end);
        } else if self.free_list.len() == self.slot_owner.len() {
            self.identity_len = 0;
        }
    }

    #[cfg(test)]
    pub(super) fn plan_wave(&mut self, needed: &BTreeSet<i32>) -> Vec<(usize, i32)> {
        self.plan_sorted(needed.len(), needed.iter().copied())
    }

    pub(super) fn plan_sorted(&mut self, count: usize, needed: impl Iterator<Item = i32>) -> Vec<(usize, i32)> {
        assert!(count <= self.slot_owner.len());
        self.stamp += 1;
        let mut misses = Vec::new();
        for c in needed {
            let s = self.cell_to_slot[usize::try_from(c).expect("cell index is nonnegative")];
            if s < 0 {
                misses.push(c);
            } else {
                self.slot_stamp[usize::try_from(s).expect("live slot is nonnegative")] = self.stamp;
            }
        }
        let mut victims_len = 0usize;
        if misses.len() > self.free_list.len() {
            let need = misses.len() - self.free_list.len();
            self.victims.clear();
            if need <= 8 {
                for s in 0..self.slot_owner.len() {
                    if self.slot_owner[s] < 0 || self.slot_stamp[s] == self.stamp {
                        continue;
                    }
                    let key = (self.slot_stamp[s], s);
                    if self.victims.len() < need {
                        let pos = self.victims.partition_point(|&v| (self.slot_stamp[v], v) < key);
                        self.victims.insert(pos, s);
                    } else if let Some(&last) = self.victims.last() {
                        if key < (self.slot_stamp[last], last) {
                            let pos = self.victims.partition_point(|&v| (self.slot_stamp[v], v) < key);
                            self.victims.pop();
                            self.victims.insert(pos, s);
                        }
                    }
                }
            } else {
                self.victims.extend((0..self.slot_owner.len()).filter(|&s| {
                    self.slot_owner[s] >= 0 && self.slot_stamp[s] != self.stamp
                }));
                if need < self.victims.len() {
                    self.victims.select_nth_unstable_by_key(need - 1, |&s| (self.slot_stamp[s], s));
                    self.victims.truncate(need);
                }
                self.victims.sort_unstable_by_key(|&s| (self.slot_stamp[s], s));
            }
            victims_len = self.victims.len();
        }
        let mut identity = self.free_list.len() == self.slot_owner.len() - self.identity_len;
        let mut v_idx = 0usize;
        misses.into_iter().map(|c| {
            let s = self.free_list.pop().map_or_else(
                || {
                    debug_assert!(v_idx < victims_len);
                    let v = self.victims[v_idx];
                    v_idx += 1;
                    identity = false;
                    v
                },
                |s| usize::try_from(s).expect("slot index fits usize"),
            );
            let old = self.slot_owner[s];
            if old >= 0 {
                self.cell_to_slot[usize::try_from(old).expect("live owner is nonnegative")] = -1;
                identity = false;
            }
            let c_u = usize::try_from(c).expect("cell index is nonnegative");
            if identity && c_u == self.identity_len && s == self.identity_len {
                self.identity_len += 1;
            } else {
                identity = false;
                self.identity_len = 0;
            }
            self.slot_owner[s] = c;
            self.slot_stamp[s] = self.stamp;
            self.cell_to_slot[c_u] = i32::try_from(s).expect("slot index fits i32");
            (c_u, i32::try_from(s).expect("slot index fits i32"))
        }).collect()
    }
}
