use std::collections::VecDeque;

use inkwell_sampler::{Penalties, Rng, SampleDist, Sampler, SamplerScratch, TokenBitmask, TokenConstraint};

use super::constrained::{verify_rows_constrained, Guided};
use super::{after_anchor, Sampling};

/// Slots of the modelled drafter ring.
const CAP: usize = 8;
/// Position of the modelled group's anchor.
const POS: usize = 100;
/// Vocabulary of the constraint fixtures.
const VOCAB: usize = 8;

/// Model one group's ring traffic: back up for `kd` drafts, run `nodes_run`
/// nodes, rewind, then replay `accepted` drafts. The live cells must match
/// pushing the anchor and those drafts serially.
fn check_ring_rollback(head: usize, len: usize, kd: usize, nodes_run: usize, accepted: usize) {
    let original = (POS - len, head, len);
    let mut cells = [0; CAP];
    for j in 0..len {
        cells[(head + j) % CAP] = j + 1;
    }
    let mut backup = [0; 4];
    let (anchored, skip) = after_anchor(original, POS, CAP);
    for (j, entry) in backup.iter_mut().enumerate().take((len + kd).saturating_sub(CAP)).skip(skip) {
        *entry = cells[(head + j) % CAP];
    }
    // Node zero writes the anchor's final cell; later ones are speculative.
    for j in 0..nodes_run {
        cells[(head + len + j) % CAP] = if j == 0 { 100 } else { 200 + j };
    }
    let ((mut base, mut first, mut live), replay_from) = if nodes_run > 0 {
        for (j, entry) in backup.iter().enumerate().take((len + nodes_run).saturating_sub(CAP)).skip(skip) {
            cells[(head + j) % CAP] = *entry;
        }
        (anchored, 101)
    } else {
        (original, 100)
    };
    for cell in replay_from..=100 + accepted {
        if live == CAP {
            first = (first + 1) % CAP;
            base += 1;
            live -= 1;
        }
        cells[(first + live) % CAP] = cell;
        live += 1;
    }
    let mut expected: VecDeque<_> = (1..=len).collect();
    expected.extend(100..=100 + accepted);
    while expected.len() > CAP { expected.pop_front(); }
    assert_eq!(base + live, POS + accepted + 1);
    assert_eq!(live, expected.len());
    assert!((0..live).map(|j| cells[(first + j) % CAP]).eq(expected),
        "head {head} len {len} kd {kd} nodes {nodes_run} accepted {accepted}");
}

#[test]
fn retained_anchor_matches_replay() {
    for head in 0..CAP {
        for len in 0..=CAP {
            for kd in 0..=4 {
                for nodes_run in 0..=kd {
                    for actual_kd in 0..=kd {
                        for accepted in 0..=actual_kd {
                            check_ring_rollback(head, len, kd, nodes_run, accepted);
                        }
                    }
                }
            }
        }
    }
}

/// Allows a fixed id set per step; `None` and later steps are free.
#[derive(Debug)]
struct Script {
    steps: Vec<Option<Vec<u32>>>,
    seen: Vec<u32>,
}

impl Script {
    fn new(steps: &[Option<&[u32]>]) -> Self {
        let steps = steps.iter().map(|step| step.map(<[u32]>::to_vec)).collect();
        Self { steps, seen: Vec::new() }
    }
}

impl TokenConstraint for Script {
    fn checkpoint(&self) -> usize { self.seen.len() }
    fn rollback(&mut self, checkpoint: usize) { self.seen.truncate(checkpoint); }
    fn fill_mask(&self, mask: &mut TokenBitmask) -> bool {
        let Some(Some(ids)) = self.steps.get(self.seen.len()) else { return false };
        for &id in ids { mask.set(id); }
        true
    }
    fn advance(&mut self, token: u32) { self.seen.push(token); }
    fn is_complete(&self) -> bool { self.seen.len() >= self.steps.len() }
}

fn row_bytes(rows: &[[f32; VOCAB]]) -> Vec<u8> {
    rows.iter().flatten().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn forced_run_stops_at_the_limit_or_a_branch() {
    for (limit, expected) in [(1, &[3][..]), (2, &[3, 5][..]), (4, &[3, 5][..])] {
        let mut script = Script::new(&[Some(&[3]), Some(&[5]), Some(&[1, 2])]);
        let mut guided = Guided::new(&mut script, VOCAB);
        assert!(guided.fill());
        assert_eq!(guided.mask.single_allowed(), Some(3));
        assert_eq!(guided.forced_run(3, limit), expected);
        guided.rewind();
        assert_eq!(script.seen, Vec::<u32>::new());
    }
}

#[test]
fn greedy_rows_follow_the_constraint_and_leave_it_committed() {
    let rows = row_bytes(&[
        [9.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 9.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
        [f32::NAN; VOCAB],
    ]);
    let steps: [Option<&[u32]>; 3] = [Some(&[2, 3]), None, Some(&[4, 6])];
    for (drafts, verdict, seen) in [
        (&[3, 1][..], (2, 4), &[3, 1, 4][..]),
        (&[3, 0][..], (1, 1), &[3, 1][..]),
        (&[2, 1][..], (0, 3), &[3][..]),
        (&[][..], (0, 3), &[3][..]),
    ] {
        let mut script = Script::new(&steps);
        let mut guided = Guided::new(&mut script, VOCAB);
        let got = verify_rows_constrained(None, &mut guided, &rows, VOCAB * 4, &mut Vec::new(), &[], drafts);
        assert_eq!(got.expect("every state allows a token"), verdict);
        assert_eq!(script.seen, seen);
    }
    let mut dead = Script::new(&[Some(&[])]);
    let mut guided = Guided::new(&mut dead, VOCAB);
    assert!(verify_rows_constrained(None, &mut guided, &rows, VOCAB * 4, &mut Vec::new(), &[], &[]).is_err());
}

#[test]
fn sampled_rows_accept_forced_proposals() {
    let sampler = Sampler::default();
    let rows = row_bytes(&[[0.0; VOCAB]; 2]);
    for last_n in [0, 4] {
        let penalties = Penalties { repeat: 1.5, frequency: 0.0, presence: 0.0, last_n };
        for (draft, verdict) in [(4, (1, 5)), (6, (0, 4))] {
            let (mut rng, mut scratch) = (Rng::new(3), SamplerScratch::new(VOCAB));
            let mut sampling = Sampling { sampler: &sampler, penalties: &penalties, rng: &mut rng,
                scratch: &mut scratch, recent: &[1] };
            let mut script = Script::new(&[Some(&[4]), Some(&[5])]);
            let mut guided = Guided::new(&mut script, VOCAB);
            let got = verify_rows_constrained(Some(&mut sampling), &mut guided, &rows, VOCAB * 4,
                &mut Vec::new(), &[SampleDist::deterministic(draft)], &[draft]);
            assert_eq!(got.expect("every state allows a token"), verdict);
            assert_eq!(script.is_complete(), verdict.0 == 1);
        }
    }
}
