//! Prefix checkpoints at several depths of the live session
//! (`INKWELL_Q4_PREFIX_SLOTS` above 1).
//!
//! A long prefill runs as [`LADDER_SEGMENT`]-token continuations, each ending
//! in a snapshot. A prompt whose history was edited or compacted resumes from
//! the deepest snapshot before the edit, and a cancelled prefill keeps the
//! segments it finished.
//!
//! A [`PrefixLadder`] only ever holds completed snapshots. While a prefill
//! runs, its captures go to buffers that [`Climb`] owns separately, and the
//! newest completed snapshot is never one of them.

use inkwell_core::{Error, Result};

use super::prefix::{Checkpoint, Source, capture_boundary, reusable_boundary, reuse_source};
use super::stash::SessionStash;
use super::{prefill, Engine};

/// Tokens between two snapshots of a long prefill.
pub(super) const LADDER_SEGMENT: usize = 4096;

/// The completed snapshots of one session.
pub(super) struct PrefixLadder {
    /// Shallowest first, all shallower than `newest`. With one slot this
    /// stays empty and never allocates.
    older: Vec<Checkpoint>,
    newest: Checkpoint,
}

impl PrefixLadder {
    pub(super) fn single(newest: Checkpoint) -> Self {
        Self { older: Vec::new(), newest }
    }

    /// A ladder of `rungs`, shallowest first, or `None` without any.
    pub(super) fn from_rungs(mut rungs: Vec<Checkpoint>) -> Option<Self> {
        let newest = rungs.pop()?;
        Some(Self { older: rungs, newest })
    }

    /// Every snapshot, shallowest first.
    pub(super) fn into_rungs(self) -> Vec<Checkpoint> {
        let mut rungs = self.older;
        rungs.push(self.newest);
        rungs
    }

    pub(super) fn newest(&self) -> &Checkpoint {
        &self.newest
    }

    pub(super) fn into_newest(self) -> Checkpoint {
        self.newest
    }

    /// Free every snapshot but the newest. Returns whether there were any.
    pub(super) fn shrink(&mut self) -> bool {
        !std::mem::take(&mut self.older).is_empty()
    }
}

/// Index of the deepest rung whose tokens are a strict prefix of `incoming`.
pub(super) fn select_deepest(rungs: &[Checkpoint], incoming: &[u32]) -> Option<usize> {
    rungs
        .iter()
        .map(|rung| reusable_boundary(rung.tokens(), incoming))
        .enumerate()
        .filter(|&(_, boundary)| boundary != 0)
        .max_by_key(|&(_, boundary)| boundary)
        .map(|(index, _)| index)
}

/// One continuation of a prefill: the prompt tokens it runs, and the absolute
/// position it snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Segment {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) capture: Option<usize>,
}

/// Split the prefill of `boundary..len` at absolute segment boundaries. The
/// last segment also runs the tail past the prompt's own capture. With one
/// slot the prefill stays whole.
pub(super) fn plan_segments(boundary: usize, len: usize, rows: usize, slots: usize) -> Vec<Segment> {
    let last_capture = capture_boundary(len, rows);
    let mut plan = Vec::new();
    let mut start = boundary;
    if slots > 1 {
        // Snapshots must sit on chunk boundaries, or later captures miss them.
        let step = LADDER_SEGMENT / rows * rows;
        let mut end = (start / step + 1) * step;
        while end < last_capture {
            plan.push(Segment { start, end, capture: Some(end) });
            start = end;
            end += step;
        }
    }
    let capture = (last_capture > boundary).then_some(last_capture);
    plan.push(Segment { start, end: len, capture });
    plan
}

/// The snapshots and buffers of a prefill in progress.
#[derive(Default)]
pub(super) struct Climb {
    /// Completed snapshots, shallowest first.
    pub(super) done: Vec<Checkpoint>,
    /// Buffers free to capture into.
    pub(super) spare: Vec<Checkpoint>,
}

impl Climb {
    fn buffers(&self) -> usize {
        self.done.len() + self.spare.len()
    }

    /// Free everything but the newest snapshot. Returns whether there was
    /// anything to free.
    pub(super) fn shrink(&mut self) -> bool {
        let extra = self.done.len() > 1 || !self.spare.is_empty();
        self.spare.clear();
        let older = self.done.len().saturating_sub(1);
        drop(self.done.drain(..older));
        extra
    }

    /// The newest snapshot, else a free buffer.
    fn into_slot(mut self) -> Checkpoint {
        self.done.pop().or_else(|| self.spare.pop()).unwrap_or_default()
    }

    /// A cleared buffer for the next capture: a free one, else the oldest
    /// snapshot's. `None` rather than ever giving up the newest snapshot.
    fn next_buffer(&mut self) -> Option<Checkpoint> {
        let mut slot = match self.spare.pop() {
            Some(slot) => slot,
            None if self.done.len() > 1 => self.done.remove(0),
            None => return None,
        };
        slot.clear();
        Some(slot)
    }

    /// Run every segment of `plan`, publishing each snapshot once its segment
    /// has succeeded. Returns the ladder to keep and the last logits.
    ///
    /// Cancelling keeps the published snapshots, because the session has
    /// committed all of their tokens. Any other error drops them.
    pub(super) fn run(
        mut self, tokens: &[u32], plan: &[Segment],
        mut run_segment: impl FnMut(Segment, Option<&mut Checkpoint>) -> Result<Vec<f32>>,
    ) -> (Option<PrefixLadder>, Result<Vec<f32>>) {
        let mut logits = Vec::new();
        for &segment in plan {
            let mut slot = segment.capture.and_then(|_| self.next_buffer());
            match run_segment(segment, slot.as_mut()) {
                Ok(output) => logits = output,
                Err(Error::Cancelled) => {
                    return (PrefixLadder::from_rungs(self.done), Err(Error::Cancelled));
                }
                Err(error) => return (None, Err(error)),
            }
            self.done.extend(slot.and_then(|slot| slot.committed(tokens)));
        }
        (PrefixLadder::from_rungs(self.done), Ok(logits))
    }
}

impl Engine {
    /// [`Self::prefill_continuation`] with more than one checkpoint slot.
    /// `capture_at` is the prompt's own, deepest capture.
    pub(super) fn prefill_laddered(
        &mut self, tokens: &[u32], capture_at: usize, cancelled: &dyn Fn() -> bool,
    ) -> Result<(Vec<f32>, usize)> {
        let (mut climb, boundary) = self.resume_ladder(tokens)?;
        // The request's KV rows come first; snapshots get what RAM is left.
        if let Err(error) = self.ensure_host_kv(tokens.len()) {
            if !climb.shrink() {
                return Err(error);
            }
            self.ensure_host_kv(tokens.len())?;
        }
        let plan = plan_segments(boundary, tokens.len(), self.prefill_rows, self.prefix_slots);
        let captures = plan.iter().filter(|segment| segment.capture.is_some()).count();
        if captures != 0 && self.provision(&mut climb, captures, capture_at) < 2 {
            // One buffer cannot protect a snapshot while taking the next, so
            // behave exactly as with one slot.
            return self.prefill_single(tokens, climb.into_slot(), boundary, capture_at, cancelled);
        }
        let (ladder, logits) = climb.run(tokens, &plan, |segment, slot| {
            let capture = slot.zip(segment.capture);
            prefill::run_with_checkpoint(self, &tokens[segment.start..segment.end], capture, cancelled)
        });
        self.prefix = ladder;
        logits.map(|logits| (logits, tokens.len() - boundary))
    }

    /// Bring the session to the deepest reusable prefix of `tokens`, dropping
    /// the snapshots past it. Returns what is left to climb from and the
    /// prefix length, zero after a reset.
    fn resume_ladder(&mut self, tokens: &[u32]) -> Result<(Climb, usize)> {
        let mut rungs = self.prefix.take().map_or_else(Vec::new, PrefixLadder::into_rungs);
        let picked = select_deepest(&rungs, tokens);
        let live = picked.map_or(&[][..], |index| rungs[index].tokens());
        let stashed = self.stash.as_ref().map_or(&[][..], SessionStash::tokens);
        let source = reuse_source(live, stashed, tokens);
        // A side request can share a rung with a long session (say, the same
        // system prompt). Stash that session when resuming would abandon
        // enough of it, just as when nothing is shared.
        let abandoned = rungs.last().map_or(0, |rung| rung.tokens().len()) - live.len();
        let displaced = if self.stash_min_tokens.is_some_and(|min| abandoned >= min) {
            rungs.pop()
        } else {
            None
        };
        match source {
            Source::Active(boundary) => {
                rungs.truncate(picked.map_or(0, |index| index + 1));
                if let Some(newest) = displaced {
                    drop(self.stash_session(newest));
                }
                if let Some(rung) = rungs.last() {
                    rung.restore(self)?;
                }
                Ok((Climb { done: rungs, spare: Vec::new() }, boundary))
            }
            Source::Stash(boundary) => {
                // The stashed session needs its KV rows back more than the
                // abandoned one needs snapshots.
                drop(rungs);
                Ok(match self.swap_stash(displaced)? {
                    Some(rung) => (Climb { done: vec![rung], spare: Vec::new() }, boundary),
                    None => (Climb::default(), 0),
                })
            }
            Source::Fresh => {
                let newest = displaced.or_else(|| rungs.pop()).unwrap_or_default();
                drop(rungs);
                let mut buffer = self.stash_session(newest);
                self.reset_sequence();
                // Nothing may publish the old session's snapshot from here.
                buffer.clear();
                Ok((Climb { done: Vec::new(), spare: vec![buffer] }, 0))
            }
        }
    }

    /// Allocate buffers for `captures` more snapshots, up to the slot limit.
    /// Returns how many buffers there are, completed snapshots included.
    ///
    /// Only the first buffer may cost the stashed session, as with one slot.
    /// The rest are optional: a shortage just means a shorter ladder.
    fn provision(&mut self, climb: &mut Climb, captures: usize, capture_at: usize) -> usize {
        climb.spare.retain_mut(|slot| self.prepare_capture(slot, capture_at));
        let wanted = self.prefix_slots.min(climb.done.len() + captures);
        while climb.buffers() < wanted {
            let mut slot = Checkpoint::default();
            if !self.prepare_slot(&mut slot, capture_at, &mut None) {
                break;
            }
            climb.spare.push(slot);
        }
        climb.buffers()
    }
}
