use super::Penalties;

/// Penalty windows up to this size sort on the stack instead of the heap.
pub(super) const PENALTY_STACK: usize = 256;

/// Apply penalties to logits over `recent` tokens.
///
/// # Panics
/// Never; out-of-range ids in the window are ignored.
#[expect(clippy::cast_precision_loss, reason = "occurrence counts stay small")]
pub fn apply_penalties(logits: &mut [f32], recent: &[u32], p: &Penalties) {
    let repeat_on = p.repeat > 0.0 && (p.repeat - 1.0).abs() > f32::EPSILON;
    let subtract_on = p.frequency != 0.0 || p.presence != 0.0;
    if (!repeat_on && !subtract_on) || p.last_n == 0 {
        return;
    }
    let start = recent.len().saturating_sub(p.last_n);
    let window = &recent[start..];
    // Sorting a compact copy is cheaper than hashing a map per token and
    // yields the same per-token occurrence counts.
    let mut stack = [0u32; PENALTY_STACK];
    let mut overflow = Vec::new();
    let ids: &mut [u32] = if window.len() <= PENALTY_STACK {
        stack[..window.len()].copy_from_slice(window);
        &mut stack[..window.len()]
    } else {
        overflow.extend_from_slice(window);
        &mut overflow
    };
    ids.sort_unstable();
    let mut pos = 0usize;
    while pos < ids.len() {
        let token = ids[pos];
        let mut count = 1u32;
        while pos + (count as usize) < ids.len() && ids[pos + count as usize] == token {
            count += 1;
        }
        pos += count as usize;
        let Some(logit) = logits.get_mut(token as usize) else {
            continue;
        };
        if repeat_on {
            if *logit > 0.0 {
                *logit /= p.repeat;
            } else {
                *logit *= p.repeat;
            }
        }
        if subtract_on {
            *logit -= p.frequency * count as f32 + p.presence;
        }
    }
}
