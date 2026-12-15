

#[cfg(any(feature = "cuda", test))]
pub(super) fn completion_budget(ctx: usize, prompt: usize, requested: usize) -> usize {
    requested.min(ctx.saturating_sub(prompt))
}
