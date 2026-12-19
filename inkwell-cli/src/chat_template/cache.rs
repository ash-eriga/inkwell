use inkwell_core::ModelKind;
use crate::backend::EngineError;
use super::{PromptPartKind, PromptPart};
use super::render::seed_len;
#[cfg(test)]
use super::{ChatMessage, render_parts};

/// A text encoder: a backend's `encode`, or a byte-level test double.
pub type TextEncoder<'a> = dyn Fn(&str, bool) -> Result<Vec<u32>, EngineError> + 'a;

/// Encode rendered parts, template runs with special tokens and content runs
/// without.
///
/// # Errors
///
/// Whatever the encoder reports.
pub fn encode_parts(
    enc: &TextEncoder<'_>,
    parts: &[PromptPart],
) -> Result<Vec<u32>, EngineError> {
    let mut out = Vec::new();
    encode_parts_range(enc, parts, 0, usize::MAX, &mut out)?;
    Ok(out)
}

/// Append the ids of the rendered text in `[skip, end)` to `out`.
///
/// Both bounds are byte offsets into the concatenation of the parts' text, so a
/// caller holding the ids for a prefix of the prompt only pays for the tail.
/// Slices are taken per part, which keeps the template/content modes intact.
pub(super) fn encode_parts_range(
    enc: &TextEncoder<'_>,
    parts: &[PromptPart],
    skip: usize,
    end: usize,
    out: &mut Vec<u32>,
) -> Result<(), EngineError> {
    let mut pos = 0usize;
    for part in parts {
        let part_start = pos;
        pos += part.text.len();
        if pos <= skip {
            continue;
        }
        if part_start >= end {
            break;
        }
        let from = skip.saturating_sub(part_start);
        let to = (end - part_start).min(part.text.len());
        let Some(text) = part.text.get(from..to) else {
            return Err(EngineError::Unsupported(
                "prompt cache offset split a UTF-8 character".to_owned(),
            ));
        };
        out.extend(enc(text, part.kind == PromptPartKind::Template)?);
    }
    Ok(())
}

/// Total bytes of rendered prompt text.
pub(super) fn parts_len(parts: &[PromptPart]) -> usize {
    parts.iter().map(|p| p.text.len()).sum()
}

/// Incrementally tokenized chat prompt for the REPL.
///
/// A conversation only grows and the template renders it front to back, so the
/// ids of the turns already sent stay valid: each turn encodes just the new
/// tail. Without this a long session was O(turns²) in tokens, because every turn
/// re-encoded every earlier turn.
///
/// The cached prefix is reused only while the render still starts with it:
/// [`Self::invalidate`] must be called when the history is rewritten instead of
/// appended to (`/clear`, `/system`, a dropped failed turn). Reasoning effort and
/// model kind are part of the cache identity because they move prompt text.
#[derive(Debug, Default)]
pub struct ChatPromptCache {
    /// Ids of the rendered conversation body, everything but the final seed.
    pub(super) ids: Vec<u32>,
    /// Bytes of rendered text those ids cover.
    pub(super) text_len: usize,
    /// Turns the cached render was built from.
    pub(super) turns: usize,
    /// Effort the cached render was built with.
    pub(super) effort: f32,
    /// Model family the cached render was built for.
    pub(super) kind: Option<ModelKind>,
}

impl ChatPromptCache {
    /// Forget the cached prefix: the next call encodes the whole history.
    pub fn invalidate(&mut self) {
        self.ids.clear();
        self.text_len = 0;
        self.turns = 0;
        self.effort = 0.0;
        self.kind = None;
    }

    /// Token ids for `messages`, encoding only the turns added since the last
    /// call.
    ///
    /// # Errors
    ///
    /// Whatever [`render_parts`] or `enc` reports.
    #[cfg(test)]
    pub fn encode(
        &mut self,
        enc: &TextEncoder<'_>,
        messages: &[ChatMessage],
        effort: f32,
        kind: ModelKind,
    ) -> Result<Vec<u32>, EngineError> {
        let parts = render_parts(messages, &[], effort, kind)?;
        self.encode_rendered(enc, &parts, messages.len(), effort, kind)
    }

    /// Encode already-rendered prompt parts, reusing the cached prefix.
    ///
    /// # Errors
    ///
    /// Whatever `enc` reports.
    pub fn encode_rendered(
        &mut self,
        enc: &TextEncoder<'_>,
        parts: &[PromptPart],
        turns: usize,
        effort: f32,
        kind: ModelKind,
    ) -> Result<Vec<u32>, EngineError> {
        let full_len = parts_len(parts);
        // The seed, when present, is the last text the template emits, so the
        // body ends exactly `seed_len` bytes before it. Caching the body (not
        // the seed) keeps the cached prefix a prefix of every later turn's
        // render; templates that emit no trailing seed (Inkling with tools at
        // effort zero) cache the full render.
        let body_len = full_len.saturating_sub(seed_len(parts));
        // Exact bit comparison on purpose: the effort comes from `parse_effort`
        // and any change to it changes the rendered text.
        if self.kind != Some(kind)
            || self.effort.to_bits() != effort.to_bits()
            || self.text_len > body_len
            || self.turns >= turns
        {
            self.invalidate();
            self.effort = effort;
            self.kind = Some(kind);
        }

        let mut ids = std::mem::take(&mut self.ids);
        encode_parts_range(enc, parts, self.text_len, body_len, &mut ids)?;
        let mut request = ids.clone();
        encode_parts_range(enc, parts, body_len, full_len, &mut request)?;

        self.ids = ids;
        self.text_len = body_len;
        self.turns = turns;
        Ok(request)
    }
}
