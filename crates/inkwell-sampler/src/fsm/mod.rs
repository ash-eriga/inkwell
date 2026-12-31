//! Grammar and tool-call finite-state machine [`TokenConstraint`](crate::TokenConstraint)s.
//!
//! All constraints operate directly over a [`VocabTable`]'s flat decoded byte
//! buffer and compact byte-prefix trie, memoize masks in a bounded
//! [`MaskCache`], and support exact O(1) checkpoint/rollback for speculative
//! decoding.

mod error;
mod json;
mod schema;
mod schema_budget;
mod schema_compile;
mod schema_key;
mod schema_state;
mod schema_validate;
mod tool;
mod tool_qwen;
mod vocab;

#[cfg(test)]
mod tests;

pub use error::FsmError;
pub use json::{JsonObjectConstraint, ReasoningPreamble};
pub use schema::JsonSchemaConstraint;
pub use tool::{ToolChoiceConstraint, ToolChoiceMode, ToolDialect, ToolSpec};
pub use vocab::{FsmStateKey, MaskCache, SpecialTokens, VocabTable};
