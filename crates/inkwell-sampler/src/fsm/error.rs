//! Error types for grammar and tool-call FSM compilation and setup.

use thiserror::Error;

/// Error returned when validating a vocabulary table, compiling a JSON Schema,
/// or constructing a tool-call [`TokenConstraint`](crate::TokenConstraint).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FsmError {
    /// The vocabulary offset table or special-token metadata is malformed.
    #[error("invalid vocabulary table: {0}")]
    InvalidVocab(String),
    /// A required special token ID is missing from [`SpecialTokens`](super::SpecialTokens).
    #[error("missing required special token: {0}")]
    MissingSpecialToken(&'static str),
    /// A JSON Schema keyword is not supported by this constraint compiler.
    #[error("unsupported JSON Schema keyword `{0}`")]
    UnsupportedKeyword(String),
    /// A JSON Schema keyword combination cannot be enforced exactly by the FSM.
    #[error("unsupported JSON Schema combination: {0}")]
    UnsupportedCombination(String),
    /// A JSON Schema union expansion exceeds the bounded branch budget.
    #[error("JSON Schema expansion exceeds budget: {0}")]
    ExpansionBudget(String),
    /// A JSON Schema `$ref` is external, malformed, or unresolvable.
    #[error("invalid or unsupported JSON Schema $ref `{0}`")]
    InvalidRef(String),
    /// A JSON Schema `$ref` graph contains a cycle.
    #[error("cyclic JSON Schema $ref `{0}`")]
    CyclicRef(String),
    /// A JSON Schema has an invalid value or type definition.
    #[error("invalid JSON Schema: {0}")]
    InvalidSchema(String),
    /// A tool choice constraint was given an empty tool list.
    #[error("tool list must not be empty")]
    EmptyToolList,
    /// A named tool choice does not match any declared tool.
    #[error("unknown tool `{0}`")]
    UnknownTool(String),
    /// A tool declaration has an empty or invalid name.
    #[error("invalid tool name `{0}`")]
    InvalidToolName(String),
}
