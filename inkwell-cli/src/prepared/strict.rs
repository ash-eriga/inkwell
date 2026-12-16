//! Strict evaluation validation for checkpoint sampling configuration and
//! resolved request parameters.

use crate::backend::{GenParams, SamplingConfigState};
use super::{format_f32, PrepareContext, PrepareError, SamplingFieldProvenance, SamplingFieldSource};

/// Reject a checkpoint sampling config that cannot support strict evaluation.
///
/// # Errors
/// Missing or invalid `generation_config.json`, `do_sample` not true, or an
/// out-of-range declared sampling value.
pub fn validate_strict_context(context: &PrepareContext) -> Result<(), PrepareError> {
    let config = &context.model_sampling.provenance;
    let profile = context.profile();
    if config.state != SamplingConfigState::Loaded {
        return Err(PrepareError::ModelConfig(format!(
            "strict evaluation requires a readable generation_config.json: state={:?}{} [{profile}]",
            config.state,
            config
                .error
                .as_deref()
                .map_or_else(String::new, |error| format!(" error={error}")),
        )));
    }
    if config.do_sample != Some(true) {
        return Err(PrepareError::ModelConfig(format!(
            "strict evaluation requires generation_config.json do_sample=true: got {:?} [{profile}]",
            config.do_sample,
        )));
    }
    let Some(declared) = &context.model_sampling.declared else {
        return Err(PrepareError::ModelConfig(format!(
            "strict evaluation found no declared sampling fields [{profile}]"
        )));
    };
    let invalid = |field: &str, value: String, expectation: &str| {
        PrepareError::ModelConfig(format!(
            "strict evaluation: generation_config.json {field}={value} must be {expectation} [{profile}]"
        ))
    };
    if let Some(temperature) = declared.temperature {
        if !(temperature.is_finite() && temperature > 0.0) {
            return Err(invalid("temperature", format_f32(temperature), "finite and > 0"));
        }
    }
    if let Some(top_p) = declared.top_p {
        if !(top_p.is_finite() && top_p > 0.0 && top_p <= 1.0) {
            return Err(invalid("top_p", format_f32(top_p), "finite and in (0, 1]"));
        }
    }
    if let Some(min_p) = declared.min_p {
        if !(min_p.is_finite() && (0.0..1.0).contains(&min_p)) {
            return Err(invalid("min_p", format_f32(min_p), "finite and in [0, 1)"));
        }
    }
    Ok(())
}

/// Reject resolved request values that cannot represent sampled evaluation.
///
/// # Errors
/// Degenerate sampling values, non-finite penalties, empty stops, or a zero
/// completion budget.
pub(super) fn validate_strict_resolved(
    context: &PrepareContext,
    params: &GenParams,
    fields: &[SamplingFieldProvenance],
) -> Result<(), PrepareError> {
    let source = |field: &str| {
        fields
            .iter()
            .find(|entry| entry.field == field)
            .map_or(SamplingFieldSource::EngineDefault, |entry| entry.source)
    };
    let invalid = |field: &str, value: String, origin: SamplingFieldSource, expectation: &str| {
        let message = format!(
            "strict evaluation: {field}={value} from {} must be {expectation} [{}]",
            origin.as_str(),
            context.profile(),
        );
        if origin == SamplingFieldSource::Explicit {
            PrepareError::Request(message)
        } else {
            PrepareError::ModelConfig(message)
        }
    };
    if !(params.temperature.is_finite() && params.temperature > 0.0) {
        return Err(invalid("temperature", format_f32(params.temperature), source("temperature"), "finite and > 0"));
    }
    if !(params.top_p.is_finite() && params.top_p > 0.0 && params.top_p <= 1.0) {
        return Err(invalid("top_p", format_f32(params.top_p), source("top_p"), "finite and in (0, 1]"));
    }
    if !(params.min_p.is_finite() && (0.0..1.0).contains(&params.min_p)) {
        return Err(invalid("min_p", format_f32(params.min_p), source("min_p"), "finite and in [0, 1)"));
    }
    if params.top_k == 1 {
        return Err(invalid("top_k", "1".to_owned(), source("top_k"), "zero or at least 2"));
    }
    if !(params.repeat_penalty.is_finite() && params.repeat_penalty > 0.0) {
        return Err(PrepareError::Request(format!(
            "strict evaluation: repeat_penalty={} must be finite and > 0 [{}]",
            format_f32(params.repeat_penalty),
            context.profile(),
        )));
    }
    if !params.presence_penalty.is_finite() || !params.frequency_penalty.is_finite() {
        return Err(PrepareError::Request(format!(
            "strict evaluation: presence/frequency penalties must be finite [{}]",
            context.profile(),
        )));
    }
    if params.max_tokens == 0 {
        return Err(PrepareError::Request(format!(
            "strict evaluation: max_tokens must be at least 1 [{}]",
            context.profile(),
        )));
    }
    if params.stop.iter().any(String::is_empty) {
        return Err(PrepareError::Request(format!(
            "strict evaluation: stop sequences must not be empty [{}]",
            context.profile(),
        )));
    }
    Ok(())
}
