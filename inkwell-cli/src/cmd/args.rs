use crate::{chat_template, FLAGS, CliError, GenParams};
use crate::cli_ui::{CliRunOpts};


/// `; did you mean X?` when `word` is close to one of `known`.
pub(crate) fn suggest(word: &str, known: &[&str]) -> String {
    nearest(word, known).map_or_else(String::new, |near| format!("; did you mean {near}?"))
}

/// Closest entry of `known` within an edit distance of two.
pub(crate) fn nearest<'a>(word: &str, known: &[&'a str]) -> Option<&'a str> {
    known
        .iter()
        .map(|candidate| (*candidate, edit_distance(word, candidate)))
        .filter(|(_, distance)| *distance <= 2)
        .min_by_key(|(_, distance)| *distance)
        .map(|(candidate, _)| candidate)
}

/// Levenshtein distance, used only for suggestions.
pub(crate) fn edit_distance(a: &str, b: &str) -> usize {
    let b_chars: Vec<char> = b.chars().collect();
    let mut previous: Vec<usize> = (0..=b_chars.len()).collect();
    let mut current = vec![0usize; b_chars.len() + 1];
    for (row, a_char) in a.chars().enumerate() {
        current[0] = row + 1;
        for (column, b_char) in b_chars.iter().enumerate() {
            let cost = usize::from(a_char != *b_char);
            current[column + 1] = (previous[column] + cost)
                .min(previous[column + 1] + 1)
                .min(current[column] + 1);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[b_chars.len()]
}

/// The value that follows a flag.
pub(crate) fn next_val(args: &[String], index: &mut usize, flag: &str) -> Result<String, CliError> {
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| CliError::Usage(format!("{flag} needs a value")))
}

/// Parse a listen port, including `0` (the OS picks one).
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) fn parse_port(value: &str) -> Result<u16, CliError> {
    value.parse::<u16>().map_err(|_| {
        CliError::Usage(format!("--port must be 0-65535, got {value}"))
    })
}

/// Parse a context window length.
pub(crate) fn parse_ctx(value: &str) -> Result<usize, CliError> {
    match value.parse::<usize>() {
        Ok(ctx) if ctx > 0 && ctx <= 1 << 21 => Ok(ctx),
        _ => Err(CliError::Usage(format!(
            "--ctx must be 1-2097152, got {value}"
        ))),
    }
}

/// Parse a positive count.
pub(crate) fn parse_count(flag: &str, value: &str) -> Result<usize, CliError> {
    match value.parse::<usize>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err(CliError::Usage(format!("{flag} must be at least 1, got {value}"))),
    }
}

/// Parse a finite float.
fn parse_float(flag: &str, value: &str) -> Result<f32, CliError> {
    value
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| CliError::Usage(format!("{flag} must be a finite number, got {value}")))
}

/// `true` when `flag` is one of the sampling flags [`apply_sampling`] handles.
pub(crate) fn is_sampling_flag(flag: &str) -> bool {
    matches!(
        flag,
        "--max-tokens"
            | "--temperature"
            | "--top-p"
            | "--top-k"
            | "--min-p"
            | "--repeat-penalty"
            | "--seed"
            | "--stop"
    )
}

/// Apply one sampling flag.
pub(crate) fn apply_sampling(flag: &str, value: &str, params: &mut GenParams) -> Result<(), CliError> {
    match flag {
        "--max-tokens" => params.max_tokens = parse_count(flag, value)?,
        "--temperature" => {
            params.temperature = parse_float(flag, value)?;
            params.sampling_overrides |= 1;
        }
        "--top-p" => {
            params.top_p = parse_float(flag, value)?;
            params.sampling_overrides |= 2;
        }
        "--top-k" => {
            params.top_k = parse_count(flag, value)?;
            params.sampling_overrides |= 4;
        }
        "--min-p" => {
            params.min_p = parse_float(flag, value)?;
            params.sampling_overrides |= 8;
        }
        "--repeat-penalty" => params.repeat_penalty = parse_float(flag, value)?,
        "--seed" => {
            params.seed = Some(
                value
                    .parse::<u64>()
                    .map_err(|_| CliError::Usage(format!("--seed must be a u64, got {value}")))?,
            );
        }
        "--stop" => {
            if value.is_empty() {
                return Err(CliError::Usage(
                    "--stop must not be empty: it is a prefix of every reply".to_owned(),
                ));
            }
            params.stop.push(value.to_owned());
        }
        _ => {
            return Err(CliError::Usage(format!("unknown flag {flag}")));
        }
    }
    Ok(())
}

pub(crate) fn apply_loopcd(args: &[String], index: &mut usize) -> Result<bool, CliError> {
    let flag = args[*index].as_str();
    let (key, value) = match flag {
        "--no-loopcd" => ("INKWELL_LOOPCD_MODE", "off".to_owned()),
        "--loopcd" => {
            let mode = next_val(args, index, flag)?.trim().to_ascii_lowercase();
            if !matches!(mode.as_str(), "off" | "hidden" | "logits" | "adaptive") {
                return Err(CliError::Usage("--loopcd expects off, hidden, logits or adaptive".into()));
            }
            ("INKWELL_LOOPCD_MODE", mode)
        }
        "--loopcd-omega" => {
            let value = next_val(args, index, flag)?;
            parse_float(flag, &value)?;
            ("INKWELL_LOOPCD_OMEGA", value)
        }
        "--loopcd-ref" => {
            let value = next_val(args, index, flag)?;
            value.parse::<u32>().map_err(|_| CliError::Usage("--loopcd-ref expects a nonnegative u32".into()))?;
            ("INKWELL_LOOPCD_REF", value)
        }
        _ => return Ok(false),
    };
    std::env::set_var(key, value);
    Ok(true)
}

/// Resolved CLI intent for `LoRA` loading, validated against the selected model family later.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) enum LoraMode {
    #[default]
    Auto,
    Disabled,
    Explicit(String),
}

/// Structured `LoRA` flags captured from `--lora`, `--lora-scale`, and `--no-lora`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct LoraSelection {
    pub(crate) mode: LoraMode,
    pub(crate) scale: Option<f32>,
}

/// Parse one `LoRA` adapter flag into `sel`; `false` when the argument is not one.
pub(crate) fn apply_lora(
    args: &[String],
    index: &mut usize,
    sel: &mut LoraSelection,
) -> Result<bool, CliError> {
    let flag = args[*index].as_str();
    match flag {
        "--no-lora" => {
            sel.mode = LoraMode::Disabled;
            Ok(true)
        }
        "--lora" => {
            let spec = next_val(args, index, flag)?;
            if spec.trim().is_empty() {
                return Err(CliError::Usage("--lora needs a non-empty adapter path or slug".into()));
            }
            sel.mode = LoraMode::Explicit(spec);
            Ok(true)
        }
        "--lora-scale" => {
            let value = next_val(args, index, flag)?;
            sel.scale = Some(parse_float(flag, &value)?);
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Flags shared by `run` and `chat`.
#[cfg(test)]
pub(crate) fn parse_run_opts(args: &[String], prompt: &mut Option<String>) -> Result<CliRunOpts, CliError> {
    parse_run_opts_with_lora(args, prompt).map(|(opts, _)| opts)
}

/// Flags shared by `run` and `chat`, returning both [`CliRunOpts`] and [`LoraSelection`].
pub(crate) fn parse_run_opts_with_lora(
    args: &[String],
    prompt: &mut Option<String>,
) -> Result<(CliRunOpts, LoraSelection), CliError> {
    let mut opts = CliRunOpts::default();
    let mut lora = LoraSelection::default();
    let mut index = 0usize;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--model" => opts.model = Some(next_val(args, &mut index, arg)?),
            "--ctx" => opts.ctx = parse_ctx(&next_val(args, &mut index, arg)?)?,
            "--effort" => {
                let value = next_val(args, &mut index, arg)?;
                opts.effort = chat_template::parse_effort(Some(&value))
                    .map_err(|error| CliError::Usage(error.to_string()))?;
            }
            "--system" => opts.system = Some(next_val(args, &mut index, arg)?),
            "--prompt" | "-p" => *prompt = Some(next_val(args, &mut index, arg)?),
            "--prompt-file" => opts.prompt_file = Some(next_val(args, &mut index, arg)?),
            "--stdin" => opts.read_stdin = true,
            "--strict-eval" => opts.strict_eval = true,
            "--no-stats" => opts.show_stats = false,
            _ if apply_loopcd(args, &mut index)? || apply_lora(args, &mut index, &mut lora)? => {}
            other => {
                if is_sampling_flag(other) {
                    let value = next_val(args, &mut index, other)?;
                    apply_sampling(other, &value, &mut opts.params)?;
                } else if prompt.is_none() && !other.starts_with('-') {
                    *prompt = Some(other.to_owned());
                } else {
                    return Err(CliError::Usage(format!(
                        "unknown flag {other}{}",
                        suggest(other, FLAGS)
                    )));
                }
            }
        }
        index += 1;
    }
    let sources = usize::from(prompt.is_some())
        + usize::from(opts.prompt_file.is_some())
        + usize::from(opts.read_stdin);
    if sources > 1 {
        return Err(CliError::Usage(
            "use one prompt source: positional/-p, --prompt-file, or --stdin".to_owned(),
        ));
    }
    Ok((opts, lora))
}
