use crate::CliError;
#[cfg(feature = "server")]
use crate::{chat_template, config, server, FLAGS};
#[cfg(feature = "server")]
use super::args::{suggest, next_val, parse_port, parse_ctx, apply_loopcd, apply_lora, LoraSelection};
#[cfg(feature = "server")]
use super::run::{load_config, configured_args, load_backend};

/// Parsed `inkwell serve` options, before the backend loads.
#[cfg(feature = "server")]
#[derive(Debug)]
#[allow(clippy::struct_excessive_bools, reason = "each bool is one independent CLI switch")]
pub(crate) struct ServeArgs {
    pub(crate) model: Option<String>,
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) ctx: usize,
    pub(crate) effort: String,
    pub(crate) strict_eval: bool,
    pub(crate) announce_port: bool,
    pub(crate) allow_prefix_reuse: bool,
    pub(crate) accept_any_model: bool,
    pub(crate) served_model_name: Option<String>,
    pub(crate) lora: LoraSelection,
}

/// Parse `inkwell serve` flags over the configured defaults.
#[cfg(feature = "server")]
pub(crate) fn parse_serve_args(args: &[String], cfg: &config::UserConfig) -> Result<ServeArgs, CliError> {
    let mut parsed = ServeArgs {
        model: cfg.defaults.model_path.clone().map(|p| p.to_string_lossy().into_owned()),
        host: "127.0.0.1".to_owned(),
        port: 8080,
        ctx: cfg.defaults.ctx,
        effort: cfg.defaults.effort.clone(),
        strict_eval: false,
        announce_port: false,
        allow_prefix_reuse: false,
        accept_any_model: false,
        served_model_name: None,
        lora: LoraSelection::default(),
    };
    let mut index = 0usize;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--model" => parsed.model = Some(next_val(args, &mut index, arg)?),
            "--host" => parsed.host = next_val(args, &mut index, arg)?,
            "--port" => parsed.port = parse_port(&next_val(args, &mut index, arg)?)?,
            "--ctx" => parsed.ctx = parse_ctx(&next_val(args, &mut index, arg)?)?,
            "--effort" => parsed.effort = next_val(args, &mut index, arg)?,
            "--strict-eval" => parsed.strict_eval = true,
            "--announce-port" => parsed.announce_port = true,
            "--allow-prefix-reuse" => parsed.allow_prefix_reuse = true,
            "--accept-any-model" => parsed.accept_any_model = true,
            "--served-model-name" => {
                let value = next_val(args, &mut index, arg)?;
                if value.trim().is_empty() {
                    return Err(CliError::Usage(
                        "--served-model-name must not be empty".to_owned(),
                    ));
                }
                parsed.served_model_name = Some(value);
            }
            _ if apply_loopcd(args, &mut index)? || apply_lora(args, &mut index, &mut parsed.lora)? => {}
            other => {
                return Err(CliError::Usage(format!(
                    "unknown flag {other}{}",
                    suggest(other, FLAGS)
                )))
            }
        }
        index += 1;
    }
    chat_template::parse_effort(Some(&parsed.effort))
        .map_err(|error| CliError::Usage(error.to_string()))?;
    Ok(parsed)
}

/// `inkwell serve`: the OpenAI-compatible HTTP + SSE server.
#[cfg(feature = "server")]
pub(crate) fn serve(args: &[String]) -> Result<(), CliError> {
    let (args, cfg, selection) = configured_args(args, load_config()?)?;
    let parsed = parse_serve_args(args.as_slice(), &cfg)?;
    crate::hardware::print_dedicated_profile_hint(cfg.machine_profile, selection);
    let backend = load_backend(parsed.model.as_deref(), parsed.ctx, &cfg, &parsed.lora)?;
    let opts = server::ServeOpts {
        model: parsed.model.unwrap_or_else(|| backend.model_id().to_owned()),
        host: parsed.host,
        port: parsed.port,
        ctx: parsed.ctx,
        default_effort: parsed.effort,
        strict_eval: parsed.strict_eval,
        announce_port: parsed.announce_port,
        allow_prefix_reuse: parsed.allow_prefix_reuse,
        accept_any_model: parsed.accept_any_model,
        served_model_name: parsed.served_model_name,
    };
    server::run_server(&opts, backend)?;
    Ok(())
}

/// `inkwell serve` in a build without the HTTP module.
#[cfg(not(feature = "server"))]
pub(crate) fn serve(_args: &[String]) -> Result<(), CliError> {
    Err(CliError::Usage(
        "the server requires the `server` feature: rebuild with --features server".to_owned(),
    ))
}
