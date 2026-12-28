use crate::CliError;
#[cfg(feature = "server")]
use crate::{chat_template, server, FLAGS};
#[cfg(feature = "server")]
use super::args::{suggest, next_val, parse_port, parse_ctx, apply_loopcd, apply_lora, LoraSelection};
#[cfg(feature = "server")]
use super::run::{load_config, configured_args, load_backend};

/// `inkwell serve`: the OpenAI-compatible HTTP + SSE server.
#[cfg(feature = "server")]
pub(crate) fn serve(args: &[String]) -> Result<(), CliError> {
    let (args, cfg) = configured_args(args, load_config()?)?;
    let args = args.as_slice();
    let mut model = cfg.defaults.model_path.as_ref().map(|p| p.to_string_lossy().into_owned());
    let mut host = "127.0.0.1".to_owned();
    let mut port = 8080u16;
    let mut ctx = cfg.defaults.ctx;
    let mut effort = cfg.defaults.effort.clone();
    let mut strict_eval = false;
    let mut announce_port = false;
    let mut lora = LoraSelection::default();
    let mut index = 0usize;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--model" => model = Some(next_val(args, &mut index, arg)?),
            "--host" => host = next_val(args, &mut index, arg)?,
            "--port" => port = parse_port(&next_val(args, &mut index, arg)?)?,
            "--ctx" => ctx = parse_ctx(&next_val(args, &mut index, arg)?)?,
            "--effort" => effort = next_val(args, &mut index, arg)?,
            "--strict-eval" => strict_eval = true,
            "--announce-port" => announce_port = true,
            _ if apply_loopcd(args, &mut index)? || apply_lora(args, &mut index, &mut lora)? => {}
            other => {
                return Err(CliError::Usage(format!(
                    "unknown flag {other}{}",
                    suggest(other, FLAGS)
                )))
            }
        }
        index += 1;
    }
    chat_template::parse_effort(Some(&effort)).map_err(|error| CliError::Usage(error.to_string()))?;
    let backend = load_backend(model.as_deref(), ctx, &cfg, &lora)?;
    let opts = server::ServeOpts {
        model: model.unwrap_or_else(|| backend.model_id().to_owned()),
        host,
        port,
        ctx,
        default_effort: effort,
        strict_eval,
        announce_port,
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
