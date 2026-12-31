use crate::CliError;

pub(crate) fn open(args: &[String]) -> Result<(), CliError> {
    if matches!(args, [arg] if arg == "--help" || arg == "-h") {
        println!("Usage: inkwell open <model> [--harness pi] [--ctx <n>] [--port <n>] [--lora <spec>] [--lora-scale <f>] [--no-lora]");
        return Ok(());
    }
    #[cfg(all(feature = "server", unix))]
    return supported::open(args);
    #[cfg(not(all(feature = "server", unix)))]
    Err(CliError::Usage(
        "open requires a Unix build with the `server` feature".into(),
    ))
}

#[cfg(all(feature = "server", unix))]
mod supported {
    use crate::{cmd, harness, CliError};

    pub(super) fn open(args: &[String]) -> Result<(), CliError> {
        let (args, cfg, _) = cmd::run::configured_args(args, cmd::run::load_config()?)?;
        let mut model = None;
        let mut kind = harness::Kind::Pi;
        let mut ctx = cfg.defaults.ctx;
        let mut port = 0;
        let mut lora = cmd::args::LoraSelection::default();
        let mut index = 0;
        while let Some(arg) = args.get(index).map(String::as_str) {
            use cmd::args::{apply_lora, next_val, parse_ctx, parse_port};
            match arg {
                "--model" if model.is_none() => model = Some(next_val(&args, &mut index, arg)?),
                "--ctx" => ctx = parse_ctx(&next_val(&args, &mut index, arg)?)?,
                "--port" => port = parse_port(&next_val(&args, &mut index, arg)?)?,
                "--harness" => {
                    let value = next_val(&args, &mut index, arg)?;
                    kind = harness::Kind::from_name(&value)
                        .ok_or_else(|| CliError::Usage(format!("unsupported harness {value}")))?;
                }
                _ if apply_lora(&args, &mut index, &mut lora)? => {}
                path if !path.starts_with('-') && model.is_none() => model = Some(path.to_owned()),
                _ => {
                    return Err(CliError::Usage(format!(
                        "unexpected argument to open: {arg}"
                    )))
                }
            }
            index += 1;
        }
        let model = model.ok_or_else(|| CliError::Usage("open needs a checkpoint path".into()))?;
        let installed = harness::Installed::find(kind)
            .ok_or_else(|| CliError::Usage(format!("{} was not found on PATH", kind.label())))?;
        let choice = crate::models::select_or_detect(Some(model))?;
        cmd::run::apply_lora_for_model(&cfg, choice.kind, &lora)?;
        installed
            .launch(&choice.path, ctx, port, &cfg.defaults.effort)
            .map_err(cmd::run::setup_error)
    }
}
