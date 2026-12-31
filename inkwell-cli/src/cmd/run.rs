use inkwell_core::ModelKind;
use crate::{chat_template, cli_ui, config, hardware, loras, models, onboarding, theme, CliError, EngineError, Backend};
use crate::cli_ui::CliRunOpts;
use super::args::{next_val, parse_run_opts_with_lora, LoraMode, LoraSelection};

#[expect(clippy::needless_pass_by_value, reason = "adapter for Result::map_err")]
pub(crate) fn setup_error(error: std::io::Error) -> CliError {
    CliError::Runtime(EngineError::Unsupported(error.to_string()))
}

pub(crate) fn load_config() -> Result<config::UserConfig, CliError> {
    config::UserConfig::load().map_err(setup_error)
}

pub(crate) fn validate_profile_for_session(
    profile: config::MachineProfile,
    session: crate::hardware::SessionKind,
) -> Result<(), CliError> {
    if profile == config::MachineProfile::Dedicated && session == crate::hardware::SessionKind::Desktop {
        return Err(CliError::Usage(
            "Dedicated / Headless profile cannot run inside an active desktop session (WAYLAND_DISPLAY, DISPLAY, or XDG_CURRENT_DESKTOP detected). Use `--profile desktop` (1024 MiB free VRAM) or configure a Custom profile.".into(),
        ));
    }
    Ok(())
}

pub(crate) fn profile(args: &[String]) -> Result<(), CliError> {
    let mut cfg = load_config()?;
    if let Some(value) = args.first().filter(|v| v.as_str() != "show") {
        let profile = config::MachineProfile::parse(value)
            .ok_or_else(|| CliError::Usage("profile expects desktop, dedicated, or show".into()))?;
        validate_profile_for_session(profile, crate::hardware::session_kind())?;
        cfg.machine_profile = profile;
        cfg.resources = profile.resources();
        cfg.save().map_err(setup_error)?;
    }
    println!("{} · {} MiB VRAM reserve · {} MiB RAM reserve\n{}",
        cfg.machine_profile.label(), cfg.resources.vram_reserve_mib,
        cfg.resources.host_ram_reserve_mib, config::path().display());
    Ok(())
}

pub(crate) fn configured_args(
    args: &[String],
    mut cfg: config::UserConfig,
) -> Result<(Vec<String>, config::UserConfig, hardware::ProfileSelection), CliError> {
    let mut filtered = Vec::new();
    let mut selection = hardware::ProfileSelection::Auto;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--profile" => {
                let value = next_val(args, &mut index, "--profile")?;
                cfg.machine_profile = config::MachineProfile::parse(&value)
                    .ok_or_else(|| CliError::Usage("--profile expects desktop or dedicated".into()))?;
                cfg.resources = cfg.machine_profile.resources();
                selection = hardware::ProfileSelection::Explicit;
            }
            "--kv-mode" => {
                let value = next_val(args, &mut index, "--kv-mode")?;
                if !matches!(value.as_str(), "nvfp4_ram" | "fp16_vram") {
                    return Err(CliError::Usage("--kv-mode expects nvfp4_ram or fp16_vram".into()));
                }
                std::env::set_var("INKWELL_Q4_KV_MODE", value);
            }
            "--dfly2" => {
                let value = next_val(args, &mut index, "--dfly2")?;
                match value.as_str() {
                    "off" | "0" | "none" => {
                        std::env::set_var("INKWELL_Q4_DFLY2", "0");
                        std::env::remove_var("INKWELL_Q4_DFLY2_PATH");
                    }
                    "auto" | "on" | "1" => {
                        std::env::remove_var("INKWELL_Q4_DFLY2");
                        std::env::remove_var("INKWELL_Q4_DFLY2_PATH");
                    }
                    _ => {
                        std::env::remove_var("INKWELL_Q4_DFLY2");
                        std::env::set_var("INKWELL_Q4_DFLY2_PATH", value);
                    }
                }
            }
            _ => filtered.push(args[index].clone()),
        }
        index += 1;
    }
    validate_profile_for_session(cfg.machine_profile, crate::hardware::session_kind())?;
    cfg.apply_env_defaults();
    Ok((filtered, cfg, selection))
}

fn configured_opts(
    args: &[String],
    prompt: &mut Option<String>,
    cfg: config::UserConfig,
 ) -> Result<(CliRunOpts, LoraSelection, config::UserConfig, hardware::ProfileSelection), CliError> {
    let (filtered, cfg, selection) = configured_args(args, cfg)?;
    let (mut opts, lora) = parse_run_opts_with_lora(&filtered, prompt)?;
    if opts.model.is_none() {
        opts.model = cfg.defaults.model_path.as_ref().map(|p| p.to_string_lossy().into_owned());
    }
    if !filtered.iter().any(|v| v == "--ctx") {
        opts.ctx = cfg.defaults.ctx;
    }
    if !filtered.iter().any(|v| v == "--effort") {
        opts.effort = chat_template::parse_effort(Some(&cfg.defaults.effort))
            .map_err(|e| CliError::Usage(e.to_string()))?;
    }
    Ok((opts, lora, cfg, selection))
}

/// Resolve and apply `LoRA` environment variables strictly for `kind` (fail-closed).
#[expect(clippy::disallowed_methods, reason = "Validates and resolves INKWELL_LORA env override before engine load")]
pub(crate) fn apply_lora_for_model(
    cfg: &config::UserConfig,
    kind: ModelKind,
    sel: &LoraSelection,
) -> Result<(), CliError> {
    let models_dir = cfg.effective_models_dir();
    match &sel.mode {
        LoraMode::Disabled => {
            std::env::remove_var("INKWELL_LORA");
            std::env::remove_var("INKWELL_LORA_SCALE");
        }
        LoraMode::Explicit(spec) => {
            let (path, default_scale) = loras::resolve_for_model(&models_dir, kind, spec)?;
            std::env::set_var("INKWELL_LORA", &path);
            if let Some(scale) = sel.scale.or(default_scale) {
                std::env::set_var("INKWELL_LORA_SCALE", scale.to_string());
            } else if std::env::var_os("INKWELL_LORA_SCALE").is_none() {
                std::env::remove_var("INKWELL_LORA_SCALE");
            }
        }
        LoraMode::Auto => {
            if let Some(env_val) = std::env::var_os("INKWELL_LORA").filter(|v| !v.is_empty()) {
                let spec = env_val.to_string_lossy();
                let (path, default_scale) = loras::resolve_for_model(&models_dir, kind, &spec)?;
                std::env::set_var("INKWELL_LORA", &path);
                if let Some(scale) = sel.scale {
                    std::env::set_var("INKWELL_LORA_SCALE", scale.to_string());
                } else if let Some(scale) =
                    default_scale.filter(|_| std::env::var_os("INKWELL_LORA_SCALE").is_none())
                {
                    std::env::set_var("INKWELL_LORA_SCALE", scale.to_string());
                }
            } else if let Some(active) = cfg.active_lora(kind) {
                let (path, _) = loras::resolve_for_model(&models_dir, kind, &active.slug)?;
                std::env::set_var("INKWELL_LORA", &path);
                let scale = sel.scale.unwrap_or(active.scale);
                std::env::set_var("INKWELL_LORA_SCALE", scale.to_string());
            } else {
                std::env::remove_var("INKWELL_LORA");
                std::env::remove_var("INKWELL_LORA_SCALE");
            }
        }
    }
    Ok(())
}

/// Load the GPU backend, or explain why this build cannot.
#[cfg(feature = "cuda")]
pub(crate) fn load_backend(
    model: Option<&str>,
    ctx: usize,
    cfg: &config::UserConfig,
    lora: &LoraSelection,
) -> Result<Box<dyn Backend>, CliError> {
    let choice = models::select_or_detect(model.map(str::to_owned))?;
    apply_lora_for_model(cfg, choice.kind, lora)?;
    Ok(Box::new(crate::backend::EngineBackend::load(&choice.path, ctx)?))
}

/// Builds without the engine can still bench, but cannot answer requests.
#[cfg(not(feature = "cuda"))]
pub(crate) fn load_backend(
    model: Option<&str>,
    ctx: usize,
    cfg: &config::UserConfig,
    lora: &LoraSelection,
) -> Result<Box<dyn Backend>, CliError> {
    // Validate the model and LoRA arguments anyway, so a typo in `--model` or a
    // cross-family adapter is reported as a problem instead of a missing GPU.
    if model.is_some() {
        let choice = models::select_or_detect(model.map(str::to_owned))?;
        apply_lora_for_model(cfg, choice.kind, lora)?;
    }
    let _ = ctx;
    Err(CliError::Runtime(EngineError::Unsupported(
        "this build has no GPU engine: rebuild with --features cuda and run it on a CUDA host"
            .to_owned(),
    )))
}

pub(super) fn read_prompt_from(reader: &mut dyn std::io::Read) -> Result<String, CliError> {
    let mut prompt = String::new();
    reader
        .read_to_string(&mut prompt)
        .map_err(|error| CliError::Usage(format!("cannot read prompt from stdin: {error}")))?;
    Ok(prompt)
}

pub(super) fn resolve_prompt(opts: &CliRunOpts, prompt: Option<String>) -> Result<String, CliError> {
    if let Some(prompt) = prompt {
        return Ok(prompt);
    }
    if let Some(path) = &opts.prompt_file {
        return std::fs::read_to_string(path)
            .map_err(|error| CliError::Usage(format!("cannot read prompt file {path}: {error}")));
    }
    if opts.read_stdin {
        let stdin = std::io::stdin();
        return read_prompt_from(&mut stdin.lock());
    }
    Err(CliError::Usage(
        "run needs a prompt: pass it as the last argument, -p, --prompt-file, or --stdin".to_owned(),
    ))
}

/// `inkwell run`: answer one prompt.
pub(crate) fn run_prompt(args: &[String]) -> Result<(), CliError> {
    let mut prompt = None;
    let (opts, lora, cfg, selection) = configured_opts(args, &mut prompt, load_config()?)?;
    let prompt = resolve_prompt(&opts, prompt)?;
    hardware::print_dedicated_profile_hint(cfg.machine_profile, selection);
    let mut backend = load_backend(opts.model.as_deref(), opts.ctx, &cfg, &lora)?;
    cli_ui::run_oneshot(&opts, backend.as_mut(), &prompt)?;
    Ok(())
}

/// `inkwell chat`: the interactive REPL.
pub(crate) fn chat(args: &[String]) -> Result<(), CliError> {
    let mut prompt = None;
    let mut cfg = load_config()?;
    if args.is_empty() && !config::path().exists() && theme::interactive() {
        let Some(saved) = onboarding::run(cfg).map_err(setup_error)? else { return Ok(()); };
        cfg = saved;
    }
    let picking_model =
        cfg.onboarding_complete && theme::interactive() && !args.iter().any(|arg| arg == "--model");
    if picking_model && onboarding::launch_hub(&mut cfg).map_err(setup_error)?.is_none()
    {
        return Ok(());
    }
    let (opts, lora, cfg, selection) = configured_opts(args, &mut prompt, cfg)?;
    if opts.prompt_file.is_some() || opts.read_stdin {
        return Err(CliError::Usage(
            "chat does not accept --prompt-file or --stdin; use `inkwell run` for one-shot input"
                .to_owned(),
        ));
    }
    if let Some(prompt) = prompt {
        return Err(CliError::Usage(format!(
            "chat takes no prompt argument (got {prompt}); use `inkwell run` for one-shot"
        )));
    }
    #[cfg(all(feature = "server", unix))]
    if picking_model {
        if let Some(path) = opts.model.as_deref() {
            if let Ok(choice) = models::select_or_detect(Some(path.to_owned())) {
                apply_lora_for_model(&cfg, choice.kind, &lora)?;
            }
            if crate::harness::offer_run_in(
                std::path::Path::new(path), opts.ctx, &opts.effort.to_string(),
            ).map_err(setup_error)? {
                return Ok(());
            }
        }
    }
    if theme::interactive() {
        use std::io::Write as _;
        if let Ok(choice) = models::select_or_detect(opts.model.clone()) {
            eprintln!("{}", theme::Theme::detect().muted(&format!("Loading {}…", choice.label)));
            let _ = std::io::stderr().flush();
        }
    }
    hardware::print_dedicated_profile_hint(cfg.machine_profile, selection);
    let mut backend = load_backend(opts.model.as_deref(), opts.ctx, &cfg, &lora)?;
    cli_ui::run_chat(&opts, backend.as_mut())?;
    Ok(())
}
