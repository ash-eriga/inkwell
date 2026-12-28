//! Interactive `LoRA` Library screens and `inkwell loras` subcommand.

use std::io;
use std::path::Path;

use inkwell_core::ModelKind;

use crate::cmd::args::next_val;
use crate::cmd::run::{load_config, setup_error};
use crate::config::{ActiveLora, UserConfig};
use crate::{theme, CliError};

use super::install::{
    find_preset, install_from_hf, install_from_local, install_preset, presets_for_family,
    LoraPreset,
};
use super::{
    discover_for_family, family_dir, family_label, family_slug, parse_family, remove_for_family,
    resolve_for_model, validate_slug, InstalledLora,
};

const FAMILIES: [ModelKind; 2] = [ModelKind::Qwen4_35BA3B, ModelKind::Inkling2Mini];

enum FamilyAction {
    Clear,
    Activate(String, f32),
    DownloadPreset(&'static LoraPreset),
    InstallCustom,
    Remove,
}

/// Interactive `LoRA` Library manager invoked from the launch hub.
pub(crate) fn manage_lora_library(cfg: &mut UserConfig) -> io::Result<bool> {
    if !theme::interactive() {
        return Ok(false);
    }
    let mut any_changed = false;
    loop {
        let models_dir = cfg.effective_models_dir();
        let items: Vec<(String, String)> = FAMILIES
            .into_iter()
            .map(|kind| {
                let installed = discover_for_family(&models_dir, kind);
                let active = cfg.active_lora(kind).map_or("none", |l| l.slug.as_str());
                (
                    family_label(kind).to_owned(),
                    format!("Active LoRA: {active} · {} installed", installed.len()),
                )
            })
            .collect();
        let Some(idx) = theme::select_one(
            "LoRA Library",
            "Adapters are isolated per model family",
            &items,
            0,
        )?
        else {
            return Ok(any_changed);
        };
        if manage_family_library(cfg, FAMILIES[idx])? {
            any_changed = true;
        }
    }
}

fn offer_activate(cfg: &mut UserConfig, lora: &InstalledLora) -> io::Result<bool> {
    let prompt = format!("Activate {} for {}?", lora.manifest.label, family_label(lora.kind));
    if !theme::confirm(&prompt)? {
        return Ok(false);
    }
    cfg.set_active_lora(
        lora.kind,
        Some(ActiveLora { slug: lora.manifest.slug.clone(), scale: lora.manifest.default_scale }),
    );
    cfg.save()?;
    theme::receipt("Active LoRA", &format!("{}: {}", family_label(lora.kind), lora.manifest.slug));
    Ok(true)
}

fn build_family_menu(
    kind: ModelKind,
    installed: &[InstalledLora],
    active_slug: Option<&str>,
) -> (Vec<(String, String)>, Vec<FamilyAction>, usize) {
    let mut items = Vec::new();
    let mut actions = Vec::new();
    let mut default_index = 0usize;

    let none_mark = if active_slug.is_none() { " (active)" } else { "" };
    items.push((
        format!("Installed LoRAs\nNone (base model){none_mark}"),
        "Run without a LoRA adapter".to_owned(),
    ));
    actions.push(FamilyAction::Clear);

    for lora in installed {
        let is_active = active_slug == Some(lora.manifest.slug.as_str());
        if is_active {
            default_index = items.len();
        }
        let mark = if is_active { " (active)" } else { "" };
        items.push((
            format!("{}{mark}", lora.manifest.label),
            format!(
                "{} · {} pairs · max rank {} · {}",
                lora.manifest.slug, lora.manifest.pair_count, lora.manifest.max_rank, lora.manifest.source
            ),
        ));
        actions.push(FamilyAction::Activate(lora.manifest.slug.clone(), lora.manifest.default_scale));
    }

    let missing: Vec<_> = presets_for_family(kind)
        .into_iter()
        .filter(|p| !installed.iter().any(|l| l.manifest.slug == p.slug))
        .collect();
    for (idx, preset) in missing.into_iter().enumerate() {
        let prefix = if idx == 0 { "──── Download LoRA preset (Hugging Face)\n" } else { "" };
        items.push((
            format!("{prefix}{} · {} KiB", preset.label, preset.disk_kib),
            format!("{} · Hugging Face", preset.repo),
        ));
        actions.push(FamilyAction::DownloadPreset(preset));
    }

    items.push((
        "──── Manage\nInstall custom LoRA (Hugging Face repo or local path)…".to_owned(),
        "Validates tensor shapes against this family before installing".to_owned(),
    ));
    actions.push(FamilyAction::InstallCustom);

    if !installed.is_empty() {
        items.push((
            "Remove installed LoRA…".to_owned(),
            "Delete an adapter from this family's library".to_owned(),
        ));
        actions.push(FamilyAction::Remove);
    }
    (items, actions, default_index)
}

fn manage_family_library(cfg: &mut UserConfig, kind: ModelKind) -> io::Result<bool> {
    let mut changed = false;
    loop {
        let models_dir = cfg.effective_models_dir();
        let installed = discover_for_family(&models_dir, kind);
        let active_slug = cfg.active_lora(kind).map(|a| a.slug.as_str());
        let (items, actions, default_index) = build_family_menu(kind, &installed, active_slug);

        let title = format!("LoRA Library · {}", family_label(kind));
        let subtitle = format!("Directory: {}", family_dir(&models_dir, kind).display());
        let Some(choice) = theme::select_one(&title, &subtitle, &items, default_index)? else {
            return Ok(changed);
        };
        match &actions[choice] {
            FamilyAction::Clear => {
                cfg.set_active_lora(kind, None);
                cfg.save()?;
                theme::receipt("Active LoRA", &format!("{}: none", family_label(kind)));
                changed = true;
            }
            FamilyAction::Activate(slug, scale) => {
                cfg.set_active_lora(kind, Some(ActiveLora { slug: slug.clone(), scale: *scale }));
                cfg.save()?;
                theme::receipt("Active LoRA", &format!("{}: {slug}", family_label(kind)));
                changed = true;
            }
            FamilyAction::DownloadPreset(preset) => {
                let prompt = format!("Download {} ({} KiB) from {}?", preset.label, preset.disk_kib, preset.repo);
                if theme::confirm(&prompt)? {
                    match install_preset(&models_dir, preset) {
                        Ok(lora) => {
                            theme::receipt("Installed LoRA", &format!("{} ({})", lora.manifest.label, lora.path.display()));
                            if offer_activate(cfg, &lora)? {
                                changed = true;
                            }
                        }
                        Err(err) => eprintln!("inkwell: {err}"),
                    }
                }
            }
            FamilyAction::InstallCustom => {
                if handle_custom_install(cfg, &models_dir, kind)? {
                    changed = true;
                }
            }
            FamilyAction::Remove => {
                if handle_remove(cfg, &models_dir, kind, &installed)? {
                    changed = true;
                }
            }
        }
    }
}

fn handle_custom_install(cfg: &mut UserConfig, models_dir: &Path, kind: ModelKind) -> io::Result<bool> {
    let Some(source) = theme::prompt_line("Hugging Face repo (owner/repo) or local path", "")? else {
        return Ok(false);
    };
    let source = source.trim();
    if source.is_empty() {
        return Ok(false);
    }
    let Some(raw_slug) = theme::prompt_line("Adapter slug (blank for auto)", "")? else {
        return Ok(false);
    };
    let trimmed = raw_slug.trim();
    let slug = (!trimmed.is_empty()).then_some(trimmed);
    let local_path = Path::new(source);
    let installed = if local_path.exists()
        || source.starts_with('/')
        || source.starts_with('.')
        || source.contains('\\')
    {
        install_from_local(models_dir, kind, local_path, slug, None)
    } else {
        install_from_hf(models_dir, kind, source, slug)
    };
    match installed {
        Ok(lora) => {
            theme::receipt("Installed LoRA", &format!("{} ({})", lora.manifest.label, lora.path.display()));
            offer_activate(cfg, &lora)
        }
        Err(err) => {
            eprintln!("inkwell: {err}");
            Ok(false)
        }
    }
}

fn handle_remove(
    cfg: &mut UserConfig,
    models_dir: &Path,
    kind: ModelKind,
    installed: &[InstalledLora],
) -> io::Result<bool> {
    let items: Vec<_> = installed
        .iter()
        .map(|l| (l.manifest.label.clone(), l.manifest.slug.clone()))
        .collect();
    let Some(idx) = theme::select_one(
        &format!("Remove LoRA · {}", family_label(kind)),
        "Choose an adapter to delete",
        &items,
        0,
    )?
    else {
        return Ok(false);
    };
    let slug = &installed[idx].manifest.slug;
    if !theme::confirm(&format!("Remove LoRA '{slug}' from {}?", family_label(kind)))? {
        return Ok(false);
    }
    remove_for_family(models_dir, kind, slug)?;
    theme::receipt("Removed LoRA", &format!("{}: {slug}", family_label(kind)));
    if cfg.active_lora(kind).is_some_and(|a| a.slug == *slug) {
        cfg.set_active_lora(kind, None);
        cfg.save()?;
        return Ok(true);
    }
    Ok(false)
}

fn print_loras_help() {
    println!(
        r"USAGE:
    inkwell loras [list] [--for <qwen4|inkling>]
    inkwell loras install <preset|owner/repo|path> --for <qwen4|inkling> [--name <slug>] [--activate]
    inkwell loras use <slug|none> --for <qwen4|inkling> [--scale <f32>]
    inkwell loras remove <slug> --for <qwen4|inkling>

LoRAs are strictly isolated per model family under <models_dir>/loras/{{qwen4,inkling}}/."
    );
}

fn require_family(value: &str) -> Result<ModelKind, CliError> {
    parse_family(value).ok_or_else(|| {
        CliError::Usage(format!("unknown model family '{value}'; expected qwen4 or inkling"))
    })
}

/// Entry point for `inkwell loras ...`.
pub(crate) fn cmd_loras(args: &[String]) -> Result<(), CliError> {
    let Some(first) = args.first().map(String::as_str) else {
        return cmd_list(&[]);
    };
    let rest = &args[1..];
    match first {
        "-h" | "--help" | "help" => {
            print_loras_help();
            Ok(())
        }
        "list" => cmd_list(rest),
        "install" => cmd_install(rest),
        "use" => cmd_use(rest),
        "remove" => cmd_remove(rest),
        other if other.starts_with('-') => cmd_list(args),
        other => Err(CliError::Usage(format!(
            "unknown loras subcommand '{other}'; expected list, install, use, or remove"
        ))),
    }
}

fn cmd_list(args: &[String]) -> Result<(), CliError> {
    let mut filter: Option<ModelKind> = None;
    let mut index = 0usize;
    while index < args.len() {
        match args[index].as_str() {
            "-h" | "--help" => {
                print_loras_help();
                return Ok(());
            }
            "--for" => filter = Some(require_family(&next_val(args, &mut index, "--for")?)?),
            other => return Err(CliError::Usage(format!("unknown option '{other}' for `inkwell loras list`"))),
        }
        index += 1;
    }
    let cfg = load_config()?;
    let models_dir = cfg.effective_models_dir();
    let families = filter.map_or_else(|| FAMILIES.to_vec(), |k| vec![k]);
    for kind in families {
        let installed = discover_for_family(&models_dir, kind);
        let active = cfg.active_lora(kind);
        println!("{} ({}) · {}", family_label(kind), family_slug(kind), family_dir(&models_dir, kind).display());
        if installed.is_empty() {
            println!("  installed: (none)");
        } else {
            for lora in &installed {
                let mark = if active.is_some_and(|a| a.slug == lora.manifest.slug) { " * (active)" } else { "" };
                println!(
                    "  installed: {}{mark} — {} ({} pairs, max rank {}, {})",
                    lora.manifest.slug, lora.manifest.label, lora.manifest.pair_count, lora.manifest.max_rank, lora.path.display()
                );
            }
        }
        for preset in presets_for_family(kind) {
            if !installed.iter().any(|l| l.manifest.slug == preset.slug) {
                println!("  preset:    {} — {} ({} KiB · {})", preset.slug, preset.label, preset.disk_kib, preset.repo);
            }
        }
    }
    Ok(())
}

fn cmd_install(args: &[String]) -> Result<(), CliError> {
    let (mut target, mut kind, mut name, mut activate) = (None, None, None, false);
    let mut index = 0usize;
    while index < args.len() {
        match args[index].as_str() {
            "-h" | "--help" => {
                print_loras_help();
                return Ok(());
            }
            "--for" => kind = Some(require_family(&next_val(args, &mut index, "--for")?)?),
            "--name" => name = Some(next_val(args, &mut index, "--name")?),
            "--activate" => activate = true,
            other if !other.starts_with('-') && target.is_none() => target = Some(other.to_owned()),
            other => return Err(CliError::Usage(format!("unexpected argument '{other}' for `inkwell loras install`"))),
        }
        index += 1;
    }
    let kind = kind.ok_or_else(|| CliError::Usage("`inkwell loras install` requires --for <qwen4|inkling>".to_owned()))?;
    let target = target.ok_or_else(|| CliError::Usage("`inkwell loras install` requires <preset|owner/repo|path>".to_owned()))?;
    let mut cfg = load_config()?;
    let models_dir = cfg.effective_models_dir();
    let local_path = Path::new(&target);
    let installed = if local_path.exists() {
        install_from_local(&models_dir, kind, local_path, name.as_deref(), None)
    } else if let Some(preset) = find_preset(kind, &target) {
        if name.is_some() {
            return Err(CliError::Usage("--name cannot be used with curated presets".to_owned()));
        }
        install_preset(&models_dir, preset)
    } else if target.contains('/') && !target.starts_with('/') && !target.starts_with('.') {
        install_from_hf(&models_dir, kind, &target, name.as_deref())
    } else {
        install_from_local(&models_dir, kind, local_path, name.as_deref(), None)
    }
    .map_err(setup_error)?;

    println!("Installed LoRA '{}' for {} at {}", installed.manifest.slug, family_label(installed.kind), installed.path.display());
    if activate {
        cfg.set_active_lora(kind, Some(ActiveLora { slug: installed.manifest.slug.clone(), scale: installed.manifest.default_scale }));
        cfg.save().map_err(setup_error)?;
        println!("Activated LoRA '{}' for {}", installed.manifest.slug, family_label(kind));
    }
    Ok(())
}

fn cmd_use(args: &[String]) -> Result<(), CliError> {
    let (mut slug, mut kind, mut scale) = (None, None, None);
    let mut index = 0usize;
    while index < args.len() {
        match args[index].as_str() {
            "-h" | "--help" => {
                print_loras_help();
                return Ok(());
            }
            "--for" => kind = Some(require_family(&next_val(args, &mut index, "--for")?)?),
            "--scale" => {
                let raw = next_val(args, &mut index, "--scale")?;
                let parsed = raw.parse::<f32>().ok().filter(|v| v.is_finite())
                    .ok_or_else(|| CliError::Usage(format!("--scale must be a finite number, got {raw}")))?;
                scale = Some(parsed);
            }
            other if !other.starts_with('-') && slug.is_none() => slug = Some(other.to_owned()),
            other => return Err(CliError::Usage(format!("unexpected argument '{other}' for `inkwell loras use`"))),
        }
        index += 1;
    }
    let kind = kind.ok_or_else(|| CliError::Usage("`inkwell loras use` requires --for <qwen4|inkling>".to_owned()))?;
    let slug = slug.ok_or_else(|| CliError::Usage("`inkwell loras use` requires <slug|none>".to_owned()))?;
    let mut cfg = load_config()?;
    if slug == "none" {
        cfg.set_active_lora(kind, None);
        cfg.save().map_err(setup_error)?;
        println!("Cleared active LoRA for {}", family_label(kind));
        return Ok(());
    }
    validate_slug(&slug).map_err(CliError::Usage)?;
    let (_, default_scale) = resolve_for_model(&cfg.effective_models_dir(), kind, &slug)?;
    let effective_scale = scale.or(default_scale).unwrap_or(1.0);
    cfg.set_active_lora(kind, Some(ActiveLora { slug: slug.clone(), scale: effective_scale }));
    cfg.save().map_err(setup_error)?;
    println!("Active LoRA for {}: {slug} (scale {effective_scale})", family_label(kind));
    Ok(())
}

fn cmd_remove(args: &[String]) -> Result<(), CliError> {
    let (mut slug, mut kind) = (None, None);
    let mut index = 0usize;
    while index < args.len() {
        match args[index].as_str() {
            "-h" | "--help" => {
                print_loras_help();
                return Ok(());
            }
            "--for" => kind = Some(require_family(&next_val(args, &mut index, "--for")?)?),
            other if !other.starts_with('-') && slug.is_none() => slug = Some(other.to_owned()),
            other => return Err(CliError::Usage(format!("unexpected argument '{other}' for `inkwell loras remove`"))),
        }
        index += 1;
    }
    let kind = kind.ok_or_else(|| CliError::Usage("`inkwell loras remove` requires --for <qwen4|inkling>".to_owned()))?;
    let slug = slug.ok_or_else(|| CliError::Usage("`inkwell loras remove` requires <slug>".to_owned()))?;
    validate_slug(&slug).map_err(CliError::Usage)?;
    let mut cfg = load_config()?;
    remove_for_family(&cfg.effective_models_dir(), kind, &slug).map_err(setup_error)?;
    if cfg.active_lora(kind).is_some_and(|a| a.slug == slug) {
        cfg.set_active_lora(kind, None);
        cfg.save().map_err(setup_error)?;
    }
    println!("Removed LoRA '{slug}' from {}", family_label(kind));
    Ok(())
}
