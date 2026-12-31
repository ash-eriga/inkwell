use std::{io, path::PathBuf};

use crate::{config::{HostRamBudget, MachineProfile, UserConfig}, hardware::Hardware, models, theme};

const CONTEXTS: [usize; 4] = [4096, 16384, 32768, 65536];

fn ask_mib(label: &str, default: &str) -> io::Result<Option<String>> {
    loop {
        let Some(value) = theme::prompt_line(label, default)? else { return Ok(None); };
        if (value.is_empty() && default.is_empty()) || value.parse::<usize>().is_ok() {
            return Ok(Some(value));
        }
        println!("Enter a nonnegative integer in MiB.");
    }
}

pub(crate) fn choose_profile(step: &str, cfg: &mut UserConfig, hw: &Hardware) -> io::Result<bool> {
    let profiles: &[MachineProfile] = if hw.desktop {
        &[MachineProfile::MainDesktop, MachineProfile::Custom]
    } else {
        &[MachineProfile::Dedicated, MachineProfile::MainDesktop, MachineProfile::Custom]
    };
    let items: Vec<(String, String)> = profiles.iter().map(|&p| {
        let r = p.resources();
        let desc = match p {
            MachineProfile::Custom => "Enter your own reserves".into(),
            MachineProfile::Dedicated => format!(
                "Aggressive ({} MiB VRAM reserve, {} MiB RAM reserve · preload + smart offload, headless only)",
                r.vram_reserve_mib, r.host_ram_reserve_mib
            ),
            MachineProfile::MainDesktop => format!(
                "Reserve {} MiB free VRAM and {} MiB RAM · smart RAM↔SSD offload",
                r.vram_reserve_mib, r.host_ram_reserve_mib
            ),
        };
        (p.label().into(), desc)
    }).collect();
    let recommended = if cfg.onboarding_complete { cfg.machine_profile } else { hw.recommended() };
    let Some(i) = theme::select_one(step, &hw.summary(), &items,
        profiles.iter().position(|&p| p == recommended).unwrap_or(0))? else { return Ok(false); };
    let profile = profiles[i];
    let mut resources = profile.resources();
    if profile == MachineProfile::Custom {
        let Some(vram) = ask_mib("VRAM reserve in MiB", &resources.vram_reserve_mib.to_string())? else { return Ok(false); };
        let Some(ram) = ask_mib("Host RAM reserve in MiB", &resources.host_ram_reserve_mib.to_string())? else { return Ok(false); };
        let Some(cap) = ask_mib("Hard VRAM cap in MiB (blank for none)", "")? else { return Ok(false); };
        resources.vram_reserve_mib = vram.parse().expect("validated reserve");
        resources.host_ram_reserve_mib = ram.parse().expect("validated reserve");
        resources.vram_cap_mib = cap.parse().ok();
        let Some(preload) = theme::ask_yes_no("Preload experts", "no")? else { return Ok(false); };
        resources.host_ram_preload = preload;
        loop {
            let Some(mode) = theme::prompt_line("KV mode (nvfp4_ram or fp16_vram)", "nvfp4_ram")? else { return Ok(false); };
            if matches!(mode.as_str(), "nvfp4_ram" | "fp16_vram") {
                cfg.defaults.kv_mode = mode;
                break;
            }
            println!("Enter nvfp4_ram or fp16_vram.");
        }
        if resources.host_ram_preload { resources.host_ram_mb = HostRamBudget::All; }
    }
    cfg.machine_profile = profile;
    cfg.resources = resources;
    Ok(true)
}

#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
pub(crate) fn manage_my_models(cfg: &mut UserConfig, hw: &Hardware) -> io::Result<bool> {
    let mut choices = models::discover_local();
    if let Some(dir) = &cfg.models_dir {
        if std::env::var_os("INKWELL_MODELS_DIR").is_none() {
            choices = models::discover_at(dir);
        }
    }
    let mut items: Vec<_> = choices.iter().map(|m| {
        let default = if cfg.defaults.model_path.as_ref() == Some(&m.path) { " (default)" } else { "" };
        let fit = crate::hardware::assess_fit(hw, m.kind, f64::from(m.size_gib), &cfg.resources);
        (format!("{}{default} | {fit}", m.label), format!("{:.2} GiB · {}", m.size_gib, m.path.display()))
    }).collect();
    let installed: Vec<_> = choices.iter().filter_map(|m| {
        models::index_hash(&m.path).map(|hash| (m.label.as_str(), hash))
    }).collect();
    let presets = missing_presets(&models::PRESETS, &installed);
    items.extend(presets.iter().map(|preset| {
        let disk_gib = f64::from(u32::try_from(preset.disk_mib).unwrap_or(u32::MAX)) / 1024.0;
        let fit = crate::hardware::assess_fit(hw, preset.kind, disk_gib, &cfg.resources);
        (format!("{} | {fit}", preset.label()),
        format!("{disk_gib:.1} GiB · Hugging Face"))
    }));
    if !choices.is_empty() { items[0].0.insert_str(0, "Installed checkpoints\n"); }
    if !presets.is_empty() { items[choices.len()].0.insert_str(0, "──── Download EXL3 preset (Hugging Face)\n"); }
    let existing = cfg.effective_my_models();
    let initial: Vec<_> = choices.iter().enumerate().filter_map(|(i, m)| {
        ((!cfg.onboarding_complete && cfg.my_models.is_empty()) || existing.contains(&m.path)).then_some(i)
    }).collect();
    let title = if cfg.onboarding_complete { "Manage My Models" } else { "Step 2 of 3 · My Models" };
    let Some(selected) = theme::select_many(title, "Choose the checkpoints in your list", &items, &initial)? else { return Ok(false); };
    let dir = std::env::var_os("INKWELL_MODELS_DIR").map(PathBuf::from)
        .or_else(|| cfg.models_dir.clone()).unwrap_or_else(models::models_dir);
    let mut paths = Vec::new();
    for i in selected {
        let path = if let Some(choice) = choices.get(i) { choice.path.clone() } else {
            let preset = presets[i - choices.len()];
            if !theme::confirm(&format!("Download {}?", preset.repo))? { continue; }
            models::download(&dir, preset)?
        };
        let path = path.canonicalize().unwrap_or(path);
        if !paths.contains(&path) { paths.push(path); }
    }
    if paths.is_empty() { return Ok(false); }
    cfg.my_models = paths;
    if !cfg.defaults.model_path.as_ref().is_some_and(|p| cfg.my_models.contains(p)) {
        cfg.defaults.model_path = cfg.my_models.first().cloned();
    }
    let labels = cfg.my_models.iter().filter_map(|p| models::detect_model(p).ok().map(|(_, label)| label)).collect::<Vec<_>>();
    theme::receipt("My Models", &format!("{} selected ({})", labels.len(), labels.join(", ")));
    Ok(true)
}

fn missing_presets<'a>(presets: &'a [models::Preset], installed: &[(&str, String)]) -> Vec<&'a models::Preset> {
    presets.iter().filter(|preset| {
        // Qwen4 v2 and v3 can share an index even when their weights differ.
        let variant = (preset.kind == inkwell_core::ModelKind::Qwen4_35BA3B).then(|| preset.label());
        !installed.iter().any(|(label, hash)| {
            hash == preset.index_sha256 && variant.as_deref().is_none_or(|v| *label == v)
        })
    }).collect()
}

#[test]
fn a_shared_qwen_index_does_not_hide_a_different_variant() {
    let v3 = &models::PRESETS[0];
    assert_eq!(v3.repo, "Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB");
    assert_eq!(v3.kind, inkwell_core::ModelKind::Qwen4_35BA3B);
    assert_eq!(v3.label(), "Qwen4-35B-A3B (v3-12GB)");
    let v2_installed = [("Qwen4-35B-A3B (v2-12GB)", v3.index_sha256.into())];
    assert!(missing_presets(&models::PRESETS, &v2_installed).contains(&v3));
    let v3_installed = [("Qwen4-35B-A3B (v3-12GB)", v3.index_sha256.into())];
    assert!(!missing_presets(&models::PRESETS, &v3_installed).contains(&v3));
    let inkling = &models::PRESETS[1];
    let inkling_installed = [("Inkling-2-Mini", inkling.index_sha256.into())];
    assert!(!missing_presets(&models::PRESETS, &inkling_installed).contains(&inkling));
}

pub(crate) fn run(cfg: UserConfig) -> io::Result<Option<UserConfig>> {
    match run_steps(cfg) {
        Err(e) if e.kind() == io::ErrorKind::Interrupted => Ok(None),
        result => result,
    }
}

fn run_steps(mut cfg: UserConfig) -> io::Result<Option<UserConfig>> {
    enum Step { Profile, Model, Context, Confirm }
    if !theme::interactive() { return Ok(None); }
    let hw = Hardware::probe();
    println!("Inkwell v{}\n────────────────────────", env!("CARGO_PKG_VERSION"));
    let mut step = Step::Profile;
    loop {
    step = match step {
        Step::Profile => {
            if !choose_profile("Step 1 of 3 · Machine profile", &mut cfg, &hw)? { return Ok(None); }
            theme::receipt("Machine profile", &format!("{} ({} MiB VRAM reserve)", cfg.machine_profile.label(), cfg.resources.vram_reserve_mib));
            Step::Model
        }
        Step::Model => {
            if !manage_my_models(&mut cfg, &hw)? { step = Step::Profile; continue; }
            Step::Context
        }
        Step::Context => {
    if !choose_context(&mut cfg, "Step 3 of 3 · Context & defaults")? { step = Step::Model; continue; }
    Step::Confirm
        }
        Step::Confirm => {
    println!("{} · {} models · Context: {} tokens", cfg.machine_profile.label(), cfg.my_models.len(), cfg.defaults.ctx);
    if !theme::confirm("Save these defaults?")? { step = Step::Model; continue; }
    cfg.onboarding_complete = true;
    cfg.save()?;
    println!("Saved to {}\n/help · /model · /profile · /setup", crate::config::path().display());
    return Ok(Some(cfg));
        }
    };
    }
}

fn choose_context(cfg: &mut UserConfig, title: &str) -> io::Result<bool> {
    let qwen = cfg.effective_my_models().iter().any(|p| matches!(models::detect_model(p),
        Ok((inkwell_core::ModelKind::Qwen4_35BA3B, _))));
    let items = CONTEXTS.map(|ctx| {
        let desc = if qwen && cfg.defaults.kv_mode == "nvfp4_ram" {
            format!("Qwen4 NVFP4 · {:.1} MiB host KV + bounded VRAM cache",
                f64::from(u32::try_from(ctx * 5760).expect("context bound")) / 1_048_576.0)
        } else if qwen { format!("Qwen4 FP16 · {} MiB VRAM KV", ctx * 20_480 / 1_048_576) }
        else {
            let prefill_chunk = inkwell_core::runtime_config::RuntimeConfig::global()
                .map_or(128, |rc| rc.inkling().prefill_chunk);
            let icfg = inkwell_core::InklingConfig::inkling2_mini();
            let fp16_mib = inkwell_core::inkling_kv_bytes(&icfg, ctx, prefill_chunk) / 1_048_576;
            let k8v4_mib = inkwell_core::inkling_kv_bytes_k8v4(&icfg, ctx, prefill_chunk) / 1_048_576;
            format!("Inkling FP16 · {fp16_mib} MiB VRAM KV (K8V4 auto · {k8v4_mib} MiB)")
        };
        (format!("{}K", ctx / 1024), desc)
    });
    let default = CONTEXTS.iter().position(|&ctx| ctx == cfg.defaults.ctx).unwrap_or(1);
    let Some(i) = theme::select_one(title, "Choose the context window", &items, default)? else { return Ok(false); };
    cfg.defaults.ctx = CONTEXTS[i];
    theme::receipt("Context window", &format!("{} ({})", items[i].0, items[i].1));
    Ok(true)
}

pub(crate) fn launch_hub(cfg: &mut UserConfig) -> io::Result<Option<PathBuf>> {
    match hub(cfg) {
        Err(e) if e.kind() == io::ErrorKind::Interrupted => Ok(None),
        result => result,
    }
}

fn hub(cfg: &mut UserConfig) -> io::Result<Option<PathBuf>> {
    if !theme::interactive() { return Ok(None); }
    let hw = Hardware::probe();
    println!("{}", theme::Theme::detect().accent(&format!("Inkwell v{}", env!("CARGO_PKG_VERSION"))));
    loop {
        let paths = cfg.effective_my_models();
        let mut items: Vec<_> = paths.iter().filter_map(|p| {
            let (kind, label) = models::detect_model(p).ok()?;
            let size = models::size_gib(p);
            let fit = crate::hardware::assess_fit(&hw, kind, f64::from(size), &cfg.resources);
            let title = match cfg.active_lora(kind) {
                Some(lora) => format!("{label} · LoRA: {} | {fit}", lora.slug),
                None => format!("{label} | {fit}"),
            };
            Some((title, format!("{size:.2} GiB · {}", p.display())))
        }).collect();
        items.push(("──── Manage\nManage My Models…".into(), "Add, remove, or download checkpoints in your list".into()));
        items.push(("LoRA Library…".into(), "Install, activate, or remove family-isolated LoRA adapters".into()));
        items.push(("Machine profile & context…".into(), "Change Main desktop / Dedicated / Custom or context window".into()));
        let default = cfg.defaults.model_path.as_ref().and_then(|p| paths.iter().position(|v| v == p)).unwrap_or(0);
        let summary = format!("{} · {} MiB VRAM reserve · {}K context", cfg.machine_profile.label(),
            cfg.resources.vram_reserve_mib, cfg.defaults.ctx / 1024);
        let Some(index) = theme::select_one("My Models", &summary, &items, default)? else { return Ok(None); };
        if let Some(path) = paths.get(index) {
            let (_, label) = models::detect_model(path).map_err(io::Error::other)?;
            cfg.defaults.model_path = Some(path.clone());
            cfg.save()?;
            theme::receipt("Launch", &label);
            return Ok(Some(path.clone()));
        }
        let mut next = cfg.clone();
        let changed = match index - paths.len() {
            0 => manage_my_models(&mut next, &hw)?,
            1 => crate::loras::manage_lora_library(&mut next)?,
            _ => choose_profile("Machine profile", &mut next, &hw)? && choose_context(&mut next, "Context window")?,
        };
        if changed {
            next.save()?;
            *cfg = next;
        }
    }
}
