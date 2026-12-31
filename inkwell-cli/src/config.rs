use std::collections::BTreeMap;
use std::{fs, io, path::PathBuf};

use inkwell_core::ModelKind;
use serde::{Deserialize, Serialize};

const DESKTOP_VRAM_RESERVE_MIB: usize = 1024;
const LEGACY_DESKTOP_VRAM_RESERVE_MIB: usize = 1120;

const fn default_lora_scale() -> f32 {
    1.0
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub(crate) struct ActiveLora {
    pub(crate) slug: String,
    #[serde(default = "default_lora_scale")]
    pub(crate) scale: f32,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MachineProfile {
    #[default]
    MainDesktop,
    Dedicated,
    Custom,
}

impl MachineProfile {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::MainDesktop => "Main desktop",
            Self::Dedicated => "Dedicated / Headless",
            Self::Custom => "Custom",
        }
    }

    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value {
            "desktop" => Some(Self::MainDesktop),
            "dedicated" => Some(Self::Dedicated),
            _ => None,
        }
    }

    pub(crate) const fn resources(self) -> ResourcePolicy {
        if matches!(self, Self::Dedicated) {
            ResourcePolicy {
                vram_reserve_mib: 0,
                vram_cap_mib: None,
                host_ram_preload: true,
                host_ram_mb: HostRamBudget::All,
                host_ram_reserve_mib: 512,
            }
        } else {
            ResourcePolicy {
                vram_reserve_mib: DESKTOP_VRAM_RESERVE_MIB,
                vram_cap_mib: None,
                host_ram_preload: false,
                host_ram_mb: HostRamBudget::Auto,
                host_ram_reserve_mib: 3072,
            }
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum HostRamBudget {
    Auto,
    All,
    Off,
    Megabytes(usize),
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct ResourcePolicy {
    pub(crate) vram_reserve_mib: usize,
    pub(crate) vram_cap_mib: Option<usize>,
    pub(crate) host_ram_preload: bool,
    pub(crate) host_ram_mb: HostRamBudget,
    pub(crate) host_ram_reserve_mib: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct DefaultsConfig {
    pub(crate) model_path: Option<PathBuf>,
    pub(crate) ctx: usize,
    pub(crate) kv_mode: String,
    pub(crate) mtp_drafts: Option<usize>,
    pub(crate) effort: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct UserConfig {
    #[serde(default)]
    pub(crate) my_models: Vec<PathBuf>,
    #[serde(default)]
    pub(crate) active_loras: BTreeMap<String, ActiveLora>,
    version: u32,
    pub(crate) onboarding_complete: bool,
    pub(crate) machine_profile: MachineProfile,
    pub(crate) resources: ResourcePolicy,
    pub(crate) defaults: DefaultsConfig,
    pub(crate) models_dir: Option<PathBuf>,
}

impl Default for UserConfig {
    fn default() -> Self {
        Self {
            version: 1,
            my_models: Vec::new(),
            active_loras: BTreeMap::new(),
            onboarding_complete: false,
            machine_profile: MachineProfile::MainDesktop,
            resources: MachineProfile::MainDesktop.resources(),
            defaults: DefaultsConfig {
                model_path: None, ctx: 16_384, kv_mode: "nvfp4_ram".into(),
                mtp_drafts: None, effort: "none".into(),
            },
            models_dir: None,
        }
    }
}

#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
pub(crate) fn path() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()).map_or_else(
        || std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from).join(".config"),
        PathBuf::from,
    ).join("inkwell/config.json")
}

impl UserConfig {
    pub(crate) fn active_lora(&self, kind: ModelKind) -> Option<&ActiveLora> {
        self.active_loras.get(crate::loras::family_slug(kind))
    }

    pub(crate) fn set_active_lora(&mut self, kind: ModelKind, value: Option<ActiveLora>) {
        let key = crate::loras::family_slug(kind);
        match value {
            Some(active) => {
                self.active_loras.insert(key.to_owned(), active);
            }
            None => {
                self.active_loras.remove(key);
            }
        }
    }

    #[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
    pub(crate) fn effective_models_dir(&self) -> PathBuf {
        std::env::var_os("INKWELL_MODELS_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| self.models_dir.clone())
            .unwrap_or_else(crate::models::models_dir)
    }

    pub(crate) fn effective_my_models(&self) -> Vec<PathBuf> {
        let mut seen = std::collections::HashSet::new();
        let paths = if self.my_models.is_empty() {
            self.defaults.model_path.as_slice()
        } else { &self.my_models };
        paths.iter().filter(|path| {
            crate::models::detect_model(path).is_ok()
                && seen.insert(path.canonicalize().unwrap_or_else(|_| (*path).clone()))
        }).cloned().collect()
    }
    pub(crate) fn load() -> io::Result<Self> {
        let bytes = match fs::read(path()) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e),
        };
        Self::from_json(&bytes)
    }

    fn from_json(bytes: &[u8]) -> io::Result<Self> {
        let mut cfg: Self = serde_json::from_slice(bytes)?;
        if cfg.version != 1 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "unsupported Inkwell config version"));
        }
        if cfg.machine_profile == MachineProfile::MainDesktop
            && cfg.resources.vram_reserve_mib == LEGACY_DESKTOP_VRAM_RESERVE_MIB
        {
            cfg.resources.vram_reserve_mib = DESKTOP_VRAM_RESERVE_MIB;
        }
        if cfg.machine_profile == MachineProfile::Dedicated
            && cfg.resources.vram_reserve_mib == 384
            && cfg.resources.host_ram_reserve_mib == 1024
        {
            cfg.resources.vram_reserve_mib = 0;
            cfg.resources.host_ram_reserve_mib = 512;
        }
        Ok(cfg)
    }

    pub(crate) fn save(&self) -> io::Result<()> {
        use io::Write;
        let path = path();
        fs::create_dir_all(path.parent().expect("config directory"))?;
        let temp = path.with_extension(format!("tmp.{}", std::process::id()));
        let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
        let result = (|| {
            serde_json::to_writer_pretty(&mut file, self)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            fs::rename(&temp, &path)
        })();
        if result.is_err() {
            let _ = fs::remove_file(temp);
        }
        result
    }

    #[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
    pub(crate) fn apply_env_defaults(&self) {
        let r = &self.resources;
        let set = |key, value: String| {
            if std::env::var_os(key).is_none() {
                std::env::set_var(key, value);
            }
        };
        set("INKWELL_Q4_VRAM_RESERVE_MB", r.vram_reserve_mib.to_string());
        set("INKWELL_Q4_GRAPHS", "1".into());
        set("INKWELL_EXL3_PF_DP4A", "2".into());
        if let Some(cap) = r.vram_cap_mib {
            set("INKWELL_Q4_VRAM_CAP_MB", cap.to_string());
        }
        set("INKWELL_Q4_KV_MODE", self.defaults.kv_mode.clone());
        set("INKWELL_Q4_HOST_RAM_PRELOAD", usize::from(r.host_ram_preload).to_string());
        set("INKWELL_Q4_HOST_RAM_MB", match r.host_ram_mb {
            HostRamBudget::Auto => "auto".into(),
            HostRamBudget::All => "all".into(),
            HostRamBudget::Off => "0".into(),
            HostRamBudget::Megabytes(n) => n.to_string(),
        });
        set("INKWELL_Q4_HOST_RAM_RESERVE_MB", r.host_ram_reserve_mib.to_string());
        set("INKWELL_POOL_RESERVE_MB", r.vram_reserve_mib.to_string());
        if let Some(drafts) = self.defaults.mtp_drafts {
            set("INKWELL_MTP_DRAFTS", drafts.to_string());
        }
        if let Some(dir) = &self.models_dir {
            if std::env::var_os("INKWELL_MODELS_DIR").is_none() {
                std::env::set_var("INKWELL_MODELS_DIR", dir);
            }
        }
    }
}

#[test]
fn profiles_round_trip_with_expected_reserves() {
    let cfg = UserConfig { machine_profile: MachineProfile::Dedicated,
        resources: MachineProfile::Dedicated.resources(), ..UserConfig::default() };
    let copy: UserConfig = serde_json::from_slice(&serde_json::to_vec(&cfg).unwrap()).unwrap();
    assert_eq!(copy.machine_profile, MachineProfile::Dedicated);
    assert_eq!(copy.resources.vram_reserve_mib, 0);
    assert_eq!(copy.resources.host_ram_reserve_mib, 512);
    assert_eq!(MachineProfile::MainDesktop.resources().vram_reserve_mib, 1024);
    assert_eq!(MachineProfile::MainDesktop.resources().host_ram_reserve_mib, 3072);
}

#[test]
fn loading_a_saved_dedicated_profile_migrates_legacy_reserves_only() {
    let round_trip = |cfg: &UserConfig| UserConfig::from_json(&serde_json::to_vec(cfg).unwrap()).unwrap();
    let mut cfg = UserConfig {
        machine_profile: MachineProfile::Dedicated,
        resources: MachineProfile::Dedicated.resources(),
        ..UserConfig::default()
    };
    cfg.resources.vram_reserve_mib = 384;
    cfg.resources.host_ram_reserve_mib = 1024;
    let migrated = round_trip(&cfg);
    assert_eq!(migrated.resources.vram_reserve_mib, 0);
    assert_eq!(migrated.resources.host_ram_reserve_mib, 512);
    cfg.resources.vram_reserve_mib = 256;
    assert_eq!(round_trip(&cfg).resources.vram_reserve_mib, 256);
    cfg.resources.vram_reserve_mib = 384;
    cfg.machine_profile = MachineProfile::Custom;
    assert_eq!(round_trip(&cfg).resources.vram_reserve_mib, 384);
}

#[test]
fn loading_a_saved_desktop_profile_updates_the_old_preset_only() {
    let mut cfg = UserConfig::default();
    cfg.resources.vram_reserve_mib = 1120;
    let round_trip = |cfg: &UserConfig| UserConfig::from_json(&serde_json::to_vec(cfg).unwrap()).unwrap();
    assert_eq!(round_trip(&cfg).resources.vram_reserve_mib, 1024);
    cfg.resources.vram_reserve_mib = 1152;
    assert_eq!(round_trip(&cfg).resources.vram_reserve_mib, 1152);
    cfg.resources.vram_reserve_mib = 1120;
    cfg.machine_profile = MachineProfile::Custom;
    assert_eq!(round_trip(&cfg).resources.vram_reserve_mib, 1120);
}

#[test]
fn my_models_legacy_and_stale_paths() {
    let mut json = serde_json::to_value(UserConfig::default()).unwrap();
    json.as_object_mut().unwrap().remove("my_models");
    let mut cfg: UserConfig = serde_json::from_value(json).unwrap();
    assert_eq!(cfg.my_models, Vec::<std::path::PathBuf>::new());
    cfg.my_models.push(PathBuf::from("/nonexistent-inkwell-test-checkpoint"));
    let cfg: UserConfig = serde_json::from_slice(&serde_json::to_vec(&cfg).unwrap()).unwrap();
    assert_eq!(cfg.my_models.len(), 1);
    assert_eq!(cfg.effective_my_models(), Vec::<std::path::PathBuf>::new());
}

#[test]
#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
fn explicit_environment_wins() {
    const CHILD: &str = "INKWELL_TEST_ENV_PRECEDENCE_CHILD";
    if std::env::var_os(CHILD).is_some() {
        UserConfig::default().apply_env_defaults();
        assert_eq!(std::env::var("INKWELL_Q4_VRAM_RESERVE_MB").unwrap(), "999");
        assert_eq!(std::env::var("INKWELL_POOL_RESERVE_MB").unwrap(), "1432");
        assert_eq!(std::env::var("INKWELL_Q4_KV_MODE").unwrap(), "fp16_vram");
        assert!(std::env::var_os("INKWELL_Q4_NO_DP").is_none());
        assert_eq!(std::env::var("INKWELL_Q4_GRAPHS").unwrap(), "1");
        assert_eq!(std::env::var("INKWELL_EXL3_PF_DP4A").unwrap(), "2");
        return;
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "config::explicit_environment_wins"])
        .env(CHILD, "1").env("INKWELL_Q4_VRAM_RESERVE_MB", "999")
        .env("INKWELL_POOL_RESERVE_MB", "1432")
        .env("INKWELL_Q4_KV_MODE", "fp16_vram").env_remove("INKWELL_Q4_NO_DP")
        .env_remove("INKWELL_Q4_GRAPHS").env_remove("INKWELL_EXL3_PF_DP4A").status().unwrap();
    assert!(status.success());
}

#[test]
#[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
fn profile_pool_reserve_defaults() {
    const CHILD: &str = "INKWELL_TEST_POOL_RESERVE_CHILD";
    if let Ok(profile) = std::env::var(CHILD) {
        let cfg = if profile == "dedicated" {
            UserConfig {
                machine_profile: MachineProfile::Dedicated,
                resources: MachineProfile::Dedicated.resources(),
                ..UserConfig::default()
            }
        } else {
            UserConfig::default()
        };
        cfg.apply_env_defaults();
        let expected = if profile == "dedicated" { "0" } else { "1024" };
        assert_eq!(std::env::var("INKWELL_Q4_VRAM_RESERVE_MB").unwrap(), expected);
        assert_eq!(std::env::var("INKWELL_POOL_RESERVE_MB").unwrap(), expected);
        return;
    }
    for profile in ["desktop", "dedicated"] {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "config::profile_pool_reserve_defaults"])
            .env(CHILD, profile)
            .env_remove("INKWELL_Q4_VRAM_RESERVE_MB")
            .env_remove("INKWELL_POOL_RESERVE_MB")
            .status()
            .unwrap();
        assert!(status.success(), "profile={profile}");
    }
}
