use std::fs::{self, DirBuilder, File, OpenOptions, Permissions};
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Map, Value};

#[expect(
    clippy::disallowed_methods,
    reason = "Pi defines these environment variables for its config directory"
)]
pub(super) fn agent_dir() -> io::Result<PathBuf> {
    if let Some(dir) = std::env::var_os("PI_CODING_AGENT_DIR").filter(|v| !v.is_empty()) {
        return Ok(dir.into());
    }
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(|home| PathBuf::from(home).join(".pi/agent"))
        .ok_or_else(|| io::Error::other("set PI_CODING_AGENT_DIR or HOME to locate Pi's settings"))
}

pub(super) fn sync(dir: &Path, id: &str, ctx: usize, port: u16) -> io::Result<()> {
    DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
    let lock = File::open(dir)?;
    // SAFETY: the directory descriptor is valid until the sync finishes.
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let models_path = dir.join("models.json");
    let settings_path = dir.join("settings.json");
    let (old_models, mut models) = load(&models_path)?;
    let (old_settings, mut settings) = load(&settings_path)?;
    let url = format!("http://127.0.0.1:{port}/v1");
    let before = models.clone();
    upsert_model(&mut models, id, ctx, &url).map_err(|e| at(&models_path, e))?;
    let before_settings = settings.clone();
    let model_key = format!("inkwell/{id}");
    if let Some(Value::Array(enabled)) = settings.get_mut("enabledModels") {
        if !enabled.is_empty() && !enabled.iter().any(|item| item.as_str() == Some(&model_key)) {
            enabled.push(json!(model_key));
        }
    }
    if models != before {
        replace(&models_path, old_models.as_deref(), &models).map_err(|e| at(&models_path, e))?;
    }
    if settings != before_settings {
        replace(&settings_path, old_settings.as_deref(), &settings)
            .map_err(|e| at(&settings_path, e))?;
    }
    Ok(())
}

fn upsert_model(config: &mut Value, id: &str, ctx: usize, url: &str) -> io::Result<()> {
    let root = object(config, "models.json")?;
    let providers = child_object(root, "providers")?;
    let provider = child_object(providers, "inkwell")?;
    provider.insert("baseUrl".into(), json!(url));
    provider.insert("api".into(), json!("openai-completions"));
    provider.entry("apiKey").or_insert(json!("local"));
    let models = provider
        .entry("models")
        .or_insert(json!([]))
        .as_array_mut()
        .ok_or_else(|| invalid("inkwell.models must be an array"))?;
    let index = models
        .iter()
        .position(|model| model.get("id").and_then(Value::as_str) == Some(id))
        .unwrap_or_else(|| {
            models.push(json!({"id": id, "name": id}));
            models.len() - 1
        });
    let model = object(&mut models[index], "selected model")?;
    model.extend([
        ("baseUrl".into(), json!(url)),
        ("api".into(), json!("openai-completions")),
        ("reasoning".into(), json!(true)),
        ("contextWindow".into(), json!(ctx)),
        (
            "maxTokens".into(),
            json!((ctx / 2).clamp(1024, 16_384).min(ctx)),
        ),
    ]);
    child_object(model, "compat")?.extend([
        ("supportsReasoningEffort".into(), json!(true)),
        ("thinkingFormat".into(), json!("openai")),
    ]);
    child_object(model, "thinkingLevelMap")?.extend([
        ("off".into(), json!("none")),
        ("xhigh".into(), json!("xhigh")),
        ("max".into(), json!("max")),
    ]);
    Ok(())
}

fn child_object<'a>(
    parent: &'a mut Map<String, Value>,
    key: &str,
) -> io::Result<&'a mut Map<String, Value>> {
    object(parent.entry(key).or_insert(json!({})), key)
}

fn object<'a>(value: &'a mut Value, name: &str) -> io::Result<&'a mut Map<String, Value>> {
    value
        .as_object_mut()
        .ok_or_else(|| invalid(format!("{name} must be an object")))
}

fn load(path: &Path) -> io::Result<(Option<Vec<u8>>, Value)> {
    (|| {
        let file = match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok((None, json!({}))),
            Err(e) => return Err(e),
        };
        if !file.metadata()?.is_file() {
            return Err(invalid("config must be a regular file"));
        }
        use std::io::Read as _;
        let mut bytes = Vec::new();
        (&file).read_to_end(&mut bytes)?;
        let value: Value = serde_json::from_slice(&bytes)?;
        if !value.is_object() {
            return Err(invalid("config must be a JSON object"));
        }
        Ok((Some(bytes), value))
    })()
    .map_err(|e| at(path, e))
}

fn replace(path: &Path, old: Option<&[u8]>, new: &Value) -> io::Result<()> {
    let mut contents = serde_json::to_vec_pretty(new)?;
    contents.push(b'\n');
    if let Some(old) = old {
        atomic_write(&path.with_extension("json.bak"), old)?;
    }
    atomic_write(path, &contents)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let (temp, mut file) = loop {
        let suffix = NEXT.fetch_add(1, Ordering::Relaxed);
        let temp = path.with_extension(format!("tmp.{}.{suffix}", std::process::id()));
        match OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&temp)
        {
            Ok(file) => break (temp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    };
    let result = (|| {
        file.set_permissions(Permissions::from_mode(0o600))?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&temp, path)?;
        File::open(path.parent().expect("config path has a parent"))?.sync_all()
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn at(path: &Path, e: io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("{}: {e}", path.display()))
}
