use std::sync::atomic::{AtomicBool};
use crate::{chat_template, FLAGS, CliError, GenParams, Backend};
use crate::chat_template::{encode_parts, render_parts, ChatMessage};
use super::args::{suggest, next_val, parse_ctx, parse_count, is_sampling_flag, apply_sampling, apply_lora, LoraSelection};
use super::run::{load_config, configured_args, load_backend};

/// Built-in realistic coding benchmark prompt (~350 tokens) that exercises
/// multi-hundred-token prefill and sustained 512-token code generation.
const BUILTIN_PROMPT: &str = "\
Build a complete, self-contained single-file HTML/CSS/JavaScript landing page for a local-first developer observability tool called \"PulseGrid\".

Requirements:
1. Semantic HTML5 structure with a sticky responsive top navigation bar (brand mark, section links, mobile hamburger menu, and a dark/light theme toggle persisted in localStorage).
2. Hero section featuring a headline, concise value proposition, primary/secondary CTA buttons, and an interactive tabbed code preview (CLI, HTTP API, and Rust SDK) with a working copy-to-clipboard button and confirmation state.
3. Feature grid (6 cards) covering zero-copy trace ingestion, local SQLite ring buffers, live flamegraphs, anomaly alerts, OpenTelemetry compatibility, and offline replay, using clean inline SVG icons.
4. Interactive pricing calculator with a monthly/annual billing toggle (20% annual discount), an events-per-day range slider, seat count selector, and live per-month / per-year totals across Free, Team, and Self-Hosted Enterprise tiers.
5. Searchable FAQ accordion with at least 6 technical questions where typing filters items in real time and clicking toggles accessible aria-expanded panels.
6. Contact/demo request form with client-side validation (name, work email, team size, deployment target) that displays inline field errors and a non-reloading submission confirmation banner.
7. Modern responsive CSS using custom properties for light/dark themes, CSS Grid/Flexbox, focus-visible rings, and smooth reduced-motion-safe transitions.

Output the full single-file index.html with all CSS and vanilla JavaScript inline. Do not use external CDN libraries, placeholders, or ellipsis; write complete, runnable code from <!DOCTYPE html> through </html>.";

pub(super) struct BenchOpts {
    model: Option<String>,
    ctx: usize,
    passes: usize,
    warmup: usize,
    require_ram: bool,
    pub(super) prompt_len: Option<usize>,
    prompt_file: Option<String>,
    prompt_tokens: Option<Vec<u32>>,
    effort: Option<f32>,
    max_tokens_explicit: bool,
    pub(super) params: GenParams,
    pub(super) lora: LoraSelection,
}

pub(super) fn parse_bench(args: &[String]) -> Result<BenchOpts, CliError> {
    let mut model = None;
    let mut ctx = 4096usize;
    let mut passes = 8usize;
    let mut warmup = 1usize;
    let mut require_ram = false;
    let mut prompt_len = None;
    let mut prompt_file = None;
    let mut prompt_tokens = None;
    let mut effort = None;
    let mut max_tokens_explicit = false;
    let mut params = GenParams::default();
    let mut lora = LoraSelection::default();
    let mut index = 0usize;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--model" => model = Some(next_val(args, &mut index, arg)?),
            "--ctx" => ctx = parse_ctx(&next_val(args, &mut index, arg)?)?,
            "--effort" => {
                effort = Some(
                    chat_template::parse_effort(Some(&next_val(args, &mut index, arg)?))
                        .map_err(|e| CliError::Usage(e.to_string()))?,
                );
            }
            "--warmup" => warmup = next_val(args, &mut index, arg)?.parse().map_err(|_| CliError::Usage("--warmup expects a nonnegative integer".into()))?,
            "--require-ram" => require_ram = true,
            "--passes" => passes = parse_count(arg, &next_val(args, &mut index, arg)?)?,
            "--prompt-len" => prompt_len = Some(parse_count(arg, &next_val(args, &mut index, arg)?)?),
            "--prompt-file" => prompt_file = Some(next_val(args, &mut index, arg)?),
            "--prompt-tokens" => {
                prompt_tokens = Some(next_val(args, &mut index, arg)?.split(',')
                    .map(|v| v.trim().parse::<u32>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| CliError::Usage("--prompt-tokens expects comma-separated token IDs".into()))?);
            }
            _ if apply_lora(args, &mut index, &mut lora)? => {}
            other if is_sampling_flag(other) => {
                if other == "--max-tokens" {
                    max_tokens_explicit = true;
                }
                apply_sampling(other, &next_val(args, &mut index, other)?, &mut params)?;
            }
            other => {
                return Err(CliError::Usage(format!(
                    "unknown flag {other}{}",
                    suggest(other, FLAGS)
                )))
            }
        }
        index += 1;
    }
    if prompt_file.is_some() && prompt_tokens.is_some() {
        return Err(CliError::Usage("--prompt-file and --prompt-tokens are mutually exclusive".into()));
    }
    Ok(BenchOpts { model, ctx, passes, warmup, require_ram, prompt_len, prompt_file, prompt_tokens, effort, max_tokens_explicit, params, lora })
}

pub(crate) fn resize_prompt(prefix: Vec<u32>, body: &[u32], suffix: Vec<u32>, n: usize) -> Result<Vec<u32>, CliError> {
    let framing = prefix.len() + suffix.len();
    if n < framing || (n > framing && body.is_empty()) {
        return Err(CliError::Usage(format!("--prompt-len cannot fit the {framing}-token chat framing and user body")));
    }
    Ok(prefix.into_iter().chain(body.iter().copied().cycle().take(n - framing)).chain(suffix).collect())
}

fn user_body_index(parts: &[chat_template::PromptPart], content: &str) -> Result<usize, CliError> {
    parts
        .iter()
        .rposition(|part| part.kind == chat_template::PromptPartKind::Content && part.text == content)
        .ok_or_else(|| CliError::Usage("benchmark template has no user body".into()))
}

pub(crate) fn bench_prompt_ids(
    parts: &[chat_template::PromptPart],
    content: &str,
    prompt_tokens: Option<Vec<u32>>,
    prompt_len: Option<usize>,
    ctx: usize,
    encode: impl Fn(&[chat_template::PromptPart]) -> Result<Vec<u32>, CliError>,
) -> Result<Vec<u32>, CliError> {
    if let Some(tokens) = prompt_tokens {
        let n = prompt_len.unwrap_or(tokens.len());
        if n >= ctx {
            return Err(CliError::Usage("cyclic prompt must leave room for completion".into()));
        }
        Ok(tokens.into_iter().cycle().take(n).collect())
    } else if let Some(n) = prompt_len {
        if n == 0 || n >= ctx {
            return Err(CliError::Usage("--prompt-len must be positive and leave room in the context for completion".into()));
        }
        let body = user_body_index(parts, content)?;
        resize_prompt(encode(&parts[..body])?, &encode(&parts[body..=body])?, encode(&parts[body + 1..])?, n)
    } else {
        encode(parts)
    }
}

fn bench_runtime(backend: &dyn Backend) -> Option<(usize, bool, &'static str, usize, usize, String)> {
    #[cfg(feature = "cuda")]
    { backend.runtime_summary().map(|s| (s.mtp_drafts, s.graphs_enabled, s.kv_mode, s.experts_resident, s.experts_total, s.host_ram_mode)) }
    #[cfg(not(feature = "cuda"))]
    { let _ = backend; None }
}

#[expect(clippy::fn_params_excessive_bools, reason = "mirrors the --require-ram flag")]
fn check_bench_ram(backend: &dyn Backend, require: bool) -> Result<(), CliError> {
    if !require { return Ok(()); }
    match bench_runtime(backend) {
        Some((_, _, _, resident, total, _)) if ram_proven(Some((resident, total)), 0) => Ok(()),
        summary => {
            let slots = summary.map_or_else(|| "unknown".to_owned(), |(_, _, _, r, t, _)| format!("{r}/{t}"));
            let available = std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| {
                s.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse::<u64>().ok()
            }).map_or_else(|| "unknown".to_owned(), |kb| (kb / 1024).to_string());
            Err(CliError::Usage(format!("RAM residency {slots}; MemAvailable {available} MiB. Close memory-heavy apps or run with --profile dedicated.")))
        }
    }
}

/// \`inkwell bench\`: repeated generation passes with min/median/max throughput.
pub(crate) fn bench(args: &[String]) -> Result<(), CliError> {
    let (args, cfg, selection) = configured_args(args, load_config()?)?;
    let BenchOpts { model, ctx, passes, warmup, require_ram, prompt_len, prompt_file, prompt_tokens, effort, max_tokens_explicit, params, lora } = parse_bench(&args)?;
    let effort = match effort {
        Some(v) => v,
        None => chat_template::parse_effort(Some("medium")).map_err(|e| CliError::Usage(e.to_string()))?,
    };
    let model = model.or_else(|| cfg.defaults.model_path.as_ref().map(|p| p.to_string_lossy().into_owned()));
    let ctx = if args.iter().any(|v| v == "--ctx") { ctx } else { cfg.defaults.ctx };
    crate::hardware::print_dedicated_profile_hint(cfg.machine_profile, selection);
    let mut backend = load_backend(model.as_deref(), ctx, &cfg, &lora)?;
    check_bench_ram(backend.as_ref(), require_ram)?;
    let mut params = params.with_model_defaults(&backend.sampling_defaults());
    let parity = if params.temperature == 0.0 && args.windows(2).any(|pair| pair[0] == "--temperature") {
        Some(inkwell_core::official_sampling::ParityGreedy)
    } else {
        let official = inkwell_core::official_sampling::OfficialSampling::new(
            params.temperature, params.top_k, params.top_p, params.min_p,
        ).map_err(|message| CliError::Usage(message.into()))?;
        (params.temperature, params.top_k, params.top_p, params.min_p) = official.settings();
        None
    };
    let prompt_kind = if prompt_tokens.is_some() { "synthetic-cyclic" }
        else if prompt_len.is_some() { "resized" }
        else if prompt_file.is_some() { "prose-file" } else { "built-in" };
    let content = prompt_file.as_ref().map_or_else(
        || Ok(BUILTIN_PROMPT.to_owned()),
        |path| std::fs::read_to_string(path).map_err(|err| CliError::Usage(format!("cannot read prompt file: {err}"))),
    )?;
    let messages = [ChatMessage {
        role: "user".to_owned(),
        content: content.clone(),
        ..ChatMessage::default()
    }];
    let parts = render_parts(&messages, &[], effort, backend.model_kind())?;
    let encode = |parts: &[chat_template::PromptPart]| {
        encode_parts(&|text, special| backend.encode(text, special), parts).map_err(CliError::from)
    };
    let ids = bench_prompt_ids(&parts, &content, prompt_tokens, prompt_len, ctx, encode)?;
    if ids.is_empty() || ids.len() >= ctx {
        return Err(CliError::Usage("prompt must be nonempty and leave room for completion".into()));
    }
    if !max_tokens_explicit {
        params.max_tokens = ctx.saturating_sub(ids.len());
    }
    let cancel = AtomicBool::new(false);
    let (mtp, graphs, kv, resident, total, mode) = bench_runtime(backend.as_ref())
        .unwrap_or((0, false, "unknown", 0, 0, "unknown".into()));
    let graph = if graphs { "on" } else { "off" };
    println!("{}", benchmark_header(backend.model_id(),
        (ids.len(), warmup, passes), &params, (prompt_kind, graph, kv, &mode), (mtp, resident, total)));
    println!("  effort={effort}");
    if parity.is_some() {
        eprintln!("inkwell: warning: NON-STANDARD GREEDY temp=0.0 — parity/debug only, NOT an official speed benchmark");
    }
    for pass in 0..warmup {
        let stats = backend.generate(&ids, &params, &cancel, &mut |_| true)?;
        println!("  warmup {pass}: {:.1} tok/s decode | {:.1} tok/s prefill", stats.decode_tps(), stats.prefill_tps());
        check_bench_ram(backend.as_ref(), require_ram)?;
    }
    let ssd_before = ssd_reads(backend.as_ref());
    let mut measured = Vec::with_capacity(passes);
    for pass in 0..passes {
        let stats = backend.generate(&ids, &params, &cancel, &mut |_| true)?;
        check_bench_ram(backend.as_ref(), require_ram)?;
        measured.push((stats.decode_tps(), stats.prefill_tps()));
        println!(
            "  pass {pass}: {} tok out | {:.1} tok/s decode | {:.1} tok/s prefill | {}",
            stats.completion_tokens,
            stats.decode_tps(),
            stats.prefill_tps(),
            stats.finish_reason
        );
    }
    let ssd_delta = ssd_reads(backend.as_ref()).saturating_sub(ssd_before);
    let residency = bench_runtime(backend.as_ref()).map(|(_, _, _, resident, total, _)| (resident, total));
    if require_ram && !ram_proven(residency, ssd_delta) {
        return Err(CliError::Usage(format!("measured benchmark read {ssd_delta} experts from the checkpoint")));
    }
    let (min, median, max, prefill) = bench_summary(&mut measured);
    println!(
        "prefill {prefill:.1} tok/s | decode min {min:.1} / median {median:.1} / max {max:.1} tok/s over {passes} passes | ssd_reads={ssd_delta}"
    );
    Ok(())
}

fn ssd_reads(backend: &dyn Backend) -> u64 {
    #[cfg(feature = "cuda")]
    { backend.runtime_summary().map_or(0, |summary| summary.ssd_expert_reads) }
    #[cfg(not(feature = "cuda"))]
    { let _ = backend; 0 }
}

fn ram_proven(residency: Option<(usize, usize)>, ssd_reads: u64) -> bool {
    residency.is_some_and(|(resident, total)| total > 0 && resident == total) && ssd_reads == 0
}

fn benchmark_header(
    model: &str,
    (prompt_len, warmup, passes): (usize, usize, usize),
    params: &GenParams,
    (prompt_kind, graph, kv, mode): (&str, &str, &str, &str),
    (mtp, resident, total): (usize, usize, usize),
) -> String {
    format!(
        "bench {model}: {prompt_len} prompt tokens, {warmup} warmup + {passes} passes of <= {} tokens | prompt={prompt_kind} temp={:?} top_k={} top_p={} min_p={} seed={:?} | mtp={mtp} graphs={graph} kv={kv} ram={resident}/{total} ({mode})",
        params.max_tokens, params.temperature, params.top_k, params.top_p, params.min_p, params.seed
    )
}

#[test]
fn benchmark_header_matches_hillclimb_consumer() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let params = GenParams { seed: Some(42), max_tokens: 128, ..GenParams::default() };
    let header = benchmark_header(
        "qwen4", (128, 0, 1), &params,
        ("built-in", "on", "nvfp4_ram", "all"), (4, 256, 256),
    );
    let mut parser = Command::new("python3")
        .arg("-B").arg("-c")
        .arg("import sys; from parse_receipt import bench; assert bench(sys.stdin.read())['prompt_kind'] == 'built-in'")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../scripts"))
        .stdin(Stdio::piped()).spawn().expect("start receipt parser");
    writeln!(parser.stdin.take().expect("parser stdin"),
        "{header}\n  pass 0: 128 tok out | 40.0 tok/s decode | 220.0 tok/s prefill | length\nprefill 220.0 tok/s | decode min 40.0 / median 40.0 / max 40.0 tok/s over 1 passes | ssd_reads=0"
    ).expect("send benchmark receipt");
    assert!(parser.wait().expect("receipt parser status").success());
}

#[test]
fn parse_bench_handles_effort_flag() {
    let args = |xs: &[&str]| xs.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    assert_eq!(parse_bench(&args(&[])).expect("default").effort, None);
    assert_eq!(parse_bench(&args(&["--effort", "none"])).expect("none").effort, Some(0.0));
    assert_eq!(parse_bench(&args(&["--effort", "medium"])).expect("medium").effort, Some(0.7));
    assert!(parse_bench(&args(&["--effort", "bogus"])).is_err());
}

#[test]
fn ram_requires_positive_exact_residency_and_no_measured_reads() {
    for residency in [None, Some((0, 0)), Some((500, 10_240)), Some((10_241, 10_240))] {
        assert!(!ram_proven(residency, 0));
    }
    assert!(ram_proven(Some((10_240, 10_240)), 0));
    assert!(!ram_proven(Some((10_240, 10_240)), 1));
}

#[expect(clippy::cast_precision_loss, reason = "pass count fits in f64")]
pub(crate) fn bench_summary(measured: &mut [(f64, f64)]) -> (f64, f64, f64, f64) {
    let prefill = measured.iter().map(|p| p.1).sum::<f64>() / measured.len() as f64;
    measured.sort_by(|a, b| a.0.total_cmp(&b.0));
    let pick = |index: usize| measured.get(index).map_or(0.0, |p| p.0);
    (pick(0), pick(measured.len() / 2), pick(measured.len().saturating_sub(1)), prefill)
}
