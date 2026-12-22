# Field Report — Inkwell v0.2.0 on RTX 2060 6 GB / Qwen4-35B-A3B EXL3-V3 (2026-12-21)

A verified diagnostic run of the Qwen4-35B-A3B support in v0.2.0 on an RTX 2060
(sm_75), recorded for reference. Diagnostic field run — not an official reward run
(no trusted-checkout evaluator/anchor; build is dirty per the note below).

## Summary Table

| # | Area | Verdict | Evidence |
|---|---|---|---|
| R1 | Release binary generates on sm_75 | **FAIL (CUDA 209)** | Release tarball loads/serves/detects but first generate returns HTTP 500 `CUDA error 209: no kernel image available`; `cuobjdump` shows sm_61-only fatbins, no PTX. |
| R2 | Source build (sm_75) generates | **PASS** | `inkwell 0.2.0 (4abacdee2f6e-dirty)`, 23 sm_75 fatbin sections; PONG HTTP 200 [0.7 s]; full ladder rc=0. |
| R3 | 64K context | **PASS** | ctx 65536 serves + generates, rc=0, prefill 428.0 tok/s, decode 20.1 tok/s, ssd_reads=0. |
| R4 | 128K context | **PASS (fully functional)** | ctx 131072 serves; needles at 15/60/75% depth retrieved in ~114K-token prompts; forced 768-token decode `finish_reason=length`. |
| R5 | Tool calling | **PASS (10/12)** | Single calls, round-trip, multi-stage chains correct. Limits: `tool_choice` object form → 400 (string forms only); no parallel calls in one turn. |
| R6 | Resource behavior | **PASS** | ssd_reads=0 every rung; swap flat 280 MB baseline (peak 280); peak GPU 5008/6144 MiB; RAM-resident KV. |
| R7 | No-AVX2 host (Pentium G3258) | **PASS** | Runs via guarded dispatch; v0.1.3 baseline-ISA fixes carry over. |

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 2060, 6144 MiB, compute cap 7.5 (sm_75, Turing TU106) |
| Driver | 595.112.07 |
| CPU / RAM | Pentium G3258 (2 cores, no AVX2) / 24 GB DDR3 |
| OS | Ubuntu 26.04.1 LTS |
| Model | `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB` (22 GB, EXL3 V3 preset) |
| Binary | source build `inkwell 0.2.0 (4abacdee2f6e-dirty)`, sm_75, `--features server` |
| CUDA toolchain | nvcc 12.4.131, clang 21.1.8, g++-13 |
| Engine config | `kv=nvfp4_ram`, `ram=10240/10240 (all)`, MTP-4, graphs=on |
| Sampling (bench) | temp=1.0, top_k=20, top_p=0.95, min_p=0.05, warmup 1, passes 2 |

**Dirty-build note:** the working sm_75 build required patching
`crates/inkwell-cuda/build_support/cubin.rs` gencode `sm_61 → sm_75` (the nvcc path
hardcodes sm_61 and ignores `INKWELL_CUDA_ARCH`). Hence `dirty=true` and no frozen
baseline is claimed.

## Measurement rule

All ladder numbers from the `bench` harness (temp=1.0 engine default, warmup 1 +
passes 2, prompt_len = ctx−256), one receipt per rung, kill-guarded. Serve-level
replicas use temp=0 streaming and are labelled. Published comparison numbers are the
developer's GTX 1060 6 GB (sm_61, V2 preset, commit `4438580`) figures — **not a clean
A/B** (different GPU and preset); recorded as indicative context only.

## Context ladder (source build, RTX 2060, V3 preset) — all rungs rc=0

| ctx | prompt_len | prefill tok/s | decode min | decode median | decode max | ssd_reads |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 256 | 237.6 | 27.0 | 28.4 | 28.4 | 0 |
| 1024 | 768 | 382.5 | 22.6 | 23.9 | 23.9 | 0 |
| 2048 | 1792 | 453.7 | 20.6 | 21.8 | 21.8 | 0 |
| 4096 | 3840 | 467.0 | 20.5 | 23.3 | 23.3 | 0 |
| 8192 | 7936 | 456.5 | 21.4 | 23.6 | 23.6 | 0 |
| 12288 | 12032 | 457.1 | 21.1 | 21.8 | 21.8 | 0 |
| 16384 | 16128 | 456.3 | 19.8 | 21.5 | 21.5 | 0 |
| 24576 | 24320 | 450.3 | 21.5 | 23.5 | 23.5 | 0 |
| 32768 | 32512 | 446.9 | 20.8 | 21.8 | 21.8 | 0 |
| 49152 | 48896 | 436.8 | 19.9 | 25.4 | 25.4 | 0 |
| 65536 | 65280 | 428.0 | 18.0 | 20.1 | 20.1 | 0 |

Every rung banner: `kv=nvfp4_ram ram=10240/10240 (all)`, `ssd_reads=0`.

**Reading:** prefill ramps 237→454 (512→2048), plateaus ~450–467 tok/s across 2K–32K,
declines to 428 at 64K. Decode ~20–25 tok/s and flat across the whole range (28.4 at
512 → 20.1 at 64K) — decode appears bound by something context-independent (weight /
expert streaming), while prefill scales with batch efficiency.

## 128K dedicated run (ctx 131072)

Serve at ctx 131072 boots (healthy ~60 s, `context_length=131072`). Filler ratio
calibrated at runtime (1.164 tok/word). Needle-at-depth probe (~114K-token prompts):

| Leg | Depth | Needle | Result | cached_tokens | Elapsed |
|---|---|---|---|---:|---:|
| deep-15 | 15% | ZULU-7734 | PASS | 0 | 403.3 s |
| deep-60 | 60% | MIKE-4821 | PASS | 0 | 403.4 s |
| deep-75 | 75% | BRAVO-9163 | PASS | 0 | 401.8 s |
| decodelen | fill to 130304 + count instruction | — | PASS (`finish_reason=length`, completion_tokens=768) | — | 429.3 s |

The 128K context is fully functional, not merely boot-accepted.

## Tuning campaign — optimal performance (verified)

A dedicated tuning campaign measured what actually makes this hardware fast: 20 config-lever
experiments, a 16-run variance-controlled MTP confirmation, an effort sweep across all five
levels, and a context-boundary probe — all on the dedicated profile, warm state.

### Optimal config
- **Profile: dedicated** — fully RAM-resident (ssd_reads=0) vs the installed-default `auto`
  profile (streams weights from SSD). ~3.4× decode and ~8× prefill from RAM residency alone.
- **KV: nvfp4_ram** — fp16_vram is slower (16.8 vs 20.8 tok/s) and uses more VRAM on the 6 GB card.
- **MTP: 2, not the default 4.** Variance-controlled (4 interleaved rounds each, so thermal/temp
  drift hits every config equally): mtp0=**21.50** (spread 0.1), **mtp2=23.35** (+8.6%),
  mtp3=21.50, mtp4=**22.25** (engine range 0..=4; 6/8 rejected). mtp=0 is the most consistent;
  any MTP>0 adds speculation variance. The win over the default mtp=4 is modest (+4.9%) and the
  ranges overlap, so it is within noise — but mtp=2 is the reproducible peak.

### Effort sweep (serve path, per-request reasoning_effort)
| effort | decode tok/s | completion tokens | reasoning chunks | content chunks |
|---|---:|---:|---:|---:|
| none | 37.0 | 276 | 0 | 276 |
| low | 41.1 | 389 | 157 | 231 |
| medium | 42.3 | 507 | 158 | 348 |
| high | 43.9 | 425 | 155 | 269 |
| xhigh | 41.7 | 416 | 132 | 283 |

- **effort=none disables thinking** (0 reasoning chunks) → direct answer, fastest total (7.46 s).
- **effort low+ enables thinking** (~130–158 reasoning chunks) → more tokens, longer total.
- **Decode rate is ~37–44 tok/s regardless of effort** — effort changes the token COUNT (thinking
  on/off), not the per-token streaming rate, so total response time grows with effort.

### Context boundary
- **Model native max: 262144 (256k)** — serves/generates end-to-end (prefill 347.1, decode 20.8,
  ssd=0, no OOM).
- **Engine hard limit: 2097152 (2M)** — accepts ctx 1–2M; rejects above with "--ctx must be 1-2097152".
- **nvfp4 KV is RAM-resident and compact** (~850 MiB at 262k), so the engine allocates up to 2M
  without OOM. Beyond the model's native 262144, RoPE extrapolation degrades quality.

### Final validation
- Combined optimal config (dedicated + nvfp4_ram + mtp=2) works end-to-end — correct answers,
  context accumulates across turns.
- **The model is multimodal** (qwen4_moe, `vision_config` present). Prompts referencing an implied
  attachment ("explain what THIS inference box is") trigger "I don't see anything attached";
  direct text prompts work fine. A modality quirk to flag for the developer, not a bug.

## Functional verification (tool-call battery, 10/12)

- A1–A6 single tool calls (weather / flight / files / event / thermostat / currency): correct function + args.
- B1/B2 no-call cases: correctly no call.
- C1 round-trip and C2 multi-stage chain: grounded correctly.
- **B3 (forced `tool_choice`, object form):** HTTP 400 — `unsupported tool_choice ...; supported values are "auto", "none", or "required"`. String forms all work.
- **C3 (parallel calls):** "Paris and London" → one call (Paris); no parallel emission in a single turn.

Serve-endpoint probes 6/6: `/v1/models` fields, basic chat, SSE streaming (53 chunks),
`/v1/prefix/warm`, oversized-prompt 400 (`context_length_exceeded`), prefix-cache
accounting (`cached_tokens=0` at 41 tokens, below the cache threshold).

## Release-workload replicas (temp 0, diagnostic)

- **Decode-turn replica:** cold TTFT 0.9 s / 31.91 tok/s; warm TTFT 0.8 s / 36.14 tok/s. Published 1060 decode-turn-v1: 35.22 cold / 37.72 warm — comparable.
- **Prefill-turn replica (4K filler, different packet shape):** 3945 tokens, TTFT 7.19 s, 548.68 tok/s. Published 1060 prefill-turn-v1 (1484-token packet): 122.69 cold / 252.29 warm — not a strict replication; recorded as a prefill diagnostic.

## Resource behavior

- ssd_reads=0 at every rung (RAM-resident KV never paged to SSD).
- Swap flat at the 280 MB baseline (peak 280 MB) across all rungs and the 128K load; the 280 MB is pre-existing system baseline, not test-induced.
- Peak GPU 5008 MiB / 6144 MiB; GPU temp peaked ~79 °C under sustained prefill, ~46 °C at idle.
- 1979 monitor samples at 2 s cadence.

## Comparison to the published baseline (indicative only)

| Metric | Published GTX 1060 (V2, `4438580`) | This run, RTX 2060 (V3, `4abacdee2f6e`) |
|---|---|---|
| Prefill (lengths not matched) | 252.29 tok/s warm @ 1,484-tok packet (prefill-turn-v1) | 467.0 tok/s @ 3,840-tok prompt (bench ladder 4096 rung) |
| Decode @ ~4K | 37.72 warm / 35.22 cold (decode-turn-v1) | 23.3 tok/s (bench ladder) |
| Decode @ 64K | 23.8 tok/s | 20.1 tok/s |

Different GPU (sm_75 vs sm_61), different preset (V3 vs V2), different commit, and different
prefill lengths — the published figure is a 1,484-token packet while this run's ladder rung uses
a 3,840-token prompt, so the prefill row is not a matched workload. The 2060 prefill is higher
and decode lower than the published 1060 numbers; the data does not separate whether the decode
gap is the heavier V3 preset, the sm_75 kernel path, or the no-AVX2 host. Recorded as-is.

## Notes for maintainers

- The release binary is sm_61-only (hardcoded nvcc gencode, no PTX) and fails on
  non-sm_61 GPUs with CUDA 209 at first generate; the documented `INKWELL_CUDA_ARCH`
  workaround does not retarget the nvcc path. See the companion issue for the full
  findings and recommendations.
- Raw receipts, ladder logs, and harnesses are available on request.