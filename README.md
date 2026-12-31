# Inkwell

**Inkwell** is a Rust and CUDA inference engine for Inkling-2-Mini and Qwen4-35B-A3B EXL3 checkpoints. It supports terminal chat, Pi, and an OpenAI-compatible HTTP server.

## Verified Benchmarks

### Historical Reference (`4438580`)

Measured on `4438580` at `ctx=4096`: GTX 1060 6 GB (`sm_61`, CUDA 12.6), 16 GiB RAM, SATA SSD, Qwen 4 35B-A3B EXL3 `v2-12GB`, `nvfp4_ram`, MTP-4, and exact FP64 norms. All runs met the reserves used for these measurements (3,072 MiB RAM and 1,120 MiB VRAM) with 0 MiB process swap. Cold Q1 is the first measured request after evaluator warmup.

| Benchmark | Workload and checks | Result |
| --- | --- | --- |
| `decode-turn-v1` | 501 Python tokens; 25/25 isolated functional tests | **37.72 tok/s warm** (Q2–Q4 mean, 0 B SSD reads); **35.22 tok/s cold Q1** |
| `prefill-turn-v1` | 1,484 non-cyclic real tokens; 0 cached prefix tokens; 6/6 ID extractions | **252.29 tok/s warm** (Q2–Q4 median, 0 B SSD reads); **122.69 tok/s cold Q1** |
| `pi-html-v1` | Pi 1.10.0 three-turn HTML bug fix; 79/79 Chromium desktop/mobile checks | **20.47 s end to end**; **1.02 s final visible TTFT** |

### What's New in v0.2.5 (GTX 1060 6 GB Diagnostics)

Local paired `eval/evaluator.py diagnostic` and `inkwell bench` runs on GTX 1060 6 GB (`sm_61`, CUDA 12.6), 16 GiB RAM, active desktop session. These are diagnostic comparisons, not official reward runs (see [the benchmark policy](docs/BENCHMARK_POLICY.md)). Sampling for `inkwell bench`: `--effort none --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.05 --seed 42`.

**Earlier paired A/B vs v0.2.0 (`4abacdee2f6e`)** on master `8f375b5a435e` (a pre-#35 ancestor of v0.2.5), measured on the same machine and session:

- **Qwen4-35B-A3B EXL3 at 4K (`ctx=4096`):** warm `inkwell bench` improved **+28.1% decode** (`40.6` vs `31.7 tok/s`) and **+19.2% prefill** (`232.9` vs `195.4 tok/s`) on `v2-12GB`. A dedicated RAM-resident 4K bench (`--profile dedicated --require-ram`, 512-token prompt, 2 passes) measured **44.6 tok/s median decode** / **293.2 tok/s prefill** with **0 SSD reads**. On `v3-12GB`, warm decode improved **+30.0%** (`43.8` vs `33.7 tok/s`) and prefill **+18.9%** (`261.2` vs `219.6 tok/s`).
- **Inkling-2-Mini at 4K:** chunked prefill measured **4.89×** faster (`84.1` vs `17.2 tok/s`) and decode **+6.3%** (`15.2` vs `14.3 tok/s`), cutting total benchmark time from `190.5 s` to `97.1 s`. PR #35 does not modify Inkling kernels.
- **`pi-html-v1` (diagnostic):** end-to-end time fell **-16.9%** (`33.0 s` vs `39.8 s`) with an identical passing HTML artifact.

**Final v0.2.5 measurements** (4K/64K dedicated rows measured on the code-identical PR #36 binary `6046499444e7`; desktop and v3 rows measured on the earlier `3efdd433c527` run; 512-token code prompt for 4K, 60,000-token code prompt for 64K, `--max-tokens 256`, 1 warmup + 4 passes for 4K, 2 passes for 64K):

- **Qwen4-35B-A3B `v2-12GB` 4K:** `--profile dedicated` on PR #36 measured **46.0 tok/s median decode** (`42.6–46.3` across four passes) and **324.6 tok/s mean prefill** (peak **334.1**), `ram=10240/10240 (all)`, `ssd_reads=0`, peak process swap `1745.5 MiB` (transient; `193 MiB` at end). Earlier `3efdd433c527` desktop: `--profile desktop --kv-mode nvfp4_ram` measured **42.0 tok/s median decode** (`41.5–42.2`) and **305.3 tok/s mean prefill** (peak **312.1**), `ssd_reads=0`, `2.8 MiB` process swap.
- **Qwen4-35B-A3B `v2-12GB` 64K (`ctx=65536`):** `--profile dedicated` on PR #36 pass 0 `31.4 tok/s decode / 260.3 tok/s prefill`, pass 1 `33.4 / 262.9`; **33.4 tok/s median decode** / **261.6 tok/s mean prefill**, `ram=10240/10240 (all)`, `ssd_reads=0`, peak process swap `267.3 MiB` (transient; `29.3 MiB` at end). Earlier `3efdd433c527` desktop: `--profile desktop --kv-mode nvfp4_ram` pass 0 `16.1 / 192.6`, pass 1 `20.4 / 227.0`; **20.4 tok/s median decode** / **209.8 tok/s mean prefill**, `ssd_reads=51574`, `0 MiB` swap. The fixed binary completes the 60K desktop run that previously thrashed.
- **Qwen4-35B-A3B `v3-12GB` 4K (earlier `3efdd433c527`):** `--profile dedicated` median **43.4 tok/s decode** / mean **296.6 tok/s prefill** (peak **303.4**) with `15.6 MiB` swap and `ssd_reads=0`; `--profile desktop --kv-mode nvfp4_ram` median **43.4 tok/s decode** / mean **309.7 tok/s prefill** (peak **322.6**), `ssd_reads=3`, `0 MiB` swap.
- **`SmartMemory` pin-swap leak fix:** `promote_if_hot` now always discards the promoted slot's anonymous slab pages. On `v2-12GB` 64K dedicated the old binary swapped `2.57 GiB`, read experts from the SSD `17,832` times, and measured `19.6` median decode / `197.6` mean prefill; the fixed run is the 64K dedicated row above. A deterministic `mincore(2)` slab-residency suite in `smart_mem/tests.rs` now enforces that every free and pinned slot holds zero resident slab pages and live unpinned slots hold exactly their page count across admit/evict/drop/reclaim/pressure cycles and `RamActive`/`RamConstrained` pin swaps. It runs GPU-free in `scripts/verify-cpu.sh` (pre-fix code fails immediately: `pinned slot 2 retains 16 slab pages`) and natively in `scripts/verify-gpu.sh` with the CUDA pinned pool.
- **PR #35 Pascal kernel and long-context staging gains:** lossless `sm_61` EXL3/MoE/attention/DeltaNet kernel and paging work (zero fast-math, byte-exact greedy parity) reported paired A/B **+5.3% to +10.5%** 4K dedicated decode (`45.2–47.8` vs `39.2–45.4 tok/s`) and up to **+25.8%** 16K prefill (`267.5` vs `212.7 tok/s`).
- **Multi-GPU forward compatibility:** release binaries now bundle native `sm_61` SASS plus embedded PTX (verified with `CUDA_FORCE_PTX_JIT=1`), and both the Clang and nvcc paths honor single or comma-separated `INKWELL_CUDA_ARCH` values. This fixes the `sm_61`-only release binary failure reported in [#29](https://github.com/ash-eriga/inkwell/issues/29).

### Community Field Reports

- [RTX 2060 6 GB (`sm_75`) Qwen4-35B-A3B EXL3 `v3-12GB` field report](docs/field-report-2026-12-21-rtx2060-qwen4.md) by `@CtrlStackOnX`: a diagnostic v0.2.0 source-build run on an RTX 2060 6 GB (`sm_75`) and Pentium G3258 (no AVX2), covering 512→64K context (`428.0 tok/s` prefill / `20.1 tok/s` decode at 64K, `ssd_reads=0`), 128K needle-at-depth retrieval (15/60/75%), and tool calling (10/12).

## Quick Install (Linux x86_64 · CUDA 12)

```bash
curl -fsSL https://raw.githubusercontent.com/ash-eriga/inkwell/master/install.sh | sh
```

Release packages bundle the CUDA 12 runtime plus native `sm_61` SASS and embedded PTX for newer NVIDIA GPUs (`sm_75+`), and require a compatible NVIDIA driver. Updates and rollbacks are built in:

```bash
inkwell update              # download latest release, verify SHA-256, swap atomically
inkwell update --check      # check for updates without installing
inkwell update --rollback   # switch back to the previous installed version
```

## Build from Source

**Requirements:** Linux x86_64, an NVIDIA GPU, CUDA Toolkit 12.x, Clang with CUDA support, and Rust (`cargo`). Inkwell v0.2 uses EXL3 checkpoints and does not require patched `ggml`.

```bash
export CUDA_HOME=/usr/local/cuda  # Set this to your toolkit directory.
cargo build --release -p inkwell-cli --features server
```

The binary is at `target/release/inkwell`. CUDA is enabled by default; omit `--features server` if you only need the CLI. The CUDA build defaults to `sm_61` and embeds PTX for forward compatibility, so newer NVIDIA GPUs can JIT the kernels. Set `INKWELL_CUDA_ARCH` to one architecture or a comma-separated list (for example `sm_75` or `sm_61,sm_75`) to emit native SASS for your GPU alongside PTX; both the Clang and nvcc kernel paths honor it. Set `INKWELL_CUDA_CC` if Clang is not installed at `/usr/bin/clang++`.

The examples below use `inkwell` on your `PATH`. You can also run `./target/release/inkwell` from the workspace.

**Runtime notes.** The wrapper script generated by `inkwell update` (and by `install.sh`) exports two
environment variables that matter when running `target/release/inkwell` directly:

- `GGML_PASCAL_GRAPHS=1` — enables the patched ggml's CUDA-graph decode path
  (patch 0008 gates graph compute on this variable; 0009 additionally force-disables
  graphs for `cc < Volta` unless it is set). Without it, decode measured ~25% slower
  on an RTX 2060 (sm_75) with the same binary: 39.3 → 52.7 tok/s (2.26bpw EXL3 model,
  ctx 12288, temp 0). Prefill is unaffected.
- `INKWELL_PREFILL_CHUNK=1024` — matches the runner default (clamped 1..1024);
  exported explicitly by the wrapper for clarity.

Ubuntu note: on Ubuntu 26.04 the NVIDIA repository ships CUDA 13.x only; the
multiverse `nvidia-cuda-toolkit` (12.4) builds Inkwell + patched ggml cleanly
(the driver installs separately). On small machines, single-arch builds
(`CMAKE_CUDA_ARCHITECTURES="<arch>"` for ggml) cut build time dramatically.

## Quick Start

For Qwen4, select **Qwen4-35B-A3B (v3-12GB)** in the **My Models** download
list, or download it with the Hugging Face CLI:

```bash
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB --local-dir ~/models/qwen4-35b-a3b-exl3-v3-12gb
```

### Interactive Chat

```bash
inkwell chat                    # uses the checkpoint if exactly one is found locally
inkwell chat --model ~/models/qwen4-35b-a3b-exl3-v3-12gb --ctx 4096 --effort none
```

### Open a model in Pi Agent

With `pi` on your `PATH` and Inkwell built with `--features server`, run:

```bash
inkwell open ~/models/qwen4-35b-a3b-exl3-v3-12gb --harness pi --ctx 32768
```

From **My Models**, select a checkpoint and choose **Pi** under **Run in:**.
Choose **Terminal chat** to chat in Inkwell, or **Start local server** to decide
what to open later. Once the server is ready, select **Pi Agent** under
**Open in:** or keep serving without Pi. Inkwell updates Pi's
model context and loopback URL in `models.json`, then stops the server when Pi
exits. It respects `PI_CODING_AGENT_DIR` and backs up any Pi config file it replaces.

### One-Shot Generation

```bash
inkwell run --model ~/models/qwen4-35b-a3b-exl3-v3-12gb -p "Explain trellis quantization in 3 bullet points." --max-tokens 256
```

### OpenAI-Compatible Server

```bash
inkwell serve                   # uses the checkpoint if exactly one is found locally
inkwell serve --model ~/models/qwen4-35b-a3b-exl3-v3-12gb --host 127.0.0.1 --port 8080 --ctx 4096
# Single-tenant container (e.g. Docker `-p 127.0.0.1:8080:8080`):
inkwell serve --model ~/models/qwen4-35b-a3b-exl3-v3-12gb --host 0.0.0.0 --port 8080 --ctx 4096 --allow-prefix-reuse
```

On loopback, Qwen4 chat can reuse a tiled prefill checkpoint when the new
prompt starts with the checkpoint's exact token prefix and adds at least one
token. The suffix after the checkpoint can differ from the previous prompt.
This uses one host checkpoint, subject to the host RAM reserve: up to 64 MiB
for checkpoint state, plus a 16 MiB drafter ring when a long context can wrap
the ring and its memory has not been reclaimed. Non-loopback listeners do not reuse checkpoints
unless started with `--allow-prefix-reuse` (they log a startup warning and
re-prefill the full prompt on every turn); the flag is intended for single-tenant
container port-forwarding (for example `127.0.0.1:<port>:8080`).
Do not expose a loopback listener through a multi-tenant proxy.

`--served-model-name <id>` overrides the model id reported by the API and
accepted in requests, so container gateways can address the backend under their
own model name.

#### Coding agents

The server also speaks the OpenAI Responses API (`POST /v1/responses`, used by
Codex CLI) and the Anthropic Messages API (`POST /v1/messages` and
`POST /v1/messages/count_tokens`, used by Claude Code). Start it with
`--accept-any-model` so the model aliases these agents send, including those of
their sub-agents, are served by the loaded model instead of rejected:

```bash
inkwell serve --ctx 65536 --accept-any-model
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

Requests must carry the full conversation (`previous_response_id` is refused).
Hosted tools such as web search, forced tool choice, and image input are
rejected with a `400`.

Local Qwen4 clients can send chat messages and tools to `POST /v1/prefix/warm`
to prefill a prefix without generating a response. Warmup yields to chat and
completion requests, and does not emit strict-eval generation provenance. Chat
usage reports reused tokens in `prompt_tokens_details.cached_tokens`.
Token counting (`/tokenize`, `/v1/tokenize`, `/v1/messages/count_tokens`)
encodes directly on the connection thread, so it answers while the worker is
busy and never preempts a warm-up.

`GET /metrics` reports request, token, latency, and engine metrics in the
Prometheus text format. Scrapes never wait for the inference worker; engine
gauges are updated after each job. Replies whose client disconnected count as
`finish_reason="cancelled"`.

Test with `curl`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true,
    "max_tokens": 128
  }'
```

## Verification and Benchmarks

Run the CPU tests, deterministic `SmartMemory` `mincore(2)` leak suite, evaluator unit tests, strict Clippy, and baseline ISA checks without CUDA:

```sh
sh scripts/verify-cpu.sh
```

The evaluator tests require the dependencies listed in
[`eval/README.md`](eval/README.md). Set `SKIP_EVAL_TESTS=1` to skip them, for
example in a CI job that runs them separately. While iterating, set
`SKIP_EVAL_TESTS=auto` to skip them only when every change since `origin/master`
is under `crates/` or `opt/`. CI always runs them.

On a CUDA host, verify native tests, the deterministic `SmartMemory` and host KV backing `mincore(2)` leak suites against the real CUDA pinned pool, and greedy CLI parity. The build uses `INKWELL_NVCC_CXX`, then `CXX`, then `g++` on PATH. Set `INKWELL_NVCC_CXX` if the default compiler is incompatible with your CUDA toolkit.

```sh
scripts/verify-gpu.sh --model /path/to/checkpoint --inkwell-bin ./target/release/inkwell
```

The unified benchmark suite for both Qwen4 and Inkling is
[`eval/evaluator.py`](eval/evaluator.py). It runs the canonical `pi-html-v1`,
`decode-turn-v1`, and `prefill-turn-v1` workloads in `official` mode (trusted
manifest and anchor) or `diagnostic` mode (local comparisons without an anchor):

```sh
python3 -B eval/evaluator.py official --help
python3 -B eval/evaluator.py diagnostic --help
```

See [the benchmark policy](docs/BENCHMARK_POLICY.md#developer-loop) and [`eval/README.md`](eval/README.md) for the official developer loop, workload details, and isolation requirements.

## Workspace Layout

- `inkwell-cli/` — CLI (`serve`, `chat`, `run`, benchmark harness)
- `crates/inkwell-cuda/` — CUDA kernels and Rust launch bindings
- `crates/inkwell-engine/` — Inkling and Qwen4 execution, KV state, and expert paging
- `crates/inkwell-tokenizer/` — Byte-level GPT-4o BPE tokenizer with special-token support
- `crates/inkwell-sampler/` — Penalty & top-k/top-p/min-p/temperature sampler
- `crates/inkwell-{core,st,pager}/` — Core runtime crates
- `docs/` — Architecture and porting notes
- `opt/` — Kernel microbenchmarks, optimization ledger, and measurement scripts

## Credits & Acknowledgments

- **LoopCD:** Inkling's default adaptive decoding follows [Decoding Looped Transformers Better for (Almost) Free](https://arxiv.org/abs/2610.02185). The margin-based weight and control-token protection are based on [oMLX](https://github.com/jundot/omlx/pull/5640) (Apache-2.0).
- **EXL3 / QTIP:** trellis quantization and Hadamard incoherence processing follow [QTIP](https://arxiv.org/abs/2406.11235) and the ExLlamaV3 format.

## License

MIT — see [LICENSE](LICENSE).
