# Inkwell

**Inkwell** is a Rust and CUDA inference engine for Inkling-2-Mini and Qwen4-35B-A3B EXL3 checkpoints. It supports terminal chat, Pi, and an OpenAI-compatible HTTP server.

## Verified Benchmarks

Measured on `4438580` at `ctx=4096`: GTX 1060 6 GB (`sm_61`, CUDA 12.6), 16 GiB RAM, SATA SSD, Qwen 4 35B-A3B EXL3 `v2-12GB`, `nvfp4_ram`, MTP-4, and exact FP64 norms. All runs met the reserves used for these measurements (3,072 MiB RAM and 1,120 MiB VRAM) with 0 MiB process swap. Cold Q1 is the first measured request after evaluator warmup.

| Benchmark | Workload and checks | Result |
| --- | --- | --- |
| `decode-turn-v1` | 501 Python tokens; 25/25 isolated functional tests | **37.72 tok/s warm** (Q2–Q4 mean, 0 B SSD reads); **35.22 tok/s cold Q1** |
| `prefill-turn-v1` | 1,484 non-cyclic real tokens; 0 cached prefix tokens; 6/6 ID extractions | **252.29 tok/s warm** (Q2–Q4 median, 0 B SSD reads); **122.69 tok/s cold Q1** |
| `pi-html-v1` | Pi 1.10.0 three-turn HTML bug fix; 79/79 Chromium desktop/mobile checks | **20.47 s end to end**; **1.02 s final visible TTFT** |

## Quick Install (Linux x86_64 · CUDA 12)

```bash
curl -fsSL https://raw.githubusercontent.com/ash-eriga/inkwell/master/install.sh | sh
```

Release packages bundle the CUDA 12 runtime and require a compatible NVIDIA driver. Updates and rollbacks are built in:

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
```

On loopback, Qwen4 chat can reuse a tiled prefill checkpoint when the new
prompt starts with the checkpoint's exact token prefix and adds at least one
token. The suffix after the checkpoint can differ from the previous prompt.
This uses one host checkpoint, subject to the host RAM reserve: up to 64 MiB
for checkpoint state, plus a 16 MiB drafter ring when a long context can wrap
the ring and its memory has not been reclaimed. Non-loopback listeners do not reuse checkpoints.
Do not expose a loopback listener through a multi-tenant proxy.

Local Qwen4 clients can send chat messages and tools to `POST /v1/prefix/warm`
to prefill a prefix without generating a response. Warmup yields to chat,
completion, and tokenization requests, and does not emit strict-eval generation
provenance. Chat usage reports reused tokens in `prompt_tokens_details.cached_tokens`.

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

Run the CPU tests, evaluator unit tests, strict Clippy, and baseline ISA checks without CUDA:

```sh
sh scripts/verify-cpu.sh
```

The evaluator tests require the dependencies listed in
[`eval/README.md`](eval/README.md). Set `SKIP_EVAL_TESTS=1` to skip them, for
example in a CI job that runs them separately.

On a CUDA host, verify native tests and greedy CLI parity. The build uses `INKWELL_NVCC_CXX`, then `CXX`, then `g++` on PATH. Set `INKWELL_NVCC_CXX` if the default compiler is incompatible with your CUDA toolkit.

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
