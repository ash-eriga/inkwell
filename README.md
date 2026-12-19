# Inkwell

**Inkwell** is a standalone Rust + CUDA inference engine for **Inkling-2** MoE models in **EXL3 (Trellis + Hadamard)** and GGUF formats, engineered from scratch to run fast on consumer GPUs without Tensor Cores (including NVIDIA Pascal / GTX 1060 6 GB).

## Highlights (v0.1.2)

- **Custom EXL3 CUDA kernels** (`crates/inkwell-cuda`):
  - Exact-track dense and 8-wide MoE GEMV kernels with fail-closed Pascal SASS NOP-stripping (`ch2nopless`), `ch2_mul16_lo` PRMT pairing, batched dense attention projections (`gemv_batchf`), fused attention gate/sink/relbias (`decode_fuse.cuh`), and vectorized Hadamard (`HADVEC`).
  - Adaptive chunked prefill engine (`chunk=1024` default, threshold 24 tokens in chat/serve) with dynamic arena allocation, active-expert H2D coalescing, cache-scratch overlap, and automatic per-architecture GEMM dispatch (`gpu_caps.cuh`):
    - **Turing / Ampere / Ada / Hopper (`sm_75+` with Tensor Cores)**: INT8 Tensor Core `IMMA` dense and grouped MoE GEMMs (`prefill_tc_i8.cuh`, `mma.sync.aligned.m16n8k32` on `sm_80+` and `4× m8n8k16` on `sm_75`).
    - **Pascal GP102/104/106 (`sm_61`) & non-TC Turing**: centered INT8 `dp4a` dense and grouped MoE GEMMs.
    - **Tesla P100 (`sm_60`)**: native `half2`/`__hfma2` FP16 EXL3 prefill kernels (`prefill_fp16.cuh`) with software `dp4a` guards (`ink_bytesum_u32()`).
    - **Fallback**: bit-exact FP32.
  - Quantized KV cache (`K8V4` + `INT8`/`FP8`/`K8V6`/`K4V2`) with single-pass GQA3 decode attention (`attn_kvq_gqa3.cuh`) and 16-row paired head-major `K8V4` layout across decode and flash prefill. Auto-defaults keep `F16` up to `8,192` tokens and switch to `K8V4` + `dp4a` above `8,192` tokens.
  - **Dynamic GPU-agnostic VRAM placement**: GPUs `> 6.5 GiB` automatically size resident expert layers and per-layer cache from free VRAM (placing all `24/24` MoE layers on GPU on 12/16/24 GB cards such as Tesla P100 16 GB), while GPUs `<= 6.5 GiB` preserve the exact tuned 6 GB GTX 1060 profile (`10/24` resident layers + DP-tuned `kslot` cache ladder up to `1,264 MiB`).
  - **7-arch CUDA fatbin**: native CUBINs for `sm_60, sm_61, sm_75, sm_80, sm_86, sm_89, sm_90` plus `compute_90` PTX forward compatibility (both `inkwell` and bundled `libggml-cuda.so`).
- **Fast Rust host pipeline**: AVX2-accelerated sampler (up to 8.3× faster at 131K vocab), parallelized BPE tokenizer, and overlapped direct `mmap → pinned` model startup (~21.1 s warm).
- **OpenAI-compatible HTTP/SSE server** (`inkwell serve`): `/health`, `/v1/models`, `/v1/chat/completions` (streaming & non-streaming, `reasoning_effort`, `reasoning_content`), and `/v1/completions`.
- **Interactive terminal chat & one-shot CLI** (`inkwell`, `inkwell chat`, `inkwell run`) with live UTF-8 streaming, incremental KV prefix reuse, and thinking-channel formatting.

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

Requires an NVIDIA driver + CUDA 12 runtime (`libcudart.so.12`, `libcublas.so.12`). Updates and rollbacks are built in:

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

The binary is at `target/release/inkwell`. CUDA is enabled by default; omit `--features server` if you only need the CLI. The CUDA build defaults to `sm_61`; set `INKWELL_CUDA_ARCH` to your architecture if needed. Set `INKWELL_CUDA_CC` if Clang is not installed at `/usr/bin/clang++`.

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

Run the CPU tests, strict Clippy, and baseline ISA checks without CUDA:

```sh
sh scripts/verify-cpu.sh
```

On a CUDA host, verify native tests and greedy CLI parity. Build with an nvcc-compatible host C++ compiler; set `INKWELL_NVCC_CXX` to its path when the default is unavailable.

```sh
scripts/verify-gpu.sh --model /path/to/checkpoint --inkwell-bin ./target/release/inkwell
```

For low-level diagnostics only, use the legacy benchmark or compare with a frozen diagnostic baseline:

```sh
INKWELL_BIN=./target/release/inkwell bash scripts/official-bench.sh --model /path/to/checkpoint --ctx 65536
scripts/hillclimb.sh --model /path/to/checkpoint --ctx 65536 --baseline benchmarks/baselines/gtx1060-qwen4-64k.json
```

For the paired HTML-edit evaluation, see [the official developer loop](docs/BENCHMARK_POLICY.md#developer-loop). The [diagnostic baseline instructions](benchmarks/baselines/README.md) cover the legacy kernel loop.

## Workspace Layout

- `inkwell-cli/` — CLI (`serve`, `chat`, `run`, benchmark harness)
- `crates/inkwell-cuda/` — Custom CUDA kernels (`kernels.cu`, `prefill.cu`) and FFI bindings
- `crates/inkwell-run/` — Model loader, graph execution, MoE cache/pager, chunked prefill driver
- `crates/inkwell-tokenizer/` — Byte-level GPT-4o BPE tokenizer with special-token support
- `crates/inkwell-sampler/` — Penalty & top-k/top-p/min-p/temperature sampler
- `crates/inkwell-{core,gguf,st,model,kv,pager,graph,spec,ggml}/` — Core runtime crates
- `docs/` — Architecture and porting notes
- `opt/` — Kernel microbenchmarks, optimization ledger, and measurement scripts

## License

MIT — see [LICENSE](LICENSE).
