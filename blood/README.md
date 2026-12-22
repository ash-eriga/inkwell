# Blood backend POC (experiment)

Experimental port of Inkwell's backend building blocks to Blood v0.0.19, on
branch `exp/blood`. It links the real CUDA kernels from `libinkwell_cuda.a`.

## Workspace

- `core/` — `Exl3K`, `DType`, `KvMode`, `ModelArch` (Inkling2 Mini + Qwen4
  35B-A3B), `RuntimeConfig`, `GenParams`, alignment/budget helpers.
- `st/` — safetensors/EXL3 model directory: shard headers, tensor table and
  mmap advice, page-aligned offsets, EXL3/expert/ngram classification.
- `tokenizer/` — byte-level BPE tokenizer with generated Unicode tables,
  hand-written GPT-4o/Qwen pre-tokenizers, HF `tokenizer.json` + GGUF
  metadata loaders, exact special-token scanning, Qwen4/Inkling chat template
  rendering, incremental prompt cache, and Inkling/Qwen stream parsers.
- `sampler/` — penalties, splitmix64/xorshift64* RNG, top-k/top-p/min-p
  sampling, scalar exp/softmax, block-sum full-vocab draw, `SamplerScratch`
  reuse, distribution readout. Decode hot path makes zero heap allocations.
- `pager/` — frequency-class LRU expert `Pager` (fixed/partitioned slots,
  prefetch, pending-fill rewrite, evictions, decay, resize) and the O(1)
  intrusive-LRU `Seats` allocator (descending free list, identity reset).
- `cuda/` — `extern service` CUDA runtime + Inkwell kernel bindings and
  typed pointer wrappers.
- `engine/` — Inkling (48-visit sequential EXL3 forward) and Qwen4-35B-A3B
  (40-layer sequential DeltaNet/attention/MoE forward) loaders and greedy/step
  engines over the linked CUDA kernels; `step_logits` exposes full logits.
- `cli/` — `inkwell`-compatible CLI: `run`, `bench`, and OpenAI-compatible
  `serve` (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`,
  `/tokenize`) with JSON and SSE streaming, tools, stop sequences, and usage.

Tests live in `*_tests.blood` and `pager/pager_tests.blood` includes
`pkg/verify` model-checking proofs (35 states for 4 cells × 2 seats, 476
states for 5 cells × 3 seats) plus shrinking property tests for pager
invariants.

## Running

```sh
cd blood
BLOOD_NO_VERDICT_CACHE=1 blood test --timeout=180   # all 117 tests (GPU tests included)
blood check                                        # workspace typecheck
blood build cli --release -o /tmp/inkwell-blood/inkwell-blood

# run once and OpenAI-compatible server (examples)
/tmp/inkwell-blood/inkwell-blood run --model /home/ash/models/qwen4-35b-a3b-exl3-v2-12gb 'The capital of France is'
/tmp/inkwell-blood/inkwell-blood serve --model /home/ash/models/inkling --ctx 4096 --port 8080
```

Runtime binaries linked to CUDA need `LD_LIBRARY_PATH=/home/ash/lfm-gtx1060-bench/cuda-12.6/lib64`.

The CUDA archive and runtime are not committed. Stage them first:

```sh
# after building crates/inkwell-cuda (release), e.g.:
#   CUDA_HOME=/home/ash/lfm-gtx1060-bench/cuda-12.6 \
#   INKWELL_NVCC_CXX=/home/ash/.local/share/mise/installs/conda-gxx-linux-64/13.4.0/bin/x86_64-conda-linux-gnu-g++ \
#   CARGO_TARGET_DIR=/tmp/inkwell-blood/target-cuda CARGO_BUILD_JOBS=4 \
#   cargo build --release -p inkwell-cuda
./scripts/build-cuda-lib.sh
```

`build-cuda-lib.sh` copies `libinkwell_cuda.a` and static
`libcudart_static.a` into `cuda/lib/` (gitignored). Static cudart avoids
needing an rpath: Blood's manifest validator rejects absolute paths in
`ld_flags`, and `libcuda.so.1` resolves through the system loader.

## Known Blood v0.0.19 edges observed

- `cuda.Stream.create()` (an explicit stream handle) works; passing
  `std.ffi.Ptr.null::<u8>()` as the CUDA stream traps with
  `assertion_failed` inside the generated FFI call. Use an owned stream.
- `std.ffi` has no way to take a raw pointer from a Blood slice. To call
  `cudaMemcpy` with one host slice and one device pointer, the binding
  declares the same C symbol twice with `@ptr` on the host-slice side and
  `std.ffi.Ptr/MutPtr` on the device side.
- `Ffi.Link.lib_dirs` must be package-relative and `ld_flags` rejects
  absolute paths.
- No `let mut` or `if let`; locals are mutable by default and pattern
  matches use `if x is .Some(v)`.
- `blood test tokenizer` / `blood test cli` run a single package's tests.
