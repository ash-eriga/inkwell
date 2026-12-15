# Inkwell repository map

- `inkwell-cli`: commands, configuration, chat templates, and HTTP/SSE.
- `inkwell-engine`: model execution, speculative decode, and session state.
- `inkwell-cuda`: CUDA source, build, and Rust launch ABI.
- `inkwell-core`: shared types and errors.
- `inkwell-sampler`: filters, penalties, draws, and speculative verification.
- `inkwell-pager`: weight paging and bounded staging.
- `inkwell-st`: checkpoint tensor parsing and loading.
- `inkwell-tokenizer`: tokenization and special-token policy.
- `opt/`: research only; not a shipped execution path.

## Verification

- CPU: `sh scripts/verify-cpu.sh`.
- GPU parity and HEAD-bound receipt: `scripts/verify-gpu.sh`.
- Official speed: `scripts/official-bench.sh`, all experts in RAM
  with `--require-ram`, using model sampling defaults from
  `generation_config.json`. Never use temperature zero for an official result.
- Kernel/engine hillclimb: `scripts/hillclimb.sh`.

## Invariants

Keep exact CUDA math: no `--use_fast_math` or active `__expf`.
Select exactly 512 QSA pools and keep the causal tail.
Keep x86-64 baseline SSE2; dispatch wider SIMD at runtime.
Resolve runtime environment options in `RuntimeConfig`, not ad hoc in hot paths.
Keep comments for safety, hardware/ABI constraints, and non-obvious invariants.
