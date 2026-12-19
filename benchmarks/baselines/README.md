# Frozen benchmark baselines

These baselines are for kernel and engine diagnostics, not official user-facing rewards. Record on a quiet single-GPU CUDA host. Start from a clean Git tree and put the candidate receipt outside the tree. Recording requires full expert residency and refuses existing baseline paths or desktop offload. Use one baseline per GPU, checkpoint, context, prompt and runtime contract. Older receipts without `prompt_kind` must be recorded again; do not add the field to existing receipts by hand.

```sh
scripts/hillclimb.sh --record-baseline benchmarks/baselines/gtx1060-qwen4-64k.json \
  --ctx 65536 --target-dir "$HOME/.cache/inkwell-gpu/p9cd-target"
scripts/hillclimb.sh --baseline benchmarks/baselines/gtx1060-qwen4-64k.json \
  --ctx 65536 --op qsa --target-dir "$HOME/.cache/inkwell-gpu/p9cd-target"
```

For Inkling use the matching checkpoint and context (for example 4096) and a separate file. A frozen baseline conforms to [schema.json](schema.json). Candidate receipts also represent failed and incomplete runs, and are not frozen baselines. Keep the original baseline immutable; record a new named baseline and review the old/new receipts together when hardware, checkpoint, or contract deliberately changes. Compare desktop offload separately.

The verdict uses decode median and prefill mean over measured passes. Each may vary within the noise band; a speedup must exceed the band on at least one metric without going below it on the other. Repeat A/A on the target host to choose the band. Compare the same workload and sampling contract. The checkpoint field records the absolute path, not a content hash: do not change weights in place. The parity arms are greedy correctness checks only.

VRAM is maximum sampled device-wide use during parity and benchmark, not a hardware high-water counter. Use an otherwise idle device; polling can miss brief spikes. Resource usage is optional. CUDA local-memory bytes are not interchangeable with spill bytes; spill fields are present only when the dump actually exposes them. A targeted test is a quick preflight, not a replacement for full parity in a hillclimb verdict. Build and test times depend on the retained target and GPU; no runtime SLA is implied.
