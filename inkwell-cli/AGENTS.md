# CLI ownership

Commands own argument handling and user configuration; the backend owns
generation and model-specific execution.

## Configuration order

- Apply `UserConfig::apply_env_defaults()` before `load_backend()` in
  `run`, `chat`, `bench`, and `serve`.
- Preserve explicit environment overrides when applying user defaults.
- Keep explicit sampling fields distinct from omitted fields, including
  explicit temperature zero.

## HTTP and templates

- Keep OpenAI response fields, status codes, and SSE ordering compatible.
- Preserve the final `[DONE]` event and disconnect cancellation behavior.
- Connection threads handle network I/O; the inference worker owns the
  backend and must not wait on a slow SSE writer.
- Keep template control parts separate from plain user content. Do not
  enable special-token encoding for user content.
- Preserve tokenization modes and incremental stream boundaries across
  refactors.

## Benchmarks

- The runtime contract header records the effective sampling, MTP, graph,
  KV, and RAM residency settings.
- `--require-ram` must fail closed when residency is incomplete or unknown.
- Keep warmup out of measured decode and prefill summaries.
- Do not substitute the mock backend for a failed official model load.
- Keep stable output useful for callers and benchmark tooling.
