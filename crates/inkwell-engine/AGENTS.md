# Engine ownership

The `Engine` facade owns the callers' model-independent contract.
Keep architecture-specific session and scratch state behind that facade.

## State and rollback

- Distinguish committed tokens from tentative speculative rows.
- The verified anchor and accepted drafts commit; the correction or bonus
  token is the next uncommitted successor.
- Rewind rejected rows before folding accepted DeltaNet pending state.
- Invalidate rolled-back KV seats, preserving reusable accepted cells.
- Restore MTP ring metadata and overwritten cells, then reseed only the
  committed prefix.
- Context limits apply to tentative rows as well as committed tokens.
- Respect stream fences before reusing scratch or pinned transfer storage.

## Runtime policy

- Read environment policy through `RuntimeConfig`; pass resolved settings
  to hot paths.
- SmartMemory trims a proportional reserve deficit rather than dropping
  the cache at the reserve boundary.
- Keep the SSD recovery threshold distinct from RAM hysteresis, and
  distinguish current residency from the admission target.

## Sampling and evidence

- `OfficialSampling` uses checkpoint generation defaults.
- `ParityGreedy` is for deterministic comparisons, not official speed.
- Match target and draft history/penalty ordering before verification.
- Host-only tests validate policy and rollback bookkeeping, not CUDA
  ordering or graph execution.
