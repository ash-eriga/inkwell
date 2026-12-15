# Benchmark policy

Use `scripts/official-bench.sh` with the shipping CLI for official speed numbers. Use the model's default sampling (never greedy), a recorded seed, and full expert RAM residency enforced by `--require-ram`. Warmup is explicit and excluded from measured aggregates. Label desktop SSD/offload results separately; do not compare them as RAM speed measurements. Record the CLI version, model, context, prompt length, GPU and actual runtime header. For MTP A/B require verified draft counts and full residency in both arms.

Do not use `--use_fast_math`, `__expf`, or a reduced QSA pool count. Greedy runs are parity/debug runs, not official throughput results.
