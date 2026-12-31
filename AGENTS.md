# Inkwell

- `eval/evaluator.py` is the only benchmark suite for both Qwen4 and Inkling. Its canonical workloads are `pi-html-v1`, `decode-turn-v1`, and `prefill-turn-v1`; it covers both official rewards and local diagnostics.
- Official reward: `python3 -B eval/evaluator.py official --help`. Run from a trusted checkout with a maintainer-owned manifest and baseline. See the [benchmark policy](docs/BENCHMARK_POLICY.md) for the full command.
- Local diagnostics: `python3 -B eval/evaluator.py diagnostic --help`.
- Maintainers own the workload, baseline and acceptable quality loss. Changes to the grader and scoring policy require maintainer approval.
- Waiting on a background job: `scripts/wait-for.sh -p PID` or `scripts/wait-for.sh -f LOG -g 'PASSED|FAILED' -p PID`. It returns when the job ends. Do not use a fixed `sleep N`.
