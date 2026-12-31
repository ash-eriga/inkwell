# External Inkwell evaluation harness

`eval/` is an external, black-box paired evaluator for Inkwell and the single
benchmark suite for both Qwen4 and Inkling. It drives the
production `inkwell serve` surface, measures time with its own monotonic
clock, and grades completed artifacts outside the candidate process. It imports
no engine crate, calls no `bench`/example binary, and does not build Inkwell.

Use one manifest for each canonical workload:

| Suite | `--families` | Output checked |
| --- | --- | --- |
| `pi-html-v1` | `pi_html` | The page Pi 1.10.0 actually edits, against Chromium behavior and preservation checks |
| `decode-turn-v1` | `decode` | A complete Python utility that passes seeded functional cases in an isolated process |
| `prefill-turn-v1` | `prefill` | A short answer grounded in distant sections of a seeded packet |

Record Pi wall time, visible response interval for decode, and time to first
visible output for prefill. Keep each metric paired with its quality result;
do not pool suites. `html-edit-v1` and the `run` surface remain available for
legacy regression checks.

Every canonical server session makes one short, unrelated streaming chat
request after `/health` and before any timed work. It uses the checkpoint's
sampling policy without a task prompt, tool schema, or conversation history.
The receipts report startup and warmup separately; the canonical startup limit
is the lower of the manifest's limit and 240 seconds, and warmup has a separate
60-second deadline. A failed startup or warmup rejects the run, even when other
sessions solve their tasks.

Strict stats must account for prefill honestly. `prefilled_tokens` plus
`cached_prompt_tokens` must equal `prompt_tokens`; legacy reports without
`cached_prompt_tokens` default it to 0. Warmup, single-turn canonical suites,
and Pi's first turn require zero cached tokens and a full prompt prefill. Pi
continuation turns may report cached tokens only up to the previous turn's
prompt length.

## Layout

- `evaluator.py` - CLI (`official`, `diagnostic`, `qualify`, `replay`).
- `inkwell_eval/tasks.py` - seeded workload selection. Canonical task definitions
  live in `pi_workload.py`, `code_workload.py`, and `text_workloads.py`.
  References and expected results stay in the grader.
- `inkwell_eval/pi_agent.py` - isolated Pi process and trusted HTTP/SSE relay.
- `inkwell_eval/browser_driver.js` - Playwright/CDP browser oracle. Fresh offline
  browser context per viewport/candidate, network requests aborted, assertions in
  a CDP isolated world, real mouse/keyboard input.
- `inkwell_eval/oracle.py` - Python wrapper + task qualification (reference must
  pass, original broken page and empty response must fail).
- `inkwell_eval/protocol.py` - strict HTML artifact parser and black-box
  `run`/`serve` episode drivers with external timing and output/time limits.
- `inkwell_eval/trust.py` - manifest validation, external trust anchor
  verification, hashes, provenance, and explicit certification limits.
- `inkwell_eval/scoring.py` - paired metrics, verdicts, versioned receipt schema.
- `inkwell_eval/runner.py` - alternating-order paired loop and receipt assembly.
- `tests/` - unittest suite, fake production binary fixture, and replay fixtures
  in `tests/replays/`.
- `trust/make_anchor.py` - helper to build an external trust anchor;
  `trust/examples/official_manifest.example.json` is a template only.

## CLI

### Official (manifest + external trust anchor)

```sh
python3 eval/evaluator.py official \
  --manifest /outside/candidate/official_manifest.json \
  --trust-anchor /outside/candidate/anchor.json \
  --baseline-bin /path/to/baseline-inkwell \
  --candidate-bin /path/to/candidate-inkwell \
  --model /path/to/checkpoint \
  --out /path/to/official_receipt.json \
  [--log-dir /path/to/logs] [--candidate-root /home/ash/inkwell]
```

There are no sampling/cell/task override flags in `official`; everything comes
from the manifest. Official mode verifies:

1. Trust anchor pins the exact manifest bytes (`manifest_sha256`) and every
   runtime grader file (`evaluator.py`, `inkwell_eval/**`).
2. Manifest and anchor paths live outside the candidate/evaluated root.
3. Manifest schema: official=true, suite/seed/families/task count, surface, cells,
   sampling (`temperature` must be finite and in `(0, 2]`; never zero), policy
   (quality margin, threshold, qualification/trust required), baseline binary
   sha256, checkpoint sha256.
4. Baseline binary sha256 matches the manifest; checkpoint tree hash matches the
   manifest. Candidate binary sha256 is recorded but not pinned.
5. Oracle qualification: every task's reference solution passes and both null
   responses fail; otherwise evaluation aborts without a receipt.

Filled manifests and anchors must be created and stored outside candidate
control. `python3 eval/trust/make_anchor.py --manifest ... --out ...` creates an
anchor for a filled manifest after code review.

The example manifest runs a pinned calibration split and a fresh split in the
same command. The evaluator draws a private seed for the fresh split at runtime
and uses the resulting tasks for both binaries. Both splits must pass to accept
the candidate. Keep receipts and logs private if they contain calibration seeds
or task artifacts. Calibration-only manifests are supported for setup checks.
For either text suite, change `suite.name` and both splits' `families` to the
matching names above. Set the context, token cap, and timeout for the checkpoint
and cell before pinning the manifest.

### Diagnostic (never an official result)

```sh
python3 eval/evaluator.py diagnostic \
  --baseline-bin ... --candidate-bin ... --model ... \
  --surface serve --families pi_html --task-count 1 --suite-seed 1 \
  --max-tokens 256 --timeout 900 --out /path/to/diagnostic_receipt.json \
  [--log-dir ...] [--label ...]
```

A diagnostic run reuses the checkpoint digest from an earlier run when the path,
inode, size, mtime and ctime of every file are unchanged. The receipt records this
as `provenance.checkpoint.sha256_source: "stat_cache"`. Entries live in
`~/.cache/inkwell-eval/checkpoints`; delete them to force a full hash. Official
runs always hash every byte.

Diagnostic mode has no trust anchor/manifest and permits overrides (including
greedy `--temperature 0`, custom seeds/tasks, `--env KEY=VALUE`). Its receipt has
`kind: "inkwell-eval-diagnostic"`, `official: false`, `status: "diagnostic"`, and
a `DIAGNOSTIC ...` top-level verdict; it can never satisfy official validation.

### Qualify / replay

```sh
python3 eval/evaluator.py qualify --suite-seed 1 --task-count 3 [--out qualify.json]
python3 eval/evaluator.py replay --fixtures-dir eval/tests/replays
```

Exit codes: `0` verdict `ACCEPT` (official or diagnostic), `10` verdict `REJECT`
(receipt is still written for protocol-valid paired runs), `2` usage/trust/
protocol error (no receipt written).

## Production binary interface

`eval/` does not modify the binary; the CLI owner owns integration.

- `run` surface (expected production contract):
  ```
  inkwell run --model PATH --ctx N --effort E [--profile P] [--kv-mode M] \
    --prompt-file FILE --max-tokens N --seed S --strict-eval --no-stats [--stop X ...]
  ```
  The prompt file is the only task input; stdout is the assistant response
  artifact and must be a complete HTML document (`<!DOCTYPE html>` ...
  `</html>`). Strict mode emits versioned JSON provenance and generation stats
  on stderr, including optional `cached_prompt_tokens` in the `schema: 1` stats
  record. The evaluator verifies the reported contract, but measures time and
  grades the HTML independently.
- `serve` surface:
  ```
  inkwell serve --model PATH --host 127.0.0.1 --port 0 --ctx N --effort E \
    [--profile P] [--kv-mode M] --strict-eval
  ```
  The official harness connects through a Unix socket to a private network
  namespace, waits for `/health` 200, and sends streaming
  `POST /v1/chat/completions` requests (`stream: true`,
  `stream_options.include_usage: true`, and `seed`). For both surfaces,
  generation leaves sampling filters to the checkpoint-backed defaults and
  checks the resolved values and sources against the manifest.
  A checkpoint field that is absent can use a known engine default only if the
  manifest pins that value; the receipt distinguishes it from a checkpoint value.
  First visible content delta, first reasoning delta, finish reason,
  usage (cross-checked against stderr stats, still untrusted), and `[DONE]` are recorded. Server startup is
  measured separately from episode latency.

On the official runner, the sandbox mounts NVIDIA driver module metadata
read-only. It also mounts only the CUDA 12 runtime library if found under the
runner's `INKWELL_CUDA_HOME`, `CUDA_HOME`, standard toolkit paths, or the CUDA
build's default toolkit directory. For another layout, set the trusted
runner's `INKWELL_EVAL_CUDART` to the absolute path of `libcudart.so.12`.
Usage agreement checks wire consistency, not an independent token recount.
The receipt records prefill/decode milliseconds and the configured draft limit.
The draft limit is not an MTP acceptance measurement.

Strict artifact protocol: the response text (stdout or concatenated SSE
`content`) must, after trimming whitespace, start with `<!DOCTYPE html>`, end
with `</html>`, contain exactly one doctype, and fit `max_output_bytes`.
Markdown fences, commentary, empty/incomplete responses, timeouts, non-zero
exits, HTTP errors, and malformed streams are explicit errors.

## Scoring

For each cell, baseline and candidate run on the same generated tasks and
derived seeds with alternating order (per task for `run`; per session round for
`serve`, where servers are started/stopped per round so baseline and candidate
never need to fit in memory together).

- Primary serial metric: `cost_per_solved_ms = sum(elapsed_ms including failures
  and timeouts) / resolved_tasks`; undefined (`null`) when zero tasks resolve.
  Resolution requires a complete artifact that passes its trusted oracle.
- Quality is compared first: fewer resolutions than baseline beyond
  `policy.quality_margin_tasks` (default 0) yields `REJECT (QUALITY_DROP)`;
  speed can never buy quality loss.
- With quality preserved and cost defined: cost change beyond
  `policy.speedup_threshold_pct` yields `ACCEPT (SPEEDUP)` / `REJECT (REGRESSION)`;
  within threshold yields `ACCEPT (NEUTRAL)`. Multiple cells: any reject rejects
  overall; overall speedup requires every cell to be a speedup.
- For canonical text, use the worse of adjusted cost change and the change
  in median focused time on jointly solved tasks. Decode uses first to last
  visible text; a buffered single visible event has no measurable interval.
  Prefill uses request start to first non-whitespace visible text. Pi uses
  external wall time for the whole agent turn, excluding server startup and
  Chromium grading. Pi also records external request-local timings for
  visible text on each upstream turn; tool-only turns have no visible-text
  TTFT or decode interval. Effective rates using reported token counts and
  external clocks are descriptive, not independently counted tokens or
  trusted kernel timings.
- Receipts report resolved counts, cost per solved, p50/p95 when sample
  permits, TTFT visible/reasoning, finish reasons, errors by category, output
  bytes/hashes, candidate-reported usage/stats (marked untrusted), session
  startup times, provenance, qualification results, and per-episode artifacts
  when `--log-dir` is given.

## Oracle and isolation

Decode executes generated Python in a network-isolated subprocess. The
trusted evaluator compares its results against seeded functional cases,
including malformed input and edge cases. An empty answer, stub, or runnable
but incorrect implementation cannot qualify. There is no word or line target.
Receipts for the previous decode briefing are not comparable to this workload.
Prefill checks the requested labels and grounded IDs, not the answer's length.

Tasks are generated from `suite_seed` + index and never put the reference or
oracle spec in the model prompt. Each task is qualified before scoring:
reference must pass every check across desktop (1280x800) and mobile (480x900)
viewports; the untouched broken page and empty response must fail. Checks cover
DOM state, real click/keyboard interactions (Escape, Tab order, Enter/Space,
Arrow/Home/End), accessible attributes (`aria-expanded`, `aria-invalid`,
`aria-describedby`, live regions), empty state, exact count/status text, layout
preservation of untouched elements (text/tag/geometry tolerance), and no
horizontal overflow.

Browser isolation: fresh headless Chromium context per candidate/viewport,
`offline: true`, all requests routed and aborted, service workers blocked, no
Node/file access exposed to page scripts. Assertions execute in a CDP isolated
world, so page-level prototype monkey-patching cannot alter oracle helpers;
interactions are sent as real Playwright input.

## What cannot yet be certified

Official receipts embed an explicit `certification.not_certified` list:

- Build provenance of a binary (source commit/toolchain/flags) beyond its file
  hash.
- A candidate can report false runtime provenance. Run only maintainer-built
  release artifacts and keep the resulting receipt bytes under maintainer control.
- Integrity of the anchor, Python/Node/Playwright runtime, OS, or host.
- Host integrity. The official candidate runs in Linux namespaces with no host
  networking and sees mounted read-only system dependencies, the binary, the
  checkpoint and its own temporary workspace. It does not receive the grader,
  the baseline or the manifest. The host, GPU stack and mounts remain trusted.
- Task secrecy if the maintainer exposes protected seeds, grader files or logs.
- Browser-engine vulnerabilities or host-level compromise.
- GPU execution correctness, kernel math, and hardware identity beyond advisory
  reporting.
- Independent attestation of wall-clock timing (scheduler/thermal/background
  noise remain); candidate-reported usage/stats are never trusted.

## Tests

```sh
python3 -B eval/tests/run_parallel.py   # same tests as: python3 -B -m unittest discover -s eval/tests -v
python3 eval/evaluator.py replay --fixtures-dir eval/tests/replays
python3 eval/evaluator.py qualify --suite-seed 1 --task-count 3
```

Requirements: Python 3.10+ stdlib; Node.js + Playwright module (default lookup
`/usr/lib/node_modules/@playwright/cli/node_modules/playwright`, override with
`PLAYWRIGHT_MODULE`) and Chromium headless shell in the Playwright cache; `node`
via `PATH` or `INKWELL_EVAL_NODE`. The Pi integration tests also require
trusted Pi 1.10.0 at `/usr/bin/pi`, bubblewrap with user namespaces, and `socat`.
CI checks the digest of the upstream release archive before installing Pi.
No CUDA or engine build is needed: tests use fake servers, never real weights.
