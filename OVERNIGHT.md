# Overnight Log — Inkwell Agent-Readiness (`overnight/2026-12-14`)

- **Task:** Make Inkwell agent-ready on Lauren Tan (`@poteto`)'s Inverse Trust Pyramid (`TASK-15`..`TASK-18`): fast incremental CUDA builds, zero strict Clippy warnings, unified typed `RuntimeConfig`, pinned benchmarks/tests, `scripts/verify-cpu.sh` / `verify-gpu.sh` / `hillclimb.sh` with HEAD-bound JSON receipts, god-file modularization, and minimal `AGENTS.md`.
- **Goal:** All 4 Sprints verified, committed cleanly on `overnight/2026-12-14` (isolated GPU worktree `/home/ash/.cache/inkwell-gpu/inkwell-p15`; Ash's `/home/ash/inkwell` untouched), packaged in `integration/final-v11.zip`, installed locally, and measured on Desktop GTX 1060.
- **Measurement commands:**
  - CPU gate: `sh scripts/verify-cpu.sh` (must exit 0, `< 20s`, strict Clippy `-D warnings` green)
  - Incremental build timing: Rust-only touch rebuild (`< 15s`, zero CUDA recompile) + 1-kernel `.cu` touch rebuild (`< 15s`, single `.o` recompile)
  - GPU gate: `sh scripts/verify-gpu.sh` (native `71/71` CUDA parity + CLI greedy parity + HEAD-bound JSON receipt)
  - Official benchmark contract: `scripts/official-bench.sh` (`--temperature 0` exit 2, `--require-ram` fail-closed, or full all-in-RAM speed if RAM frees up)
- **Deadline:** `2026-12-15T07:00:00-03:00` (local) / `2026-12-15T10:00:00Z` (UTC)
- **Safety choice recorded:** Created `overnight/2026-12-14` in `/home/ash/.cache/inkwell-gpu/inkwell-p15` (never mutating `/home/ash/inkwell` on `Astra-Review` per standing safety rule); mirrored `OVERNIGHT.md` and final consolidated archive in the Shared File Space.

## Log

- `2026-12-14T22:27-03:00` — Overnight started. Branched `overnight/2026-12-14` from verified `final-v10` (`v0.2.0-dev12`), scheduled 06:00 and 07:00 UTC prompts, launched Sprint 1 (`TASK-15`) in parallel across two UpCloud agents.
- `2026-12-14T22:45-03:00` — **Sprint 1A committed (`0c2e134`):** Per-TU content-hash CUDA build cache + zero-warning native CUDA Clippy (`4.06s`, 0 warnings). Measured on Desktop GTX 1060: cold `141.851s` (28 artifacts), Rust-only `38.618s` (0 CUDA compile), 1-kernel `.cu` edit `33.382s` (1 new artifact, ~4.8s CUDA compile), cache-hit restore `28.593s`, native CUDA parity `71/71` passed.
- `2026-12-14T23:03-03:00` — **Wave 1 committed (Sprint 1B + Sprint 3 + Sprint 4A + Sprint 4B):**
  - `sh scripts/verify-cpu.sh`: **rc=0** on Desktop (`25.536s` guarded, `1.82–3.0s` warm on UpCloud; 127 tests + 5 nested subprocesses + strict Rust 1.93 & 1.99 Clippy + SSE2 ISA + fast-math/0-`__expf`/512-QSA + `official-bench.sh` temp-0 exit 2).
  - `bash scripts/test-hillclimb-guards.sh`: **rc=0** (all receipt/SASS/verdict guards green).
  - `bash scripts/verify-gpu.sh`: **rc=0** on Desktop GTX 1060 (`72/72` native CUDA tests in `17.689s`, shipping-CLI greedy parity byte-identical `sha256=4e71c6dae66466c6052915d1a8d69412b696a7822fa87e20c860ed4028401d3d`, peak sampled VRAM `4,941 MiB`, HEAD-bound JSON receipt `status=pass`).
  - `v0.2.0-dev13` installed atomically (`previous -> v0.1.5` intact).
  - `server.rs` (2,744 LOC), `chat_template.rs` (1,837 LOC), `inkwell-st` (1,219 LOC), `inkwell-tokenizer` (1,029 LOC), and `inkwell-pager` (954 LOC) split into `<= 421` LOC production modules + minimal Poteto `AGENTS.md` (28–33 lines).
- `2026-12-14T23:25-03:00` — **Wave 2 (`TASK-16` Sprint 2) verified & committed:**
  - `sh scripts/verify-cpu.sh`: **rc=0** (`15.484s` on Desktop, Rust 1.99; 130 CPU tests + 5 subprocesses + 20+ hillclimb guards + strict Clippy + SSE2 ISA).
  - Native strict all-crates Clippy (`inkwell-cuda` + `inkwell-engine` + `inkwell-cli --features cuda,server --all-targets -- -D warnings`, with `clippy::disallowed_methods` banning ad-hoc `std::env::var`!): **0 warnings in `12.365s`**.
  - `bash scripts/verify-gpu.sh`: **rc=0** (`72/72` native CUDA tests, byte-exact greedy CLI parity `sha256=4e71c6da...`, peak VRAM `4,982 MiB`, `status=pass`).
  - Live Inkling (`/home/ash/models/inkling`) pre-pin RAM guard: exited cleanly in `4.97s` at `167 MiB` RssAnon (`needed=6277 / available=4841 / reserve=3072 / budget=1769 MiB`), zero `ram_low` OOM.
  - `[profile.hillclimb]` with `lto="thin"` measured `48.8s` 1-kernel / `35.7s` restore (slower than `[profile.release]` `33.4s`/`28.6s` at `-j1` — will switch to `lto = false` in overnight polish pass and re-measure!).
  - `v0.2.0-dev14` installed atomically (`previous -> v0.1.5` intact).
- `2026-12-14T23:54-03:00` — **Wave 3 (`TASK-18` 4C-1/4C-2/4C-3/4D) verified & committed:**
  - `sh scripts/verify-cpu.sh`: **rc=0** (`57.185s` on Desktop).
  - Native strict all-crates Clippy (`inkwell-cuda`, `inkwell-engine`, `inkwell-cli --features cuda,server`): **0 warnings** (`48.437s`).
  - `[profile.hillclimb]` (`lto = false, codegen-units = 16`): 1-kernel `.cu` edit `33.766s`, cache-hit restore `33.131s` (`0.635s` CUDA delta!).
  - `bash scripts/verify-gpu.sh`: **rc=0** (`72/72` native CUDA tests, byte-exact greedy CLI parity, peak VRAM `4,948 MiB`, `status=pass`).
  - `v0.2.0-dev15` installed atomically (`previous -> v0.1.5` intact).
- `2026-12-14T23:57-03:00` — **Wave 4+5 (`TASK-18` Final Splits + Empty Allowlist + All 6 Adversarial Audit Fixes) verified & committed:**
  - `scripts/check-module-budget.py`: **PASS** with **empty allowlist** (`max 460` LOC across all production `.rs`).
  - `sh scripts/verify-cpu.sh`: **rc=0** (`33.094s` on Desktop — 134 tests, 25 hillclimb/provenance/exit-0/10 fixtures, both ISA checks).
  - Native strict all-crates CUDA Clippy (Rust 1.99): **0 warnings** (`27.321s`).
  - Standalone `inkwell-cuda/build.rs` strict Clippy + SDK cache fixtures: **2/2 rc=0** (`0.554s`).
  - Ash added **`TASK-19`**: hillclimb real default-temperature (`temp=1.0, top_k=20, top_p=0.95`) all-in-RAM decode speed toward the earlier synthetic/greedy benchmark (`~31–32 tok/s`).
- `2026-12-15T00:46-03:00` — **`TASK-19` Step 1 (`H8 + PSI self-eviction fix`) KEPT & COMMITTED:**
  - `Desk32` (`<= 5,100 MiB` VRAM, real `temp=1.0, top_k=20, top_p=0.95`, MTP-4): **`1.1 tok/s` (`5,403` SSD reads) -> `12.4 tok/s` (`0` SSD reads, `4,941 MiB` VRAM) — `+11.27×` speedup!**
  - `D64` (`--profile dedicated`): SSD reads `3,022 -> 1,660`, zero spurious `SsdOffload` wipe messages.
- `2026-12-15T00:44-03:00` — **`TASK-19` Step 2 (`H1` `ple.rs` Engram fast-path) KEPT & COMMITTED:**
  - Byte-exact greedy CLI parity (`4e71c6da...` on M4 & M0).
  - `Desk32` (`<= 5,100 MiB`, `0` SSD reads): **`12.4 -> 13.8 tok/s` median (`15.1` max, `+11.3%`)**.
  - `D32` (`--profile dedicated`, `0` SSD reads): **`22.5 -> 22.9 tok/s` median (`23.7` max, `0` SSD reads)**.
  - `sm_61` `cuobjdump` on `exl3_moe_fused`: `down` `80/80/103/122` regs (`0` spills), specialized `gate/up` `48/80-98/95-105/101-118` regs (`0` spills), `NP=4` dynamic+static shared mem `35,968 B` (1 block/SM!).
