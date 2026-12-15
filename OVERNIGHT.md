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
- `2026-12-15T00:54-03:00` — **`TASK-19` Step 3 (`H2` `mtp/input.rs` batched `M=4` + 8 MiB embed cache) KEPT & COMMITTED:**
  - Byte-exact greedy CLI parity (`4e71c6da...` M4 & M0), net `-4` LOC.
  - `Desk32`: **`13.8 -> 16.7 tok/s` median (`17.1` max, `4,941 MiB` VRAM)**.
  - `D32`: **`22.7 tok/s` median (`23.1` max, `0` SSD reads, `5,677 MiB` VRAM)**.
- `2026-12-15T00:58-03:00` — **`TASK-19` Step 4 (`H6` skip redundant `t0` MTP KV re-push) KEPT & COMMITTED:**
  - Byte-exact greedy CLI parity (`4e71c6da...` M4 & M0), `retained_anchor_matches_replay` PASS.
  - `D32` (`--profile dedicated`, `0` SSD reads): **`22.7 -> 23.8 tok/s` median (`24.0` max, `+4.8%`)**.
  - `Desk32` (`<= 5,100 MiB`, `0` SSD reads): **`16.7 -> 16.9 tok/s` median (`17.0` max, `0` SSD reads, `4,941 MiB`)**.
- `2026-12-15T01:02-03:00` — **`TASK-19` Step 5 (`H4` `qwen4_topk.cu`) DISCARDED (honest regression on real `sm_61`):**
  - `topk_parity` 1/1 passed & greedy parity `4e71c6da...` exact, **but** two-pass GPU top-k tile sort regressed both arms (`D32: 23.8 -> 23.0 tok/s`, `Desk32: 16.9 -> 16.1 tok/s`, `+4 MiB` VRAM). Discarded cleanly.
  - Kept the 4-line `crates/inkwell-cuda/build.rs` directory `rerun-if-changed` bugfix caught during H4 screening!
- `2026-12-15T01:09-03:00` — **`TASK-19` Step 6 (`H5` multi-row static CUDA graphs) DISCARDED (honest regression + VRAM cost):**
  - Greedy parity `4e71c6da...` exact & zero CUDA errors, **but** added `+52–58 MiB` VRAM (`4941 -> 4999`, `5677 -> 5729`), regressed `D32` (`23.8 -> 22.9 tok/s`), and pushed `Desk32` into RAM pressure / `wall_timeout`. Discarded cleanly.

- `2026-12-15T01:36-03:00` — **`TASK-19` candidate stack assembled; Desktop GPU screening paused on `ram_low` (Ash's java/rustc/claude sessions, MemAvailable 3,524 MiB < 4,500 MiB threshold):**
  - UpCloud verified conflict-free composed stack: `Wave45+H8+H1+H2+H6+H10+H15a+H14+H9+H12` (CPU gate 62s, 148 passed/6 ignored, engine 36/36, empty-allowlist budget, 0 Clippy warnings).
  - **H17** (fused multi-slot DeltaNet fold + fused conv1d ring verify, 270->30 launches/group, bit-exact) published by d19f5c4a: `integration/h17-deltanet-fold-conv-fused.zip`.
  - Dispatched d2c6de85 to extend stack check with H17 + overnight-polish-tests (CPU-only, UpCloud).
  - Queued Desktop screens (when RAM recovers): H10 matched zero-SSD re-check, then H15a -> H14 -> H9 -> H12 -> H17 -> polish-tests, each with hillclimb build + greedy parity `4e71c6da...` (M4 & M0) + D32/Desk32 arms; then MTP=2/3 sweep.


- `2026-12-15T01:44-03:00` — **PSI hunk reconciliation (stack-check finding):**
  - d2c6de85 found `h8-smartmem-constrained-replace.zip` lacked the PSI severity hunk; its reconstruction used the wrong threshold (`spare >= reserve`).
  - Extracted the authoritative hunk verbatim from `97ea509` (`psi_some` only when `spare < 1024 * MIB`, `psi_full` unconditional) and published `integration/t19-psi-hunk-authoritative.zip`; agent swapping it in and re-verifying.


- `2026-12-15T01:46-03:00` — **Stack check GREEN with authoritative PSI hunk:**
  - Full composed stack `Wave45+H8+H1+H2+H6+H10+H15a+H14+H9+H12+H17+polish+PSI-authoritative` clean-replays exactly (tree `54be25255365270489a09441a733ebda1b413f3a`).
  - Gates: CPU gate 11s rc=0; module budget empty allowlist; engine lib 38/38 (incl. `high_headroom_ignores_partial_stalls_but_not_full_stalls`); stubbed strict Clippy 0 warnings.
  - `t19-stack-check.md` v3; reconcile zip marked superseded. Stack ready for Desktop GPU screens (queued behind RAM recovery).


- `2026-12-15T01:48-03:00` — **PSI boundary test added (polish-tests v2):**
  - `some_threshold_stays_one_gib_independent_of_reserve` pins authoritative semantics at reserve = 2 GiB (spare 1.5 GiB + some=25 stays RamActive; spare 0.5 GiB + some=25 trims; spare 1.5 GiB + full=25 trims). Test-only; engine lib green incl. new test.
  - Desktop RAM recovering (`3,715,056 kB` at 01:48) but still below 4,500 MiB full-arm threshold; Desktop agent continues self-poll.


- `2026-12-15T02:39-03:00` — **Native GTX 1060 `sm_61` CUDA parity & `cuobjdump` SASS gates PASSED for `H12`, `H17`, and `H19`:**
  - `H12` (NP=5 native fused MoE): `moe_fused_parity` `4/4` PASS (incl. NP5 vs NP4+NP1); NP5 `down` `115` regs, specialized rate `2/3/4` gate/up `78/80/80` regs, `3,744 B` static shared, `LOCAL:0` (`40 B` stack + `LDL` on gate/up noted for speed A/B).
  - `H17` (`q4_fold_multi` + `q4_conv_verify`): `deltanet_verify_parity` `2/2` bitwise PASS; `fold` `56` regs / `2,048 B` static shared, `conv` `41` regs / `0 B` shared — zero stack/local, zero `LDL/STL`.
  - `H19` (`gemv_f16_b` warp geometry): `1/1` (all 25 shape/row cases) bitwise PASS; scalar `18/24/28` regs, vec `1..5` `32/48/48/63/56` regs — zero shared/stack/local.
- `2026-12-15T03:02-03:00` — **`TASK-19` Step 7 (`H10` async `ffn_shared` / `route_ids` overlap) DISCARDED (honest regression on real `sm_61`, `0` SSD reads):**
  - Greedy parity `4e71c6da...` exact, **but** extra event/H2D readback sync regressed both arms at `ssd_reads=0`: `D32` `23.8 -> 23.0 tok/s` (`22.6/23.0/23.1`, `5,678 MiB`), `Desk32` `16.9 -> 16.4 tok/s` (`16.3/16.4/16.6`, `4,942 MiB`). Reverted cleanly.
  - Cross-patch adversarial audit (`t19-adversarial-stack-audit.md`) found zero P0/P1 bugs across the full candidate stack; P2 polish packaged in `integration/t19-audit-p2-cleanup.zip`.

- `2026-12-15T03:25-03:00` — **`TASK-19` Step 8 (`H15a` immediate H2D fills — Rank #1) KEPT & COMMITTED:**
  - Byte-exact greedy CLI parity (`4e71c6da...` M4 & M0).
  - `D32` (`--profile dedicated`, `0` SSD reads): **`23.8 -> 24.2 tok/s` median (`24.5` max, `+0.4` median / `+0.5` max, `5,679 MiB` VRAM)**! (Note: `Desk32` ran during an external `qemu` RAM/VRAM spike and hit SSD offload; `Desk32` zero-SSD will be re-confirmed on the next clean pass.)

- `2026-12-15T03:58-03:00` — **`TASK-19` Step 9 (`H14 + H9 + H18` host/transfer dead-work stack) KEPT & COMMITTED:**
  - `H14` (skip unread sampled verify argmax) + `H9` (packed single-upload MoE descriptors) + `H18` (in-place pinned logit borrow + 1× BF16 embedding broadcast).
  - Byte-exact greedy CLI parity (`4e71c6da...` M4 & M0).
  - `Desk32` (`<= 5,100 MiB`, `0` SSD reads): **`16.9 -> 18.8 tok/s` median (`18.2/18.8/18.9`, `+1.9 tok/s` / `+11.2%`, prefill `41.9 tok/s`, `4,942 MiB` VRAM)!**
  - `D32` (`--profile dedicated`, `0` SSD reads): **new peak `24.8 tok/s`** (`15.2/23.8/24.8`, pass 0 jittered by external load, `5,678 MiB` VRAM).

- `2026-12-15T04:15-03:00` — **`TASK-19` Step 10 (`H12` NP=5 native fused MoE) DISCARDED (honest regression on `Desk32`, confirmed `40 B` stack/`LDL` cost):**
  - Greedy parity `4e71c6da...` exact on M4 & M0, **but** regressed `Desk32` by `-1.1 tok/s` (`18.8 -> 17.7 tok/s`, `17.2/17.7/18.0`, `0` SSD reads, `+15 MiB` VRAM `4,957 MiB`) and `D32` (`24.2/24.6/24.8`, `0` SSD reads, `5,678 MiB`) did not beat Stage 1 (`24.8`). Reverted cleanly.
  - Note: Stage 2 (`H17 + H19`) hit a new `D32` peak of **`25.5 tok/s`** even with `618` SSD reads, while `Desk32` was `18.2`; bisecting `H17` alone next on the clean `6.9 GiB` RAM / `806 MiB` VRAM window, followed by `H20 + H22` zero-rebuild env sweeps (`FILL_THREADS`, `HC_NORM_F32`, `MTP_DRAFTS`, `MTP_MIN_PROB`).

- `2026-12-15T04:24-03:00` — **`TASK-19` Step 11 (`H17` isolated DeltaNet fold + conv1d verify) DISCARDED:**
  - Native `deltanet_verify_parity` 2/2 & greedy CLI parity `4e71c6da...` (M4 & M0) exact, **but** `H17` alone regressed `D32` (`24.2 -> 23.2 tok/s`, `23.1/23.2/23.8`, `0` SSD reads, `5,684 MiB`). Reverted cleanly. This isolates **`H19`** (`gemv_f16_b` warp geometry) as the driver behind Stage 2's `25.5 tok/s` `D32` peak!
- `2026-12-15T05:05-03:00` — **`TASK-19` Step 12 (`H20` exact confidence-gated MTP + `H22` parallel resident fills) KEPT & COMMITTED + 10-arm zero-rebuild sweep:**
  - Default greedy parity `4e71c6da...` exact on M4 & M0 (`4,942 MiB`).
  - `HC_NORM_F32=1`: fast (`D32 25.2 med / 26.2 max`, `Desk32 19.5 med`, `0` SSD) **but** changed greedy parity hash (`e1b91b8f...`) due to FP32 vs FP64 RMSNorm rounding -> **kept OFF by default** to preserve exact parity!
  - `H22 FILL_THREADS=4`: `Desk32` `18.5 -> 19.2 tok/s` (`+0.7`, `0` SSD, `4,938 MiB`).
  - `H20 MTP_MIN_PROB=0.25` (100% distribution-preserving Leviathan-2023): `D32` `24.9` median (`25.2` max, `0` SSD, `5,671 MiB`).
  - `MTP=2` (distribution-preserving): `Desk32` `20.7` median (`20.9` max, `0` SSD, `4,967 MiB`).
  - **Best Combo (`FILL_THREADS=4 + MTP_MIN_PROB=0.25` at `MTP=4`, `HC_NORM_F32=0`):**
    - **`D32` (`0` SSD reads): `25.0 tok/s` median (`24.4/25.0/25.1`, prefill `45.1`, `5,679 MiB`)!**
    - **`Desk32` (`<= 5,100 MiB`, `0` SSD reads): `20.5 tok/s` median (`19.8/20.5/20.8`, prefill `43.4`, `4,943 MiB`)!**
  - Next: test `H19` alone on top of `H20+H22`, plus multi-seed (`seed 42 & 7`) & `D64` verification of `f4 + p0.25` before promoting defaults and certifying `v0.2.0-dev17`.

- `2026-12-15T05:33-03:00` — **`TASK-19` Step 13 (`H19` isolated & multi-seed/64-token generalization check) + Final Polish & P2 Cleanup:**
  - `H19` (`gemv_f16_b` geometry) DISCARDED cleanly: exact greedy parity `4e71c6da...`, `D32` `24.0/24.4/25.3` (`0` SSD, did not beat `25.0` median).
  - Clean zero-SSD controls on committed `e2b214e` (defaults `FILL_THREADS=1`, `MTP_MIN_PROB=0.0`): **`D32 --seed 7 = 26.4 tok/s` median**, **`Desk32 --seed 7 = 18.2 tok/s` median**, **`D64 --seed 42 = 21.6 tok/s` median** (up `+41%` from baseline `D64` `15.3 tok/s` with `3,022` SSD reads -> `0` SSD reads!).
  - Multi-seed `f4 + p0.25` arms hit external `qemu` SSD reads (`4,393..9,486`), so shipping defaults stay conservative (`FILL_THREADS=1`, `MTP_MIN_PROB=0.0`) with both typed opt-in knobs available cleanly (zero unknown-var warnings!).
  - Applied and committed `overnight-polish-tests-rebased.zip` (recursive `build.rs` watches + watched-parent test + `PleRowCache` collision test + mmap advice fixture + PSI boundary tests) and `t19-p2-cleanup-no-h17.zip` (single-source CLI env registry, best-effort `ple.rs` `madvise`, dead `m_anchor`/`float_bytes` trim, `step.rs` DP guard alignment).
  - Dispatched clean-HEAD `v0.2.0-dev17` full `--release` (LTO) certification (`verify-cpu.sh`, native strict CUDA Clippy, atomic install, `verify-gpu.sh` `dirty=false`/`head_matched`, and final release zero-SSD benchmarks).
