#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=bfd} -D warnings"
start=$(date +%s)
stage() { printf '[%ss] %s\n' "$(( $(date +%s) - start ))" "$*"; }

stage "Wait helper fixtures"
sh scripts/test-wait-for.sh

stage "Static CUDA invariants"
python3 scripts/check_no_fast_math.py
python3 scripts/check-module-budget.py
# tests/build_support.rs runs these too, but only where CUDA is installed.
build_tests=$(mktemp)
rustc --edition 2021 --test crates/inkwell-cuda/build.rs -o "$build_tests"
"$build_tests" -q
rm -f "$build_tests"
python3 - <<'PY'
from pathlib import Path
import re

def code(path):
    return re.sub(r'//[^\n]*|/\*.*?\*/', ' ', path.read_text(), flags=re.S)

cuda = Path('crates/inkwell-cuda')
for tree in ('kernels', 'cubin'):
    for path in sorted((cuda / tree).rglob('*')):
        if path.is_file() and re.search(r'\b__expf\s*\(', code(path)):
            raise SystemExit(f'{path}: active __expf call')
qsa = code(cuda / 'kernels/qwen4/qwen4_qsa.cu')
launches = re.findall(r'\bq4_qsa_topk_kernel\s*<<<\s*rows\s*,[^>]*>>>\s*\(([^)]*)\)', qsa)
if not launches or any(args.split(',')[2].strip() != '512' for args in launches):
    raise SystemExit('QSA top-k launch must select exactly 512 pools')
PY
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git diff --check
    if git rev-parse --verify HEAD >/dev/null 2>&1; then git diff --cached --check; fi
fi

set -- inkwell-core inkwell-st inkwell-tokenizer inkwell-sampler inkwell-pager
stage "Locked CPU tests"
# Several crates ship an example named bench.
for package do cargo test --locked -p "$package"; done
cargo test --locked -p inkwell-cli --no-default-features --features server
stage "Deterministic SmartMemory leak tests"
cargo test --locked -p inkwell-engine --no-default-features --lib -- --test-threads=1
stage "Strict CPU Clippy"
for package do cargo clippy --locked -p "$package" --all-targets -- -D warnings; done
cargo clippy --locked -p inkwell-cli --no-default-features --features server --all-targets -- -D warnings
cargo clippy --locked -p inkwell-engine --no-default-features --lib --tests -- -D warnings

stage "Baseline x86-64 ISA"
cargo build --locked -p inkwell-cli --no-default-features --features server
sh scripts/check-baseline-isa.sh "${CARGO_TARGET_DIR:-target}/debug/inkwell"
artifacts=$(mktemp)
trap 'rm -f "$artifacts"' EXIT HUP INT TERM
cargo test --locked -p inkwell-sampler --lib --no-run --message-format=json > "$artifacts"
sampler=$(python3 -c 'import json,sys; print(next(m["executable"] for m in map(json.loads, sys.stdin) if m.get("reason") == "compiler-artifact" and m.get("profile", {}).get("test") and m.get("executable")))' < "$artifacts")
sh scripts/check-baseline-isa.sh "$sampler"

# Last because it is the slowest stage: a compile, test or lint error above
# should not cost a full evaluator run first.
# CI runs the evaluator tests in its own job with the browser and Pi dependencies.
# SKIP_EVAL_TESTS=auto is for local iteration: it skips the suite only when every
# change since origin/master is under crates/ or opt/. The suite never reads
# those. inkwell-cli/ is left out on purpose: it owns the wire format that the
# suite's fake binary copies. Any other path, or any Git error, runs the suite.
eval_unaffected() {
    base=$(git merge-base HEAD origin/master 2>/dev/null) || return 1
    changed=$(git diff --name-only --no-renames "$base" --) || return 1
    untracked=$(git ls-files --others --exclude-standard) || return 1
    printf '%s\n' "$changed" "$untracked" | grep -Evq '^(crates/.*|opt/.*)?$'
    [ $? -eq 1 ] # 1 means no other path; a grep error also runs the suite
}
skip_eval=${SKIP_EVAL_TESTS:-0}
if [ "$skip_eval" = auto ]; then
    skip_eval=0
    if eval_unaffected; then skip_eval=1; fi
fi
if [ "$skip_eval" = 1 ]; then
    stage "Unified evaluator suite (skipped)"
else
    stage "Unified evaluator suite"
    python3 -B eval/tests/run_parallel.py
fi

stage "CPU gate passed"
