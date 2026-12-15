#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=bfd} -D warnings"
start=$(date +%s)
stage() { printf '[%ss] %s\n' "$(( $(date +%s) - start ))" "$*"; }

stage "Static CUDA invariants"
python3 scripts/check_no_fast_math.py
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

stage "Official benchmark guards"
bash -n scripts/official-bench.sh
for temperature in 0 0.0; do
    rc=0
    bash scripts/official-bench.sh --temperature "$temperature" || rc=$?
    if [ "$rc" -ne 2 ]; then
        echo "expected exit 2 for temperature $temperature, got $rc" >&2
        exit 1
    fi
done

set -- -p inkwell-core -p inkwell-st -p inkwell-tokenizer -p inkwell-sampler -p inkwell-pager
stage "Locked CPU tests"
cargo test --locked "$@"
cargo test --locked -p inkwell-cli --no-default-features --features server
stage "Strict CPU Clippy"
cargo clippy --locked "$@" --all-targets -- -D warnings
cargo clippy --locked -p inkwell-cli --no-default-features --features server --all-targets -- -D warnings

stage "Baseline x86-64 ISA"
cargo build --locked -p inkwell-cli --no-default-features --features server
sh scripts/check-baseline-isa.sh "${CARGO_TARGET_DIR:-target}/debug/inkwell"
artifacts=$(mktemp)
trap 'rm -f "$artifacts"' EXIT HUP INT TERM
cargo test --locked -p inkwell-sampler --lib --no-run --message-format=json > "$artifacts"
sampler=$(python3 -c 'import json,sys; print(next(m["executable"] for m in map(json.loads, sys.stdin) if m.get("reason") == "compiler-artifact" and m.get("profile", {}).get("test") and m.get("executable")))' < "$artifacts")
sh scripts/check-baseline-isa.sh "$sampler"
stage "CPU gate passed"
