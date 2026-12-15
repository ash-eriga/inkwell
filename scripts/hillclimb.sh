#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
source "$(dirname "$0")/verify-gpu.sh"
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
model=/home/ash/models/qwen4-35b-a3b-exl3-v2-12gb
target=${CARGO_TARGET_DIR:-$root/target}
baseline= record= op= prompt= image= out=
ctx=65536 passes=4 warmup=1 tokens=128 seed=42 cap=5200 band=2.0 jobs=1
ram=all-in-ram
profile=release
while (($#)); do
    case $1 in
        --desktop-offload) ram=desktop-offload; shift; continue ;;
        --fast-link) profile=hillclimb; shift; continue ;;
        --baseline|--record-baseline|--op|--model|--ctx|--prompt-len|--passes|--warmup|--max-tokens|--seed|--vram-cap-mib|--noise-band-pct|--cubin|--obj|--target-dir|--jobs|--out)
            [[ $# -ge 2 && -n $2 && $2 != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
            case $1 in
                --baseline) baseline=$2 ;; --record-baseline) record=$2 ;; --op) op=$2 ;;
                --model) model=$2 ;; --ctx) ctx=$2 ;; --prompt-len) prompt=$2 ;;
                --passes) passes=$2 ;; --warmup) warmup=$2 ;; --max-tokens) tokens=$2 ;;
                --seed) seed=$2 ;; --vram-cap-mib) cap=$2 ;; --noise-band-pct) band=$2 ;;
                --cubin|--obj)
                    [[ -z $image ]] || { echo "Specify only one --cubin or --obj" >&2; exit 2; }
                    image=$2 ;;
                --target-dir) target=$2 ;; --jobs) jobs=$2 ;; --out) out=$2 ;;
            esac ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift 2
done
usage_error() { echo "$*" >&2; exit 2; }
[[ -n $baseline && -z $record || -z $baseline && -n $record ]] ||
    usage_error "Specify exactly one --baseline or --record-baseline"
[[ -z $record || $profile == release ]] ||
    usage_error "--record-baseline cannot be combined with --fast-link"
for n in "$ctx" "$passes" "$tokens" "$cap" "$jobs" "${prompt:-1}"; do
    [[ $n =~ ^[1-9][0-9]*$ ]] || usage_error "Expected positive integers"
done
[[ $warmup =~ ^[0-9]+$ && $seed =~ ^[0-9]+$ && $band =~ ^[0-9]+(\.[0-9]+)?$ ]] ||
    usage_error "Invalid warmup, seed, or noise band"
python3 -c 'import math,sys; sys.exit(not math.isfinite(float(sys.argv[1])))' "$band" ||
    usage_error "Noise band must be finite"
[[ -z $op || $op =~ ^[a-zA-Z0-9_:]+$ ]] || usage_error "Invalid --op"
for var in model target baseline record image out; do
    if [[ -n ${!var} ]]; then printf -v "$var" '%s' "$(realpath -m -- "${!var}")"; fi
done
cd "$root"
head=$(git rev-parse HEAD)
out=${out:-/tmp/inkwell-hillclimb-${head:0:12}.json}
[[ $out != "$record" && $out != "$baseline" ]] || usage_error "--out must not overwrite a baseline"
[[ -z $baseline || -r $baseline ]] || usage_error "Baseline not readable: $baseline"
[[ -z $record || ( ! -e $record && $ram == all-in-ram ) ]] ||
    usage_error "Recording requires a new baseline path and an all-in-RAM run"
work=$(mktemp -d)
monitor=
cleanup() {
    if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || :; wait "$monitor" 2>/dev/null || :; fi
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
git status --porcelain > "$work/git-status"
dirty=false
[[ ! -s $work/git-status ]] || dirty=true
build_s=0
bench_peak=0
sass=()
finish() {
    local verdict_rc=0
    local extra=()
    [[ -z $baseline ]] || extra+=(--baseline "$baseline")
    [[ -z $record ]] || extra+=(--record "$record")
    python3 scripts/parse_receipt.py hill --out "$out" --commit "$head" --dirty "$dirty" \
        --reason "$1" --ram-mode "$ram" --checkpoint "$model" --ctx "$ctx" \
        --cap "$cap" --band "$band" --build-s "$build_s" --bench-peak "$bench_peak" \
        --verify "$work/gpu.json" --bench "$work/bench" "${sass[@]}" "${extra[@]}" || verdict_rc=$?
    exit "$verdict_rc"
}
[[ -z $record || $dirty == false ]] || finish BASELINE_REQUIRES_CLEAN_RAM_RUN
for tool in cargo nvcc nvidia-smi; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; finish PARITY_FAIL; }
done
[[ -r $model/config.json ]] || { echo "Checkpoint missing: $model" >&2; finish PARITY_FAIL; }
TIMEFORMAT=%3R
rc=0
{ time CARGO_PROFILE_RELEASE_STRIP=none CARGO_PROFILE_HILLCLIMB_STRIP=none cargo build --locked --profile "$profile" "-j$jobs" \
    -p inkwell-cli --features cuda,server --target-dir "$target" >&2; } 2>"$work/build" || rc=$?
build_s=$(tail -n 1 "$work/build")
cat "$work/build" >&2
((rc == 0)) || finish BUILD
bin=$target/$profile/inkwell
python3 scripts/check_no_fast_math.py || finish FAST_MATH
bash scripts/check-baseline-isa.sh "$bin" || finish BASELINE_ISA
python3 - <<'PYTHON' || finish EXPF
import re
from pathlib import Path
for p in Path("crates/inkwell-cuda").rglob("*"):
    if p.suffix in {".cu", ".cuh", ".h", ".hpp", ".cpp", ".rs", ".cc", ".c"}:
        source = re.sub(r"/\*.*?\*/|//[^\n]*", "", p.read_text(), flags=re.S)
        if re.search(r"\b__expf\s*\(", source):
            raise SystemExit(f"__expf call in {p}")
PYTHON
verify=(--model "$model" --inkwell-bin "$bin" --target-dir "$target" --jobs "$jobs")
if [[ -n $op ]]; then
    scripts/verify-gpu.sh "${verify[@]}" --op "$op" --skip-cli-parity --out "$work/targeted.json" ||
        { mv "$work/targeted.json" "$work/gpu.json" 2>/dev/null || :; finish PARITY_FAIL; }
fi
scripts/verify-gpu.sh "${verify[@]}" --out "$work/gpu.json" || finish PARITY_FAIL
args=(--model "$model" --ctx "$ctx" --passes "$passes" --warmup "$warmup" --max-tokens "$tokens" --seed "$seed")
[[ -z $prompt ]] || args+=(--prompt-len "$prompt")
[[ $ram != desktop-offload ]] || args+=(--desktop-offload)
start_monitor "$work/peak" || finish VRAM_TELEMETRY
rc=0
INKWELL_BIN="$bin" bash scripts/official-bench.sh "${args[@]}" > "$work/bench" 2> "$work/bench-err" || rc=$?
stop_monitor "$work/peak" || finish VRAM_TELEMETRY
bench_peak=$sampled_peak
cat "$work/bench" "$work/bench-err" >&2
((rc == 0)) || finish BENCHMARK
if [[ -n $image ]]; then
    [[ -r $image ]] || finish RESOURCE_ARTIFACT
    if command -v cuobjdump >/dev/null; then
        cuobjdump --dump-resource-usage "$image" > "$work/sass" || finish RESOURCE_DUMP
        sass=(--sass "$work/sass")
    else
        echo "cuobjdump unavailable; kernel resources not recorded" >&2
    fi
fi
[[ $(git rev-parse HEAD) == "$head" ]] &&
    git status --porcelain | cmp -s "$work/git-status" - || finish GIT_IDENTITY_CHANGED
finish ok
