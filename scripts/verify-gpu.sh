#!/usr/bin/env bash
set -euo pipefail

# A synchronous first sample makes missing telemetry a hard failure.
vram_sample() {
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
        awk 'NF != 1 || $1 !~ /^[0-9]+$/ {bad=1} {v=$1} END {if(NR!=1 || bad) exit 1; print v}'
}
# One nvidia-smi samples for the whole run. Starting a new one for every sample
# used CPU next to the workload being checked.
start_monitor() {
    local initial
    initial=$(vram_sample) || return 1
    printf '%s\n' "$initial" > "$1"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits --loop-ms=50 > "$1.loop" 2>&1 &
    monitor=$!
}
stop_monitor() {
    local lost=0
    # The loop never exits by itself, so an early exit means lost telemetry.
    kill "$monitor" 2>/dev/null || lost=1
    wait "$monitor" 2>/dev/null || :
    monitor=
    ((lost == 0)) || return 1
    # Drop a last line that the kill cut short.
    sed -n '$!p' "$1.loop" >> "$1" || return 1
    vram_sample >> "$1" || return 1
    sampled_peak=$(awk '/^[0-9]+$/ {if($1>max) max=$1; next} {bad=1} END {if(bad || !max || NR<3) exit 1; print max}' "$1")
}
[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0
export LC_ALL=C
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
model=/home/ash/models/qwen4-35b-a3b-exl3-v2-12gb
bin=
op=
skip=0
external=0
out=
jobs=1
target=()
while (($#)); do
    case $1 in
        --allow-external-binary) external=1; shift; continue ;;
        --skip-cli-parity) skip=1; shift; continue ;;
        --model|--inkwell-bin|--op|--out|--target-dir|--jobs)
            [[ $# -ge 2 && -n $2 && $2 != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
            case $1 in
                --model) model=$2 ;;
                --inkwell-bin) bin=$2 ;;
                --op) op=$2 ;;
                --out) out=$2 ;;
                --target-dir) target=(--target-dir "$(realpath -m -- "$2")") ;;
                --jobs) jobs=$2 ;;
            esac ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift 2
done
[[ $jobs =~ ^[1-9][0-9]*$ && ( $skip == 0 || -n $op ) ]] ||
    { echo "Use positive --jobs; --skip-cli-parity requires --op" >&2; exit 2; }
[[ -z $op || $op =~ ^[a-zA-Z0-9_:]+$ ]] || { echo "Invalid --op filter" >&2; exit 2; }
model=$(realpath -m -- "$model")
if [[ -z $bin ]]; then
    bin=$HOME/.local/bin/inkwell
    [[ -x $bin ]] || bin=$root/target/release/inkwell
fi
bin=$(realpath -m -- "$bin")
out=${out:+$(realpath -m -- "$out")}
cd "$root"
head=$(git rev-parse HEAD)
out=${out:-/tmp/inkwell-gpu-receipt-${head:0:12}.json}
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
wall=0
parity=not_run
peak=
finish() {
    local rc=$1 reason=$2
    if [[ $rc != 0 ]]; then printf 'GPU verification failed: %s\n' "$reason" >&2; fi
    if ! python3 scripts/parse_receipt.py gpu "$work" --out "$out" --commit "$head" --dirty "$dirty" \
        --op "$op" --wall "$wall" --parity "$parity" --peak "$peak" --reason "$reason"; then
        ((rc != 0)) || rc=1
    fi
    exit "$rc"
}
cuda_lib=
# Do not put this nvcc on PATH. The kernel build script reruns when PATH changes,
# so that rebuilt every CUDA crate here and again in the next normal build.
nvcc=$(command -v nvcc || true)
if [[ -z $nvcc ]]; then
    for d in "${INKWELL_CUDA_HOME:-}" "${CUDA_HOME:-}" /opt/cuda /usr/local/cuda; do
        if [[ -n $d && -x $d/bin/nvcc ]]; then
            nvcc=$d/bin/nvcc
            cuda_lib="$d/targets/x86_64-linux/lib"
            break
        fi
    done
fi
if [[ -z $cuda_lib ]]; then
    if [[ -n $nvcc ]]; then
        candidate="$(dirname "$(dirname "$nvcc")")/targets/x86_64-linux/lib"
        if [[ -d $candidate ]]; then cuda_lib=$candidate; fi
    fi
fi
printf '%s\n' "$bin" > "$work/binary-path"
[[ -f $bin && -x $bin ]] || finish 5 "binary missing or not executable: $bin"
binary_version=$("$bin" --version) || finish 5 "CLI binary version unavailable"
printf '%s\n' "$binary_version" > "$work/binary-version"
binary_digest=$(sha256sum < "$bin") || finish 5 "CLI binary digest unavailable"
printf '%s\n' "${binary_digest%% *}" > "$work/binary-sha256"
if ((external)); then
    echo external > "$work/binary-provenance"
else
    [[ $binary_version =~ ^inkwell\ [^[:space:]]+\ \(${head:0:12}(-dirty)?\)$ ]] ||
        finish 5 "CLI binary commit does not match checkout HEAD"
    echo head_matched > "$work/binary-provenance"
fi
[[ -n $nvcc ]] || finish 3 "missing nvcc"
for tool in nvidia-smi cargo; do
    command -v "$tool" >/dev/null || finish 3 "missing $tool"
done
[[ -d $model && -r $model/config.json ]] || finish 4 "checkpoint missing or unreadable: $model"
cp /proc/meminfo "$work/mem"
"$nvcc" --version > "$work/nvcc" || finish 3 "nvcc --version failed"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits > "$work/gpu-raw" ||
    finish 3 "nvidia-smi GPU query failed"
awk -F, 'NF<3 || $(NF-1)!~/^ *[0-9]+ *$/ || $NF!~/^ *[0-9]+ *$/ {bad=1} END {exit (bad || NR!=1)}' \
    "$work/gpu-raw" || finish 3 "expected exactly one GPU with numeric VRAM telemetry"
mv "$work/gpu-raw" "$work/gpu"
# Thin-LTO links of the test binaries dominated this gate at -j1. The kernels are
# device code that Rust LTO never touches, and the CLI parity run below checks the
# shipped LTO binary. This does not change the profile of any other build.
export CARGO_PROFILE_RELEASE_LTO=off
test_args=(-- --test-threads=1)
[[ -z $op ]] || test_args+=("$op")
TIMEFORMAT=%3R
rc=0
{ time cargo test --locked --release "-j$jobs" -p inkwell-cuda "${target[@]}" "${test_args[@]}" >"$work/cuda" 2>"$work/cuda-stderr"; } 2>"$work/time" || rc=$?
wall=$(<"$work/time")
cat "$work/cuda-stderr"
cat "$work/cuda"
((rc == 0)) || finish 6 "native CUDA tests failed"
sm_env=()
if [[ -n $cuda_lib ]]; then
    sm_env=(env "LD_LIBRARY_PATH=$cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}")
fi
sm_rc=0
{ time "${sm_env[@]}" cargo test --locked --release "-j$jobs" "${target[@]}" -p inkwell-engine --lib smart_mem:: -- --test-threads=1 >"$work/smart_mem" 2>"$work/smart_mem-stderr"; } 2>"$work/smart_mem-time" || sm_rc=$?
cat "$work/smart_mem-stderr"
cat "$work/smart_mem"
((sm_rc == 0)) || finish 6 "SmartMemory leak tests failed"
kv_rc=0
{ time "${sm_env[@]}" cargo test --locked --release "-j$jobs" "${target[@]}" -p inkwell-engine --lib qwen4::kv_ram::backing::host_backing_mincore_tracks_commit_release_and_repeated_cycles -- --exact --test-threads=1 >"$work/kv_backing" 2>"$work/kv_backing-stderr"; } 2>"$work/kv_backing-time" || kv_rc=$?
cat "$work/kv_backing-stderr"
cat "$work/kv_backing"
((kv_rc == 0)) || finish 6 "host KV backing leak test failed"
lfu_rc=0
{ time "${sm_env[@]}" cargo test --locked --release "-j$jobs" "${target[@]}" -p inkwell-engine --lib inkling::tests::decay_lfu_in_zeroes_only_counters_and_leaves_tags_and_rings -- --exact --ignored --test-threads=1 >"$work/lfu_decay" 2>"$work/lfu_decay-stderr"; } 2>"$work/lfu_decay-time" || lfu_rc=$?
cat "$work/lfu_decay-stderr"
cat "$work/lfu_decay"
((lfu_rc == 0)) || finish 6 "LFU decay boundary test failed"
if ((skip)); then
    parity=skipped
else
    parity=failed
    echo "Greedy CLI parity only, not a speed benchmark."
    start_monitor "$work/peak" || finish 3 "VRAM sampling unavailable"
    for m in 4 0; do
        if ! INKWELL_MTP_DRAFTS=$m "$bin" run --model "$model" --temperature 0 --ctx 4096 \
            --max-tokens 24 "The capital of France is" >"$work/out-$m" 2>"$work/err-$m"; then
            cat "$work/err-$m" >&2
            finish 7 "CLI parity arm M=$m failed"
        fi
    done
    stop_monitor "$work/peak" || finish 3 "incomplete VRAM samples"
    peak=$sampled_peak
    if grep -Eq '^[[:space:]]*q4c:' "$work"/{out,err}-{4,0}; then
        finish 7 "unexpected q4c diagnostics"
    fi
    [[ -s $work/out-4 ]] && cmp -s "$work/out-4" "$work/out-0" || finish 7 "parity stdout differs or is empty"
    ((peak <= 5200)) || finish 7 "peak sampled VRAM exceeds 5200 MiB"
    sha256sum "$work/out-4" | awk '{print $1}' > "$work/hash"
    parity=passed
fi
[[ $(git rev-parse HEAD) == "$head" ]] &&
    git status --porcelain | cmp -s "$work/git-status" - || finish 8 "Git identity changed during verification"
finish 0 ok
