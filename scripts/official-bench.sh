#!/usr/bin/env bash
set -euo pipefail
args=(--passes 5 --warmup 1 --max-tokens 128 --seed 42)
ab=0
offload=0
synthetic=0
cyclic=0
while (($#)); do
    case "$1" in
        --ab) ab=1; shift ;;
        --desktop-offload) offload=1; shift ;;
        --synthetic-encode-parity) synthetic=1; shift ;;
        --prompt-tokens)
            (($# >= 2)) || { echo "Missing value for $1" >&2; exit 2; }
            cyclic=1; args+=("$1" "$2"); shift 2 ;;
        --model|--ctx|--prompt-len|--prompt-file|--passes|--warmup|--max-tokens|--seed)
            (($# >= 2)) || { echo "Missing value for $1" >&2; exit 2; }
            args+=("$1" "$2"); shift 2 ;;
        *) echo "Unsupported official benchmark option: $1 (sampling overrides are prohibited)" >&2; exit 2 ;;
    esac
done
if (( cyclic != synthetic )); then
    echo "Use --prompt-tokens and --synthetic-encode-parity together" >&2
    exit 2
fi
if ((synthetic)); then printf '%s\n' 'SYNTHETIC CYCLIC ENCODE PARITY / NOT AN OFFICIAL SPEED RESULT'; fi
if ((offload && ab)); then echo "--ab requires full RAM residency" >&2; exit 2; fi
bin=${INKWELL_BIN:-$HOME/.local/bin/inkwell}
if [[ -z ${INKWELL_BIN:-} && ! -x $bin ]]; then bin=./target/release/inkwell; fi
memory() { awk '/^MemAvailable:/ {print $2 " KiB"}' /proc/meminfo; }
"$bin" --version
printf 'MemAvailable before: %s\n' "$(memory)"
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi
if ((offload)); then
    printf '%s\n' 'DESKTOP-OFFLOAD / NON-RAM'
    "$bin" bench --profile desktop "${args[@]}"
else
    run() {
        local output header
        output=$(INKWELL_MTP_DRAFTS="$1" "$bin" bench --profile dedicated --require-ram "${args[@]}") || return $?
        printf '%s\n' "$output"
        header=$(printf '%s\n' "$output" | awk '/^bench /{print; n++} END {if(n!=1) exit 2}') || return 2
        [[ $header =~ temp=([^[:space:]]+) ]] || return 2
        awk -v t="${BASH_REMATCH[1]}" 'BEGIN { exit !(t+0>0) }' || return 2
        [[ $header =~ ram=([0-9]+)/([0-9]+) ]] || return 2
        (( BASH_REMATCH[2] > 0 && BASH_REMATCH[1] == BASH_REMATCH[2] )) || return 2
        grep -Eq '^prefill .* \| ssd_reads=0$' <<< "$output" || return 2
        if ((ab)); then [[ " $header " == *" mtp=$1 "* ]] || return 2; fi
    }
    run 4
    if ((ab)); then run 0; fi
fi
printf 'MemAvailable after: %s\n' "$(memory)"
