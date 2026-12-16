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
if ((synthetic)); then printf '%s\n' 'SYNTHETIC CYCLIC ENCODE PARITY / NOT AN OFFICIAL SPEED RESULT' >&2; fi
if ((offload && ab)); then echo "--ab requires full RAM residency" >&2; exit 2; fi
printf '%s\n' 'DIAGNOSTIC ONLY: this legacy wrapper does not evaluate task quality.' >&2
parser=$(cd "$(dirname "$0")" && pwd)/parse_receipt.py
bin=${INKWELL_BIN:-$HOME/.local/bin/inkwell}
if [[ -z ${INKWELL_BIN:-} && ! -x $bin ]]; then bin=./target/release/inkwell; fi
memory() { awk '/^MemAvailable:/ {print $2 " KiB"}' /proc/meminfo; }
"$bin" --version
printf 'MemAvailable before: %s\n' "$(memory)"
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi
if ((offload)); then
    printf '%s\n' 'DESKTOP-OFFLOAD / NON-RAM' >&2
    output=$("$bin" bench --profile desktop "${args[@]}") || exit $?
    printf '%s\n' "$output"
    python3 "$parser" diagnostic < <(printf '%s\n' "$output")
else
    run() {
        local output
        output=$(INKWELL_MTP_DRAFTS="$1" "$bin" bench --profile dedicated --require-ram "${args[@]}") || return $?
        printf '%s\n' "$output"
        python3 "$parser" diagnostic --ram --mtp "$1" <<< "$output"
    }
    run 4
    if ((ab)); then run 0; fi
fi
printf 'MemAvailable after: %s\n' "$(memory)"
