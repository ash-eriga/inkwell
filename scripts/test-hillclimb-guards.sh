#!/usr/bin/env bash
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
rc=0
bash "$scripts/hillclimb.sh" --record-baseline "$work/baseline.json" --fast-link >"$work/fast-link" 2>&1 || rc=$?
[[ $rc == 2 && ! -e $work/baseline.json ]]
grep -Fq -- '--record-baseline cannot be combined with --fast-link' "$work/fast-link"
echo "PASS fast-link rejects baseline recording"
for s in verify-gpu hillclimb test-hillclimb-guards; do bash -n "$scripts/$s.sh"; done
PYTHONPYCACHEPREFIX="$work/cache" python3 -m py_compile "$scripts/parse_receipt.py"
python3 -B - "$scripts" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from parse_receipt import bench, resources, resource_diff, compare

source = """bench qwen4: 128 prompt tokens, 1 warmup + 2 passes of <= 128 tokens | temp=0.7 top_k=40 top_p=0.95 min_p=0.05 seed=Some(42) | mtp=4 graphs=on kv=nvfp4_ram ram=256/256 (all)
  warmup 0: 999.0 tok/s decode | 999.0 tok/s prefill
  pass 0: 128 tok out | 40.0 tok/s decode | 220.0 tok/s prefill | length
  pass 1: 128 tok out | 41.0 tok/s decode | 230.0 tok/s prefill | length
prefill 225.0 tok/s | decode min 40.0 / median 41.0 / max 41.0 tok/s over 2 passes
"""
parsed = bench(source)
assert parsed["prefill"] == 225 and parsed["decode_median"] == 41 and parsed["temp"] == 0.7
for broken in (source + source, source.replace("pass 1:", "pass 0:"), source.replace("median 41", "median 42")):
    try:
        bench(broken)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid benchmark accepted")
print("PASS benchmark format, warmup exclusion, malformed evidence")
dump = """Fatbin elf code:
arch = sm_61
identifier = qsa.cu
Resource usage:
 Function qsa:
  REG:32 STACK:16 SHARED:64 LOCAL:8 CONSTANT[0]:320 SPILL_LOAD:4
"""
a = resources(dump)
b = resources(dump.replace("REG:32", "REG:36").replace("SPILL_LOAD:4", "SPILL_LOAD:0"))
diff = resource_diff(b, a)["sm_61/qsa.cu/qsa"]
assert diff == {"registers": 4, "smem_bytes": 0, "stack_bytes": 0, "local_bytes": 0, "spill_load_bytes": -4}
print("PASS CUDA resource parsing and signed diff")
base = dict(parsed, schema_version=1, kind="frozen-baseline", dirty=False, status="pass",
            vram_cap_mib=5200, peak_vram_mib=5100, ram_mode="all-in-ram", ctx=65536,
            checkpoint="/models/qwen4", gpu_name="GTX 1060", gpu_total_mib=6144,
            verification={"status": "pass", "cli_parity": "passed"})
for changes, verdict in [
    ({"decode_median": 43}, "ACCEPT (SPEEDUP)"),
    ({"decode_median": 41 * 1.02}, "ACCEPT (NEUTRAL)"),
    ({"decode_median": 44, "prefill": 200}, "REJECT (REGRESSION)"),
    ({"peak_vram_mib": 5201}, "REJECT (VRAM_CAP)"),
    ({"temp": 0.8}, "REJECT (CONTRACT_MISMATCH: temp)"),
    ({"mtp": 0}, "REJECT (CONTRACT_MISMATCH: mtp)"),
    ({"ram_mode": "desktop-offload"}, "REJECT (CONTRACT_MISMATCH: ram_mode)"),
    ({"ram_resident": 255}, "REJECT (RAM_RESIDENCY)"),
    ({"verification": {"status": "fail"}}, "REJECT (PARITY_FAIL)"),
    ({"verification": {"status": "pass", "cli_parity": "skipped"}}, "REJECT (PARITY_FAIL)"),
]:
    assert compare(dict(base, **changes), base, 5200, 2.0)[0] == verdict, verdict
    print("PASS " + verdict)
PY
mkdir -p "$work/repo/scripts" "$work/bin" "$work/model"
cp "$scripts"/{verify-gpu.sh,parse_receipt.py} "$work/repo/scripts/"
git -C "$work/repo" init -q
# Construct a fixture HEAD without relying on a local Git identity.
tree=$(git -C "$work/repo" mktree </dev/null)
head=$(printf 'tree %s\nauthor Fixture <fixture@example.invalid> 1 +0000\ncommitter Fixture <fixture@example.invalid> 1 +0000\n\nFixture\n' "$tree" |
    git -C "$work/repo" hash-object -t commit -w --stdin)
git -C "$work/repo" update-ref HEAD "$head"
for tool in bash git realpath mktemp python3 rm awk cp mv cat dirname; do
    ln -s "$(command -v "$tool")" "$work/bin/$tool"
done
verify="$work/repo/scripts/verify-gpu.sh"
run_fail() {
    local want=$1 message=$2 rc=0
    PATH="$work/bin" bash "$verify" --out "$work/gpu.json" --model "$work/model" \
        --inkwell-bin "$work/missing" > "$work/log" 2>&1 || rc=$?
    [[ $rc == "$want" ]] || { cat "$work/log"; return 1; }
    python3 - "$work/gpu.json" "$head" "$message" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r["commit"] == sys.argv[2] and r["dirty"] is True
assert r["status"] == "fail" and r["reason"].startswith(sys.argv[3])
assert r["cli_parity"] == "not_run" and r["cuda_tests"]["passed"] == 0
print(f"PASS HEAD-bound failure receipt: {sys.argv[3]}")
PY
}
run_fail 3 "missing nvcc"
for tool in nvcc nvidia-smi cargo; do
    printf '#!/bin/bash\nexit 0\n' > "$work/bin/$tool"
    chmod +x "$work/bin/$tool"
done
run_fail 4 "checkpoint missing"
touch "$work/model/config.json"
run_fail 5 "binary missing"
printf '#!/bin/bash\nexit 0\n' > "$work/missing"
chmod +x "$work/missing"
run_fail 3 "expected exactly one GPU"
printf '#!/bin/bash\nprintf "GTX 1060, 6144, 6000\\n"\n' > "$work/bin/nvidia-smi"
printf '#!/bin/bash\nprintf "test result: ok. 3 passed; 0 failed; 1 ignored; 9 filtered out; finished in 0.02s\\n"\n' > "$work/bin/cargo"
ln -s "$(command -v cmp)" "$work/bin/cmp"
PATH="$work/bin" bash "$verify" --out "$work/gpu.json" --model "$work/model" \
    --inkwell-bin "$work/missing" --op qsa --skip-cli-parity
python3 - "$work/gpu.json" "$head" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r["commit"] == sys.argv[2] and r["status"] == "pass"
assert r["cli_parity"] == "skipped" and r["peak_vram_mib"] is None
assert r["cuda_tests"]["passed"] == 3 and r["cuda_tests"]["ignored"] == 1
print("PASS targeted receipt records parity skipped, never passed")
PY

for tool in sleep grep sha256sum; do
    ln -s "$(command -v "$tool")" "$work/bin/$tool"
done
cat > "$work/bin/nvidia-smi" <<'SH'
#!/bin/bash
case "$1" in
    --query-gpu=memory.used) echo 5100 ;;
    *) echo "GTX 1060, 6144, 6000" ;;
esac
SH
cat > "$work/missing" <<'SH'
#!/bin/bash
[[ $1 == run && $* == *"--temperature 0"* ]] || exit 2
sleep 0.2
echo Paris
if [[ ${DIVERGE:-0} == 1 && $INKWELL_MTP_DRAFTS == 0 ]]; then echo divergent; fi
SH
PATH="$work/bin" bash "$verify" --out "$work/gpu.json" --model "$work/model" \
    --inkwell-bin "$work/missing"
python3 - "$work/gpu.json" <<'PY'
import hashlib, json, sys
r = json.load(open(sys.argv[1]))
assert r["status"] == "pass" and r["cli_parity"] == "passed"
assert r["peak_vram_mib"] == 5100
assert r["parity_stdout_sha256"] == hashlib.sha256(b"Paris\n").hexdigest()
print("PASS identical greedy stdout hash and sampled VRAM")
PY
rc=0
DIVERGE=1 PATH="$work/bin" bash "$verify" --out "$work/gpu.json" --model "$work/model" \
    --inkwell-bin "$work/missing" || rc=$?
[[ $rc == 7 ]]
python3 - "$work/gpu.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r["status"] == "fail" and r["cli_parity"] == "failed"
assert "stdout differs" in r["reason"]
print("PASS divergent greedy stdout rejects")
PY
