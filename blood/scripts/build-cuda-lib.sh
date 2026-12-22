#!/usr/bin/env bash
# Stage libinkwell_cuda.a + libcudart.so into blood/cuda/lib so the Blood
# package can link the real CUDA kernels from a relative lib_dirs entry.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BLOOD_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="$BLOOD_DIR/cuda/lib"
CUDA_HOME="${INKWELL_BLOOD_CUDA_HOME:-${CUDA_HOME:-/home/ash/lfm-gtx1060-bench/cuda-12.6}}"
REPO_DIR="$(cd "$BLOOD_DIR/.." && pwd)"

mkdir -p "$OUT_DIR"

candidates=()
if [[ -n "${INKWELL_BLOOD_CUDA_ARCHIVE:-}" ]]; then
  candidates+=("${INKWELL_BLOOD_CUDA_ARCHIVE}")
fi
if [[ -n "${CARGO_TARGET_DIR:-}" ]]; then
  candidates+=("$CARGO_TARGET_DIR")
fi
candidates+=("$REPO_DIR/target" "$BLOOD_DIR/../target" "/tmp/inkwell-blood/target-cuda")

archive=""
for base in "${candidates[@]}"; do
  found="$(find "$base" -path '*/build/inkwell-cuda-*/out/libinkwell_cuda.a' -type f -print -quit 2>/dev/null || true)"
  if [[ -n "$found" ]]; then
    archive="$found"
    break
  fi
done
if [[ -z "$archive" ]]; then
  echo "error: libinkwell_cuda.a not found; build inkwell-cuda first (cargo build --release -p inkwell-cuda) or set INKWELL_BLOOD_CUDA_ARCHIVE" >&2
  exit 1
fi
cp -f "$archive" "$OUT_DIR/libinkwell_cuda.a"

cudart=""
# Link libcudart statically: Blood's manifest validator rejects absolute
# rpath ld_flags, and a staged shared libcudart.so would need a runtime search
# path. The driver library (libcuda.so.1) resolves through the system ldconfig.
cudart=""
for d in "$CUDA_HOME/targets/x86_64-linux/lib" "$CUDA_HOME/lib64" "$CUDA_HOME/lib"; do
  if [[ -e "$d/libcudart_static.a" ]]; then
    cudart="$d/libcudart_static.a"
    break
  fi
done
if [[ -z "$cudart" ]]; then
  echo "error: libcudart_static.a not found under CUDA_HOME=$CUDA_HOME" >&2
  exit 1
fi
rm -f "$OUT_DIR/libcudart.so" "$OUT_DIR/libcudart.so.12"
cp -Lf "$cudart" "$OUT_DIR/libcudart.a"

echo "staged $OUT_DIR/libinkwell_cuda.a from $archive"
echo "staged $OUT_DIR/libcudart.a from $cudart"
