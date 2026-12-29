#!/usr/bin/env python3
"""Quantize the DFly2-QSA Qwen4 drafter to INT4-g128 symmetric dp4a.

Every 2D matrix except the tiny 1x2048 confidence projection is stored as
MSE-clipped symmetric group-128 weights (`q` in [-8, 7], stored as `q + 8` in
interleaved nibbles) plus FP16 per-group scales. Norms, gates, the confidence
projection and its bias stay FP16. There is no draft KV cache in the file.

Usage:
    python3 scripts/quantize_dfly2_qsa_q4.py \
        [--src drafter_best.safetensors] \
        [--dst dfly2_qsa_q4.safetensors]
"""
import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

GROUP = 128
ALPHAS = (0.72, 0.78, 0.84, 0.90, 0.95, 1.00)
SKIP_QUANT = {"confidence_head.proj.weight"}


def bf16_bytes_to_f32(raw: bytes, shape):
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def quantize_q4_g128_mse(w_f32: np.ndarray):
    n, k = w_f32.shape
    assert k % GROUP == 0, f"K={k} is not a multiple of {GROUP}"
    ng = k // GROUP
    wg = w_f32.reshape(n, ng, GROUP)
    amax = np.max(np.abs(wg), axis=2, keepdims=True)

    best_err = np.full(amax.shape, np.inf, dtype=np.float32)
    best_s16 = np.maximum(amax / 7.0, 1e-8).astype(np.float16)
    for alpha in ALPHAS:
        s16 = np.maximum(amax * alpha / 7.0, 1e-8).astype(np.float16)
        sf = s16.astype(np.float32)
        q = np.clip(np.rint(wg / sf), -8.0, 7.0)
        err = np.mean((wg - q * sf) ** 2, axis=2, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s16 = np.where(better, s16, best_s16)

    sf = best_s16.astype(np.float32)
    q = np.clip(np.rint(wg / sf), -8.0, 7.0).astype(np.int32)
    recon = q.astype(np.float32) * sf
    rel_rmse = float(
        np.sqrt(np.mean((wg - recon) ** 2)) / (np.sqrt(np.mean(wg ** 2)) + 1e-12)
    )

    u = (q + 8).astype(np.uint8).reshape(n, k // 8, 8)
    packed = (u[:, :, 0:4] | (u[:, :, 4:8] << 4)).reshape(n, k // 2)
    return packed, best_s16.reshape(n, ng), rel_rmse


def main():
    ap = argparse.ArgumentParser()
    root = Path("/home/ash/models/qwen4-dfly2-qsa")
    ap.add_argument("--src", default=str(root / "drafter_best.safetensors"))
    ap.add_argument("--dst", default=str(root / "dfly2_qsa_q4.safetensors"))
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    t0 = time.time()
    with open(src, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
        data_start = 8 + hlen

        out_tensors = []
        q_bytes = 0
        q_rows = 0
        norm_bytes = 0
        quant_count = 0
        rmses = []

        for name in sorted(k for k in header if k != "__metadata__"):
            meta = header[name]
            off0, off1 = meta["data_offsets"]
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
            shape = meta["shape"]
            if meta["dtype"] != "BF16":
                raise ValueError(f"{name}: expected BF16 source, got {meta['dtype']}")

            if len(shape) == 2 and name not in SKIP_QUANT:
                w = bf16_bytes_to_f32(raw, shape)
                packed, scales, rel_rmse = quantize_q4_g128_mse(w)
                rmses.append((name, rel_rmse))
                base = name[: -len(".weight")]
                pb = packed.tobytes()
                sb = scales.tobytes()
                out_tensors.append((base + ".qdata", "U8", list(packed.shape), pb))
                out_tensors.append((base + ".scales", "F16", list(scales.shape), sb))
                q_bytes += len(pb) + len(sb)
                q_rows += shape[0]
                quant_count += 1
            else:
                w = bf16_bytes_to_f32(raw, shape).astype(np.float16)
                wb = w.tobytes()
                out_tensors.append((name, "F16", shape, wb))
                norm_bytes += len(wb)

    out_header = {
        "__metadata__": {
            "format": "inkwell-dfly2-qsa-q4g128-v1",
            "source": "drafter_best.safetensors",
            "quant": "int4-g128-symmetric-dp4a",
            "group_size": str(GROUP),
            "packing": "low_nibble_k0-3_high_nibble_k4-7",
            "draft_kv_bytes": "0",
        }
    }
    offset = 0
    for name, dt, sh, blob in out_tensors:
        end = offset + len(blob)
        out_header[name] = {"dtype": dt, "shape": sh, "data_offsets": [offset, end]}
        offset = end

    hbytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    hbytes += b" " * ((8 - (len(hbytes) % 8)) % 8)

    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "wb") as out:
        out.write(struct.pack("<Q", len(hbytes)))
        out.write(hbytes)
        for _, _, _, blob in out_tensors:
            out.write(blob)
    tmp.replace(dst)

    max_rmse = max(rmses, key=lambda x: x[1])
    mean_rmse = sum(r for _, r in rmses) / len(rmses)
    print(f"Wrote {dst} ({dst.stat().st_size / (1024 * 1024):.2f} MiB) in {time.time() - t0:.2f}s")
    print(f"  quantized matrices: {quant_count} ({q_bytes / (1024 * 1024):.2f} MiB, {q_rows} rows)")
    print(f"  FP16 tensors:       {len(out_tensors) - 2 * quant_count} ({norm_bytes / 1024:.1f} KiB)")
    print(f"  Q4-g128 MSE-clipped rel RMSE: mean={mean_rmse:.4f}, max={max_rmse[1]:.4f} ({max_rmse[0]})")


if __name__ == "__main__":
    main()
