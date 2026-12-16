#!/usr/bin/env python3
import argparse
import json
import math
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

NUM = r"(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
REQUIRED_CUDA_PARITY = frozenset({
    "rmsnorm_matches_f64_refops",
    "kv_pack_f16_bit_exact_qwen4_geometry",
    "m4_batched_matches_m1_serial_all_rates",
    "prefill_gemm_matches_f64_all_rates",
    "moe_fused_gold_oracle_gate",
    "qkvr_prep_matches_f64_refops",
})


def unique(pattern, source):
    matches = list(re.finditer(pattern, source, re.M))
    if len(matches) != 1:
        raise ValueError(f"expected one record matching {pattern}; saw {len(matches)}")
    return matches[0].groups()


def bench(source):
    model, prompt, warmup, count, tokens, kind, temp, k, p, minimum, seed, mtp, graphs, kv, resident, total, mode = unique(
        rf"^bench (.+): (\d+) prompt tokens, (\d+) warmup \+ (\d+) passes of <= (\d+) tokens \| prompt=(built-in|prose-file|synthetic-cyclic|resized) temp={NUM} top_k=(\d+) top_p={NUM} min_p={NUM} seed=Some\((\d+)\) \| mtp=(\d+) graphs=(on|off) kv=(\S+) ram=(\d+)/(\d+) \(([^)]*)\)$",
        source,
    )
    passes = [
        dict(index=int(i), tokens=int(n), decode_tps=float(d), prefill_tps=float(pf), finish=finish)
        for i, n, d, pf, finish in re.findall(
            rf"^  pass (\d+): (\d+) tok out \| {NUM} tok/s decode \| {NUM} tok/s prefill \| (.+)$",
            source, re.M,
        )
    ]
    pf, low, mid, high, measured, ssd_reads = unique(
        rf"^prefill {NUM} tok/s \| decode min {NUM} / median {NUM} / max {NUM} tok/s over (\d+) passes \| ssd_reads=(\d+)$", source
    )
    if not passes or int(count) != int(measured) or [p["index"] for p in passes] != list(range(int(count))):
        raise ValueError("incomplete measured pass sequence")
    if any(not 0 < p["tokens"] <= int(tokens) for p in passes):
        raise ValueError("invalid measured completion length")
    warms = re.findall(r"^  warmup (\d+):", source, re.M)
    if list(map(int, warms)) != list(range(int(warmup))):
        raise ValueError("incomplete warmup sequence")
    rates = sorted(p["decode_tps"] for p in passes)
    if [float(low), float(mid), float(high)] != [rates[0], rates[len(rates)//2], rates[-1]]:
        raise ValueError("decode summary disagrees with measured passes")
    if abs(float(pf) - sum(p["prefill_tps"] for p in passes) / len(passes)) > 0.101:
        raise ValueError("prefill summary disagrees with measured passes")
    result = dict(model=model, prompt_kind=kind, prompt_len=int(prompt), warmup=int(warmup), pass_count=int(count),
                  max_tokens=int(tokens), temp=float(temp), top_k=int(k), top_p=float(p),
                  min_p=float(minimum), seed=int(seed), mtp=int(mtp), graphs=graphs, kv=kv,
                  ram_resident=int(resident), ram_total=int(total), host_ram_mode=mode,
                  passes=passes, decode_min=float(low), decode_median=float(mid),
                  decode_max=float(high), prefill=float(pf), ssd_reads=int(ssd_reads))
    if not all(math.isfinite(v) for v in [result["temp"], result["top_p"], result["min_p"], *rates,
                                        *(p["prefill_tps"] for p in passes), float(pf)]):
        raise ValueError("non-finite benchmark value")
    return result


def resources(source):
    kernels = {}
    image = arch = ""
    lines = iter(source.splitlines())
    for line in lines:
        if line.startswith("Fatbin elf code:"):
            image = arch = ""
        if match := re.match(r"\s*arch\s*=\s*(\S+)", line):
            arch = match[1]
        if match := re.match(r"\s*identifier\s*=\s*(.+)", line):
            image = match[1]
        if match := re.match(r"\s*Function\s+(.+?):\s*(.*)", line):
            keys = {"REG": "registers", "SHARED": "smem_bytes", "STACK": "stack_bytes",
                    "LOCAL": "local_bytes", "SPILL": "spill_bytes", "SPILL_LOAD": "spill_load_bytes",
                    "SPILL_STORE": "spill_store_bytes"}
            metrics = match[2] or next(lines, "")
            fields = {keys[k]: int(v) for k, v in re.findall(r"\b([A-Z_]+):\s*(\d+)", metrics) if k in keys}
            name = "/".join(filter(None, (arch, image, match[1])))
            if "registers" not in fields or name in kernels:
                raise ValueError(f"invalid or duplicate resource record: {name}")
            kernels[name] = fields
    if not kernels:
        raise ValueError("no kernel resources in cuobjdump output")
    return kernels


def resource_diff(candidate, baseline):
    return {
        k: ({"added": candidate[k]} if k not in baseline else
            {"removed": baseline[k]} if k not in candidate else
            {field: candidate[k][field] - baseline[k][field]
             for field in sorted(candidate[k].keys() & baseline[k].keys())})
        for k in sorted(candidate.keys() | baseline.keys())
    }


def contract(r):
    return {name: r[name] for name in (
        "temp", "mtp", "graphs", "kv", "ram_mode", "top_k", "top_p", "min_p", "seed",
        "model", "prompt_kind", "prompt_len", "ctx", "warmup", "pass_count", "max_tokens",
        "ram_total", "checkpoint", "gpu_name", "gpu_total_mib"
    )}


def gate(r, cap):
    if r["verification"]["status"] != "pass" or r["verification"]["cli_parity"] != "passed":
        return "REJECT (PARITY_FAIL)"
    peak = r["peak_vram_mib"]
    if type(peak) is not int or not 0 < peak <= cap:
        return "REJECT (VRAM_CAP)"
    if r["temp"] <= 0 or r["kv"] == "unknown" or r.get("prompt_kind") not in {"built-in", "prose-file"}:
        return "REJECT (NON_STANDARD_BENCH)"
    if r["ram_mode"] == "all-in-ram" and (r["ram_total"] <= 0 or r["ram_resident"] != r["ram_total"] or r.get("ssd_reads") != 0):
        return "REJECT (RAM_RESIDENCY)"
    if any(not math.isfinite(r[k]) or r[k] <= 0 for k in ("decode_median", "prefill")):
        return "REJECT (INVALID_RATES)"
    return None


def compare(candidate, baseline, cap, band):
    verdict = gate(candidate, cap)
    if verdict:
        return verdict, None, None
    if (baseline["schema_version"] != 1 or baseline["kind"] != "frozen-baseline"
            or baseline["status"] != "pass" or baseline["dirty"] is not False
            or baseline["ram_mode"] != "all-in-ram" or gate(baseline, baseline["vram_cap_mib"])):
        return "REJECT (INVALID_BASELINE)", None, None
    for key, value in contract(candidate).items():
        if value != baseline[key]:
            return f"REJECT (CONTRACT_MISMATCH: {key})", None, None
    decode, prefill = ((candidate[k] / baseline[k] - 1) * 100 for k in ("decode_median", "prefill"))
    if min(decode, prefill) < -band - 1e-9:
        return "REJECT (REGRESSION)", decode, prefill
    if max(decode, prefill) > band + 1e-9:
        return "ACCEPT (SPEEDUP)", decode, prefill
    return "ACCEPT (NEUTRAL)", decode, prefill


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, data, create=False):
    path = Path(path)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".inkwell-receipt-")
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")
        if create:
            os.link(temp, path)
        else:
            os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def gpu_receipt(a):
    read = lambda name: (a.work / name).read_text() if (a.work / name).exists() else ""
    cuda_log = read("cuda")
    statuses = re.findall(
        r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) filtered out;", cuda_log, re.M
    )
    counts = {k: sum(int(row[i]) for row in statuses)
              for i, k in enumerate(("passed", "failed", "ignored"), 1)}
    cuda_ok = counts["passed"] > 0 and counts["failed"] == 0 and all(row[0] == "ok" for row in statuses)
    passed_ids = re.findall(r"^test ([\w:]+) \.\.\. ok$", cuda_log, re.M)
    missing = sorted(REQUIRED_CUDA_PARITY.difference(passed_ids)) if not a.op else []
    incomplete = not a.op and (missing or counts["ignored"] or any(int(row[4]) for row in statuses)
                               or len(passed_ids) != counts["passed"])
    devices = []
    for line in read("gpu").splitlines():
        name, total, free = line.rsplit(",", 2)
        devices.append(dict(name=name.strip(), total_mib=int(total), free_mib=int(free)))
    memory = re.search(r"^MemAvailable:\s+(\d+)", read("mem"), re.M)
    status = "pass" if a.reason == "ok" and cuda_ok and not incomplete and devices and memory else "fail"
    result = dict(schema_version=1, commit=a.commit, dirty=a.dirty == "true",
                  git_status=read("git-status"), timestamp_utc=timestamp(), gpu=devices,
                  nvcc=read("nvcc").strip(), mem_available_kib=int(memory[1]) if memory else None,
                  cuda_tests=dict(**counts, wall_s=float(a.wall), filter=a.op or None),
                  cli_parity=a.parity, parity_stdout_sha256=read("hash").strip() or None,
                  peak_vram_mib=int(a.peak) if a.peak else None, status=status, reason=a.reason,
                  binary_path=read("binary-path").strip() or None,
                  binary_sha256=read("binary-sha256").strip() or None,
                  binary_version=read("binary-version").strip() or None,
                  binary_provenance=read("binary-provenance").strip() or None)
    if status == "fail" and a.reason == "ok":
        result["reason"] = (
            f"incomplete native CUDA test inventory; missing required IDs: {', '.join(missing) or 'none'}"
            if incomplete else "missing GPU metadata or no passing native CUDA tests"
        )
    write(a.out, result)
    return 0 if status == "pass" else 1


def verdict_table(r):
    fmt = lambda x: "n/a" if x is None else f"{x:+.2f}%"
    print(r["verdict"])
    print(f"HEAD: {r['commit']} (dirty={r['dirty']})")
    print(f"Parity: {r.get('verification', {}).get('cli_parity', 'not run')}")
    print(f"VRAM: {r.get('peak_vram_mib')} / {r['vram_cap_mib']} MiB")
    print(f"Decode median: {r.get('decode_median', 'n/a')} tok/s ({fmt(r.get('decode_delta_pct'))})")
    print(f"Prefill mean: {r.get('prefill', 'n/a')} tok/s ({fmt(r.get('prefill_delta_pct'))})")


def hill_receipt(a):
    result = dict(schema_version=1, kind="hillclimb", commit=a.commit, dirty=a.dirty == "true",
                  timestamp_utc=timestamp(), ram_mode=a.ram_mode, vram_cap_mib=a.cap,
                  noise_band_pct=a.band, ctx=a.ctx, checkpoint=a.checkpoint, build_s=a.build_s)
    verdict = f"REJECT ({a.reason})"
    decode = prefill = None
    try:
        if a.verify and Path(a.verify).is_file():
            result["verification"] = json.loads(Path(a.verify).read_text())
            result["peak_vram_mib"] = result["verification"]["peak_vram_mib"]
        if a.reason == "ok":
            verify = result["verification"]
            if verify["commit"] != a.commit or verify["dirty"] != result["dirty"]:
                raise ValueError("verification identity differs from benchmark identity")
            result.update(gpu_name=verify["gpu"][0]["name"], gpu_total_mib=verify["gpu"][0]["total_mib"])
            result.update(bench(Path(a.bench).read_text()))
            result["peak_vram_mib"] = max(result["peak_vram_mib"], a.bench_peak)
            result["bench_peak_vram_mib"] = a.bench_peak
            if a.sass:
                result["kernel_resources"] = resources(Path(a.sass).read_text())
            if a.baseline:
                baseline = json.loads(Path(a.baseline).read_text())
                if "kernel_resources" in result and "kernel_resources" in baseline:
                    result["kernel_resource_diff"] = resource_diff(result["kernel_resources"], baseline["kernel_resources"])
                verdict, decode, prefill = compare(result, baseline, a.cap, a.band)
            else:
                verdict = gate(result, a.cap) or "ACCEPT (BASELINE)"
                if result["dirty"] or a.ram_mode != "all-in-ram":
                    verdict = "REJECT (BASELINE_REQUIRES_CLEAN_RAM_RUN)"
    except (KeyError, TypeError, ValueError, OSError) as exc:
        result["error"] = str(exc)
        verdict = "REJECT (INVALID_EVIDENCE)"
    result.update(verdict=verdict, decode_delta_pct=decode, prefill_delta_pct=prefill,
                  status="pass" if verdict.startswith("ACCEPT") else "fail")
    if a.record and result["status"] == "pass":
        try:
            write(a.record, dict(result, kind="frozen-baseline"), create=True)
        except OSError as exc:
            result.update(error=str(exc), status="fail", verdict="REJECT (BASELINE_WRITE)")
    write(a.out, result)
    verdict_table(result)
    return 0 if result["status"] == "pass" else 10


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    gpu = commands.add_parser("gpu")
    gpu.add_argument("work", type=Path)
    for field in ("out", "commit", "dirty", "reason", "wall", "op", "parity", "peak"):
        gpu.add_argument("--" + field, required=True)
    hill = commands.add_parser("hill")
    for field in ("out", "commit", "dirty", "reason", "ram-mode", "checkpoint"):
        hill.add_argument("--" + field, required=True)
    for field in ("verify", "bench", "baseline", "record", "sass"):
        hill.add_argument("--" + field)
    for field, typ in (("cap", int), ("band", float), ("ctx", int), ("build-s", float), ("bench-peak", int)):
        hill.add_argument("--" + field, type=typ, required=True)
    diagnostic = commands.add_parser("diagnostic")
    diagnostic.add_argument("--ram", action="store_true")
    diagnostic.add_argument("--mtp", type=int)
    args = parser.parse_args()
    if args.command == "diagnostic":
        try:
            row = bench(sys.stdin.read())
            if row["temp"] <= 0.0:
                raise ValueError("sampling temperature must be positive")
            if args.ram and (row["ram_total"] <= 0 or row["ram_resident"] != row["ram_total"] or row["ssd_reads"] != 0):
                raise ValueError("full RAM residency with zero SSD reads was not demonstrated")
            if args.mtp is not None and row["mtp"] != args.mtp:
                raise ValueError(f"expected MTP {args.mtp}, got {row['mtp']}")
        except ValueError as exc:
            print(f"Invalid diagnostic evidence: {exc}", file=sys.stderr)
            return 2
        return 0
    return gpu_receipt(args) if args.command == "gpu" else hill_receipt(args)


if __name__ == "__main__":
    raise SystemExit(main())
