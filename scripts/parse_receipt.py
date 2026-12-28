#!/usr/bin/env python3
import argparse
import json
import math
import os
import re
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
ALLOWED_IGNORED_CUDA_TESTS = frozenset({"gemv_kernel_throughput_table"})
REQUIRED_SMART_MEM_TESTS = frozenset({
    "smart_mem::tests::cuda_mincore_pin_swaps_drop_evict_and_pressure_leave_no_slab_pages",
    "smart_mem::direct::cuda::paid_pinned_slots_stay_usable_under_pressure_and_hot_slab_promotes",
})
KV_BACKING_FILTER = "qwen4::kv_ram::backing::host_backing_mincore_tracks_commit_release_and_repeated_cycles"
REQUIRED_KV_BACKING_TESTS = frozenset({KV_BACKING_FILTER})
LFU_DECAY_FILTER = "inkling::tests::decay_lfu_in_zeroes_only_counters_and_leaves_tags_and_rings"
REQUIRED_LFU_DECAY_TESTS = frozenset({LFU_DECAY_FILTER})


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
        r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;(?: \d+ measured;)? (\d+) filtered out;", cuda_log, re.M
    )
    counts = {k: sum(int(row[i]) for row in statuses)
              for i, k in enumerate(("passed", "failed", "ignored"), 1)}
    cuda_ok = counts["passed"] > 0 and counts["failed"] == 0 and all(row[0] == "ok" for row in statuses)
    passed_ids = re.findall(r"^test ([\w:]+) \.\.\. ok$", cuda_log, re.M)
    ignored_ids = re.findall(r"^test ([\w:]+) \.\.\. ignored(?:, .*)?$", cuda_log, re.M)
    unexpected_ignored = sorted(set(ignored_ids).difference(ALLOWED_IGNORED_CUDA_TESTS))
    missing = sorted(REQUIRED_CUDA_PARITY.difference(passed_ids)) if not a.op else []
    incomplete = not a.op and (
        missing
        or len(ignored_ids) != counts["ignored"]
        or bool(unexpected_ignored)
        or any(int(row[4]) for row in statuses)
        or len(passed_ids) != counts["passed"]
    )
    sm_log = read("smart_mem")
    sm_statuses = re.findall(
        r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;(?: \d+ measured;)? (\d+) filtered out;", sm_log, re.M
    )
    sm_counts = {k: sum(int(row[i]) for row in sm_statuses)
                 for i, k in enumerate(("passed", "failed", "ignored"), 1)}
    sm_ok = sm_counts["passed"] > 0 and sm_counts["failed"] == 0 and all(row[0] == "ok" for row in sm_statuses)
    sm_passed_ids = re.findall(r"^test ([\w:]+) \.\.\. ok$", sm_log, re.M)
    sm_ignored_ids = re.findall(r"^test ([\w:]+) \.\.\. ignored(?:, .*)?$", sm_log, re.M)
    sm_missing = sorted(REQUIRED_SMART_MEM_TESTS.difference(sm_passed_ids))
    sm_unexpected_ignored = sorted(sm_ignored_ids)
    sm_foreign = sorted(name for name in [*sm_passed_ids, *sm_ignored_ids] if not name.startswith("smart_mem::"))
    sm_incomplete = (
        not sm_ok
        or bool(sm_missing)
        or bool(sm_unexpected_ignored)
        or bool(sm_foreign)
        or len(sm_passed_ids) != sm_counts["passed"]
        or len(sm_ignored_ids) != sm_counts["ignored"]
    )
    kv_log = read("kv_backing")
    kv_statuses = re.findall(
        r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;(?: \d+ measured;)? (\d+) filtered out;", kv_log, re.M
    )
    kv_counts = {k: sum(int(row[i]) for row in kv_statuses)
                 for i, k in enumerate(("passed", "failed", "ignored"), 1)}
    kv_ok = kv_counts["passed"] > 0 and kv_counts["failed"] == 0 and all(row[0] == "ok" for row in kv_statuses)
    kv_passed_ids = re.findall(r"^test ([\w:]+) \.\.\. ok$", kv_log, re.M)
    kv_ignored_ids = re.findall(r"^test ([\w:]+) \.\.\. ignored(?:, .*)?$", kv_log, re.M)
    kv_missing = sorted(REQUIRED_KV_BACKING_TESTS.difference(kv_passed_ids))
    kv_unexpected_ignored = sorted(kv_ignored_ids)
    kv_foreign = sorted(name for name in [*kv_passed_ids, *kv_ignored_ids] if name not in REQUIRED_KV_BACKING_TESTS)
    kv_incomplete = (
        not kv_ok
        or bool(kv_missing)
        or bool(kv_unexpected_ignored)
        or bool(kv_foreign)
        or len(kv_passed_ids) != kv_counts["passed"]
        or len(kv_ignored_ids) != kv_counts["ignored"]
    )
    lfu_log = read("lfu_decay")
    lfu_statuses = re.findall(
        r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;(?: \d+ measured;)? (\d+) filtered out;", lfu_log, re.M
    )
    lfu_counts = {k: sum(int(row[i]) for row in lfu_statuses)
                  for i, k in enumerate(("passed", "failed", "ignored"), 1)}
    lfu_ok = lfu_counts["passed"] > 0 and lfu_counts["failed"] == 0 and all(row[0] == "ok" for row in lfu_statuses)
    lfu_passed_ids = re.findall(r"^test ([\w:]+) \.\.\. ok$", lfu_log, re.M)
    lfu_ignored_ids = re.findall(r"^test ([\w:]+) \.\.\. ignored(?:, .*)?$", lfu_log, re.M)
    lfu_missing = sorted(REQUIRED_LFU_DECAY_TESTS.difference(lfu_passed_ids))
    lfu_unexpected_ignored = sorted(lfu_ignored_ids)
    lfu_foreign = sorted(name for name in [*lfu_passed_ids, *lfu_ignored_ids] if name not in REQUIRED_LFU_DECAY_TESTS)
    lfu_incomplete = (
        not lfu_ok
        or bool(lfu_missing)
        or bool(lfu_unexpected_ignored)
        or bool(lfu_foreign)
        or len(lfu_passed_ids) != lfu_counts["passed"]
        or len(lfu_ignored_ids) != lfu_counts["ignored"]
    )
    devices = []
    for line in read("gpu").splitlines():
        name, total, free = line.rsplit(",", 2)
        devices.append(dict(name=name.strip(), total_mib=int(total), free_mib=int(free)))
    memory = re.search(r"^MemAvailable:\s+(\d+)", read("mem"), re.M)
    status = "pass" if a.reason == "ok" and cuda_ok and not incomplete and not sm_incomplete and not kv_incomplete and not lfu_incomplete and devices and memory else "fail"
    result = dict(schema_version=1, commit=a.commit, dirty=a.dirty == "true",
                  git_status=read("git-status"), timestamp_utc=timestamp(), gpu=devices,
                  nvcc=read("nvcc").strip(), mem_available_kib=int(memory[1]) if memory else None,
                  cuda_tests=dict(**counts, wall_s=float(a.wall), filter=a.op or None),
                  smart_mem_tests=dict(**sm_counts, wall_s=float(read("smart_mem-time").strip() or 0), filter="smart_mem::"),
                  kv_backing_tests=dict(**kv_counts, wall_s=float(read("kv_backing-time").strip() or 0), filter=KV_BACKING_FILTER),
                  lfu_decay_tests=dict(**lfu_counts, wall_s=float(read("lfu_decay-time").strip() or 0), filter=LFU_DECAY_FILTER),
                  cli_parity=a.parity, parity_stdout_sha256=read("hash").strip() or None,
                  peak_vram_mib=int(a.peak) if a.peak else None, status=status, reason=a.reason,
                  binary_path=read("binary-path").strip() or None,
                  binary_sha256=read("binary-sha256").strip() or None,
                  binary_version=read("binary-version").strip() or None,
                  binary_provenance=read("binary-provenance").strip() or None)
    if status == "fail" and a.reason == "ok":
        reasons = []
        if incomplete:
            cuda_reasons = [f"missing required IDs: {', '.join(missing) or 'none'}"]
            if len(ignored_ids) != counts["ignored"]:
                cuda_reasons.append(f"ignored inventory mismatch: {len(ignored_ids)} listed vs {counts['ignored']} reported")
            if len(passed_ids) != counts["passed"]:
                cuda_reasons.append(f"passed inventory mismatch: {len(passed_ids)} listed vs {counts['passed']} reported")
            if unexpected_ignored:
                cuda_reasons.append(f"unexpected ignored tests: {', '.join(unexpected_ignored)}")
            reasons.append("incomplete native CUDA test inventory; " + "; ".join(cuda_reasons))
        if sm_incomplete:
            sm_reasons = []
            if not sm_ok:
                sm_reasons.append(f"SmartMemory tests did not pass ({sm_counts['passed']} passed, {sm_counts['failed']} failed)")
            if sm_missing:
                sm_reasons.append(f"missing required SmartMemory IDs: {', '.join(sm_missing)}")
            if len(sm_passed_ids) != sm_counts["passed"]:
                sm_reasons.append(f"SmartMemory passed inventory mismatch: {len(sm_passed_ids)} listed vs {sm_counts['passed']} reported")
            if len(sm_ignored_ids) != sm_counts["ignored"]:
                sm_reasons.append(f"SmartMemory ignored inventory mismatch: {len(sm_ignored_ids)} listed vs {sm_counts['ignored']} reported")
            if sm_unexpected_ignored:
                sm_reasons.append(f"unexpected ignored SmartMemory tests: {', '.join(sm_unexpected_ignored)}")
            if sm_foreign:
                sm_reasons.append(f"non-SmartMemory tests in inventory: {', '.join(sm_foreign)}")
            reasons.append("incomplete SmartMemory leak test inventory; " + "; ".join(sm_reasons))
        if kv_incomplete:
            kv_reasons = []
            if not kv_ok:
                kv_reasons.append(f"host KV backing leak test did not pass ({kv_counts['passed']} passed, {kv_counts['failed']} failed)")
            if kv_missing:
                kv_reasons.append(f"missing required host KV backing ID: {', '.join(kv_missing)}")
            if len(kv_passed_ids) != kv_counts["passed"]:
                kv_reasons.append(f"host KV backing passed inventory mismatch: {len(kv_passed_ids)} listed vs {kv_counts['passed']} reported")
            if len(kv_ignored_ids) != kv_counts["ignored"]:
                kv_reasons.append(f"host KV backing ignored inventory mismatch: {len(kv_ignored_ids)} listed vs {kv_counts['ignored']} reported")
            if kv_unexpected_ignored:
                kv_reasons.append(f"unexpected ignored host KV backing tests: {', '.join(kv_unexpected_ignored)}")
            if kv_foreign:
                kv_reasons.append(f"unexpected tests in host KV backing inventory: {', '.join(kv_foreign)}")
            reasons.append("incomplete host KV backing leak test inventory; " + "; ".join(kv_reasons))
        if lfu_incomplete:
            lfu_reasons = []
            if not lfu_ok:
                lfu_reasons.append(f"LFU decay boundary test did not pass ({lfu_counts['passed']} passed, {lfu_counts['failed']} failed)")
            if lfu_missing:
                lfu_reasons.append(f"missing required LFU decay ID: {', '.join(lfu_missing)}")
            if len(lfu_passed_ids) != lfu_counts["passed"]:
                lfu_reasons.append(f"LFU decay passed inventory mismatch: {len(lfu_passed_ids)} listed vs {lfu_counts['passed']} reported")
            if len(lfu_ignored_ids) != lfu_counts["ignored"]:
                lfu_reasons.append(f"LFU decay ignored inventory mismatch: {len(lfu_ignored_ids)} listed vs {lfu_counts['ignored']} reported")
            if lfu_unexpected_ignored:
                lfu_reasons.append(f"unexpected ignored LFU decay tests: {', '.join(lfu_unexpected_ignored)}")
            if lfu_foreign:
                lfu_reasons.append(f"unexpected tests in LFU decay inventory: {', '.join(lfu_foreign)}")
            reasons.append("incomplete LFU decay boundary test inventory; " + "; ".join(lfu_reasons))
        result["reason"] = "; ".join(reasons) if reasons else "missing GPU metadata or no passing native CUDA tests"
    write(a.out, result)
    return 0 if status == "pass" else 1


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    gpu = commands.add_parser("gpu")
    gpu.add_argument("work", type=Path)
    for field in ("out", "commit", "dirty", "reason", "wall", "op", "parity", "peak"):
        gpu.add_argument("--" + field, required=True)
    args = parser.parse_args()
    return gpu_receipt(args)


if __name__ == "__main__":
    raise SystemExit(main())
