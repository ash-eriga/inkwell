#!/usr/bin/env python3
"""Refuse a long `inkwell bench` run that a short trial already shows to be unsafe.

    python3 scripts/gpu_preflight.py -- inkwell bench --model M --ctx 65536 ... && <the long run>

The trial runs the same command with a small prompt, one pass and a few output
tokens. It stops at the first breach of the RAM reserve, the VRAM reserve or
the no-swap rule. A pass means "worth starting", never a result: the trial
prints no speed, and the long run still needs its own guard, because a long
prompt can use more memory than the trial did.

Exit codes: 0 pass, 1 trial command failed, 2 usage, 70 reserve, swap, or telemetry timeout.
"""
import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPLACED = {"--prompt-file", "--prompt-tokens", "--prompt-len", "--warmup", "--passes", "--max-tokens"}
TELEMETRY_TIMEOUT = 5.0


def trial_command(command, prompt_len):
    """The same command, shortened. Every other flag stays as given."""
    if len(command) < 2 or command[1] != "bench":
        raise ValueError("expected an `inkwell bench` command after --")
    out, index = [], 0
    while index < len(command):
        if command[index] in REPLACED:
            index += 2
            continue
        out.append(command[index])
        index += 1
    return out + ["--prompt-len", str(prompt_len), "--warmup", "0", "--passes", "1", "--max-tokens", "8"]


def missing_inputs(command):
    """Paths named by the long command that it could not open."""
    values = dict(zip(command, command[1:]))
    missing = []
    if "--model" in values:
        model = Path(values["--model"])
        if not (model.is_dir() and os.access(model, os.R_OK)):
            missing.append(str(model))
    if "--prompt-file" in values:
        prompt = Path(values["--prompt-file"])
        if not (prompt.is_file() and os.access(prompt, os.R_OK)):
            missing.append(str(prompt))
    return missing


def _fields(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        parts = line.replace(":", " ").split()
        if len(parts) >= 2 and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out


def sample(pid, timeout=TELEMETRY_TIMEOUT):
    """MiB of RAM and VRAM left, KiB swapped by the trial, pages swapped out by the host."""
    try:
        swapped = _fields(f"/proc/{pid}/status").get("VmSwap", 0)
    except OSError:
        swapped = 0
    vram = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=timeout).stdout.split()
    return {
        "ram": _fields("/proc/meminfo")["MemAvailable"] // 1024,
        "vram": min(int(value) for value in vram),
        "swapped": swapped,
        "pswpout": _fields("/proc/vmstat")["pswpout"],
    }


def breach(now, start, min_ram, min_vram):
    if now["ram"] < min_ram:
        return f"{now['ram']} MiB RAM available, reserve is {min_ram} MiB"
    if now["vram"] < min_vram:
        return f"{now['vram']} MiB VRAM free, reserve is {min_vram} MiB"
    if now["swapped"]:
        return f"the trial has {now['swapped']} KiB in swap"
    if now["pswpout"] != start["pswpout"]:
        return "the host swapped memory out during the trial"
    return None


def stop(child):
    if child.poll() is None:
        child.send_signal(signal.SIGINT)
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def run_trial(command, min_ram, min_vram, timeout, sampler=sample, interval=0.25):
    """Return (exit code, reason)."""
    try:
        start = sampler(os.getpid())
    except subprocess.TimeoutExpired:
        return 70, "before the trial: telemetry timed out"
    reason = breach(start, start, min_ram, min_vram)
    if reason:
        return 70, f"before the trial: {reason}"
    with tempfile.TemporaryFile() as log:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + timeout
            while child.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return 1, f"the trial did not finish in {timeout:g} s"
                try:
                    if sampler is sample:
                        now = sampler(child.pid, timeout=min(TELEMETRY_TIMEOUT, remaining))
                    else:
                        now = sampler(child.pid)
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        return 1, f"the trial did not finish in {timeout:g} s"
                    return 70, "telemetry timed out"
                reason = breach(now, start, min_ram, min_vram)
                if reason:
                    return 70, reason
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return 1, f"the trial did not finish in {timeout:g} s"
                try:
                    child.wait(timeout=min(interval, remaining))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            stop(child)
        if child.returncode:
            log.seek(0)
            tail = log.read().decode(errors="replace").strip().splitlines()[-5:]
            return 1, "\n  ".join([f"the trial exited with {child.returncode}", *tail])
        if time.monotonic() >= deadline:
            return 1, f"the trial did not finish in {timeout:g} s"
        try:
            end = sampler(os.getpid())
        except subprocess.TimeoutExpired:
            return 70, "after the trial: telemetry timed out"
        reason = breach(end, start, min_ram, min_vram)
        if reason:
            return 70, f"after the trial: {reason}"
    return 0, "ok"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    split = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-ram-mib", type=int, default=3072)
    parser.add_argument("--min-vram-mib", type=int, default=1120)
    parser.add_argument("--prompt-len", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args(argv[:split])
    command = argv[split + 1:]
    try:
        trial = trial_command(command, args.prompt_len)
    except ValueError as error:
        parser.error(str(error))
    missing = missing_inputs(command)
    if missing:
        code, reason = 1, f"cannot read {', '.join(missing)}"
    else:
        code, reason = run_trial(trial, args.min_ram_mib, args.min_vram_mib, args.timeout)
    print(f"preflight {'passed' if code == 0 else 'refused'}: {reason}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
