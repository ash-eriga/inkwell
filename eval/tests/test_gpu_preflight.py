"""Tests for scripts/gpu_preflight.py with a fake binary and fake memory readings."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PATH = Path(__file__).resolve().parents[2] / "scripts" / "gpu_preflight.py"
spec = importlib.util.spec_from_file_location("inkwell_gpu_preflight", PATH)
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)

GOOD = {"ram": 8000, "vram": 2000, "swapped": 0, "pswpout": 5}


def readings(*later):
    """First reading is healthy; the later ones repeat from the last."""
    values = [GOOD, *({**GOOD, **change} for change in later)]
    return lambda _pid: values.pop(0) if len(values) > 1 else values[0]


def trial(code, sampler, timeout=5):
    return preflight.run_trial([sys.executable, "-c", code], 3072, 1120, timeout, sampler, interval=0.01)


class GpuPreflightTests(unittest.TestCase):
    def test_trial_changes_only_the_length_flags(self):
        command = ["inkwell", "bench", "--model", "m", "--ctx", "65536", "--prompt-file", "p", "--warmup", "2",
                   "--passes", "5", "--max-tokens", "256", "--seed", "42", "--kv-mode", "nvfp4_ram"]
        self.assertEqual(preflight.trial_command(command, 1024), [
            "inkwell", "bench", "--model", "m", "--ctx", "65536", "--seed", "42", "--kv-mode", "nvfp4_ram",
            "--prompt-len", "1024", "--warmup", "0", "--passes", "1", "--max-tokens", "8"])
        for bad in ([], ["inkwell"], ["inkwell", "serve"]):
            with self.assertRaises(ValueError):
                preflight.trial_command(bad, 1024)

    def test_replaced_flags_exist_in_the_cli(self):
        cli = PATH.parents[1] / "inkwell-cli" / "src" / "cmd"
        source = (cli / "bench.rs").read_text(encoding="utf-8") + (cli / "args.rs").read_text(encoding="utf-8")
        for flag in preflight.REPLACED:
            self.assertIn(f'"{flag}"', source)
        self.assertIn('"--prompt-len" => prompt_len = Some(parse_count(', source)

    def test_healthy_trial_passes(self):
        self.assertEqual(trial("pass", readings()), (0, "ok"))

    def test_each_breach_stops_the_trial_early(self):
        for change in ({"ram": 3071}, {"vram": 1119}, {"swapped": 4}, {"pswpout": 6}):
            with self.subTest(change):
                code, _ = trial("import time; time.sleep(60)", readings(change))
                self.assertEqual(code, 70)

    def test_unsafe_host_never_starts_the_trial(self):
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / "started"
            code, reason = trial(f"open({str(marker)!r}, 'w')", lambda _pid: {**GOOD, "ram": 100})
            self.assertEqual((code, marker.exists()), (70, False))
            self.assertIn("before the trial", reason)

    def test_failed_or_hung_trial_is_refused(self):
        code, reason = trial("import sys; print('cudaMalloc: out of memory'); sys.exit(3)", readings())
        self.assertEqual(code, 1)
        self.assertIn("out of memory", reason)
        self.assertEqual(trial("import time; time.sleep(60)", readings(), timeout=0.1)[0], 1)

    def test_lost_telemetry_is_an_error_not_a_pass(self):
        def broken(_pid):
            raise OSError("nvidia-smi is gone")
        with self.assertRaises(OSError):
            trial("pass", broken)

    def test_sample_bounds_nvidia_smi_with_timeout(self):
        result = mock.Mock(stdout="2048\n1536\n")
        with mock.patch.object(preflight.subprocess, "run", return_value=result) as run:
            reading = preflight.sample(os.getpid())
        self.assertEqual(reading["vram"], 1536)
        self.assertEqual(run.call_args.kwargs["timeout"], preflight.TELEMETRY_TIMEOUT)
        self.assertGreater(run.call_args.kwargs["timeout"], 0)

    def test_stalled_telemetry_before_launch_refuses_without_starting_trial(self):
        def stalled(_pid):
            raise subprocess.TimeoutExpired("nvidia-smi", preflight.TELEMETRY_TIMEOUT)
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / "started"
            code, reason = trial(f"open({str(marker)!r}, 'w')", stalled)
            self.assertEqual((code, marker.exists()), (70, False))
            self.assertIn("before the trial", reason)
            self.assertIn("timed out", reason)

    def test_stalled_telemetry_during_trial_stops_child(self):
        seen_pids = []
        def stall_during_trial(pid):
            seen_pids.append(pid)
            if len(seen_pids) == 1:
                return GOOD
            raise subprocess.TimeoutExpired("nvidia-smi", preflight.TELEMETRY_TIMEOUT)
        code, reason = trial("import time; time.sleep(60)", stall_during_trial)
        self.assertEqual(code, 70)
        self.assertIn("timed out", reason)
        self.assertGreaterEqual(len(seen_pids), 2)
        child_pid = seen_pids[1]
        self.assertNotEqual(child_pid, os.getpid())
        with self.assertRaises(ProcessLookupError):
            os.kill(child_pid, 0)

    def test_stalled_telemetry_after_child_exit_is_refused(self):
        calls = []
        def stall_after_exit(pid):
            calls.append(pid)
            if len(calls) > 1 and pid == os.getpid():
                raise subprocess.TimeoutExpired("nvidia-smi", preflight.TELEMETRY_TIMEOUT)
            return GOOD
        code, reason = trial("pass", stall_after_exit)
        self.assertEqual(code, 70)
        self.assertIn("after the trial", reason)
        self.assertIn("timed out", reason)
        self.assertEqual(calls[0], os.getpid())
        self.assertEqual(calls[-1], os.getpid())

    def test_pswpout_increment_after_child_exit_is_refused(self):
        calls = []
        def swap_after_exit(pid):
            calls.append(pid)
            if len(calls) > 1 and pid == os.getpid():
                return {**GOOD, "pswpout": GOOD["pswpout"] + 1}
            return GOOD
        code, reason = trial("pass", swap_after_exit)
        self.assertEqual(code, 70)
        self.assertIn("swapped memory out", reason)
        self.assertEqual(calls[0], os.getpid())
        self.assertEqual(calls[-1], os.getpid())

    def test_timeout_enforced_within_poll_interval(self):
        code, reason = preflight.run_trial(
            [sys.executable, "-c", "import time; time.sleep(0.12)"],
            3072, 1120, 0.05, readings(), interval=0.25)
        self.assertEqual(code, 1)
        self.assertIn("did not finish", reason)

    def test_no_sampler_call_after_deadline(self):
        calls = []
        def fail_if_called_after_deadline(pid):
            calls.append(pid)
            if len(calls) >= 3:
                raise subprocess.TimeoutExpired("nvidia-smi", preflight.TELEMETRY_TIMEOUT)
            return GOOD
        code, reason = preflight.run_trial(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            3072, 1120, 0.05, fail_if_called_after_deadline, interval=0.25)
        self.assertEqual(code, 1)
        self.assertIn("did not finish", reason)
        self.assertEqual(len(calls), 2)

    def test_sample_timeout_capped_to_remaining_deadline(self):
        timeouts = []
        def fake_run(*_args, **kwargs):
            timeouts.append(kwargs["timeout"])
            return mock.Mock(stdout="2048\n")
        with mock.patch.object(preflight.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(preflight, "_fields", return_value={"MemAvailable": 8000 * 1024, "pswpout": 5, "VmSwap": 0}):
            code, reason = preflight.run_trial(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                3072, 1120, 0.05, interval=0.25)
        self.assertEqual(code, 1)
        self.assertIn("did not finish", reason)
        self.assertEqual(timeouts[0], preflight.TELEMETRY_TIMEOUT)
        self.assertGreaterEqual(len(timeouts), 2)
        self.assertLessEqual(timeouts[1], 0.05)
        self.assertGreater(timeouts[1], 0)

    def test_capped_sample_timeout_at_deadline_reports_trial_timeout(self):
        call_count = 0
        def slow_on_second(*_args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return mock.Mock(stdout="2048\n")
            import time
            time.sleep(max(0.0, kwargs["timeout"]))
            raise subprocess.TimeoutExpired("nvidia-smi", kwargs["timeout"])
        with mock.patch.object(preflight.subprocess, "run", side_effect=slow_on_second), \
             mock.patch.object(preflight, "_fields", return_value={"MemAvailable": 8000 * 1024, "pswpout": 5, "VmSwap": 0}):
            code, reason = preflight.run_trial(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                3072, 1120, 0.05, interval=0.25)
        self.assertEqual(code, 1)
        self.assertIn("did not finish", reason)

    def test_unreadable_inputs_are_found_without_a_trial(self):
        self.assertEqual(preflight.missing_inputs(["inkwell", "bench", "--model", "/no", "--prompt-file", "/nope"]),
                         ["/no", "/nope"])
        with tempfile.TemporaryDirectory() as temp:
            for index_name in ("index.json", "model.safetensors.index.json"):
                with self.subTest(index_name=index_name):
                    model = Path(temp) / f"qwen4-v3-{index_name}"
                    model.mkdir()
                    (model / index_name).write_text("{}", encoding="utf-8")
                    prompt = Path(temp) / "prompt.txt"
                    prompt.write_text("hi", encoding="utf-8")
                    self.assertEqual(
                        preflight.missing_inputs(
                            ["inkwell", "bench", "--model", str(model), "--prompt-file", str(prompt)]),
                        [])
            not_a_dir = Path(temp) / "file.bin"
            not_a_dir.write_text("x", encoding="utf-8")
            self.assertEqual(
                preflight.missing_inputs(["inkwell", "bench", "--model", str(not_a_dir)]),
                [str(not_a_dir)])
            not_a_file = Path(temp) / "prompt_dir"
            not_a_file.mkdir()
            self.assertEqual(
                preflight.missing_inputs(["inkwell", "bench", "--prompt-file", str(not_a_file)]),
                [str(not_a_file)])


if __name__ == "__main__":
    unittest.main()
