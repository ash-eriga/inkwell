"""Tests for scripts/parse_receipt.py CUDA inventory rules."""

import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
PARSE_RECEIPT_PATH = REPO_DIR / "scripts" / "parse_receipt.py"

spec = importlib.util.spec_from_file_location("inkwell_parse_receipt", PARSE_RECEIPT_PATH)
parse_receipt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parse_receipt)

PARITY_IDS = sorted(parse_receipt.REQUIRED_CUDA_PARITY)
SMART_MEM_IDS = sorted(parse_receipt.REQUIRED_SMART_MEM_TESTS)
KV_BACKING_IDS = sorted(parse_receipt.REQUIRED_KV_BACKING_TESTS)
LFU_DECAY_IDS = sorted(parse_receipt.REQUIRED_LFU_DECAY_TESTS)


def make_cuda_log(*, result="ok", missing=(), ignored=(), failed=0, filtered=0,
                  measured=None, ignored_count=None):
    passed = [name for name in PARITY_IDS if name not in missing]
    lines = [f"test {name} ... ok" for name in passed]
    lines += [f"test {name} ... ignored, throughput only; run this target with --ignored --nocapture" for name in ignored]
    ignored_total = len(ignored) if ignored_count is None else ignored_count
    measured_field = f" {measured} measured;" if measured is not None else ""
    lines.append(
        f"test result: {result}. {len(passed)} passed; {failed} failed; "
        f"{ignored_total} ignored;{measured_field} {filtered} filtered out; finished in 0.01s"
    )
    return "\n".join(lines) + "\n"


def make_smart_mem_log(*, result="ok", missing=(), ignored=(), failed=0, filtered=59,
                        foreign=(), ignored_count=None):
    passed = [name for name in SMART_MEM_IDS if name not in missing]
    lines = [f"test {name} ... ok" for name in passed]
    lines += [f"test {name} ... ok" for name in foreign]
    lines += [f"test {name} ... ignored, debug only" for name in ignored]
    ignored_total = len(ignored) if ignored_count is None else ignored_count
    lines.append(
        f"test result: {result}. {len(passed) + len(foreign)} passed; {failed} failed; "
        f"{ignored_total} ignored; {filtered} filtered out; finished in 0.01s"
    )
    return "\n".join(lines) + "\n"


def make_kv_backing_log(*, result="ok", missing=(), ignored=(), failed=0, filtered=0,
                        foreign=(), ignored_count=None):
    passed = [name for name in KV_BACKING_IDS if name not in missing]
    lines = [f"test {name} ... ok" for name in passed]
    lines += [f"test {name} ... ok" for name in foreign]
    lines += [f"test {name} ... ignored, debug only" for name in ignored]
    ignored_total = len(ignored) if ignored_count is None else ignored_count
    lines.append(
        f"test result: {result}. {len(passed) + len(foreign)} passed; {failed} failed; "
        f"{ignored_total} ignored; {filtered} filtered out; finished in 0.01s"
    )
    return "\n".join(lines) + "\n"


def make_lfu_decay_log(*, result="ok", missing=(), ignored=(), failed=0, filtered=0,
                       foreign=(), ignored_count=None):
    passed = [name for name in LFU_DECAY_IDS if name not in missing]
    lines = [f"test {name} ... ok" for name in passed]
    lines += [f"test {name} ... ok" for name in foreign]
    lines += [f"test {name} ... ignored, debug only" for name in ignored]
    ignored_total = len(ignored) if ignored_count is None else ignored_count
    lines.append(
        f"test result: {result}. {len(passed) + len(foreign)} passed; {failed} failed; "
        f"{ignored_total} ignored; {filtered} filtered out; finished in 0.01s"
    )
    return "\n".join(lines) + "\n"


class ParseReceiptGpuTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="inkwell-parse-receipt-")
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name) / "work"
        self.work.mkdir()
        self.out = Path(self.tmp.name) / "receipt.json"
        (self.work / "gpu").write_text("NVIDIA GeForce GTX 1060, 6144, 5000\n", encoding="utf-8")
        (self.work / "mem").write_text("MemAvailable: 8388608 kB\n", encoding="utf-8")

    def run_receipt(self, cuda_log, smart_mem_log=None, kv_backing_log=None,
                    lfu_decay_log=None, **overrides):
        (self.work / "cuda").write_text(cuda_log, encoding="utf-8")
        (self.work / "smart_mem").write_text(
            make_smart_mem_log() if smart_mem_log is None else smart_mem_log,
            encoding="utf-8",
        )
        (self.work / "smart_mem-time").write_text("0.250\n", encoding="utf-8")
        (self.work / "kv_backing").write_text(
            make_kv_backing_log() if kv_backing_log is None else kv_backing_log,
            encoding="utf-8",
        )
        (self.work / "kv_backing-time").write_text("0.125\n", encoding="utf-8")
        (self.work / "lfu_decay").write_text(
            make_lfu_decay_log() if lfu_decay_log is None else lfu_decay_log,
            encoding="utf-8",
        )
        (self.work / "lfu_decay-time").write_text("0.0625\n", encoding="utf-8")
        args = dict(
            work=self.work,
            out=self.out,
            commit="abc123",
            dirty="false",
            reason="ok",
            wall="1.000",
            op="",
            parity="passed",
            peak="4096",
        )
        args.update(overrides)
        rc = parse_receipt.gpu_receipt(argparse.Namespace(**args))
        return rc, json.loads(self.out.read_text(encoding="utf-8"))

    def test_cargo_measured_field_is_accepted(self):
        rc, receipt = self.run_receipt(make_cuda_log(measured=2))
        self.assertEqual(rc, 0)
        self.assertEqual(receipt["status"], "pass")
        self.assertEqual(receipt["reason"], "ok")
        self.assertEqual(receipt["cuda_tests"]["passed"], len(PARITY_IDS))

    def test_allowlisted_ignored_throughput_test_passes(self):
        rc, receipt = self.run_receipt(
            make_cuda_log(ignored=("gemv_kernel_throughput_table",))
        )
        self.assertEqual(rc, 0)
        self.assertEqual(receipt["status"], "pass")
        self.assertEqual(receipt["cuda_tests"]["ignored"], 1)

    def test_unallowlisted_ignored_test_fails(self):
        rc, receipt = self.run_receipt(make_cuda_log(ignored=("some_other_cuda_test",)))
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("unexpected ignored tests: some_other_cuda_test", receipt["reason"])

    def test_missing_required_parity_id_fails(self):
        missing = PARITY_IDS[0]
        rc, receipt = self.run_receipt(make_cuda_log(missing=(missing,)))
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn(missing, receipt["reason"])

    def test_filtered_out_test_fails(self):
        rc, receipt = self.run_receipt(make_cuda_log(filtered=1))
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")

    def test_ignored_inventory_mismatch_fails(self):
        rc, receipt = self.run_receipt(
            make_cuda_log(
                ignored=("gemv_kernel_throughput_table",),
                ignored_count=2,
            )
        )
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("ignored inventory mismatch", receipt["reason"])

    def test_smart_mem_and_kv_backing_inventories_are_required_and_reported(self):
        rc, receipt = self.run_receipt(make_cuda_log())
        self.assertEqual(rc, 0)
        self.assertEqual(receipt["status"], "pass")
        self.assertEqual(receipt["smart_mem_tests"]["passed"], len(SMART_MEM_IDS))
        self.assertEqual(receipt["smart_mem_tests"]["filter"], "smart_mem::")
        self.assertEqual(receipt["smart_mem_tests"]["wall_s"], 0.25)
        self.assertEqual(receipt["kv_backing_tests"]["passed"], len(KV_BACKING_IDS))
        self.assertEqual(receipt["kv_backing_tests"]["filter"], KV_BACKING_IDS[0])
        self.assertEqual(receipt["kv_backing_tests"]["wall_s"], 0.125)
        self.assertEqual(receipt["lfu_decay_tests"]["passed"], len(LFU_DECAY_IDS))
        self.assertEqual(receipt["lfu_decay_tests"]["filter"], LFU_DECAY_IDS[0])
        self.assertEqual(receipt["lfu_decay_tests"]["wall_s"], 0.0625)

    def test_missing_required_smart_mem_id_fails(self):
        missing = SMART_MEM_IDS[0]
        rc, receipt = self.run_receipt(make_cuda_log(), smart_mem_log=make_smart_mem_log(missing=(missing,)))
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("missing required SmartMemory IDs", receipt["reason"])
        self.assertIn(missing, receipt["reason"])

    def test_unexpected_ignored_smart_mem_test_fails(self):
        rc, receipt = self.run_receipt(
            make_cuda_log(),
            smart_mem_log=make_smart_mem_log(ignored=("smart_mem::tests::ignored_leak",)),
        )
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("unexpected ignored SmartMemory tests: smart_mem::tests::ignored_leak", receipt["reason"])

    def test_non_smart_mem_test_in_inventory_fails(self):
        rc, receipt = self.run_receipt(
            make_cuda_log(),
            smart_mem_log=make_smart_mem_log(foreign=("qwen4::other_test",)),
        )
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("non-SmartMemory tests in inventory: qwen4::other_test", receipt["reason"])

    def test_smart_mem_ignored_inventory_mismatch_fails(self):
        rc, receipt = self.run_receipt(
            make_cuda_log(),
            smart_mem_log=make_smart_mem_log(ignored=("smart_mem::tests::ignored_leak",), ignored_count=2),
        )
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("SmartMemory ignored inventory mismatch", receipt["reason"])

    def test_missing_smart_mem_log_fails(self):
        rc, receipt = self.run_receipt(make_cuda_log(), smart_mem_log="")
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("SmartMemory tests did not pass", receipt["reason"])

    def test_missing_required_kv_backing_id_fails(self):
        missing = KV_BACKING_IDS[0]
        rc, receipt = self.run_receipt(
            make_cuda_log(), kv_backing_log=make_kv_backing_log(missing=(missing,))
        )
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("missing required host KV backing ID", receipt["reason"])
        self.assertIn(missing, receipt["reason"])

    def test_zero_kv_backing_tests_fails(self):
        rc, receipt = self.run_receipt(
            make_cuda_log(),
            kv_backing_log=make_kv_backing_log(missing=KV_BACKING_IDS, filtered=60),
        )
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn(
            "host KV backing leak test did not pass (0 passed, 0 failed)", receipt["reason"]
        )

    def test_unexpected_kv_backing_test_in_inventory_fails(self):
        rc, receipt = self.run_receipt(
            make_cuda_log(),
            kv_backing_log=make_kv_backing_log(foreign=("qwen4::kv_ram::backing::other_test",)),
        )
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn(
            "unexpected tests in host KV backing inventory: qwen4::kv_ram::backing::other_test",
            receipt["reason"],
        )

    def test_unexpected_ignored_kv_backing_test_fails(self):
        rc, receipt = self.run_receipt(
            make_cuda_log(),
            kv_backing_log=make_kv_backing_log(ignored=("qwen4::kv_ram::backing::ignored_test",)),
        )
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn(
            "unexpected ignored host KV backing tests: qwen4::kv_ram::backing::ignored_test",
            receipt["reason"],
        )

    def test_missing_kv_backing_log_fails(self):
        rc, receipt = self.run_receipt(make_cuda_log(), kv_backing_log="")
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("host KV backing leak test did not pass", receipt["reason"])

    def test_missing_required_lfu_decay_id_fails(self):
        missing = LFU_DECAY_IDS[0]
        rc, receipt = self.run_receipt(
            make_cuda_log(), lfu_decay_log=make_lfu_decay_log(missing=(missing,))
        )
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("missing required LFU decay ID", receipt["reason"])
        self.assertIn(missing, receipt["reason"])

    def test_ignored_lfu_decay_test_fails(self):
        rc, receipt = self.run_receipt(
            make_cuda_log(),
            lfu_decay_log=make_lfu_decay_log(ignored=(LFU_DECAY_IDS[0],)),
        )
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn(
            f"unexpected ignored LFU decay tests: {LFU_DECAY_IDS[0]}", receipt["reason"]
        )

    def test_unexpected_lfu_decay_test_in_inventory_fails(self):
        rc, receipt = self.run_receipt(
            make_cuda_log(),
            lfu_decay_log=make_lfu_decay_log(foreign=("inkling::other_test",)),
        )
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn(
            "unexpected tests in LFU decay inventory: inkling::other_test", receipt["reason"]
        )

    def test_missing_lfu_decay_log_fails(self):
        rc, receipt = self.run_receipt(make_cuda_log(), lfu_decay_log="")
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("LFU decay boundary test did not pass", receipt["reason"])


if __name__ == "__main__":
    unittest.main()
