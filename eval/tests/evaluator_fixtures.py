"""Shared test helpers for fixture binaries, models, maps, and trust files."""

from __future__ import annotations

import hashlib
import json
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
EVAL_DIR = TESTS_DIR.parent
REPO_DIR = EVAL_DIR.parent
FAKE_BIN = TESTS_DIR / "fake_inkwell.py"

if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from inkwell_eval.tasks import Task  # noqa: E402
from inkwell_eval.trust import build_anchor_payload, sha256_bytes, sha256_file, tree_sha256  # noqa: E402


def temp_dir(prefix: str = "inkwell-eval-test-") -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))


def make_model(root: Path) -> Path:
    model = root / "model"
    model.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text('{"model": "fixture"}\n', encoding="utf-8")
    (model / "generation_config.json").write_text(
        '{"do_sample": true, "temperature": 0.7, "top_k": 40, "top_p": 0.95, "min_p": 0.05}\n',
        encoding="utf-8",
    )
    return model


def write_map(path: Path, mapping: dict[str, str]) -> Path:
    path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return path


def reference_map(tasks: list[Task], include: set[int] | None = None) -> dict[str, str]:
    mapping = {}
    for task in tasks:
        if include is not None and task.index not in include:
            continue
        mapping[task.prompt_sha256()] = task.reference_html
    return mapping


def broken_map(tasks: list[Task], include: set[int] | None = None) -> dict[str, str]:
    mapping = {}
    for task in tasks:
        if include is not None and task.index not in include:
            continue
        mapping[task.prompt_sha256()] = task.broken_html
    return mapping


def make_wrapper(root: Path, name: str, env: dict[str, str], log_args: Path | None = None) -> Path:
    path = root / name
    lines = ["#!/bin/sh"]
    for key, value in env.items():
        lines.append(f"export {key}={shlex.quote(str(value))}")
    if log_args is not None:
        lines.append(f'printf "%s\\n" "$@" > {shlex.quote(str(log_args))}')
    lines.append(f'exec {shlex.quote(sys.executable)} {shlex.quote(str(FAKE_BIN))} "$@"')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def make_isolated_fixture(root: Path, name: str, env: dict[str, str], mapping: dict[str, str]) -> Path:
    source = FAKE_BIN.read_text(encoding="utf-8")
    setup = {**env, "FAKE_INLINE_MAP": json.dumps(mapping)}
    source = source.replace("import os\n", f"import os\nos.environ.update({setup!r})\n", 1)
    path = root / name
    path.write_text(source, encoding="utf-8")
    path.chmod(0o755)
    return path


def make_manifest(model: Path, baseline_bin: Path, **overrides: Any) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "kind": "inkwell-eval-manifest",
        "official": True,
        "manifest_id": "test-manifest",
        "suite": {
            "name": "html-edit-v1",
            "suite_seed": 4242,
            "task_count": 2,
            "families": ["filter_state", "form_validation", "accordion_nav"],
        },
        "model": {"checkpoint_sha256": tree_sha256(model)},
        "surface": "run",
        "cells": [
            {
                "name": "dedicated",
                "profile": "dedicated",
                "ctx": 4096,
                "effort": "none",
                "kv_mode": None,
            }
        ],
        "sampling": {
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.05,
            "max_tokens": 1024,
            "seed_base": 42,
        },
        "policy": {
            "timeout_s": 30,
            "max_output_bytes": 262144,
            "server_startup_timeout_s": 60,
            "quality_margin_tasks": 0,
            "speedup_threshold_pct": 0.0,
            "require_reference_qualification": True,
            "require_trust_anchor": True,
            "allow_diagnostic_overrides": False,
        },
        "baseline": {"binary_sha256": sha256_file(baseline_bin)},
    }
    manifest.update(overrides)
    return manifest


def write_manifest_and_anchor(tmp: Path, manifest: dict[str, Any],
                              eval_root: Path | None = None) -> tuple[Path, Path]:
    manifest_path = tmp / "manifest.json"
    raw = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    manifest_path.write_bytes(raw)
    anchor = build_anchor_payload(eval_root or EVAL_DIR, sha256_bytes(raw), issued_by="test")
    anchor_path = tmp / "anchor.json"
    anchor_path.write_text(json.dumps(anchor, indent=2), encoding="utf-8")
    return manifest_path, anchor_path


def run_cli(args: list[str], timeout: float = 240) -> Any:
    import subprocess

    return subprocess.run(
        [sys.executable, str(EVAL_DIR / "evaluator.py"), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()
