"""Official manifests, trust anchors, hashes, and provenance limits."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import (
    ALL_FAMILIES, CANONICAL_SUITE_FAMILIES, KIND_ANCHOR, KIND_MANIFEST, LEGACY_SUITE_FAMILIES,
    SCHEMA_VERSION, SUITE_FAMILIES, TASK_SUITE_NAME, get_suite_name,
)
from .protocol import CellSpec, PolicySpec, SamplingSpec


class TrustError(Exception):
    """Official trust requirements were not met."""


@dataclass(frozen=True)
class FreshSplitSpec:
    """Manifest-controlled fresh split shape; its seed is never pinned."""

    task_count: int
    families: tuple[str, ...]
    seed_source: str = "cryptographic"


_FRESH_SPLIT_KEYS = frozenset({"enabled", "task_count", "families", "seed_source"})


def generate_fresh_private_seed(exclude: tuple[int, ...] | list[int] | set[int] = ()) -> int:
    """Draw a fresh 128-bit seed from the host CSPRNG, never a pinned value."""
    excluded = set(exclude)
    while True:
        seed = secrets.randbits(128)
        if seed and seed not in excluded:
            return seed


def fresh_split_from_manifest(manifest: dict[str, Any]) -> FreshSplitSpec | None:
    """Validate and parse the optional manifest-controlled fresh split."""
    block = manifest.get("fresh_split")
    if block is None:
        return None
    _require(isinstance(block, dict), "manifest.fresh_split must be an object")
    for forbidden in ("suite_seed", "seed", "seed_base"):
        _require(
            forbidden not in block,
            f"manifest.fresh_split must not pin {forbidden}; fresh split seeds are generated "
            "cryptographically at run time",
        )
    unknown = sorted(set(block) - _FRESH_SPLIT_KEYS)
    _require(not unknown, f"manifest.fresh_split has unsupported fields: {unknown}")
    enabled = block.get("enabled", True)
    _require(isinstance(enabled, bool), "manifest.fresh_split.enabled must be a boolean")
    if not enabled:
        return None
    seed_source = block.get("seed_source", "cryptographic")
    _require(
        seed_source == "cryptographic",
        "manifest.fresh_split.seed_source must be 'cryptographic'",
    )
    task_count = block.get("task_count")
    _require(
        isinstance(task_count, int) and not isinstance(task_count, bool) and 1 <= task_count <= 64,
        "manifest.fresh_split.task_count must be an integer in 1..64",
    )
    families = block.get("families")
    _require(
        isinstance(families, list) and bool(families),
        "manifest.fresh_split.families must be a non-empty list",
    )
    _require(
        all(isinstance(f, str) and f in ALL_FAMILIES for f in families),
        f"manifest.fresh_split.families must be a subset of {list(ALL_FAMILIES)}",
    )
    _require(len(set(families)) == len(families), "manifest.fresh_split.families must not contain duplicates")
    suite = manifest.get("suite")
    if isinstance(suite, dict):
        suite_name = suite.get("name")
        if suite_name in CANONICAL_SUITE_FAMILIES:
            expected_families = list(CANONICAL_SUITE_FAMILIES[suite_name])
            _require(
                families == expected_families,
                f"manifest.fresh_split.families must use the same single family "
                f"{expected_families[0]!r} as canonical suite {suite_name!r}",
            )
        elif suite_name == TASK_SUITE_NAME:
            _require(
                all(f in LEGACY_SUITE_FAMILIES for f in families),
                f"legacy suite {suite_name!r} fresh split families must be a subset of "
                f"{list(LEGACY_SUITE_FAMILIES)}",
            )
    return FreshSplitSpec(task_count=task_count, families=tuple(families), seed_source=seed_source)


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EFFORT_VALUES = {"none", "off", "minimal", "low", "medium", "high", "xhigh", "max"}


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(path: Path) -> str:
    """Deterministic content hash of a file or directory."""
    path = Path(path)
    if path.is_file():
        return sha256_file(path)
    if not path.is_dir():
        raise TrustError(f"path does not exist or is not a file/directory: {path}")
    digest = hashlib.sha256()
    files = sorted((p for p in path.rglob("*") if p.is_file()), key=lambda p: p.relative_to(path).as_posix())
    for file_path in files:
        rel = file_path.relative_to(path).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(file_path.stat().st_size).encode("ascii"))
        digest.update(b"\x00")
        with file_path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\x00")
    return digest.hexdigest()


def _tree_state(path: Path) -> list[list[Any]]:
    """Identity of every file `tree_sha256` reads. Any write to a file changes its ctime."""
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    state = []
    for file_path in files:
        info = file_path.stat()
        state.append([file_path.relative_to(path).as_posix(), info.st_dev, info.st_ino,
                      info.st_size, info.st_mtime_ns, info.st_ctime_ns])
    return state


def diagnostic_tree_sha256(path: Path, cache_dir: Path | None = None,
                           min_bytes: int = 256 * 1024 * 1024) -> tuple[str, str]:
    """`tree_sha256` for diagnostic runs, reusing the digest of an unchanged tree.

    Returns the digest and its source, "content" or "stat_cache". Official runs
    must call `tree_sha256`: file metadata is not evidence of file contents.
    """
    path = Path(path).resolve()
    if cache_dir is None:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
        cache_dir = Path(base) / "inkwell-eval" / "checkpoints"
    entry = cache_dir / f"{sha256_bytes(os.fsencode(path))}.json"
    before = _tree_state(path) if path.exists() else []
    if sum(row[3] for row in before) < min_bytes:
        return tree_sha256(path), "content"
    try:
        saved = json.loads(entry.read_text(encoding="utf-8"))
        if saved["state"] == before and is_sha256(saved["sha256"]):
            return saved["sha256"], "stat_cache"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    digest = tree_sha256(path)
    # A file changed during or just before hashing may share its timestamp with a later write.
    settled = time.time_ns() - max(max(row[4], row[5]) for row in before) > 2_000_000_000
    if settled and _tree_state(path) == before:
        temporary = entry.with_suffix(f".{os.getpid()}.tmp")
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps({"path": str(path), "sha256": digest, "state": before}), encoding="utf-8")
            os.replace(temporary, entry)
        except OSError:
            with contextlib.suppress(OSError):
                temporary.unlink()
    return digest, "content"


def is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def critical_grader_files(eval_root: Path) -> dict[str, str]:
    """Hash every runtime file of the trusted harness (excluding tests)."""
    eval_root = Path(eval_root).resolve()
    files: list[Path] = []
    entry = eval_root / "evaluator.py"
    if entry.is_file():
        files.append(entry)
    package_dir = eval_root / "inkwell_eval"
    if package_dir.is_dir():
        for path in sorted(package_dir.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            # Ignore transient editor/writer temp files and hidden swap files.
            if path.name.startswith(".") or path.suffix in (".tmp", ".swp"):
                continue
            files.append(path)
    result: dict[str, str] = {}
    for path in files:
        rel = path.relative_to(eval_root).as_posix()
        result[rel] = sha256_file(path)
    if not result:
        raise TrustError(f"no grader files found under {eval_root}")
    return result


def build_anchor_payload(eval_root: Path, manifest_sha256: str, issued_by: str = "maintainer",
                         issued_at: str | None = None) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND_ANCHOR,
        "issued_by": issued_by,
        "issued_at": issued_at or datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_sha256,
        "grader_files": critical_grader_files(eval_root),
    }


def _load_json(path: Path, label: str) -> tuple[dict[str, Any], str]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TrustError(f"cannot read {label} at {path}: {exc}") from exc
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise TrustError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise TrustError(f"{label} must be a JSON object")
    return obj, sha256_bytes(raw)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TrustError(message)


def validate_anchor(anchor: dict[str, Any], eval_root: Path) -> None:
    _require(anchor.get("schema_version") == SCHEMA_VERSION, "anchor schema_version mismatch")
    _require(anchor.get("kind") == KIND_ANCHOR, "anchor kind mismatch")
    _require(isinstance(anchor.get("issued_by"), str) and bool(anchor["issued_by"].strip()),
             "anchor.issued_by must be a non-empty string")
    _require(isinstance(anchor.get("issued_at"), str) and bool(anchor["issued_at"].strip()),
             "anchor.issued_at must be a non-empty string")
    _require(is_sha256(anchor.get("manifest_sha256")), "anchor.manifest_sha256 must be a sha256 hex digest")
    declared = anchor.get("grader_files")
    _require(isinstance(declared, dict) and bool(declared), "anchor.grader_files must be a non-empty object")
    actual = critical_grader_files(eval_root)
    if set(declared.keys()) != set(actual.keys()):
        missing = sorted(set(actual) - set(declared))
        extra = sorted(set(declared) - set(actual))
        raise TrustError(f"anchor grader_files set mismatch; missing={missing} extra={extra}")
    for rel, expected in declared.items():
        _require(is_sha256(expected), f"anchor.grader_files[{rel}] is not a sha256 hex digest")
        if actual[rel] != expected:
            raise TrustError(f"grader file hash mismatch for {rel}: anchor={expected} actual={actual[rel]}")


def _parse_effort_value(value: Any, where: str) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not (0.0 <= float(value) <= 0.99):
            raise TrustError(f"{where} must be in [0.0, 0.99]")
        return str(float(value))
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _EFFORT_VALUES:
            return text
        try:
            number = float(text)
        except ValueError as exc:
            raise TrustError(f"{where} is not a valid effort: {value!r}") from exc
        if not (0.0 <= number <= 0.99):
            raise TrustError(f"{where} must be in [0.0, 0.99]")
        return text
    raise TrustError(f"{where} must be a string or number")


def validate_manifest(manifest: dict[str, Any], manifest_path: Path, candidate_root: Path) -> dict[str, Any]:
    _require(manifest.get("schema_version") == SCHEMA_VERSION, "manifest schema_version mismatch")
    _require(manifest.get("kind") == KIND_MANIFEST, "manifest kind mismatch")
    _require(manifest.get("official") is True, "manifest must declare official=true")
    _require(isinstance(manifest.get("manifest_id"), str) and bool(manifest["manifest_id"].strip()),
             "manifest.manifest_id must be a non-empty string")
    if is_under(manifest_path, candidate_root):
        raise TrustError(
            f"manifest path {manifest_path} is inside the candidate/evaluated root {candidate_root}; "
            "official manifests must live outside candidate control"
        )

    suite = manifest.get("suite")
    _require(isinstance(suite, dict), "manifest.suite must be an object")
    suite_name = suite.get("name")
    _require(isinstance(suite_name, str) and bool(suite_name.strip()), "suite.name required")
    if suite_name not in SUITE_FAMILIES:
        raise TrustError(
            f"unsupported suite name {suite_name!r}; expected one of {list(SUITE_FAMILIES)}"
        )
    _require(isinstance(suite.get("suite_seed"), int) and not isinstance(suite["suite_seed"], bool),
             "suite.suite_seed must be an integer")
    _require(isinstance(suite.get("task_count"), int) and not isinstance(suite["task_count"], bool)
             and 1 <= suite["task_count"] <= 64, "suite.task_count must be an integer in 1..64")
    families = suite.get("families")
    _require(isinstance(families, list) and bool(families), "suite.families must be a non-empty list")
    _require(all(isinstance(f, str) and f in ALL_FAMILIES for f in families),
             f"suite.families must be a subset of {list(ALL_FAMILIES)}")
    _require(len(set(families)) == len(families), "suite.families must not contain duplicates")
    if suite_name in CANONICAL_SUITE_FAMILIES:
        expected_families = list(CANONICAL_SUITE_FAMILIES[suite_name])
        _require(
            families == expected_families,
            f"canonical suite {suite_name!r} requires exactly one family "
            f"{expected_families[0]!r}",
        )
    else:
        _require(
            all(f in LEGACY_SUITE_FAMILIES for f in families),
            f"legacy suite {suite_name!r} families must be a subset of "
            f"{list(LEGACY_SUITE_FAMILIES)}",
        )
    try:
        derived_suite = get_suite_name(families)
    except ValueError as exc:
        raise TrustError(str(exc)) from exc
    _require(derived_suite == suite_name,
             f"suite.families {families!r} identify suite {derived_suite!r}, not {suite_name!r}")
    fresh_split_from_manifest(manifest)
    canonical_suite = suite_name in CANONICAL_SUITE_FAMILIES

    model = manifest.get("model")
    _require(isinstance(model, dict), "manifest.model must be an object")
    _require(is_sha256(model.get("checkpoint_sha256")), "model.checkpoint_sha256 must be a sha256 hex digest")

    surface = manifest.get("surface")
    _require(surface in ("run", "serve"), "manifest.surface must be 'run' or 'serve'")
    if canonical_suite:
        _require(surface == "serve",
                 f"canonical suite {suite_name!r} requires manifest.surface='serve'")

    cells = manifest.get("cells")
    _require(isinstance(cells, list) and 1 <= len(cells) <= 8, "manifest.cells must contain 1..8 cells")
    seen_names: set[str] = set()
    for i, cell in enumerate(cells):
        _require(isinstance(cell, dict), f"cells[{i}] must be an object")
        name = cell.get("name")
        _require(isinstance(name, str) and bool(name.strip()), f"cells[{i}].name required")
        _require(name not in seen_names, f"duplicate cell name {name!r}")
        seen_names.add(name)
        _require(cell.get("profile") in ("desktop", "dedicated"),
                 f"cells[{i}].profile must be 'desktop' or 'dedicated'")
        ctx = cell.get("ctx")
        _require(isinstance(ctx, int) and not isinstance(ctx, bool) and 1 <= ctx <= 1 << 21,
                 f"cells[{i}].ctx out of range")
        _parse_effort_value(cell.get("effort", "none"), f"cells[{i}].effort")
        kv = cell.get("kv_mode")
        _require(kv is None or kv in ("nvfp4_ram", "fp16_vram"),
                 f"cells[{i}].kv_mode must be nvfp4_ram, fp16_vram, or null")

    sampling = manifest.get("sampling")
    _require(isinstance(sampling, dict), "manifest.sampling must be an object")
    temperature = sampling.get("temperature")
    _require(isinstance(temperature, (int, float)) and not isinstance(temperature, bool)
             and float(temperature) == float(temperature) and 0.0 < float(temperature) <= 2.0,
             "sampling.temperature must be finite and in (0.0, 2.0]; official runs never use temperature 0")
    top_p = sampling.get("top_p")
    _require(isinstance(top_p, (int, float)) and not isinstance(top_p, bool)
             and float(top_p) == float(top_p) and 0.0 < float(top_p) <= 1.0,
             "sampling.top_p must be finite and in (0.0, 1.0]")
    top_k = sampling.get("top_k")
    _require(isinstance(top_k, int) and not isinstance(top_k, bool) and (top_k == 0 or top_k >= 2),
             "sampling.top_k must be zero or an integer >= 2; top_k=1 is greedy")
    min_p = sampling.get("min_p")
    _require(isinstance(min_p, (int, float)) and not isinstance(min_p, bool)
             and float(min_p) == float(min_p) and 0.0 <= float(min_p) < 1.0,
             "sampling.min_p must be finite and in [0.0, 1.0)")
    max_tokens = sampling.get("max_tokens")
    _require(isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens >= 1,
             "sampling.max_tokens must be an integer >= 1")
    seed_base = sampling.get("seed_base")
    _require(isinstance(seed_base, int) and not isinstance(seed_base, bool) and seed_base >= 0,
             "sampling.seed_base must be an integer >= 0")
    stop = sampling.get("stop", [])
    _require(isinstance(stop, list) and len(stop) <= 4 and all(isinstance(s, str) and s for s in stop),
             "sampling.stop must be a list of at most 4 non-empty strings")
    if canonical_suite:
        _require(not stop, f"canonical suite {suite_name!r} must not set sampling.stop overrides")

    policy = manifest.get("policy")
    _require(isinstance(policy, dict), "manifest.policy must be an object")
    timeout = policy.get("timeout_s")
    _require(isinstance(timeout, (int, float)) and not isinstance(timeout, bool)
             and 0 < float(timeout) <= 3600, "policy.timeout_s must be in (0, 3600]")
    max_output = policy.get("max_output_bytes")
    _require(isinstance(max_output, int) and not isinstance(max_output, bool)
             and 1024 <= max_output <= 16 * 1024 * 1024,
             "policy.max_output_bytes must be an integer in 1024..16777216")
    startup = policy.get("server_startup_timeout_s", 240)
    _require(isinstance(startup, (int, float)) and not isinstance(startup, bool)
             and 0 < float(startup) <= 3600, "policy.server_startup_timeout_s must be in (0, 3600]")
    margin = policy.get("quality_margin_tasks", 0)
    _require(isinstance(margin, int) and not isinstance(margin, bool) and 0 <= margin <= suite["task_count"],
             "policy.quality_margin_tasks must be an integer in 0..task_count")
    if canonical_suite:
        _require(margin == 0,
                 f"canonical suite {suite_name!r} requires policy.quality_margin_tasks=0 "
                 "(zero quality loss)")
    threshold = policy.get("speedup_threshold_pct", 0.0)
    _require(isinstance(threshold, (int, float)) and not isinstance(threshold, bool)
             and math.isfinite(float(threshold)) and float(threshold) >= 0.0,
             "policy.speedup_threshold_pct must be finite and >= 0")
    _require(policy.get("require_reference_qualification", True) is True,
             "policy.require_reference_qualification must be true for official runs")
    _require(policy.get("require_trust_anchor", True) is True,
             "policy.require_trust_anchor must be true for official runs")
    _require(policy.get("allow_diagnostic_overrides", False) is False,
             "policy.allow_diagnostic_overrides must be false for official runs")
    rounds = policy.get("serve_tasks_per_round")
    _require(rounds is None or (isinstance(rounds, int) and not isinstance(rounds, bool) and rounds >= 1),
             "policy.serve_tasks_per_round must be null or a positive integer")

    baseline = manifest.get("baseline")
    _require(isinstance(baseline, dict), "manifest.baseline must be an object")
    _require(is_sha256(baseline.get("binary_sha256")), "baseline.binary_sha256 must be a sha256 hex digest")

    env = manifest.get("env", {})
    _require(isinstance(env, dict), "manifest.env must be an object")
    for key, value in env.items():
        _require(isinstance(key, str) and key and isinstance(value, str),
                 "manifest.env keys and values must be strings")
        _require(key.startswith("INKWELL_") or key in ("CUDA_VISIBLE_DEVICES",),
                 f"manifest.env key {key!r} is not an allowed runtime key")

    return manifest


def load_trust(manifest_path: Path, anchor_path: Path, eval_root: Path, candidate_root: Path) -> dict[str, Any]:
    """Validate an official manifest against an external trust anchor."""
    manifest_path = Path(manifest_path)
    anchor_path = Path(anchor_path)
    for label, path in (("manifest", manifest_path), ("trust anchor", anchor_path)):
        if is_under(path, candidate_root):
            raise TrustError(
                f"{label} path {path} is inside the candidate/evaluated root {candidate_root}; "
                "official trust files must live outside candidate control"
            )
    anchor, anchor_sha = _load_json(anchor_path, "trust anchor")
    validate_anchor(anchor, eval_root)
    manifest, manifest_sha = _load_json(manifest_path, "manifest")
    if manifest_sha != anchor["manifest_sha256"]:
        raise TrustError(
            f"manifest sha256 {manifest_sha} does not match trust anchor manifest_sha256 "
            f"{anchor['manifest_sha256']}"
        )
    validate_manifest(manifest, manifest_path, candidate_root)
    return {
        "manifest": manifest,
        "anchor": anchor,
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": manifest_sha,
        "anchor_path": str(anchor_path.resolve()),
        "anchor_sha256": anchor_sha,
    }


def sampling_from_manifest(manifest: dict[str, Any]) -> SamplingSpec:
    s = manifest["sampling"]
    return SamplingSpec(
        temperature=float(s["temperature"]),
        top_p=float(s["top_p"]),
        top_k=int(s["top_k"]),
        min_p=float(s["min_p"]),
        max_tokens=int(s["max_tokens"]),
        seed_base=int(s["seed_base"]),
        stop=tuple(s.get("stop", [])),
    )


def policy_from_manifest(manifest: dict[str, Any]) -> PolicySpec:
    p = manifest["policy"]
    return PolicySpec(
        timeout_s=float(p["timeout_s"]),
        max_output_bytes=int(p["max_output_bytes"]),
        server_startup_timeout_s=float(p.get("server_startup_timeout_s", 240)),
        serve_tasks_per_round=p.get("serve_tasks_per_round"),
    )


def cells_from_manifest(manifest: dict[str, Any]) -> list[CellSpec]:
    cells = []
    for cell in manifest["cells"]:
        cells.append(
            CellSpec(
                name=cell["name"],
                profile=cell["profile"],
                ctx=int(cell["ctx"]),
                effort=_parse_effort_value(cell.get("effort", "none"), "effort"),
                kv_mode=cell.get("kv_mode"),
            )
        )
    return cells


def certification_limits() -> list[str]:
    return [
        "Build provenance: binary file hashes are verified, but this harness cannot certify that a "
        "binary was compiled from a claimed source revision, toolchain, feature set, or flags.",
        "Trust anchor integrity: the harness verifies grader files and the manifest against the "
        "supplied anchor; it cannot certify that the anchor, Python interpreter, Node/Playwright "
        "runtime, operating system, or host itself is uncompromised.",
        "Candidate sandbox limits: Linux namespace isolation limits visible files and network. "
        "The platform kernel, GPU driver, read-only system runtime, and mounted checkpoint are trusted.",
        "Task secrecy still requires the maintainer to keep seeds and calibration artifacts private.",
        "Fresh-split seed privacy: the fresh split seed is drawn from the host CSPRNG at invocation "
        "time and recorded in the private official receipt; publishing that receipt or its logs "
        "reveals the round's fresh split.",
        "Browser isolation scope: candidate HTML runs in a fresh offline headless browser context "
        "with network requests aborted and assertions in a CDP isolated world; this does not "
        "certify against headless-browser engine vulnerabilities or host-level compromise.",
        "Hardware and checkpoint: hardware identity is advisory; checkpoint identity is a hash of "
        "the supplied path's files; GPU execution correctness and kernel math are not certified.",
        "Measurement: timings are external monotonic wall-clock measurements on this host and are "
        "not independently attested; scheduler, thermal, and background-load interference remain. "
        "Candidate-reported usage, stats and resolved provenance are not independent attestation. "
        "Only the external artifact oracle and elapsed time contribute to reward.",
    ]


def certification_block(trust_info: dict[str, Any], protocol_valid: bool) -> dict[str, Any]:
    return {
        "protocol_valid": protocol_valid,
        "trust_anchor_verified": True,
        "manifest_independent_of_candidate": True,
        "manifest_path": trust_info["manifest_path"],
        "manifest_sha256": trust_info["manifest_sha256"],
        "anchor_path": trust_info["anchor_path"],
        "anchor_sha256": trust_info["anchor_sha256"],
        "not_certified": certification_limits(),
    }
