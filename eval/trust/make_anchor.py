#!/usr/bin/env python3
"""Create an external trust anchor pinning a manifest and the grader files.

Run this from a trusted checkout, then move/copy the resulting anchor outside
the candidate repository before an official evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parent.parent
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from inkwell_eval.trust import build_anchor_payload, sha256_bytes  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Create an Inkwell eval trust anchor")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--issued-by", default="maintainer")
    args = parser.parse_args()
    manifest_path = Path(args.manifest)
    raw = manifest_path.read_bytes()
    anchor = build_anchor_payload(EVAL_ROOT, sha256_bytes(raw), issued_by=args.issued_by)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(anchor, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote trust anchor {out} (manifest sha256 {anchor['manifest_sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
