"""Reject explicit fast-math flags in production build configuration."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(
    r"(?<![\w-])(?:--?use_fast_math|-ffast-math|-Ofast|-ffinite-math-only|"
    r"-funsafe-math-optimizations)(?![\w-])"
)


def main() -> int:
    files = [*ROOT.glob("crates/*/build.rs"), ROOT / "inkwell-cli/build.rs"]
    files += list(ROOT.glob(".cargo/*.toml"))
    files.append(ROOT / "install.sh")
    cuda = ROOT / "crates/inkwell-cuda"
    for pattern in ("*.py", "*.sh", "*.cmake", "CMakeLists.txt", "Makefile"):
        files.extend(cuda.rglob(pattern))
    bad = False
    for path in sorted(files):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith(("//", "#")):
                continue
            if match := FORBIDDEN.search(line):
                print(f"{path.relative_to(ROOT)}:{number}: prohibited flag {match[0]}")
                bad = True
    return int(bad)


if __name__ == "__main__":
    sys.exit(main())
