"""Pure-stdlib tiktoken BPE for the Qwen4 model dir (encode + decode).

Load: python3 tok.py <model_dir> encode "text"   -> space-separated ids
      python3 tok.py <model_dir> decode 12 34 56 -> text on stdout

The pre-tokenize regex is translated from tokenizer_config.json with
approximations for \\p{L}/\\p{M} (python re lacks \\p classes); chunk-level
BPE follows tiktoken's greedy lowest-rank merge exactly.
"""

import base64
import json
import re
import sys
from pathlib import Path

# unicode letters (\p{L} plus a few \p{M} marks; an approximation)
LETTERS = r"[^\W\d_]"


def load(model_dir: str):
    cfg = json.loads((Path(model_dir) / "tokenizer_config.json").read_text())
    ranks: dict[bytes, int] = {}
    with open(Path(model_dir) / "tiktoken.model", "rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tok_b64, rank = line.split(b" ")
            ranks[base64.b64decode(tok_b64)] = int(rank)
    specials = sorted(
        (int(tid), v["content"])
        for tid, v in cfg.get("added_tokens_decoder", {}).items()
    )
    return cfg["pretokenize_regex"], ranks, specials


def pattern() -> re.Pattern:
    # [^\r\n\p{L}\p{N}]? as a char class cannot nest the letters class, so
    # the negations are expressed with lookaheads instead.
    not_letter = r"(?![^\W\d_])(?!\d)"
    return re.compile(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        rf"|(?:(?![\r\n]){not_letter}.)?[^\W\d_]+"
        rf"|\d| ?(?:{not_letter}(?!\s).)+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )


PATTERN = pattern()


def bpe(chunk: bytes, ranks: dict[bytes, int]) -> list[int]:
    parts = [bytes([b]) for b in chunk]
    while len(parts) > 1:
        best = None
        best_rank = None
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best = i
        if best is None:
            break
        parts[best : best + 2] = [parts[best] + parts[best + 1]]
    out = []
    for p in parts:
        r = ranks.get(p)
        if r is None:
            raise ValueError(f"chunk piece {p!r} not in vocab")
        out.append(r)
    return out


def encode(text: str, ranks, specials) -> list[int]:
    by_content = sorted(((c, i) for i, c in specials), key=lambda kv: -len(kv[0]))
    ids: list[int] = []
    i = 0
    while i < len(text):
        hit = None
        for c, tid in by_content:
            if text.startswith(c, i):
                hit = (tid, len(c))
                break
        if hit is not None:
            ids.append(hit[0])
            i += hit[1]
            continue
        m = PATTERN.match(text, i)
        if m is None:
            chunk = text[i].encode("utf-8")
            i += 1
        else:
            chunk = m.group(0).encode("utf-8")
            i = m.end()
        ids.extend(bpe(chunk, ranks))
    return ids


def decode(ids, ranks, specials) -> str:
    back = {r: b for b, r in ranks.items()}
    spec = {i: c.encode("utf-8") for i, c in specials}
    out = bytearray()
    for t in ids:
        out += spec.get(t) or back[t]
    return out.decode("utf-8", errors="replace")


if __name__ == "__main__":
    model_dir, mode = sys.argv[1], sys.argv[2]
    _, RANKS, SPECS = load(model_dir)
    if mode == "encode":
        print(" ".join(str(t) for t in encode(" ".join(sys.argv[3:]), RANKS, SPECS)))
    else:
        sys.stdout.write(decode([int(t) for t in sys.argv[3:]], RANKS, SPECS))
