#!/usr/bin/env python3
"""Pure-Python stdlib sm_61 CH2 SASS patcher & in-place loop NOP compactor.

Zero external dependencies (no CuAssembler, no pyelftools): parses ELF64 cubins
with ``struct``, applies the exact high-half and low-half XMAD rewrites from
``patch_sass.py`` inside each target kernel's ``.text.*`` section, compacts
the 32 retired NOPs out of each CH2 hot loop (moving them immediately after
the loop's backward ``BRA`` so every address outside the loop stays fixed),
transfers Maxwell/Pascal control bits identically to
``reasm_remove_loop_nops.py``, updates the backward ``BRA`` offset and
``.nv.info.*`` ``COOP/SHFL`` offsets, and verifies the result with
``cuobjdump``.

Usage: compact_sm61.py <obj> <output.cubin> <workdir> [cuda-home]
"""
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import traceback
from collections import Counter
from pathlib import Path

NOP_WORD = 0x50B0000000070F00
# Maxwell/Pascal 21-bit control word for trailing NOPs outside hot loops:
# stall=1, yield=1 (no-yield '-'), wrt=7 (none), rd=7 (none), wait=0, reuse=0.
NOP_CTRL = 1 | (1 << 4) | (7 << 5) | (7 << 8)
CTRL_MASK = 0x1FFFFF

KERNELS = ("gemv_moe_s", "gemv_sf_ch2", "gemv_batchf")
EXPECTED_LOOPS = {
    "gemv_moe_s": 12,
    "gemv_sf_ch2": 3,
    "gemv_batchf": 3,
}
SHIFT_SETS = {
    frozenset((2, 3, 5, 6, 8, 9, 11)): "K1.5",
    frozenset((2, 4, 6, 8, 10, 12, 14)): "K2",
    frozenset((3, 5, 8, 10, 13, 15, 18)): "K2.5",
    frozenset((4, 7, 11, 14, 18, 21, 25)): "K3.5",
    frozenset((3, 6, 9, 12, 15, 18, 21)): "K3",
    frozenset((4, 8, 12, 16, 20, 24, 28)): "K4",
}
FORBIDDEN_INNER_OPS = frozenset({
    "BRA", "BRX", "SSY", "SYNC", "PBK", "PCNT", "PRET", "EXIT",
    "CAL", "JCAL", "RET", "BPT", "JMP", "JMX", "BAR",
})

INS_RE = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?);\s*/\*\s*(0x[0-9a-f]+)\s*\*/")
FAKE_RE = re.compile(r"XMAD\s+R\d+,\s+(R\d+)(?:\.reuse)?,\s+0x83dc,\s+(R\d+)\s*;")
LP_RE = re.compile(r"XMAD\s+(R\d+),\s+(R\d+)\.H1(?:\.reuse)?,\s+0xd12d,\s+RZ\s*;")
LOW_MUL_RE = re.compile(r"XMAD\s+(R\d+),\s+(R\d+)(?:\.reuse)?,\s+0x83dc,\s+RZ\s*;")
LOW_PSL_RE = re.compile(r"XMAD\.PSL\.CLO\s+(R\d+),\s+(R\d+)(?:\.reuse)?,\s+0x1,\s+RZ\s*;")
HEX_ADDR_RE = re.compile(r"\b0x([0-9a-fA-F]+)\b")


class CompactFail(Exception):
    pass


# ---- minimal ELF64 reader ---------------------------------------------------

def parse_elf64_sections(data: bytes) -> dict[str, tuple[int, int]]:
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise CompactFail("not a little-endian ELF64 cubin")
    e_shoff, _e_flags, _e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = (
        struct.unpack_from("<QIHHHHHH", data, 40)
    )
    if e_shentsize < 64 or e_shnum == 0 or e_shstrndx >= e_shnum:
        raise CompactFail("invalid ELF64 section header table")
    raw_secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        if off + 64 > len(data):
            raise CompactFail("truncated ELF64 section header")
        sh_name, _sh_type, _sh_flags, _sh_addr, sh_offset, sh_size = struct.unpack_from(
            "<IIQQQQ", data, off
        )
        raw_secs.append((sh_name, sh_offset, sh_size))
    _sn, str_off, str_size = raw_secs[e_shstrndx]
    strtab = data[str_off:str_off + str_size]
    out: dict[str, tuple[int, int]] = {}
    for sh_name, sh_offset, sh_size in raw_secs:
        end = strtab.find(b"\x00", sh_name)
        name = strtab[sh_name:end if end >= 0 else len(strtab)].decode("utf-8", errors="replace")
        if name:
            out[name] = (sh_offset, sh_size)
    return out


def find_one_section(sections: dict[str, tuple[int, int]], prefix: str, kernel: str) -> tuple[str, int, int]:
    hits = [(n, off, sz) for n, (off, sz) in sections.items() if n.startswith(prefix) and kernel in n]
    if len(hits) != 1:
        raise CompactFail(f"{kernel}: expected one {prefix} section, found {len(hits)}: {[h[0] for h in hits]}")
    return hits[0]


# ---- cuobjdump helpers ------------------------------------------------------

def run_cmd(cmd: list[str], cwd: Path, log: Path, capture: bool = False) -> str:
    res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
                         stderr=subprocess.STDOUT if capture else subprocess.PIPE, text=True)
    if capture:
        log.write_text(res.stdout or "")
    elif res.returncode != 0:
        log.write_text(res.stderr or "")
    if res.returncode != 0:
        raise CompactFail(f"command failed rc={res.returncode}: {' '.join(cmd)}")
    return res.stdout or ""


def parse_sass_funcs(sass: str) -> dict[str, list[tuple[int, str, str, int]]]:
    funcs: dict[str, list[tuple[int, str, str, int]]] = {}
    chunks = re.split(r"\n\s*Function : ", sass)[1:]
    for chunk in chunks:
        header = chunk.split("\n", 1)[0].strip()
        ins = []
        for line in chunk.splitlines():
            m = INS_RE.search(line)
            if not m:
                continue
            addr = int(m.group(1), 16)
            full = m.group(2).replace("{", " ").replace("}", " ").strip()
            word = int(m.group(3), 16)
            op = re.sub(r"^@!?P\d\s+", "", full).split()[0].split(".")[0]
            ins.append((addr, op, full, word))
        funcs[header] = ins
    return funcs


def get_func(funcs: dict[str, list[tuple[int, str, str, int]]], kernel: str) -> list[tuple[int, str, str, int]]:
    hits = [v for k, v in funcs.items() if kernel in k]
    if len(hits) != 1:
        raise CompactFail(f"expected one {kernel} SASS function, found {len(hits)}")
    return hits[0]


# ---- exact patch_sass.py rewrites inside .text.* ----------------------------

def rewrite_fake(word: int) -> int:
    word &= ~(0xFFFF << 20)
    word |= 0xD12D << 20
    word |= 1 << 53  # source operand .H1
    word &= ~(0xFF << 39)
    word |= 0xFF << 39  # addend RZ
    return word


def rewrite_low_psl(word: int, src_reg: int) -> int:
    word &= ~(0xFF << 8)
    word |= src_reg << 8
    word &= ~(0xFFFF << 20)
    word |= 0x83DC << 20
    word &= ~(1 << 50)  # clear CLO: direct XMAD.PSL form
    return word


def apply_xmad_patches(
    data: bytearray,
    sections: dict[str, tuple[int, int]],
    funcs: dict[str, list[tuple[int, str, str, int]]],
) -> tuple[dict[str, set[int]], dict[str, int]]:
    retired_nops: dict[str, set[int]] = {}
    stats = {"fake": 0, "lp": 0, "low_pairs": 0}
    for kernel in KERNELS:
        _sec_name, sec_off, sec_size = find_one_section(sections, ".text.", kernel)
        ins = get_func(funcs, kernel)
        fakes: list[tuple[int, int, str, str]] = []
        used: set[tuple[str, str]] = set()
        for addr, _op, full, word in ins:
            if "XMAD.PSL" in full:
                continue
            m = FAKE_RE.search(full + " ;")
            if m:
                src, addend = m.groups()
                fakes.append((addr, word, src, addend))
                used.add((addend, src))
        lps: list[tuple[int, int]] = []
        for addr, _op, full, word in ins:
            if "XMAD.PSL" in full:
                continue
            m = LP_RE.search(full + " ;")
            if m and (m.group(1), m.group(2)) in used:
                lps.append((addr, word))

        muls: list[tuple[str, int, int, int]] = []
        low_pairs: list[tuple[int, int, int, int, int]] = []
        for addr, _op, full, word in ins:
            if "XMAD.PSL" in full:
                m = LOW_PSL_RE.search(full + " ;")
                if m and ".H1" not in full:
                    _dst, src = m.groups()
                    for j in range(len(muls) - 1, -1, -1):
                        if muls[j][0] == src:
                            _md, msrc_num, maddr, mword = muls[j]
                            low_pairs.append((maddr, mword, addr, word, msrc_num))
                            break
                continue
            m = LOW_MUL_RE.search(full + " ;")
            if m:
                dst, src = m.groups()
                muls.append((dst, int(src[1:]), addr, word))

        nops_set: set[int] = set()
        def write_inst(rel_addr: int, expect: int, new_word: int) -> None:
            if rel_addr < 0 or rel_addr + 8 > sec_size:
                raise CompactFail(f"{kernel}: patch offset {rel_addr:#x} out of section bounds")
            pos = sec_off + rel_addr
            got = struct.unpack_from("<Q", data, pos)[0]
            if got != expect:
                raise CompactFail(f"{kernel}: word mismatch at {rel_addr:#x}: got {got:#x} want {expect:#x}")
            struct.pack_into("<Q", data, pos, new_word)

        for addr, word, _src, _add in fakes:
            write_inst(addr, word, rewrite_fake(word))
        for addr, word in lps:
            write_inst(addr, word, NOP_WORD)
            nops_set.add(addr)
        for maddr, mword, paddr, pword, src_num in low_pairs:
            write_inst(maddr, mword, NOP_WORD)
            write_inst(paddr, pword, rewrite_low_psl(pword, src_num))
            nops_set.add(maddr)

        retired_nops[kernel] = nops_set
        stats["fake"] += len(fakes)
        stats["lp"] += len(lps)
        stats["low_pairs"] += len(low_pairs)

    if stats["fake"] < 100 or stats["lp"] < 100:
        raise CompactFail(f"too few CH2 patch sites: {stats}")
    return retired_nops, stats


# ---- sm_61 control-word / bundle helpers ------------------------------------

def unpack_ctrl(c: int) -> tuple[int, int, int, int, int, int]:
    stall = c & 0xF
    yield_bit = (c >> 4) & 1  # 0 = Y (yield), 1 = - (no yield)
    wrt = (c >> 5) & 7
    rd = (c >> 8) & 7
    wait = (c >> 11) & 0x3F
    reuse = (c >> 17) & 0xF
    return stall, yield_bit, wrt, rd, wait, reuse


def pack_ctrl(stall: int, yield_bit: int, wrt: int, rd: int, wait: int, reuse: int) -> int:
    return (
        (stall & 0xF)
        | ((yield_bit & 1) << 4)
        | ((wrt & 7) << 5)
        | ((rd & 7) << 8)
        | ((wait & 0x3F) << 11)
        | ((reuse & 0xF) << 17)
    )


def read_inst_slots(data: bytes, sec_off: int, sec_size: int) -> list[tuple[int, int, int]]:
    if sec_size % 32 != 0:
        raise CompactFail(f".text size {sec_size} is not a multiple of 32 bytes")
    slots: list[tuple[int, int, int]] = []
    for boff in range(0, sec_size, 32):
        qctrl, i0, i1, i2 = struct.unpack_from("<QQQQ", data, sec_off + boff)
        if qctrl >> 63:
            raise CompactFail(f"unexpected control bit 63 set at bundle {boff:#x}")
        slots.append((boff + 8, qctrl & CTRL_MASK, i0))
        slots.append((boff + 16, (qctrl >> 21) & CTRL_MASK, i1))
        slots.append((boff + 24, (qctrl >> 42) & CTRL_MASK, i2))
    return slots


def write_inst_slots(data: bytearray, sec_off: int, slots: list[tuple[int, int, int]]) -> None:
    if len(slots) % 3 != 0:
        raise CompactFail("slot count is not a multiple of 3")
    for k in range(0, len(slots), 3):
        boff = (k // 3) * 32
        _a0, c0, i0 = slots[k]
        _a1, c1, i1 = slots[k + 1]
        _a2, c2, i2 = slots[k + 2]
        qctrl = (c0 & CTRL_MASK) | ((c1 & CTRL_MASK) << 21) | ((c2 & CTRL_MASK) << 42)
        struct.pack_into("<QQQQ", data, sec_off + boff, qctrl, i0, i1, i2)


# ---- loop detection & in-place compaction -----------------------------------

def detect_loops(
    ins: list[tuple[int, str, str, int]],
    kernel: str,
    want_nops: int,
) -> list[dict]:
    rows = []
    for addr, op, full, _word in ins:
        if op != "BRA":
            continue
        m = re.search(r"0x([0-9a-f]+)", full)
        if not m:
            continue
        target = int(m.group(1), 16)
        if target >= addr:
            continue
        body = [x for x in ins if target <= x[0] <= addr]
        cnt = Counter(o for _, o, _, _ in body)
        psl = sum(1 for _, _, f, _ in body if f.startswith("XMAD.PSL") and "0x83dc" in f)
        if cnt["NOP"] != want_nops or psl != 32:
            continue
        shifts = [
            int(im[0], 16)
            for _, o, f, _ in body
            if o == "SHF"
            for im in [re.findall(r",\s*0x([0-9a-f]+),", f)]
            if im
        ]
        k = SHIFT_SETS.get(frozenset(shifts), "unknown")
        if k == "unknown":
            if cnt["SHF"] == 24 and cnt["PRMT"] in (4, 8):
                k = "K2"
            elif cnt["SHF"] == 8 and cnt["PRMT"] in (4, 20):
                k = "K4"
        if k == "unknown":
            continue
        rows.append({"start": target, "end": addr, "k": k, "cnt": cnt, "len": len(body)})
    rows.sort(key=lambda r: (r["start"], r["end"]))
    want = EXPECTED_LOOPS[kernel]
    if len(rows) != want or len({(r["start"], r["end"]) for r in rows}) != want:
        raise CompactFail(f"{kernel}: expected {want} CH2 loops (nop={want_nops}), got {len(rows)}: {rows}")
    for i in range(len(rows) - 1):
        if rows[i]["end"] >= rows[i + 1]["start"]:
            raise CompactFail(f"{kernel}: overlapping CH2 loops {rows[i]} vs {rows[i + 1]}")
    return rows


def sext24(v: int) -> int:
    v &= 0xFFFFFF
    return v - 0x1000000 if (v & 0x800000) else v


def encode_bra_rel(old_word: int, bra_addr: int, target_addr: int) -> int:
    delta = target_addr - (bra_addr + 8)
    if delta < -0x800000 or delta > 0x7FFFFF or (delta & 7) != 0:
        raise CompactFail(f"BRA delta {delta:#x} out of range or misaligned ({bra_addr:#x} -> {target_addr:#x})")
    return (old_word & ~(0xFFFFFF << 20)) | ((delta & 0xFFFFFF) << 20)


def verify_bra_encoding(ins: list[tuple[int, str, str, int]], kernel: str) -> None:
    checked = 0
    for addr, op, full, word in ins:
        if op != "BRA":
            continue
        m = re.search(r"0x([0-9a-f]+)", full)
        if not m:
            continue
        target = int(m.group(1), 16)
        imm = sext24((word >> 20) & 0xFFFFFF)
        if (addr + 8) + imm != target:
            raise CompactFail(
                f"{kernel}: BRA encoding self-check failed at {addr:#x}: "
                f"word={word:#x} imm={imm:#x} target={target:#x}"
            )
        checked += 1
    if checked == 0:
        raise CompactFail(f"{kernel}: no BRA instructions found for encoding check")


def compact_kernel_loops(
    data: bytearray,
    sections: dict[str, tuple[int, int]],
    ins: list[tuple[int, str, str, int]],
    kernel: str,
    retired_nops: set[int],
) -> tuple[list[dict], dict[int, int]]:
    verify_bra_encoding(ins, kernel)
    loops = detect_loops(ins, kernel, want_nops=32)

    # Reject any external jump into the interior of a compacted loop.
    for lp in loops:
        lo, hi = lp["start"], lp["end"]
        for addr, op, full, _word in ins:
            if lo <= addr <= hi:
                if addr != hi and op in FORBIDDEN_INNER_OPS:
                    raise CompactFail(f"{kernel} {lp['k']}: forbidden inner op {op} at {addr:#x}")
                continue
            if op in ("BRA", "SSY", "PBK", "PCNT", "PRET", "CAL", "JCAL"):
                for hx in HEX_ADDR_RE.findall(full):
                    tgt = int(hx, 16)
                    if lo < tgt <= hi:
                        raise CompactFail(f"{kernel} {lp['k']}: external {op} at {addr:#x} targets interior {tgt:#x}")

    _sec_name, sec_off, sec_size = find_one_section(sections, ".text.", kernel)
    slots = read_inst_slots(bytes(data), sec_off, sec_size)
    addr_to_idx = {a: i for i, (a, _c, _w) in enumerate(slots)}
    addr_map: dict[int, int] = {}

    for lp in loops:
        lo, hi = lp["start"], lp["end"]
        lo_inst = lo + 8 if (lo & 31) == 0 else lo
        if lo_inst not in addr_to_idx or hi not in addr_to_idx:
            raise CompactFail(f"{kernel} {lp['k']}: loop bounds {lo:#x}-{hi:#x} not aligned to instruction slots")
        s_idx, e_idx = addr_to_idx[lo_inst], addr_to_idx[hi]
        region = slots[s_idx:e_idx + 1]
        if len(region) != lp["len"]:
            raise CompactFail(f"{kernel} {lp['k']}: region length {len(region)} != SASS length {lp['len']}")
        if region[0][2] == NOP_WORD:
            raise CompactFail(f"{kernel} {lp['k']}: first loop instruction is a NOP")
        if region[-1][2] == NOP_WORD:
            raise CompactFail(f"{kernel} {lp['k']}: last loop instruction (BRA) is a NOP")

        del_mask = [w == NOP_WORD for _a, _c, w in region]
        n_del = sum(del_mask)
        if n_del != 32:
            raise CompactFail(f"{kernel} {lp['k']}: expected 32 NOPs in region, found {n_del}")
        for is_del, (a, c, _w) in zip(del_mask, region):
            if not is_del:
                continue
            if a not in retired_nops:
                raise CompactFail(f"{kernel} {lp['k']}: unexpected pre-existing NOP at {a:#x}")
            _st, _y, wrt, rd, _wt, _re = unpack_ctrl(c)
            if wrt != 7 or rd != 7:
                raise CompactFail(f"{kernel} {lp['k']}: deleted NOP at {a:#x} uses scoreboard wrt={wrt} rd={rd}")

        # Transfer control bits identically to reasm_remove_loop_nops.py:
        #   - wait mask ORs forward to the next surviving instruction
        #   - stall adds (clamped to 15) and yield ORs (0='Y') backward to
        #     the previous surviving instruction
        ctrls = [list(unpack_ctrl(c)) for _a, c, _w in region]
        n_reg = len(region)
        for i in range(n_reg):
            if not del_mask[i]:
                continue
            wait = ctrls[i][4]
            if wait == 0:
                continue
            j = i + 1
            while j < n_reg and del_mask[j]:
                j += 1
            if j >= n_reg:
                raise CompactFail(f"{kernel} {lp['k']}: trailing NOP wait past loop end")
            ctrls[j][4] |= wait

        i = 0
        while i < n_reg:
            if del_mask[i]:
                i += 1
                continue
            j = i + 1
            add_stall = 0
            yield_seen = False
            while j < n_reg and del_mask[j]:
                add_stall += ctrls[j][0]
                if ctrls[j][1] == 0:  # 0 = 'Y' (yield)
                    yield_seen = True
                j += 1
            if j != i + 1:
                ctrls[i][0] = min(15, ctrls[i][0] + add_stall)
                if yield_seen:
                    ctrls[i][1] = 0
            i = j

        survivors = [
            (region[k][0], pack_ctrl(*ctrls[k]), region[k][2])
            for k in range(n_reg)
            if not del_mask[k]
        ]
        # Reassign surviving instructions to the front of [s_idx, e_idx], record
        # address remaps, rewrite the backward BRA offset, and park the 32 NOPs
        # immediately after BRA (executed once on loop exit, never in-loop).
        new_bra_addr = slots[s_idx + len(survivors) - 1][0]
        for k, (old_a, new_c, w) in enumerate(survivors):
            new_a = slots[s_idx + k][0]
            addr_map[old_a] = new_a
            if k == len(survivors) - 1:
                w = encode_bra_rel(w, new_bra_addr, lo)
            slots[s_idx + k] = (new_a, new_c, w)
        for k in range(len(survivors), n_reg):
            dst_a = slots[s_idx + k][0]
            slots[s_idx + k] = (dst_a, NOP_CTRL, NOP_WORD)
        lp["new_end"] = new_bra_addr

    write_inst_slots(data, sec_off, slots)
    return loops, addr_map


# ---- .nv.info.* metadata remap & verification -------------------------------

def nvinfo_attrs(blob: bytes) -> list[tuple[int, object, int, int]]:
    pos = 0
    out = []
    while pos + 4 <= len(blob):
        vfmt, at = blob[pos], blob[pos + 1]
        key = (at << 8) + vfmt
        if vfmt == 1:
            out.append((key, None, pos, 4))
            pos += 4
        elif vfmt in (2, 3):
            out.append((key, int.from_bytes(blob[pos + 2:pos + 4], "little"), pos, 4))
            pos += 4
        elif vfmt == 4:
            n = int.from_bytes(blob[pos + 2:pos + 4], "little")
            vals = [int.from_bytes(blob[pos + 4 + 4 * i:pos + 8 + 4 * i], "little") for i in range(n // 4)]
            out.append((key, vals, pos, 4 + n))
            pos += 4 + n
        else:
            raise CompactFail(f"unknown nv.info format {vfmt}")
    if pos != len(blob):
        raise CompactFail("trailing bytes in nv.info")
    return out


def remap_nvinfo_shfl(
    data: bytearray,
    sections: dict[str, tuple[int, int]],
    kernel: str,
    addr_map: dict[int, int],
    loops: list[dict],
) -> None:
    _sec_name, base, size = find_one_section(sections, ".nv.info.", kernel)
    attrs = nvinfo_attrs(bytes(data[base:base + size]))
    for key, vals, pos, _sz in attrs:
        if key == 0x2804 and isinstance(vals, list):
            for i, old_off in enumerate(vals):
                new_off = addr_map.get(old_off, old_off)
                if new_off != old_off:
                    struct.pack_into("<I", data, base + pos + 4 + 4 * i, new_off)
        elif key == 0x1C04 and isinstance(vals, list):
            for old_off in vals:
                for lp in loops:
                    if lp["start"] <= old_off <= lp["end"]:
                        raise CompactFail(f"{kernel}: EXIT offset {old_off:#x} lies inside compacted loop")


def verify_output(
    out_cubin: Path,
    orig_loops: dict[str, list[dict]],
    cuda_bin: Path,
    workdir: Path,
) -> None:
    cuobj = str(cuda_bin / "cuobjdump")
    sass = run_cmd([cuobj, "-sass", str(out_cubin)], workdir, workdir / "compact.sass", capture=True)
    funcs = parse_sass_funcs(sass)
    data = out_cubin.read_bytes()
    sections = parse_elf64_sections(data)
    for kernel in KERNELS:
        ins = get_func(funcs, kernel)
        # No low-half 0x83dc XMAD may remain.
        rem_low = sum(
            1 for _a, _op, full, _w in ins
            if "XMAD.PSL" not in full and "XMAD" in full and "0x83dc" in full
        )
        if rem_low:
            raise CompactFail(f"{kernel}: {rem_low} low-half 0x83dc XMADs remain")
        new_loops = detect_loops(ins, kernel, want_nops=0)
        if len(new_loops) != len(orig_loops[kernel]):
            raise CompactFail(f"{kernel}: loop count mismatch after compaction")
        for old_lp, new_lp in zip(orig_loops[kernel], new_loops):
            if new_lp["start"] != old_lp["start"] or new_lp["end"] != old_lp["new_end"]:
                raise CompactFail(
                    f"{kernel} {old_lp['k']}: compacted bounds mismatch "
                    f"{new_lp['start']:#x}-{new_lp['end']:#x} != {old_lp['start']:#x}-{old_lp['new_end']:#x}"
                )
            if new_lp["cnt"]["NOP"] != 0 or new_lp["len"] != old_lp["len"] - 32:
                raise CompactFail(f"{kernel} {old_lp['k']}: NOP count or length mismatch after compaction")
        verify_bra_encoding(ins, kernel)
        # Check .nv.info EXIT (0x1c04) and COOP/SHFL (0x2804) match disassembly.
        exits = [a for a, op, _f, _w in ins if op == "EXIT"]
        shfls = [a for a, op, _f, _w in ins if op == "SHFL"]
        _sn, base, size = find_one_section(sections, ".nv.info.", kernel)
        attrs = nvinfo_attrs(data[base:base + size])
        for key, actual, label in ((0x1C04, exits, "EXIT"), (0x2804, shfls, "COOP/SHFL")):
            hits = [v for k, v, _p, _s in attrs if k == key]
            if len(hits) != 1 or hits[0] != actual:
                raise CompactFail(f"{kernel}: {label} nv.info mismatch after compaction")


def res_usage_map(cuobj: str, cubin: Path, workdir: Path, tag: str) -> dict[str, tuple[int, int, int, int]]:
    txt = run_cmd([cuobj, "-res-usage", str(cubin)], workdir, workdir / f"res_{tag}.log", capture=True)
    out: dict[str, tuple[int, int, int, int]] = {}
    for block in re.split(r"(?m)^\s*Function\s+", txt)[1:]:
        hdr = block.split("\n", 1)[0]
        m = re.search(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", block)
        if not m:
            continue
        for kernel in KERNELS:
            if kernel in hdr:
                out[kernel] = tuple(map(int, m.groups()))  # type: ignore[assignment]
    return out


def generate(obj: Path, outcubin: Path, workdir: Path, cuda_home: Path) -> None:
    cuda_bin = cuda_home / "bin"
    cuobj = cuda_bin / "cuobjdump"
    if not cuobj.is_file():
        raise CompactFail(f"cuobjdump missing at {cuobj}")
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    extract = workdir / "extract"
    extract.mkdir()
    run_cmd([str(cuobj), "-xelf", "all", str(obj)], extract, workdir / "extract.log")
    cubins = sorted(extract.glob("*.sm_61.cubin"))
    if len(cubins) != 1:
        raise CompactFail(f"expected one embedded sm_61 cubin, found {len(cubins)}")
    unpatched = workdir / "unpatched.sm_61.cubin"
    shutil.copyfile(cubins[0], unpatched)

    res_before = res_usage_map(str(cuobj), unpatched, workdir, "before")
    for k in KERNELS:
        if k not in res_before or res_before[k][1] != 0 or res_before[k][3] != 0:
            raise CompactFail(f"unexpected unpatched resource usage for {k}: {res_before.get(k)}")

    sass_u = run_cmd([str(cuobj), "-sass", str(unpatched)], workdir, workdir / "unpatched.sass", capture=True)
    data = bytearray(unpatched.read_bytes())
    sections = parse_elf64_sections(bytes(data))
    funcs_u = parse_sass_funcs(sass_u)

    retired_nops, patch_stats = apply_xmad_patches(data, sections, funcs_u)
    patched_path = workdir / "patched_nops.sm_61.cubin"
    patched_path.write_bytes(data)

    sass_p = run_cmd([str(cuobj), "-sass", str(patched_path)], workdir, workdir / "patched.sass", capture=True)
    funcs_p = parse_sass_funcs(sass_p)
    orig_loops: dict[str, list[dict]] = {}
    for kernel in KERNELS:
        ins = get_func(funcs_p, kernel)
        loops, addr_map = compact_kernel_loops(data, sections, ins, kernel, retired_nops[kernel])
        remap_nvinfo_shfl(data, sections, kernel, addr_map, loops)
        orig_loops[kernel] = loops

    compact_path = workdir / "patched_compact.sm_61.cubin"
    compact_path.write_bytes(data)
    verify_output(compact_path, orig_loops, cuda_bin, workdir)
    res_after = res_usage_map(str(cuobj), compact_path, workdir, "after")
    if res_after != res_before:
        raise CompactFail(f"resource usage changed: {res_before} -> {res_after}")

    digest = hashlib.sha256(compact_path.read_bytes()).hexdigest()
    tmp = outcubin.with_suffix(outcubin.suffix + ".tmp")
    shutil.copyfile(compact_path, tmp)
    os.replace(tmp, outcubin)
    print(
        f"ch2-compact-sm61: ok fake={patch_stats['fake']} lp={patch_stats['lp']} "
        f"low_pairs={patch_stats['low_pairs']} sha256={digest} bytes={outcubin.stat().st_size}"
    )


def main() -> int:
    if len(sys.argv) < 4:
        raise SystemExit("usage: compact_sm61.py <obj> <output.cubin> <workdir> [cuda-home]")
    obj = Path(sys.argv[1]).resolve()
    outcubin = Path(sys.argv[2]).resolve()
    workdir = Path(sys.argv[3]).resolve()
    cuda_home = Path(sys.argv[4]) if len(sys.argv) > 4 else Path.home() / "lfm-gtx1060-bench/cuda-12.6"
    try:
        generate(obj, outcubin, workdir, cuda_home)
    except CompactFail as e:
        workdir.mkdir(parents=True, exist_ok=True)
        (workdir / "compact_failure.txt").write_text(str(e) + "\n")
        print(f"ch2-compact-sm61: disabled: {e}")
        return 2
    except Exception as e:
        workdir.mkdir(parents=True, exist_ok=True)
        (workdir / "compact_failure.txt").write_text(f"{e}\n{traceback.format_exc()}")
        print(f"ch2-compact-sm61: disabled: internal error: {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
