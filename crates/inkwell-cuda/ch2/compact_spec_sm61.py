#!/usr/bin/env python3
"""Zero-dependency sm_61 CH2 XMAD patcher & loop NOP compactor for exl3_spec_cubin.

Reuses ``compact_sm61.py``'s exact ELF64, XMAD rewrite, bundle control-bit
transfer, BRA offset encoder, and ``.nv.info.*`` remapping helpers without
modifying ``compact_sm61.py`` or ``exl3_moe_cubin.cu``.

Unlike ``exl3_moe_cubin.cu`` (fixed 32 NOPs/loop across 3 kernels),
``exl3_spec_cubin.cu`` contains rate- and multiplicity-specialized kernels
(``sc_moe_*``, ``sc_sf_*``, ``sc_batchf_*``, ``sc_dual_*``) with varying unroll
factors (16 or 32 retired NOPs/loop). Each kernel's CH2 loops are detected
dynamically by matching exact retired-NOP counts and strictly verified before
publishing the compacted cubin.

Usage: compact_spec_sm61.py <obj> <output.cubin> <workdir> [cuda-home]
"""
import hashlib
import os
import re
import shutil
import struct
import sys
import traceback
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compact_sm61 as cm  # noqa: E402

SPEC_PREFIXES = ("sc_moe_", "sc_sf_", "sc_batchf_", "sc_dual_")


def is_spec_kernel(name: str) -> bool:
    return any(name.startswith(p) for p in SPEC_PREFIXES)


def find_exact_section(sections: dict[str, tuple[int, int]], prefix: str, sym: str) -> tuple[str, int, int]:
    name = prefix + sym
    if name not in sections:
        raise cm.CompactFail(f"{sym}: missing section {name}")
    off, sz = sections[name]
    return name, off, sz


def patch_kernel_xmads(
    data: bytearray,
    sec_off: int,
    sec_size: int,
    ins: list[tuple[int, str, str, int]],
    sym: str,
) -> tuple[set[int], int, int, int]:
    fakes: list[tuple[int, int]] = []
    used: set[tuple[str, str]] = set()
    for addr, _op, full, word in ins:
        if "XMAD.PSL" in full:
            continue
        m = cm.FAKE_RE.search(full + " ;")
        if m:
            src, addend = m.groups()
            fakes.append((addr, word))
            used.add((addend, src))
    lps: list[tuple[int, int]] = []
    for addr, _op, full, word in ins:
        if "XMAD.PSL" in full:
            continue
        m = cm.LP_RE.search(full + " ;")
        if m and (m.group(1), m.group(2)) in used:
            lps.append((addr, word))

    muls: list[tuple[str, int, int, int]] = []
    low_pairs: list[tuple[int, int, int, int, int]] = []
    for addr, _op, full, word in ins:
        if "XMAD.PSL" in full:
            m = cm.LOW_PSL_RE.search(full + " ;")
            if m and ".H1" not in full:
                _dst, src = m.groups()
                for j in range(len(muls) - 1, -1, -1):
                    if muls[j][0] == src:
                        _md, msrc_num, maddr, mword = muls[j]
                        low_pairs.append((maddr, mword, addr, word, msrc_num))
                        break
            continue
        m = cm.LOW_MUL_RE.search(full + " ;")
        if m:
            dst, src = m.groups()
            muls.append((dst, int(src[1:]), addr, word))

    def write_inst(rel_addr: int, expect: int, new_word: int) -> None:
        if rel_addr < 0 or rel_addr + 8 > sec_size:
            raise cm.CompactFail(f"{sym}: patch offset {rel_addr:#x} out of bounds")
        pos = sec_off + rel_addr
        got = struct.unpack_from("<Q", data, pos)[0]
        if got != expect:
            raise cm.CompactFail(f"{sym}: word mismatch at {rel_addr:#x}: got {got:#x} want {expect:#x}")
        struct.pack_into("<Q", data, pos, new_word)

    retired: set[int] = set()
    for addr, word in fakes:
        write_inst(addr, word, cm.rewrite_fake(word))
    for addr, word in lps:
        write_inst(addr, word, cm.NOP_WORD)
        retired.add(addr)
    for maddr, mword, paddr, pword, src_num in low_pairs:
        write_inst(maddr, mword, cm.NOP_WORD)
        write_inst(paddr, pword, cm.rewrite_low_psl(pword, src_num))
        retired.add(maddr)
    return retired, len(fakes), len(lps), len(low_pairs)


def detect_spec_loops(
    ins: list[tuple[int, str, str, int]],
    retired_nops: set[int],
) -> list[dict]:
    """Detect all safe non-overlapping CH2 loops containing only retired NOPs."""
    rows: list[dict] = []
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
        if cnt["NOP"] == 0:
            continue
        ret_in_body = [a for a, o, _, _ in body if o == "NOP" and a in retired_nops]
        if len(ret_in_body) != cnt["NOP"] or len(ret_in_body) < 8:
            continue
        psl = sum(1 for _, _, f, _ in body if f.startswith("XMAD.PSL") and "0x83dc" in f)
        if psl < len(ret_in_body):
            continue
        if any(a != addr and o in cm.FORBIDDEN_INNER_OPS for a, o, _, _ in body):
            continue
        # Reject any external branch/sync targeting the interior of the loop.
        ext_hit = False
        for oaddr, oop, ofull, _ow in ins:
            if target <= oaddr <= addr:
                continue
            if oop in ("BRA", "SSY", "PBK", "PCNT", "PRET", "CAL", "JCAL"):
                for hx in cm.HEX_ADDR_RE.findall(ofull):
                    tgt = int(hx, 16)
                    if target < tgt <= addr:
                        ext_hit = True
                        break
            if ext_hit:
                break
        if ext_hit:
            continue
        rows.append({"start": target, "end": addr, "len": len(body), "n_nops": len(ret_in_body)})

    rows.sort(key=lambda r: (r["start"], r["end"]))
    non_overlap: list[dict] = []
    for r in rows:
        if non_overlap and r["start"] <= non_overlap[-1]["end"]:
            continue
        non_overlap.append(r)
    return non_overlap


def compact_spec_kernel(
    data: bytearray,
    sections: dict[str, tuple[int, int]],
    ins: list[tuple[int, str, str, int]],
    sym: str,
    retired_nops: set[int],
) -> tuple[list[dict], dict[int, int], int]:
    cm.verify_bra_encoding(ins, sym)
    loops = detect_spec_loops(ins, retired_nops)
    if not loops:
        return [], {}, 0

    _sn, sec_off, sec_size = find_exact_section(sections, ".text.", sym)
    slots = cm.read_inst_slots(bytes(data), sec_off, sec_size)
    addr_to_idx = {a: i for i, (a, _c, _w) in enumerate(slots)}
    addr_map: dict[int, int] = {}
    removed = 0
    kept_loops: list[dict] = []

    for lp in loops:
        lo, hi = lp["start"], lp["end"]
        lo_inst = lo + 8 if (lo & 31) == 0 else lo
        if lo_inst not in addr_to_idx or hi not in addr_to_idx:
            continue
        s_idx, e_idx = addr_to_idx[lo_inst], addr_to_idx[hi]
        region = slots[s_idx:e_idx + 1]
        if len(region) != lp["len"] or region[0][2] == cm.NOP_WORD or region[-1][2] == cm.NOP_WORD:
            continue
        del_mask = [w == cm.NOP_WORD for _a, _c, w in region]
        if sum(del_mask) != lp["n_nops"]:
            continue
        bad = False
        for is_del, (a, c, _w) in zip(del_mask, region):
            if is_del:
                _st, _y, wrt, rd, _wt, _re = cm.unpack_ctrl(c)
                if a not in retired_nops or wrt != 7 or rd != 7:
                    bad = True
                    break
        if bad:
            continue

        ctrls = [list(cm.unpack_ctrl(c)) for _a, c, _w in region]
        n_reg = len(region)
        for i in range(n_reg):
            if not del_mask[i] or ctrls[i][4] == 0:
                continue
            j = i + 1
            while j < n_reg and del_mask[j]:
                j += 1
            if j >= n_reg:
                bad = True
                break
            ctrls[j][4] |= ctrls[i][4]
        if bad:
            continue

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
                if ctrls[j][1] == 0:
                    yield_seen = True
                j += 1
            if j != i + 1:
                ctrls[i][0] = min(15, ctrls[i][0] + add_stall)
                if yield_seen:
                    ctrls[i][1] = 0
            i = j

        survivors = [
            (region[k][0], cm.pack_ctrl(*ctrls[k]), region[k][2])
            for k in range(n_reg)
            if not del_mask[k]
        ]
        new_bra_addr = slots[s_idx + len(survivors) - 1][0]
        for k, (old_a, new_c, w) in enumerate(survivors):
            new_a = slots[s_idx + k][0]
            addr_map[old_a] = new_a
            if k == len(survivors) - 1:
                w = cm.encode_bra_rel(w, new_bra_addr, lo)
            slots[s_idx + k] = (new_a, new_c, w)
        for k in range(len(survivors), n_reg):
            dst_a = slots[s_idx + k][0]
            slots[s_idx + k] = (dst_a, cm.NOP_CTRL, cm.NOP_WORD)
        lp["new_end"] = new_bra_addr
        removed += lp["n_nops"]
        kept_loops.append(lp)

    if kept_loops:
        cm.write_inst_slots(data, sec_off, slots)
    return kept_loops, addr_map, removed


def remap_nvinfo_exact(
    data: bytearray,
    sections: dict[str, tuple[int, int]],
    sym: str,
    addr_map: dict[int, int],
    loops: list[dict],
) -> None:
    _sn, base, size = find_exact_section(sections, ".nv.info.", sym)
    attrs = cm.nvinfo_attrs(bytes(data[base:base + size]))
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
                        raise cm.CompactFail(f"{sym}: EXIT {old_off:#x} lies inside compacted loop")


def res_usage_exact(cuobj: str, cubin: Path, workdir: Path, tag: str) -> dict[str, tuple[int, int, int, int]]:
    txt = cm.run_cmd([cuobj, "-res-usage", str(cubin)], workdir, workdir / f"res_{tag}.log", capture=True)
    out: dict[str, tuple[int, int, int, int]] = {}
    for block in re.split(r"(?m)^\s*Function\s+", txt)[1:]:
        sym = block.split("\n", 1)[0].strip().rstrip(":")
        if not is_spec_kernel(sym):
            continue
        m = re.search(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", block)
        if m:
            out[sym] = tuple(map(int, m.groups()))  # type: ignore[assignment]
    return out


def verify_spec_output(
    out_cubin: Path,
    syms: list[str],
    orig_loops: dict[str, list[dict]],
    cuda_bin: Path,
    workdir: Path,
) -> None:
    cuobj = str(cuda_bin / "cuobjdump")
    sass = cm.run_cmd([cuobj, "-sass", str(out_cubin)], workdir, workdir / "spec_compact.sass", capture=True)
    funcs = cm.parse_sass_funcs(sass)
    data = out_cubin.read_bytes()
    sections = cm.parse_elf64_sections(data)
    for sym in syms:
        ins = funcs[sym]
        rem_low = sum(
            1 for _a, _op, full, _w in ins
            if "XMAD.PSL" not in full and "XMAD" in full and "0x83dc" in full
        )
        if rem_low:
            raise cm.CompactFail(f"{sym}: {rem_low} low-half 0x83dc XMADs remain")
        cm.verify_bra_encoding(ins, sym)
        exits = [a for a, op, _f, _w in ins if op == "EXIT"]
        shfls = [a for a, op, _f, _w in ins if op == "SHFL"]
        _sn, base, size = find_exact_section(sections, ".nv.info.", sym)
        attrs = cm.nvinfo_attrs(data[base:base + size])
        for key, actual, label in ((0x1C04, exits, "EXIT"), (0x2804, shfls, "COOP/SHFL")):
            hits = [v for k, v, _p, _s in attrs if k == key]
            if len(hits) != 1 or hits[0] != actual:
                raise cm.CompactFail(f"{sym}: {label} nv.info mismatch after compaction")
        for lp in orig_loops.get(sym, []):
            body = [x for x in ins if lp["start"] <= x[0] <= lp["new_end"]]
            if any(o == "NOP" for _, o, _, _ in body):
                raise cm.CompactFail(f"{sym}: residual NOP inside compacted loop {lp['start']:#x}-{lp['new_end']:#x}")


def generate(obj: Path, outcubin: Path, workdir: Path, cuda_home: Path) -> None:
    cuda_bin = cuda_home / "bin"
    cuobj = cuda_bin / "cuobjdump"
    if not cuobj.is_file():
        raise cm.CompactFail(f"cuobjdump missing at {cuobj}")
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    extract = workdir / "extract"
    extract.mkdir()
    cm.run_cmd([str(cuobj), "-xelf", "all", str(obj)], extract, workdir / "extract.log")
    cubins = sorted(extract.glob("*.sm_61.cubin"))
    if len(cubins) != 1:
        raise cm.CompactFail(f"expected one embedded sm_61 cubin, found {len(cubins)}")
    unpatched = workdir / "unpatched.sm_61.cubin"
    shutil.copyfile(cubins[0], unpatched)

    res_before = res_usage_exact(str(cuobj), unpatched, workdir, "before")
    syms = sorted(res_before.keys())
    if not syms:
        raise cm.CompactFail("no sc_* kernels found in sm_61 cubin")
    for sym in syms:
        if res_before[sym][1] != 0 or res_before[sym][3] != 0:
            raise cm.CompactFail(f"unexpected stack/local usage for {sym}: {res_before[sym]}")

    sass_u = cm.run_cmd([str(cuobj), "-sass", str(unpatched)], workdir, workdir / "unpatched.sass", capture=True)
    data = bytearray(unpatched.read_bytes())
    sections = cm.parse_elf64_sections(bytes(data))
    funcs_u = cm.parse_sass_funcs(sass_u)

    retired_map: dict[str, set[int]] = {}
    tot_fake = tot_lp = tot_low = 0
    for sym in syms:
        _sn, sec_off, sec_size = find_exact_section(sections, ".text.", sym)
        retired, nf, nl, nlp = patch_kernel_xmads(data, sec_off, sec_size, funcs_u[sym], sym)
        retired_map[sym] = retired
        tot_fake += nf
        tot_lp += nl
        tot_low += nlp

    patched_path = workdir / "patched_nops.sm_61.cubin"
    patched_path.write_bytes(data)

    sass_p = cm.run_cmd([str(cuobj), "-sass", str(patched_path)], workdir, workdir / "patched.sass", capture=True)
    funcs_p = cm.parse_sass_funcs(sass_p)
    orig_loops: dict[str, list[dict]] = {}
    tot_loops = tot_nops = 0
    for sym in syms:
        loops, addr_map, n_rem = compact_spec_kernel(data, sections, funcs_p[sym], sym, retired_map[sym])
        if loops:
            remap_nvinfo_exact(data, sections, sym, addr_map, loops)
        orig_loops[sym] = loops
        tot_loops += len(loops)
        tot_nops += n_rem

    compact_path = workdir / "patched_compact.sm_61.cubin"
    compact_path.write_bytes(data)
    verify_spec_output(compact_path, syms, orig_loops, cuda_bin, workdir)
    res_after = res_usage_exact(str(cuobj), compact_path, workdir, "after")
    if res_after != res_before:
        raise cm.CompactFail("resource usage changed after compaction")

    digest = hashlib.sha256(compact_path.read_bytes()).hexdigest()
    tmp = outcubin.with_suffix(outcubin.suffix + ".tmp")
    shutil.copyfile(compact_path, tmp)
    os.replace(tmp, outcubin)
    print(
        f"spec-compact-sm61: ok kernels={len(syms)} loops={tot_loops} nops_removed={tot_nops} "
        f"fake={tot_fake} lp={tot_lp} low_pairs={tot_low} sha256={digest} bytes={outcubin.stat().st_size}"
    )


def main() -> int:
    if len(sys.argv) < 4:
        raise SystemExit("usage: compact_spec_sm61.py <obj> <output.cubin> <workdir> [cuda-home]")
    obj = Path(sys.argv[1]).resolve()
    outcubin = Path(sys.argv[2]).resolve()
    workdir = Path(sys.argv[3]).resolve()
    cuda_home = Path(sys.argv[4]) if len(sys.argv) > 4 else Path.home() / "lfm-gtx1060-bench/cuda-12.6"
    try:
        generate(obj, outcubin, workdir, cuda_home)
    except cm.CompactFail as e:
        workdir.mkdir(parents=True, exist_ok=True)
        (workdir / "spec_compact_failure.txt").write_text(str(e) + "\n")
        print(f"spec-compact-sm61: disabled: {e}")
        return 2
    except Exception as e:
        workdir.mkdir(parents=True, exist_ok=True)
        (workdir / "spec_compact_failure.txt").write_text(f"{e}\n{traceback.format_exc()}")
        print(f"spec-compact-sm61: disabled: internal error: {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
