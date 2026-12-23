"""Independent Pure-Python RV32IM ELF Reference Interpreter (Milestone V2.5c Cross-Check).

Written independently from the RISC-V Unprivileged ISA Manual (RV32I + RV32M) with zero shared
execution code with `elf_vm.cpp` / `elf_vm.dll` or `rung36_oracle.cpp`.

Used as the non-author cross-check because `unicorn` is not installed locally on this Windows host
(`ModuleNotFoundError: No module named 'unicorn'`).

Memory map (matches ELF PT_LOAD + standard sandbox windows):
  - ELF PT_LOAD segments (PF_W segments copied into fresh per-run mutable bytearrays incl. .bss zero-fill)
  - Stack:  [0x00040000, 0x00080000) (256 KB, default sp=0x0004F000)
  - Buffer: [buf_base, buf_base + buf_len) (optional guarded buffer)
  - Heap:   [0x00400000, 0x00440000) (256 KB per-run scratch heap)
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from elftools.elf.elffile import ELFFile
from elftools.elf.sections import SymbolTableSection

RET_SENTINEL = 0xFFFFFFFC
STACK_BASE = 0x00040000
STACK_SIZE = 0x00040000
HEAP_BASE = 0x00400000
HEAP_SIZE = 0x00040000
DEFAULT_BUF_BASE = 0x00200000
DEFAULT_SP = 0x0004F000

PF_X = 1
PF_W = 2
PF_R = 4

ST_OK = 0
ST_TIMEOUT = 1
ST_BAD_INSN = 2
ST_UNALIGNED_PC = 3
ST_EXEC_FAULT = 4
ST_OOB_TRAP = 7

_STATUS_NAMES = {
    0: "OK",
    1: "TIMEOUT",
    2: "BAD_INSN",
    3: "UNALIGNED_PC",
    4: "EXEC_FAULT",
    7: "OOB_TRAP",
}


def _sext(val: int, bits: int) -> int:
    val &= (1 << bits) - 1
    sign = 1 << (bits - 1)
    return val - (1 << bits) if (val & sign) else val


def _s32(val: int) -> int:
    val &= 0xFFFFFFFF
    return val - 0x100000000 if (val & 0x80000000) else val


def _u32(val: int) -> int:
    return val & 0xFFFFFFFF


def _c_div_s32(a: int, b: int) -> int:
    sa, sb = _s32(a), _s32(b)
    if sb == 0:
        return 0xFFFFFFFF
    if sa == -0x80000000 and sb == -1:
        return 0x80000000
    q = abs(sa) // abs(sb)
    return _u32(-q if (sa < 0) ^ (sb < 0) else q)


def _c_rem_s32(a: int, b: int) -> int:
    sa, sb = _s32(a), _s32(b)
    if sb == 0:
        return _u32(a)
    if sa == -0x80000000 and sb == -1:
        return 0
    r = abs(sa) % abs(sb)
    return _u32(-r if sa < 0 else r)


def _ref_expand_rvc(h: int) -> Optional[int]:
    """Independent pure-Python RV32C decompressor for non-author cross-check."""
    h &= 0xFFFF
    q = h & 3
    f3 = (h >> 13) & 7
    def _er(f7: int, rs2: int, rs1: int, fn3: int, rd: int) -> int:
        return (((f7 & 0x7F) << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((fn3 & 7) << 12) | ((rd & 31) << 7) | 0x33) & 0xFFFFFFFF
    def _ei(im: int, rs1: int, fn3: int, rd: int, opc: int) -> int:
        return (((im & 0xFFF) << 20) | ((rs1 & 31) << 15) | ((fn3 & 7) << 12) | ((rd & 31) << 7) | (opc & 0x7F)) & 0xFFFFFFFF
    def _es(im: int, rs2: int, rs1: int, fn3: int) -> int:
        m = im & 0xFFF
        return ((((m >> 5) & 0x7F) << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((fn3 & 7) << 12) | ((m & 31) << 7) | 0x23) & 0xFFFFFFFF
    def _eu(im20: int, rd: int) -> int:
        return (((im20 & 0xFFFFF) << 12) | ((rd & 31) << 7) | 0x37) & 0xFFFFFFFF
    def _eb(im: int, rs2: int, rs1: int, fn3: int) -> int:
        m = im & 0x1FFE
        return ((((m >> 12) & 1) << 31) | (((m >> 5) & 0x3F) << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((fn3 & 7) << 12) | (((m >> 1) & 15) << 8) | (((m >> 11) & 1) << 7) | 0x63) & 0xFFFFFFFF
    def _ej(im: int, rd: int) -> int:
        m = im & 0x1FFFFF
        return ((((m >> 20) & 1) << 31) | (((m >> 1) & 0x3FF) << 21) | (((m >> 11) & 1) << 20) | (((m >> 12) & 0xFF) << 12) | ((rd & 31) << 7) | 0x6F) & 0xFFFFFFFF

    if q == 0:
        if f3 == 0:
            nzu = (((h >> 11) & 3) << 4) | (((h >> 7) & 15) << 6) | (((h >> 6) & 1) << 2) | (((h >> 5) & 1) << 3)
            return None if nzu == 0 else _ei(nzu, 2, 0, ((h >> 2) & 7) + 8, 0x13)
        if f3 == 2:
            u = (((h >> 10) & 7) << 3) | (((h >> 6) & 1) << 2) | (((h >> 5) & 1) << 6)
            return _ei(u, ((h >> 7) & 7) + 8, 2, ((h >> 2) & 7) + 8, 0x03)
        if f3 == 6:
            u = (((h >> 10) & 7) << 3) | (((h >> 6) & 1) << 2) | (((h >> 5) & 1) << 6)
            return _es(u, ((h >> 2) & 7) + 8, ((h >> 7) & 7) + 8, 2)
        return None
    if q == 1:
        rd = (h >> 7) & 31
        b12 = (h >> 12) & 1
        if f3 == 0:
            return _ei(_sext((b12 << 5) | ((h >> 2) & 31), 6), rd, 0, rd, 0x13)
        if f3 in (1, 5):
            u = (((h >> 12) & 1) << 11) | (((h >> 11) & 1) << 4) | (((h >> 9) & 3) << 8) | (((h >> 8) & 1) << 10) | (((h >> 7) & 1) << 6) | (((h >> 6) & 1) << 7) | (((h >> 3) & 7) << 1) | (((h >> 2) & 1) << 5)
            return _ej(_sext(u, 12), 1 if f3 == 1 else 0)
        if f3 == 2:
            return _ei(_sext((b12 << 5) | ((h >> 2) & 31), 6), 0, 0, rd, 0x13)
        if f3 == 3:
            if rd == 2:
                u = (b12 << 9) | (((h >> 6) & 1) << 4) | (((h >> 5) & 1) << 6) | (((h >> 3) & 3) << 7) | (((h >> 2) & 1) << 5)
                nz = _sext(u, 10)
                return None if nz == 0 else _ei(nz, 2, 0, 2, 0x13)
            nz = _sext((b12 << 5) | ((h >> 2) & 31), 6)
            return None if nz == 0 else _eu(nz, rd)
        if f3 == 4:
            op2 = (h >> 10) & 3
            rdp = ((h >> 7) & 7) + 8
            if op2 == 0:
                return None if b12 else _ei((h >> 2) & 31, rdp, 5, rdp, 0x13)
            if op2 == 1:
                return None if b12 else _ei(0x400 | ((h >> 2) & 31), rdp, 5, rdp, 0x13)
            if op2 == 2:
                return _ei(_sext((b12 << 5) | ((h >> 2) & 31), 6), rdp, 7, rdp, 0x13)
            if b12:
                return None
            rs2p = ((h >> 2) & 7) + 8
            fn2 = (h >> 5) & 3
            if fn2 == 0: return _er(0x20, rs2p, rdp, 0, rdp)
            if fn2 == 1: return _er(0x00, rs2p, rdp, 4, rdp)
            if fn2 == 2: return _er(0x00, rs2p, rdp, 6, rdp)
            return _er(0x00, rs2p, rdp, 7, rdp)
        u = (((h >> 12) & 1) << 8) | (((h >> 10) & 3) << 3) | (((h >> 5) & 3) << 6) | (((h >> 3) & 3) << 1) | (((h >> 2) & 1) << 5)
        return _eb(_sext(u, 9), 0, ((h >> 7) & 7) + 8, 0 if f3 == 6 else 1)
    if q == 2:
        rd = (h >> 7) & 31
        rs2 = (h >> 2) & 31
        b12 = (h >> 12) & 1
        if f3 == 0:
            return None if b12 else _ei(rs2, rd, 1, rd, 0x13)
        if f3 == 2:
            if rd == 0: return None
            u = (b12 << 5) | (((h >> 4) & 7) << 2) | (((h >> 2) & 3) << 6)
            return _ei(u, 2, 2, rd, 0x03)
        if f3 == 4:
            if b12 == 0:
                if rs2 == 0:
                    return None if rd == 0 else _ei(0, rd, 0, 0, 0x67)
                return _er(0x00, rs2, 0, 0, rd)
            if rs2 == 0:
                return 0x00100073 if rd == 0 else _ei(0, rd, 0, 1, 0x67)
            return _er(0x00, rs2, rd, 0, rd)
        if f3 == 6:
            u = (((h >> 9) & 15) << 2) | (((h >> 7) & 3) << 6)
            return _es(u, rs2, 2, 2)
        return None
    return None


def load_elf_raw(elf_path: Path | str) -> Dict[str, object]:
    p = Path(elf_path)
    raw = p.read_bytes()
    segs: List[Dict[str, object]] = []
    syms: Dict[str, int] = {}
    with p.open("rb") as f:
        ef = ELFFile(f)
        if ef.elfclass != 32 or not ef.little_endian or ef.header["e_machine"] != "EM_RISCV":
            raise ValueError(f"Expected 32-bit LE RV32 ELF: {p}")
        for seg in ef.iter_segments():
            if seg["p_type"] != "PT_LOAD":
                continue
            foff = int(seg["p_offset"])
            fsz = int(seg["p_filesz"])
            msz = int(seg["p_memsz"])
            segs.append({
                "vaddr": int(seg["p_vaddr"]),
                "memsz": msz,
                "filesz": fsz,
                "flags": int(seg["p_flags"]),
                "data": raw[foff : foff + fsz],
            })
        for sec in ef.iter_sections():
            if not isinstance(sec, SymbolTableSection):
                continue
            for sym in sec.iter_symbols():
                if sym["st_info"]["type"] == "STT_FUNC" and sym.name:
                    syms[sym.name] = int(sym["st_value"])
    return {"path": str(p), "segments": segs, "symbols": syms}


def run_ref_elf_function(
    elf_path: Path | str,
    sym_name: str,
    init_regs: np.ndarray,
    buf_bytes: Optional[bytes] = None,
    buf_base: int = DEFAULT_BUF_BASE,
    buf_len: int = 0,
    max_cycles: int = 100000,
) -> Dict[str, object]:
    info = load_elf_raw(elf_path)
    syms: Dict[str, int] = info["symbols"]  # type: ignore[assignment]
    if sym_name not in syms:
        raise KeyError(f"Symbol {sym_name!r} missing from {elf_path}")
    entry_pc = syms[sym_name]

    # Per-run isolated memory regions
    segs_rt = []
    for s in info["segments"]:  # type: ignore[attr-defined]
        fl = int(s["flags"])
        msz = int(s["memsz"])
        fsz = int(s["filesz"])
        raw_d: bytes = s["data"]  # type: ignore[assignment]
        if fl & PF_W:
            mem = bytearray(msz)
            mem[: min(fsz, msz)] = raw_d[: min(fsz, msz)]
        else:
            mem = None
        segs_rt.append((int(s["vaddr"]), msz, fsz, fl, raw_d, mem))

    stack = bytearray(STACK_SIZE)
    heap = bytearray(HEAP_SIZE)
    buf = bytearray(buf_len)
    if buf_len > 0 and buf_bytes:
        nb = min(buf_len, len(buf_bytes))
        buf[:nb] = buf_bytes[:nb]
    buf_written = False

    def fetch_u16(pc: int) -> Optional[int]:
        if pc & 1:
            return None
        for va, msz, fsz, fl, raw_d, mem in segs_rt:
            if (fl & PF_X) and va <= pc and pc + 2 <= va + msz:
                off = pc - va
                if off + 2 <= fsz:
                    return struct.unpack_from("<H", raw_d, off)[0]
                return 0
        return None

    def fetch_u32(pc: int) -> Optional[int]:
        if pc & 1:
            return None
        for va, msz, fsz, fl, raw_d, mem in segs_rt:
            if (fl & PF_X) and va <= pc and pc + 4 <= va + msz:
                off = pc - va
                if off + 4 <= fsz:
                    return struct.unpack_from("<I", raw_d, off)[0]
                return 0
        return None

    def read_u8(addr: int) -> Optional[int]:
        if buf_len > 0 and buf_base <= addr < buf_base + buf_len:
            return buf[addr - buf_base]
        if STACK_BASE <= addr < STACK_BASE + STACK_SIZE:
            return stack[addr - STACK_BASE]
        if HEAP_BASE <= addr < HEAP_BASE + HEAP_SIZE:
            return heap[addr - HEAP_BASE]
        for va, msz, fsz, fl, raw_d, mem in segs_rt:
            if (fl & PF_R) and va <= addr < va + msz:
                off = addr - va
                if mem is not None:
                    return mem[off]
                return raw_d[off] if off < fsz else 0
        return None

    def write_u8(addr: int, val: int) -> bool:
        nonlocal buf_written
        b = val & 0xFF
        if buf_len > 0 and buf_base <= addr < buf_base + buf_len:
            buf[addr - buf_base] = b
            buf_written = True
            return True
        if STACK_BASE <= addr < STACK_BASE + STACK_SIZE:
            stack[addr - STACK_BASE] = b
            return True
        if HEAP_BASE <= addr < HEAP_BASE + HEAP_SIZE:
            heap[addr - HEAP_BASE] = b
            return True
        for va, msz, fsz, fl, raw_d, mem in segs_rt:
            if (fl & PF_W) and va <= addr < va + msz and mem is not None:
                mem[addr - va] = b
                return True
        return False

    r = [0] * 32
    ir = np.asarray(init_regs, dtype=np.uint32).tolist()
    for k in range(min(32, len(ir))):
        r[k] = _u32(int(ir[k]))
    r[0] = 0
    r[1] = RET_SENTINEL
    if r[2] == 0:
        r[2] = DEFAULT_SP

    pc = entry_pc
    status = ST_TIMEOUT
    trap_pc = 0
    trap_addr = 0
    cyc = 0

    while cyc < max_cycles:
        if pc == RET_SENTINEL:
            status = ST_OK
            break
        if pc & 1:
            status, trap_pc, trap_addr = ST_UNALIGNED_PC, pc, pc
            break
        h16 = fetch_u16(pc)
        if h16 is None:
            status, trap_pc, trap_addr = ST_EXEC_FAULT, pc, pc
            break
        if (h16 & 3) != 3:
            ilen = 2
            insn = _ref_expand_rvc(h16)
            if insn is None:
                status, trap_pc, trap_addr = ST_BAD_INSN, pc, h16
                break
        else:
            ilen = 4
            insn = fetch_u32(pc)
            if insn is None:
                status, trap_pc, trap_addr = ST_EXEC_FAULT, pc, pc
                break
        cyc += 1
        opc = insn & 0x7F
        rd = (insn >> 7) & 0x1F
        f3 = (insn >> 12) & 7
        rs1 = (insn >> 15) & 0x1F
        rs2 = (insn >> 20) & 0x1F
        f7 = (insn >> 25) & 0x7F
        next_pc = _u32(pc + ilen)

        if opc == 0x37:  # LUI
            if rd:
                r[rd] = insn & 0xFFFFF000
        elif opc == 0x17:  # AUIPC
            if rd:
                r[rd] = _u32(pc + (insn & 0xFFFFF000))
        elif opc == 0x6F:  # JAL
            imm = _sext(
                (((insn >> 31) & 1) << 20)
                | (((insn >> 12) & 0xFF) << 12)
                | (((insn >> 20) & 1) << 11)
                | (((insn >> 21) & 0x3FF) << 1),
                21,
            )
            if rd:
                r[rd] = _u32(pc + ilen)
            next_pc = _u32(pc + imm)
        elif opc == 0x67:  # JALR
            imm = _sext((insn >> 20) & 0xFFF, 12)
            tgt = _u32(r[rs1] + imm) & ~1
            if rd:
                r[rd] = _u32(pc + ilen)
            next_pc = tgt
        elif opc == 0x63:  # BRANCH
            imm = _sext(
                (((insn >> 31) & 1) << 12)
                | (((insn >> 7) & 1) << 11)
                | (((insn >> 25) & 0x3F) << 5)
                | (((insn >> 8) & 0xF) << 1),
                13,
            )
            a, b = r[rs1], r[rs2]
            if f3 == 0:
                take = a == b
            elif f3 == 1:
                take = a != b
            elif f3 == 4:
                take = _s32(a) < _s32(b)
            elif f3 == 5:
                take = _s32(a) >= _s32(b)
            elif f3 == 6:
                take = a < b
            elif f3 == 7:
                take = a >= b
            else:
                status, trap_pc = ST_BAD_INSN, pc
                break
            if take:
                next_pc = _u32(pc + imm)
        elif opc == 0x03:  # LOAD
            imm = _sext((insn >> 20) & 0xFFF, 12)
            addr = _u32(r[rs1] + imm)
            nb = 1 if f3 in (0, 4) else (2 if f3 in (1, 5) else (4 if f3 == 2 else 0))
            if nb == 0:
                status, trap_pc = ST_BAD_INSN, pc
                break
            val = 0
            ok = True
            for k in range(nb):
                bv = read_u8(_u32(addr + k))
                if bv is None:
                    ok = False
                    break
                val |= bv << (8 * k)
            if not ok:
                status, trap_pc, trap_addr = ST_OOB_TRAP, pc, addr
                break
            if f3 == 0:
                val = _u32(_sext(val, 8))
            elif f3 == 1:
                val = _u32(_sext(val, 16))
            if rd:
                r[rd] = val
        elif opc == 0x23:  # STORE
            imm = _sext((((insn >> 25) & 0x7F) << 5) | ((insn >> 7) & 0x1F), 12)
            addr = _u32(r[rs1] + imm)
            nb = 1 if f3 == 0 else (2 if f3 == 1 else (4 if f3 == 2 else 0))
            if nb == 0:
                status, trap_pc = ST_BAD_INSN, pc
                break
            ok = True
            for k in range(nb):
                if not write_u8(_u32(addr + k), (r[rs2] >> (8 * k)) & 0xFF):
                    ok = False
                    break
            if not ok:
                status, trap_pc, trap_addr = ST_OOB_TRAP, pc, addr
                break
        elif opc == 0x13:  # OP-IMM
            imm = _sext((insn >> 20) & 0xFFF, 12)
            a, ui = r[rs1], _u32(imm)
            sh = (insn >> 20) & 0x1F
            if f3 == 0:
                res = _u32(a + ui)
            elif f3 == 2:
                res = 1 if _s32(a) < imm else 0
            elif f3 == 3:
                res = 1 if a < ui else 0
            elif f3 == 4:
                res = a ^ ui
            elif f3 == 6:
                res = a | ui
            elif f3 == 7:
                res = a & ui
            elif f3 == 1:
                res = _u32(a << sh)
            else:
                res = _u32(_s32(a) >> sh) if f7 == 0x20 else (a >> sh)
            if rd:
                r[rd] = res
        elif opc == 0x33:  # OP (RV32I + RV32M)
            a, b = r[rs1], r[rs2]
            sh = b & 0x1F
            if f7 == 0x01:
                if f3 == 0:
                    res = _u32(a * b)
                elif f3 == 1:
                    res = _u32((_s32(a) * _s32(b)) >> 32)
                elif f3 == 2:
                    res = _u32((_s32(a) * b) >> 32)
                elif f3 == 3:
                    res = _u32((a * b) >> 32)
                elif f3 == 4:
                    res = _c_div_s32(a, b)
                elif f3 == 5:
                    res = 0xFFFFFFFF if b == 0 else (a // b)
                elif f3 == 6:
                    res = _c_rem_s32(a, b)
                else:
                    res = a if b == 0 else (a % b)
            elif f7 == 0x00:
                if f3 == 0:
                    res = _u32(a + b)
                elif f3 == 1:
                    res = _u32(a << sh)
                elif f3 == 2:
                    res = 1 if _s32(a) < _s32(b) else 0
                elif f3 == 3:
                    res = 1 if a < b else 0
                elif f3 == 4:
                    res = a ^ b
                elif f3 == 5:
                    res = a >> sh
                elif f3 == 6:
                    res = a | b
                else:
                    res = a & b
            elif f7 == 0x20:
                if f3 == 0:
                    res = _u32(a - b)
                elif f3 == 5:
                    res = _u32(_s32(a) >> sh)
                else:
                    status, trap_pc, trap_addr = ST_BAD_INSN, pc, insn
                    break
            else:
                status, trap_pc, trap_addr = ST_BAD_INSN, pc, insn
                break
            if rd:
                r[rd] = res
        elif opc == 0x0F:  # FENCE
            pass
        elif opc == 0x73:  # SYSTEM
            if insn == 0x00000073 and r[17] == 93:
                status = ST_OK
                break
            status, trap_pc, trap_addr = ST_BAD_INSN, pc, insn
            break
        else:
            status, trap_pc, trap_addr = ST_BAD_INSN, pc, insn
            break

        r[0] = 0
        pc = next_pc

    return {
        "status": status,
        "status_name": _STATUS_NAMES.get(status, f"ERR_{status}"),
        "cycles": cyc,
        "trap_pc": trap_pc,
        "trap_addr": trap_addr,
        "out_regs": np.array(r, dtype=np.uint32),
        "buf_data": bytes(buf) if buf_len > 0 else b"",
        "buf_written": buf_written,
    }
