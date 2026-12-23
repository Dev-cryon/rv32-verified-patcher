"""Spec-exact 16-bit RV32IMC (RVC) Instruction Expander & Mixed-Stream Reloc/Branch Remapper (V2.8).

Supports all 27 standard RV32IMC compressed instructions across Quadrants 00, 01, 10:
  - Q00: C.ADDI4SPN, C.LW, C.SW
  - Q01: C.NOP, C.ADDI, C.JAL, C.LI, C.ADDI16SP, C.LUI, C.SRLI, C.SRAI, C.ANDI,
         C.SUB, C.XOR, C.OR, C.AND, C.J, C.BEQZ, C.BNEZ
  - Q10: C.SLLI, C.LWSP, C.JR, C.MV, C.EBREAK, C.JALR, C.ADD, C.SWSP

Cleanly rejects:
  - Floating-point compressed ops (C.FLD/C.FLW/C.FSD/C.FSW/SP variants) -> "rvc_fp_unsupported"
  - Reserved/illegal encodings (e.g. C.ADDI4SPN nzuimm=0, C.ADDI16SP/C.LUI nzimm=0,
    C.LWSP rd=0, C.JR rs1=0, C.SRLI/C.SRAI/C.SLLI bit12=1 on RV32) -> "rvc_reserved" / "rvc_illegal_rv32_shamt"
  - Odd/truncated instruction streams -> "rvc_truncated"
  - Mid-instruction branch/jump targets or relocations -> "rvc_mid_insn_branch_target" / "rvc_mid_insn_reloc"
"""

from __future__ import annotations

import struct
from typing import Dict, List, Optional, Tuple

RET_WORD = 0x00008067
NOP_WORD = 0x00000013
C_NOP_HALF = 0x0001
EBREAK_WORD = 0x00100073


def _sext(val: int, bits: int) -> int:
    val &= (1 << bits) - 1
    sign = 1 << (bits - 1)
    return (val - (1 << bits)) if (val & sign) else val


def _enc_r(f7: int, rs2: int, rs1: int, f3: int, rd: int, opc: int = 0x33) -> int:
    return (((f7 & 0x7F) << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | ((f3 & 7) << 12) | ((rd & 0x1F) << 7) | (opc & 0x7F)) & 0xFFFFFFFF


def _enc_i(imm: int, rs1: int, f3: int, rd: int, opc: int = 0x13) -> int:
    return (((imm & 0xFFF) << 20) | ((rs1 & 0x1F) << 15) | ((f3 & 7) << 12) | ((rd & 0x1F) << 7) | (opc & 0x7F)) & 0xFFFFFFFF


def _enc_s(imm: int, rs2: int, rs1: int, f3: int, opc: int = 0x23) -> int:
    im = imm & 0xFFF
    return ((((im >> 5) & 0x7F) << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | ((f3 & 7) << 12) | ((im & 0x1F) << 7) | (opc & 0x7F)) & 0xFFFFFFFF


def _enc_u(imm20: int, rd: int, opc: int = 0x37) -> int:
    return (((imm20 & 0xFFFFF) << 12) | ((rd & 0x1F) << 7) | (opc & 0x7F)) & 0xFFFFFFFF


def _enc_b(imm: int, rs2: int, rs1: int, f3: int) -> int:
    im = imm & 0x1FFE
    return (
        (((im >> 12) & 1) << 31)
        | (((im >> 5) & 0x3F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((f3 & 7) << 12)
        | (((im >> 1) & 0xF) << 8)
        | (((im >> 11) & 1) << 7)
        | 0x63
    ) & 0xFFFFFFFF


def _enc_j(imm: int, rd: int) -> int:
    im = imm & 0x1FFFFF
    return (
        (((im >> 20) & 1) << 31)
        | (((im >> 1) & 0x3FF) << 21)
        | (((im >> 11) & 1) << 20)
        | (((im >> 12) & 0xFF) << 12)
        | ((rd & 0x1F) << 7)
        | 0x6F
    ) & 0xFFFFFFFF


def _dec_b_imm(w: int) -> int:
    u = (((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3F) << 5) | (((w >> 8) & 0xF) << 1)
    return _sext(u, 13)


def _dec_j_imm(w: int) -> int:
    u = (((w >> 31) & 1) << 20) | (w & 0x000FF000) | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3FF) << 1)
    return _sext(u, 21)


def _dec_cj_imm(h: int) -> int:
    # imm[11|4|9:8|10|6|7|3:1|5] from bits [12:2]
    u = (
        (((h >> 12) & 1) << 11)
        | (((h >> 11) & 1) << 4)
        | (((h >> 9) & 3) << 8)
        | (((h >> 8) & 1) << 10)
        | (((h >> 7) & 1) << 6)
        | (((h >> 6) & 1) << 7)
        | (((h >> 3) & 7) << 1)
        | (((h >> 2) & 1) << 5)
    )
    return _sext(u, 12)


def _dec_cb_imm(h: int) -> int:
    # imm[8|4:3] at [12:10], imm[7:6|2:1|5] at [6:2]
    u = (
        (((h >> 12) & 1) << 8)
        | (((h >> 10) & 3) << 3)
        | (((h >> 5) & 3) << 6)
        | (((h >> 3) & 3) << 1)
        | (((h >> 2) & 1) << 5)
    )
    return _sext(u, 9)


def expand_rvc_16(h: int) -> Tuple[Optional[int], Optional[str]]:
    """Expand a single 16-bit RV32C instruction to its exact 32-bit RV32I equivalent.

    Returns (word32, None) on success or (None, err_reason) on FP/reserved/illegal encoding.
    """
    h &= 0xFFFF
    q = h & 0x3
    f3 = (h >> 13) & 0x7

    if q == 0x3:
        return None, "rvc_not_compressed"

    # Quadrant 00
    if q == 0x0:
        if f3 == 0x0:  # C.ADDI4SPN
            nzuimm = (
                (((h >> 11) & 0x3) << 4)
                | (((h >> 7) & 0xF) << 6)
                | (((h >> 6) & 0x1) << 2)
                | (((h >> 5) & 0x1) << 3)
            )
            if nzuimm == 0:
                return None, "rvc_reserved"
            rd = ((h >> 2) & 0x7) + 8
            return _enc_i(nzuimm, 2, 0, rd, 0x13), None
        if f3 == 0x2:  # C.LW
            uimm = (((h >> 10) & 0x7) << 3) | (((h >> 6) & 0x1) << 2) | (((h >> 5) & 0x1) << 6)
            rs1 = ((h >> 7) & 0x7) + 8
            rd = ((h >> 2) & 0x7) + 8
            return _enc_i(uimm, rs1, 2, rd, 0x03), None
        if f3 == 0x6:  # C.SW
            uimm = (((h >> 10) & 0x7) << 3) | (((h >> 6) & 0x1) << 2) | (((h >> 5) & 0x1) << 6)
            rs1 = ((h >> 7) & 0x7) + 8
            rs2 = ((h >> 2) & 0x7) + 8
            return _enc_s(uimm, rs2, rs1, 2, 0x23), None
        if f3 in (0x1, 0x3, 0x5, 0x7):
            return None, "rvc_fp_unsupported"
        return None, "rvc_reserved"

    # Quadrant 01
    if q == 0x1:
        rd = (h >> 7) & 0x1F
        b12 = (h >> 12) & 0x1
        if f3 == 0x0:  # C.NOP / C.ADDI
            imm = _sext((b12 << 5) | ((h >> 2) & 0x1F), 6)
            return _enc_i(imm, rd, 0, rd, 0x13), None
        if f3 == 0x1:  # C.JAL (RV32)
            return _enc_j(_dec_cj_imm(h), 1), None
        if f3 == 0x2:  # C.LI
            imm = _sext((b12 << 5) | ((h >> 2) & 0x1F), 6)
            return _enc_i(imm, 0, 0, rd, 0x13), None
        if f3 == 0x3:
            if rd == 2:  # C.ADDI16SP
                u = (
                    (b12 << 9)
                    | (((h >> 6) & 0x1) << 4)
                    | (((h >> 5) & 0x1) << 6)
                    | (((h >> 3) & 0x3) << 7)
                    | (((h >> 2) & 0x1) << 5)
                )
                nzimm = _sext(u, 10)
                if nzimm == 0:
                    return None, "rvc_reserved"
                return _enc_i(nzimm, 2, 0, 2, 0x13), None
            # C.LUI
            nzimm = _sext((b12 << 5) | ((h >> 2) & 0x1F), 6)
            if nzimm == 0:
                return None, "rvc_reserved"
            return _enc_u(nzimm & 0xFFFFF, rd, 0x37), None
        if f3 == 0x4:
            op2 = (h >> 10) & 0x3
            rdp = ((h >> 7) & 0x7) + 8
            if op2 == 0x0:  # C.SRLI
                if b12 != 0:
                    return None, "rvc_illegal_rv32_shamt"
                shamt = (h >> 2) & 0x1F
                return _enc_i(shamt, rdp, 5, rdp, 0x13), None
            if op2 == 0x1:  # C.SRAI
                if b12 != 0:
                    return None, "rvc_illegal_rv32_shamt"
                shamt = (h >> 2) & 0x1F
                return _enc_i(0x400 | shamt, rdp, 5, rdp, 0x13), None
            if op2 == 0x2:  # C.ANDI
                imm = _sext((b12 << 5) | ((h >> 2) & 0x1F), 6)
                return _enc_i(imm, rdp, 7, rdp, 0x13), None
            # op2 == 0x3: C.SUB / C.XOR / C.OR / C.AND
            if b12 != 0:
                return None, "rvc_reserved"
            rs2p = ((h >> 2) & 0x7) + 8
            fn2 = (h >> 5) & 0x3
            if fn2 == 0x0:
                return _enc_r(0x20, rs2p, rdp, 0, rdp, 0x33), None  # SUB
            if fn2 == 0x1:
                return _enc_r(0x00, rs2p, rdp, 4, rdp, 0x33), None  # XOR
            if fn2 == 0x2:
                return _enc_r(0x00, rs2p, rdp, 6, rdp, 0x33), None  # OR
            return _enc_r(0x00, rs2p, rdp, 7, rdp, 0x33), None      # AND
        if f3 == 0x5:  # C.J
            return _enc_j(_dec_cj_imm(h), 0), None
        if f3 == 0x6:  # C.BEQZ
            rsp = ((h >> 7) & 0x7) + 8
            return _enc_b(_dec_cb_imm(h), 0, rsp, 0), None
        if f3 == 0x7:  # C.BNEZ
            rsp = ((h >> 7) & 0x7) + 8
            return _enc_b(_dec_cb_imm(h), 0, rsp, 1), None

    # Quadrant 10
    if q == 0x2:
        rd = (h >> 7) & 0x1F
        rs2 = (h >> 2) & 0x1F
        b12 = (h >> 12) & 0x1
        if f3 == 0x0:  # C.SLLI
            if b12 != 0:
                return None, "rvc_illegal_rv32_shamt"
            return _enc_i(rs2, rd, 1, rd, 0x13), None
        if f3 == 0x2:  # C.LWSP
            if rd == 0:
                return None, "rvc_reserved"
            uimm = (b12 << 5) | (((h >> 4) & 0x7) << 2) | (((h >> 2) & 0x3) << 6)
            return _enc_i(uimm, 2, 2, rd, 0x03), None
        if f3 == 0x4:
            if b12 == 0:
                if rs2 == 0:  # C.JR
                    if rd == 0:
                        return None, "rvc_reserved"
                    return _enc_i(0, rd, 0, 0, 0x67), None
                # C.MV
                return _enc_r(0x00, rs2, 0, 0, rd, 0x33), None
            # b12 == 1
            if rs2 == 0:
                if rd == 0:  # C.EBREAK
                    return EBREAK_WORD, None
                # C.JALR
                return _enc_i(0, rd, 0, 1, 0x67), None
            # C.ADD
            return _enc_r(0x00, rs2, rd, 0, rd, 0x33), None
        if f3 == 0x6:  # C.SWSP
            uimm = (((h >> 9) & 0xF) << 2) | (((h >> 7) & 0x3) << 6)
            return _enc_s(uimm, rs2, 2, 2, 0x23), None
        if f3 in (0x1, 0x3, 0x5, 0x7):
            return None, "rvc_fp_unsupported"

    return None, "rvc_reserved"


def expand_rvc_stream(
    raw_bytes: bytes,
    relocs_by_byte_off: Optional[Dict[int, List]] = None,
    fn_vaddr: int = 0,
) -> Dict[str, object]:
    """Expand a mixed 16-bit/32-bit RV32IMC byte stream into pure 32-bit RV32IM slots.

    Remaps intra-function BRANCH/JAL offsets to exact expanded slot indices, hard-rejects
    mid-instruction branch/jump targets or relocations, and records external jump targets
    in `ext_jump_targets[slot] = target_vaddr`.
    """
    n_bytes = len(raw_bytes)
    if n_bytes == 0:
        return {
            "ok": False, "error": "empty_func", "words": [],
            "slot_byte_offsets": [], "slot_orig_lens": [], "byte_off_to_slot": {},
            "n_rvc_expanded": 0, "has_rvc": False, "ext_jump_targets": {}, "relocs_by_slot": {},
        }
    if (n_bytes % 2) != 0:
        return {
            "ok": False, "error": "rvc_truncated", "words": [],
            "slot_byte_offsets": [], "slot_orig_lens": [], "byte_off_to_slot": {},
            "n_rvc_expanded": 0, "has_rvc": False, "ext_jump_targets": {}, "relocs_by_slot": {},
        }

    words: List[int] = []
    slot_byte_offsets: List[int] = []
    slot_orig_lens: List[int] = []
    byte_off_to_slot: Dict[int, int] = {}
    n_rvc = 0
    off = 0

    while off < n_bytes:
        h = struct.unpack_from("<H", raw_bytes, off)[0]
        if (h & 0x3) != 0x3:
            w32, err = expand_rvc_16(h)
            if err is not None or w32 is None:
                return {
                    "ok": False, "error": err or "rvc_reserved", "words": [],
                    "slot_byte_offsets": [], "slot_orig_lens": [], "byte_off_to_slot": {},
                    "n_rvc_expanded": n_rvc, "has_rvc": True, "ext_jump_targets": {}, "relocs_by_slot": {},
                }
            byte_off_to_slot[off] = len(words)
            slot_byte_offsets.append(off)
            slot_orig_lens.append(2)
            words.append(w32)
            n_rvc += 1
            off += 2
        else:
            if off + 4 > n_bytes:
                return {
                    "ok": False, "error": "rvc_truncated", "words": [],
                    "slot_byte_offsets": [], "slot_orig_lens": [], "byte_off_to_slot": {},
                    "n_rvc_expanded": n_rvc, "has_rvc": n_rvc > 0, "ext_jump_targets": {}, "relocs_by_slot": {},
                }
            w32 = struct.unpack_from("<I", raw_bytes, off)[0]
            byte_off_to_slot[off] = len(words)
            slot_byte_offsets.append(off)
            slot_orig_lens.append(4)
            words.append(w32)
            off += 4

    byte_off_to_slot[n_bytes] = len(words)

    # Remap relocations strictly by original instruction boundary
    relocs_by_slot: Dict[int, List] = {}
    if relocs_by_byte_off:
        for boff, rlist in relocs_by_byte_off.items():
            if boff not in byte_off_to_slot or boff >= n_bytes:
                return {
                    "ok": False, "error": "rvc_mid_insn_reloc", "words": [],
                    "slot_byte_offsets": slot_byte_offsets, "slot_orig_lens": slot_orig_lens,
                    "byte_off_to_slot": byte_off_to_slot, "n_rvc_expanded": n_rvc,
                    "has_rvc": n_rvc > 0, "ext_jump_targets": {}, "relocs_by_slot": {},
                }
            sl = byte_off_to_slot[boff]
            dst = relocs_by_slot.setdefault(sl, [])
            for r in rlist:
                # Clone RelocEntry-like object with updated slot while preserving offset_bytes
                if hasattr(r, "__dataclass_fields__"):
                    import copy
                    rc = copy.copy(r)
                    rc.slot = sl
                    dst.append(rc)
                else:
                    dst.append(r)

    # Remap intra-function BRANCH & JAL byte offsets to expanded 4-byte slot offsets
    ext_jump_targets: Dict[int, int] = {}
    for i, w in enumerate(words):
        opc = w & 0x7F
        boff = slot_byte_offsets[i]
        if opc == 0x63:
            orig_imm = _dec_b_imm(w)
            tgt_off = boff + orig_imm
            if 0 <= tgt_off <= n_bytes:
                if tgt_off not in byte_off_to_slot:
                    return {
                        "ok": False, "error": "rvc_mid_insn_branch_target", "words": [],
                        "slot_byte_offsets": slot_byte_offsets, "slot_orig_lens": slot_orig_lens,
                        "byte_off_to_slot": byte_off_to_slot, "n_rvc_expanded": n_rvc,
                        "has_rvc": n_rvc > 0, "ext_jump_targets": {}, "relocs_by_slot": {},
                    }
                tgt_sl = byte_off_to_slot[tgt_off]
                new_imm = (tgt_sl - i) * 4
                if new_imm < -4096 or new_imm > 4094 or (new_imm & 1) != 0:
                    return {
                        "ok": False, "error": "branch_rewrite_oob", "words": [],
                        "slot_byte_offsets": slot_byte_offsets, "slot_orig_lens": slot_orig_lens,
                        "byte_off_to_slot": byte_off_to_slot, "n_rvc_expanded": n_rvc,
                        "has_rvc": n_rvc > 0, "ext_jump_targets": {}, "relocs_by_slot": {},
                    }
                words[i] = _enc_b(new_imm, (w >> 20) & 0x1F, (w >> 15) & 0x1F, (w >> 12) & 7)
            else:
                ext_jump_targets[i] = (int(fn_vaddr) + tgt_off) & 0xFFFFFFFF
        elif opc == 0x6F:
            orig_imm = _dec_j_imm(w)
            tgt_off = boff + orig_imm
            if 0 <= tgt_off <= n_bytes:
                if tgt_off not in byte_off_to_slot:
                    return {
                        "ok": False, "error": "rvc_mid_insn_branch_target", "words": [],
                        "slot_byte_offsets": slot_byte_offsets, "slot_orig_lens": slot_orig_lens,
                        "byte_off_to_slot": byte_off_to_slot, "n_rvc_expanded": n_rvc,
                        "has_rvc": n_rvc > 0, "ext_jump_targets": {}, "relocs_by_slot": {},
                    }
                tgt_sl = byte_off_to_slot[tgt_off]
                new_imm = (tgt_sl - i) * 4
                if new_imm < -1048576 or new_imm > 1048574 or (new_imm & 1) != 0:
                    return {
                        "ok": False, "error": "jal_rewrite_oob", "words": [],
                        "slot_byte_offsets": slot_byte_offsets, "slot_orig_lens": slot_orig_lens,
                        "byte_off_to_slot": byte_off_to_slot, "n_rvc_expanded": n_rvc,
                        "has_rvc": n_rvc > 0, "ext_jump_targets": {}, "relocs_by_slot": {},
                    }
                words[i] = _enc_j(new_imm, (w >> 7) & 0x1F)
            else:
                ext_jump_targets[i] = (int(fn_vaddr) + tgt_off) & 0xFFFFFFFF

    return {
        "ok": True,
        "error": None,
        "words": words,
        "slot_byte_offsets": slot_byte_offsets,
        "slot_orig_lens": slot_orig_lens,
        "byte_off_to_slot": byte_off_to_slot,
        "n_rvc_expanded": n_rvc,
        "has_rvc": n_rvc > 0,
        "ext_jump_targets": ext_jump_targets,
        "relocs_by_slot": relocs_by_slot,
    }


def trampoline_cover_bytes(raw_bytes: bytes, min_bytes: int = 4) -> Tuple[Optional[int], Optional[str]]:
    """Return smallest prefix length >= min_bytes that lands on an exact original instruction boundary."""
    off = 0
    n = len(raw_bytes)
    while off < n:
        if off >= min_bytes:
            return off, None
        h = struct.unpack_from("<H", raw_bytes, off)[0]
        step = 2 if (h & 0x3) != 0x3 else 4
        if off + step > n:
            return None, "rvc_truncated"
        off += step
    if off >= min_bytes:
        return off, None
    return None, "rvc_func_too_small"
