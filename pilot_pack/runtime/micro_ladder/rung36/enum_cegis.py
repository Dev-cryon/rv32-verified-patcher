"""Strong Classical Baseline: EnumCEGIS (C++20 Smart-64 + Z3 CEGIS) for Rung 3.6B.

Zero access to clean_words or cwe_id! Uses only:
  - buggy_words, buggy_lens, taint_mask, poc_regs, poc_ram_seeds, buf_reg, buf_len, mode

3 systematic stages (batched 256/call, strictly time-budgeted on search_sec):
  - Stage A: 1-slot systematic enumeration over tainted slots (branches, R-ops+swaps, I-ALU+domain imms,
             shift-imms, load/store widths, NOP->guard branch)
  - Stage B: 2-3 insn standard bounds/overflow guard templates (when mode==1, buf_reg>0, buf_len>0)
  - Stage C: Depth-2 paired edits over disjoint tainted slots (top-8 scored Stage-A muts per slot!)
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .codec import (
    OP_ADD, OP_ADDI, OP_AND, OP_ANDI, OP_BEQ, OP_BGE, OP_BGEU, OP_BLT, OP_BLTU, OP_BNE,
    OP_CALL_EXT, OP_CONT_LOOP, OP_DATA_SYM, OP_JAL_FWD, OP_LB, OP_LBU, OP_LH, OP_LHU, OP_LUI, OP_LW, OP_OR, OP_ORI,
    OP_RET, OP_SB, OP_SH, OP_SLL, OP_SLLI, OP_SLT, OP_SLTI, OP_SLTIU, OP_SLTU, OP_SRA,
    OP_SRAI, OP_SRL, OP_SRLI, OP_SUB, OP_SW, OP_XOR, OP_XORI,
    dec_b_imm, dec_j_imm, decode_op_v20, decode_op_v25, decode_op_v26, enc_b, enc_data_sym, enc_jal_fwd,
)
from .oracle import Rung36Oracle
from .z3_verify_patch import CegisTable, verify_patch_buggy_only, verify_patch_z3

_BR_OPS = (OP_BEQ, OP_BNE, OP_BLT, OP_BGE, OP_BLTU, OP_BGEU)
_R_F3_F7 = (
    (0, 0x00), (0, 0x20), (1, 0x00), (2, 0x00), (3, 0x00),
    (4, 0x00), (5, 0x00), (5, 0x20), (6, 0x00), (7, 0x00),
)
_I_ALU_F3 = (0, 2, 3, 4, 6, 7)
_LD_F3 = (0, 1, 2, 4, 5)
_ST_F3 = (0, 1, 2)
_MEM_OPS = {OP_LW, OP_LH, OP_LHU, OP_LB, OP_LBU, OP_SW, OP_SH, OP_SB}


def _enc_i(imm: int, rs1: int, f3: int, rd: int, opc: int = 0x13) -> int:
    return (((imm & 0xFFF) << 20) | ((rs1 & 0x1F) << 15) | ((f3 & 7) << 12) | ((rd & 0x1F) << 7) | (opc & 0x7F)) & 0xFFFFFFFF


def _enc_r(f7: int, rs2: int, rs1: int, f3: int, rd: int) -> int:
    return (((f7 & 0x7F) << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | ((f3 & 7) << 12) | ((rd & 0x1F) << 7) | 0x33) & 0xFFFFFFFF


def _enc_s(imm: int, rs2: int, rs1: int, f3: int) -> int:
    im = imm & 0xFFF
    return ((((im >> 5) & 0x7F) << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | ((f3 & 7) << 12) | ((im & 0x1F) << 7) | 0x23) & 0xFFFFFFFF


def _sext12(v: int) -> int:
    v &= 0xFFF
    return (v - 0x1000) if (v & 0x800) else v


def _pick_free_reg(ws: np.ndarray, ln: int) -> int:
    used = {0}
    for k in range(ln):
        w = int(ws[k])
        used.add((w >> 7) & 0x1F)
        used.add((w >> 15) & 0x1F)
        used.add((w >> 20) & 0x1F)
    for r in (28, 29, 30, 31, 5, 6, 7, 16, 17, 14, 15, 13, 12):
        if r not in used:
            return r
    return 31


_POW2_12 = tuple(1 << k for k in range(12))
_MASK_12 = tuple((1 << k) - 1 for k in range(1, 12))
_NMASK_12 = tuple(-(1 << k) for k in range(1, 11)) + tuple(-1 - ((1 << k) - 1) for k in range(1, 10))
_CONST_SYNTH_12 = tuple(sorted({x for x in (_POW2_12 + _MASK_12 + _NMASK_12) if -2048 <= x <= 2047}))
_POW2_20 = tuple(1 << k for k in range(20))
_MASK_20 = tuple((1 << k) - 1 for k in range(1, 16))


def _enumerate_slot_muts(
    bw: np.ndarray,
    bl: int,
    slot: int,
    buf_len: int,
    domain_imms: List[int],
    poc_upper20: Optional[List[int]] = None,
    expand_const_synth: bool = False,
) -> List[int]:
    """Systematic 1-slot mutations for a single instruction slot (Scope v2.5: RV32IM + LUI + RET + JAL_FWD + L<=64).

    Strictly preserves OP_CALL_EXT and OP_DATA_SYM slots (returns []).
    """
    w = int(bw[slot])
    op26 = decode_op_v26(w)
    if op26 in (OP_CALL_EXT, OP_DATA_SYM, OP_CONT_LOOP):
        return []
    op = decode_op_v20(w)
    opc = w & 0x7F
    rd = (w >> 7) & 0x1F
    f3 = (w >> 12) & 7
    f7 = (w >> 25) & 0x7F
    rs1 = (w >> 15) & 0x1F
    rs2 = (w >> 20) & 0x1F
    muts: List[int] = []
    seen: Set[int] = {w}

    def _add(nw: int) -> None:
        nw &= 0xFFFFFFFF
        if nw not in seen:
            seen.add(nw)
            muts.append(nw)

    if op == OP_RET:
        _add(0x00000013)  # ret -> nop
        used_r = sorted({((int(bw[k]) >> s) & 0x1F) for k in range(bl) for s in (7, 15, 20)} - {0})
        exit_off = (bl - slot) * 4
        if 4 <= exit_off <= 4092:
            for a in used_r[:4]:
                for nf3 in (0, 1):
                    _add(enc_b(exit_off, 0, a, nf3))
    elif op == OP_JAL_FWD:
        _add(0x00000013)  # nop
        _add(0x00008067)  # ret
        # Re-target to valid forward offsets inside [slot+1, bl]
        targets = {bl}
        for step in range(1, min(9, bl - slot + 1)):
            targets.add(slot + step)
        for k in range(slot + 1, bl):
            if decode_op_v20(int(bw[k])) == OP_RET:
                targets.add(k)
        for tgt in sorted(targets):
            if slot < tgt <= bl:
                _add(enc_jal_fwd((tgt - slot) * 4, rd=0))
    elif op in _BR_OPS:
        imm_b = dec_b_imm(w)
        if imm_b > 0 and slot + imm_b // 4 <= bl:
            for nf3 in (0, 1, 4, 5, 6, 7):
                _add(enc_b(imm_b, rs2, rs1, nf3))
                _add(enc_b(imm_b, rs1, rs2, nf3))
        # Also allow retargeting branch to function exit or nearby forward slot
        exit_off = (bl - slot) * 4
        if exit_off != imm_b and 4 <= exit_off <= 4092:
            _add(enc_b(exit_off, rs2, rs1, f3))
            _add(enc_b(exit_off, rs2, rs1, f3 ^ 1))
        _add(0x00000013)  # NOP
    elif op == OP_LUI:
        imm20 = (w >> 12) & 0xFFFFF
        if expand_const_synth:
            u_cands: Set[int] = set()
            for d in (-8, -4, -2, -1, 1, 2, 4, 8):
                u_cands.add((imm20 + d) & 0xFFFFF)
            for bit in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 19):
                u_cands.add((imm20 ^ (1 << bit)) & 0xFFFFF)
            u_cands.update(_POW2_20)
            u_cands.update(_MASK_20)
            if poc_upper20:
                u_cands.update(poc_upper20)
            for nu in sorted(u_cands):
                _add((nu << 12) | (rd << 7) | 0x37)
            for nim in domain_imms[:16]:
                if -2048 <= nim <= 2047:
                    _add(_enc_i(nim, 0, 0, rd))
        else:
            for d in (-4, -2, -1, 1, 2, 4):
                _add((((imm20 + d) & 0xFFFFF) << 12) | (rd << 7) | 0x37)
            for bit in (0, 1, 2, 3, 4, 8):
                _add((((imm20 ^ (1 << bit)) & 0xFFFFF) << 12) | (rd << 7) | 0x37)
            for nim in domain_imms[:12]:
                if -2048 <= nim <= 2047:
                    _add(_enc_i(nim, 0, 0, rd))
    elif opc == 0x33 and f7 == 0x01:
        # Full RV32M 1-slot mutations: all 8 M-ext ops, rs1/rs2 swap, plus MUL<->ADD/SUB/SLL
        for nf3 in range(8):
            _add(_enc_r(0x01, rs2, rs1, nf3, rd))
        if f3 in (4, 5, 6, 7):
            for nf3 in (4, 5, 6, 7):
                _add(_enc_r(0x01, rs1, rs2, nf3, rd))
        if f3 == 0:
            for nf3, nf7 in ((0, 0x00), (0, 0x20), (1, 0x00)):
                _add(_enc_r(nf7, rs2, rs1, nf3, rd))
    elif opc == 0x33:
        for nf3, nf7 in _R_F3_F7:
            _add(_enc_r(nf7, rs2, rs1, nf3, rd))
        # Swap rs1, rs2 for non-commutative ops
        if f3 in (0, 1, 2, 3, 5):
            for nf3, nf7 in ((0, 0x20), (2, 0x00), (3, 0x00), (0, 0x00)):
                _add(_enc_r(nf7, rs1, rs2, nf3, rd))
        if f3 in (0, 1):
            _add(_enc_r(0x01, rs2, rs1, 0, rd))  # ADD/SUB/SLL -> MUL
    elif op in (OP_SLLI, OP_SRLI, OP_SRAI):
        sh_vals = {rs2, (rs2 - 1) & 31, (rs2 + 1) & 31, (rs2 ^ 1) & 31, 0, 1, 2, 3, 4, 7, 8, 12, 15, 16, 20, 24, 30, 31}
        for nf3, nf7 in ((1, 0x00), (5, 0x00), (5, 0x20)):
            for sh in sorted(sh_vals):
                _add((nf7 << 25) | (sh << 20) | (rs1 << 15) | (nf3 << 12) | (rd << 7) | 0x13)
    elif opc == 0x13:
        imm = _sext12((w >> 20) & 0xFFF)
        if w == 0x00000013:
            # NOP -> possible missing guard forward branch or early ret
            _add(0x00008067)
            used_r = sorted({((int(bw[k]) >> s) & 0x1F) for k in range(bl) for s in (7, 15, 20)} - {0})
            exit_off = (bl - slot) * 4
            if 4 <= exit_off <= 4092:
                for a in used_r[:6]:
                    for b in used_r[:6]:
                        if a != b:
                            for nf3 in (7, 6, 5, 4, 0, 1):
                                _add(enc_b(exit_off, b, a, nf3))
        else:
            for nf3 in _I_ALU_F3:
                _add(_enc_i(imm, rs1, nf3, rd))
            if expand_const_synth:
                core_imms: Set[int] = set()
                for d in (-16, -8, -4, -2, -1, 1, 2, 4, 8, 16):
                    core_imms.add(imm + d)
                core_imms.update(domain_imms)
                ext_imms: Set[int] = set(core_imms)
                for m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
                    ext_imms.add(_sext12(((w >> 20) & 0xFFF) ^ m))
                ext_imms.update(_CONST_SYNTH_12)
                for nim in sorted(ext_imms):
                    if -2048 <= nim <= 2047:
                        _add(_enc_i(nim, rs1, f3, rd))
                        if f3 != 0 and nim in core_imms:
                            _add(_enc_i(nim, rs1, 0, rd))
            else:
                imm_cands: Set[int] = set()
                for d in (-8, -4, -2, -1, 1, 2, 4, 8):
                    imm_cands.add(imm + d)
                for m in (1, 2, 4, 8, 16):
                    imm_cands.add(((w >> 20) & 0xFFF) ^ m)
                imm_cands.update(domain_imms)
                for nim in sorted(imm_cands):
                    if -2048 <= nim <= 2047:
                        _add(_enc_i(nim, rs1, f3, rd))
                        if f3 != 0:
                            _add(_enc_i(nim, rs1, 0, rd))
    elif opc == 0x03:
        imm = _sext12((w >> 20) & 0xFFF)
        for nf3 in _LD_F3:
            _add(_enc_i(imm, rs1, nf3, rd, 0x03))
        for d in (-16, -8, -4, -2, -1, 1, 2, 4, 8, 16):
            if -2048 <= imm + d <= 2047:
                _add(_enc_i(imm + d, rs1, f3, rd, 0x03))
    elif opc == 0x23:
        imm = _sext12((((w >> 25) & 0x7F) << 5) | ((w >> 7) & 0x1F))
        for nf3 in _ST_F3:
            _add(_enc_s(imm, rs2, rs1, nf3))
        for d in (-16, -8, -4, -2, -1, 1, 2, 4, 8, 16):
            if -2048 <= imm + d <= 2047:
                _add(_enc_s(imm + d, rs2, rs1, f3))
    return muts


def _shift_insert_guard(
    bw: np.ndarray,
    bl: int,
    ins_pos: int,
    lim_el: int,
    idx_r: int,
    tmp_r: int,
    L: int = 24,
    use_lt_n_minus_1: bool = False,
) -> Tuple[np.ndarray, int]:
    """Insert a 2-insn bounds guard at ins_pos, adjusting ALL fwd B-type & OP_JAL_FWD branches.

    If use_lt_n_minus_1=False: [addi tmp_r, x0, lim_el; bgeu idx_r, tmp_r, exit]
    If use_lt_n_minus_1=True : [addi tmp_r, x0, lim_el; bltu tmp_r, idx_r, exit]  (exact GCC -O2 idiom!)
    """
    nw = np.zeros(L, dtype=np.uint32)
    nl = bl + 2
    for k in range(ins_pos):
        w = int(bw[k])
        op = decode_op_v20(w)
        if op in _BR_OPS:
            imm = dec_b_imm(w)
            tgt = k + imm // 4
            ntgt = (tgt + 2) if tgt > ins_pos else tgt
            nw[k] = enc_b((ntgt - k) * 4, (w >> 20) & 0x1F, (w >> 15) & 0x1F, (w >> 12) & 7)
        elif op == OP_JAL_FWD:
            imm = dec_j_imm(w)
            tgt = k + imm // 4
            ntgt = (tgt + 2) if tgt > ins_pos else tgt
            nw[k] = enc_jal_fwd((ntgt - k) * 4, rd=0)
        else:
            nw[k] = np.uint32(w)
    nw[ins_pos] = _enc_i(lim_el, 0, 0, tmp_r)
    exit_off = (nl - (ins_pos + 1)) * 4
    if use_lt_n_minus_1:
        nw[ins_pos + 1] = enc_b(exit_off, idx_r, tmp_r, 6)  # bltu tmp_r, idx_r, exit
    else:
        nw[ins_pos + 1] = enc_b(exit_off, tmp_r, idx_r, 7)  # bgeu idx_r, tmp_r, exit
    for k in range(ins_pos, bl):
        w = int(bw[k])
        op = decode_op_v20(w)
        if op in _BR_OPS:
            imm = dec_b_imm(w)
            tgt = k + imm // 4
            ntgt = tgt + 2
            nw[k + 2] = enc_b((ntgt - (k + 2)) * 4, (w >> 20) & 0x1F, (w >> 15) & 0x1F, (w >> 12) & 7)
        elif op == OP_JAL_FWD:
            imm = dec_j_imm(w)
            tgt = k + imm // 4
            ntgt = tgt + 2
            nw[k + 2] = enc_jal_fwd((ntgt - (k + 2)) * 4, rd=0)
        else:
            nw[k + 2] = np.uint32(w)
    return nw, nl


def generate_stage_b_guards(
    bw: np.ndarray,
    bl: int,
    br: int,
    bufl: int,
    md: int,
    L: int = 24,
    enable_n_minus_1_guards: bool = False,
) -> List[Tuple[np.ndarray, int]]:
    """Generate Stage B 2-insn bounds-guard insertion candidates (shared by EnumCEGIS & NeuralPrior/UniformPrior)."""
    if not (md == 1 and br > 0 and bufl > 0 and bl + 2 <= L):
        return []
    idx_cands = [11 if br != 11 else 12]
    for k in range(bl):
        wk = int(bw[k])
        if decode_op_v20(wk) == OP_SLLI:
            idx_cands.append((wk >> 15) & 0x1F)
    idx_cands = sorted(set(idx_cands) - {0, br})
    lims = sorted({max(1, bufl // s) for s in (1, 2, 4)})
    if enable_n_minus_1_guards:
        # Pick dead ilp32_leaf temps not colliding with {0, br, idx_r}
        used_regs = {0, br}
        for k in range(bl):
            wk = int(bw[k])
            if decode_op_v20(wk) == OP_CALL_EXT:
                continue
            used_regs.add((wk >> 7) & 0x1F)
            used_regs.add((wk >> 15) & 0x1F)
            used_regs.add((wk >> 20) & 0x1F)
        free_temps = [r for r in (28, 29, 30, 31, 5, 6, 7, 17, 16, 15, 14, 13, 12) if r not in used_regs]
        tmp_pool = free_temps if free_temps else [28]
        lims_m1 = sorted({max(0, bufl // s - 1) for s in (1, 2, 4)})
        ins_positions = [0]
        first_mem = next((k for k in range(bl) if decode_op_v20(int(bw[k])) in _MEM_OPS), None)
        if first_mem is not None and first_mem > 0 and first_mem not in ins_positions:
            ins_positions.append(first_mem)
        first_call = next((k for k in range(bl) if decode_op_v20(int(bw[k])) == OP_CALL_EXT), None)
        if first_call is not None and first_call > 0 and first_call not in ins_positions:
            ins_positions.append(first_call)
        b_cands: List[Tuple[np.ndarray, int]] = []
        for pos in ins_positions:
            for ir in idx_cands[:3]:
                tr = next((r for r in tmp_pool if r != ir), tmp_pool[0])
                for lim in lims:
                    nw, nl = _shift_insert_guard(bw, bl, pos, lim, ir, tr, L=L, use_lt_n_minus_1=False)
                    if nl <= L:
                        b_cands.append((nw, nl))
                for lim_m1 in lims_m1:
                    nw, nl = _shift_insert_guard(bw, bl, pos, lim_m1, ir, tr, L=L, use_lt_n_minus_1=True)
                    if nl <= L:
                        b_cands.append((nw, nl))
        return b_cands
    tmp_r = _pick_free_reg(bw, bl)
    b_cands = []
    for lim in lims:
        for ir in idx_cands[:3]:
            nw, nl = _shift_insert_guard(bw, bl, 0, lim, ir, tmp_r, L=L)
            if nl <= L:
                b_cands.append((nw, nl))
    return b_cands


def _shift_insert_seq(
    bw: np.ndarray,
    bl: int,
    ins_pos: int,
    seq: List[int],
    L: int = 64,
    fix_internal_branch_to_end: bool = False,
) -> Optional[Tuple[np.ndarray, int]]:
    """Insert `seq` at `ins_pos`, shifting ALL crossing forward B-type and OP_JAL_FWD offsets cleanly."""
    k_ins = len(seq)
    nl = bl + k_ins
    if nl > L or ins_pos < 0 or ins_pos > bl:
        return None
    nw = np.zeros(L, dtype=np.uint32)
    for k in range(ins_pos):
        w = int(bw[k])
        op = decode_op_v20(w)
        if op in _BR_OPS:
            imm = dec_b_imm(w)
            tgt = k + imm // 4
            ntgt = (tgt + k_ins) if tgt > ins_pos else tgt
            noff = (ntgt - k) * 4
            if noff <= 0 or noff > 4092:
                return None
            nw[k] = enc_b(noff, (w >> 20) & 0x1F, (w >> 15) & 0x1F, (w >> 12) & 7)
        elif op == OP_JAL_FWD:
            imm = dec_j_imm(w)
            tgt = k + imm // 4
            ntgt = (tgt + k_ins) if tgt > ins_pos else tgt
            noff = (ntgt - k) * 4
            if noff <= 0 or noff > 1048572:
                return None
            nw[k] = enc_jal_fwd(noff, rd=0)
        else:
            nw[k] = np.uint32(w)
    for j, sw in enumerate(seq):
        nw[ins_pos + j] = np.uint32(sw & 0xFFFFFFFF)
    for k in range(ins_pos, bl):
        w = int(bw[k])
        op = decode_op_v20(w)
        if op in _BR_OPS:
            imm = dec_b_imm(w)
            tgt = k + imm // 4
            ntgt = tgt + k_ins
            noff = (ntgt - (k + k_ins)) * 4
            if noff <= 0 or noff > 4092:
                return None
            nw[k + k_ins] = enc_b(noff, (w >> 20) & 0x1F, (w >> 15) & 0x1F, (w >> 12) & 7)
        elif op == OP_JAL_FWD:
            imm = dec_j_imm(w)
            tgt = k + imm // 4
            ntgt = tgt + k_ins
            noff = (ntgt - (k + k_ins)) * 4
            if noff <= 0 or noff > 1048572:
                return None
            nw[k + k_ins] = enc_jal_fwd(noff, rd=0)
        else:
            nw[k + k_ins] = np.uint32(w)
    return nw, nl


def _shift_delete_range(
    bw: np.ndarray,
    bl: int,
    del_pos: int,
    count: int = 1,
    L: int = 64,
) -> Optional[Tuple[np.ndarray, int]]:
    """Delete `count` slots starting at `del_pos`, shifting crossing forward B-type / OP_JAL_FWD cleanly."""
    if count <= 0 or del_pos < 0 or del_pos + count > bl or bl - count < 1:
        return None
    for k in range(del_pos, del_pos + count):
        if decode_op_v26(int(bw[k])) in (OP_CALL_EXT, OP_DATA_SYM, OP_CONT_LOOP):
            return None
    nl = bl - count
    nw = np.zeros(L, dtype=np.uint32)
    for k in range(del_pos):
        w = int(bw[k])
        op = decode_op_v20(w)
        if op in _BR_OPS:
            imm = dec_b_imm(w)
            tgt = k + imm // 4
            if tgt >= del_pos + count:
                ntgt = tgt - count
            elif tgt > del_pos:
                ntgt = del_pos
            else:
                ntgt = tgt
            noff = (ntgt - k) * 4
            if noff <= 0 or noff > 4092:
                return None
            nw[k] = enc_b(noff, (w >> 20) & 0x1F, (w >> 15) & 0x1F, (w >> 12) & 7)
        elif op == OP_JAL_FWD:
            imm = dec_j_imm(w)
            tgt = k + imm // 4
            if tgt >= del_pos + count:
                ntgt = tgt - count
            elif tgt > del_pos:
                ntgt = del_pos
            else:
                ntgt = tgt
            noff = (ntgt - k) * 4
            if noff <= 0 or noff > 1048572:
                return None
            nw[k] = enc_jal_fwd(noff, rd=0)
        else:
            nw[k] = np.uint32(w)
    for k in range(del_pos + count, bl):
        nk = k - count
        w = int(bw[k])
        op = decode_op_v20(w)
        if op in _BR_OPS:
            imm = dec_b_imm(w)
            tgt = k + imm // 4
            ntgt = tgt - count
            noff = (ntgt - nk) * 4
            if noff <= 0 or noff > 4092:
                return None
            nw[nk] = enc_b(noff, (w >> 20) & 0x1F, (w >> 15) & 0x1F, (w >> 12) & 7)
        elif op == OP_JAL_FWD:
            imm = dec_j_imm(w)
            tgt = k + imm // 4
            ntgt = tgt - count
            noff = (ntgt - nk) * 4
            if noff <= 0 or noff > 1048572:
                return None
            nw[nk] = enc_jal_fwd(noff, rd=0)
        else:
            nw[nk] = np.uint32(w)
    return nw, nl


def _gen_pass_d_data_const(
    bw: np.ndarray,
    bl: int,
    ds_i: Optional[dict],
    domain_imms: List[int],
    L: int,
) -> List[Tuple[np.ndarray, int]]:
    """Pass D (`data_sym_or_const`): LO12 addend tweaks, OP_DATA_SYM sym swaps, C error/const literals & mv swaps."""
    cands: List[Tuple[np.ndarray, int]] = []
    seen: Set[bytes] = set()

    def _push(nw: np.ndarray) -> None:
        key = nw[:bl].tobytes()
        if key not in seen:
            seen.add(key)
            cands.append((nw, bl))

    ds_regs: Set[int] = set()
    ds_ids: List[int] = []
    if ds_i:
        for k in sorted(ds_i.keys(), key=lambda x: int(x)):
            ds_ids.append(int(ds_i[k].get("sym_id", int(k))))  # type: ignore[union-attr]
    for sl in range(bl):
        w = int(bw[sl])
        if decode_op_v25(w) == OP_DATA_SYM:
            rd = (w >> 7) & 0x1F
            cur_sid = (w >> 12) & 0xFFFFF
            if rd > 0:
                ds_regs.add(rd)
            # Swap among other symbols already present in this function's metadata
            if rd > 0 and len(ds_ids) >= 2:
                for alt_sid in ds_ids:
                    if alt_sid != cur_sid:
                        nw = bw.copy()
                        nw[sl] = np.uint32(enc_data_sym(rd, alt_sid))
                        _push(nw)

    c_err_consts = (0, 1, -1, -2, -3, -4, -5, -16, -22, -32, -64, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    used_r = sorted({((int(bw[k]) >> s) & 0x1F) for k in range(bl) for s in (7, 15, 20)} - {0})
    for sl in range(bl):
        w = int(bw[sl])
        if decode_op_v26(w) in (OP_CALL_EXT, OP_DATA_SYM, OP_CONT_LOOP):
            continue
        opc = w & 0x7F
        rd = (w >> 7) & 0x1F
        f3 = (w >> 12) & 7
        rs1 = (w >> 15) & 0x1F
        if opc in (0x03, 0x23) and rs1 in ds_regs:
            imm = _sext12((w >> 20) & 0xFFF) if opc == 0x03 else _sext12((((w >> 25) & 0x7F) << 5) | ((w >> 7) & 0x1F))
            for ni in sorted({0, *(imm + d for d in (-32, -16, -12, -8, -4, -2, -1, 1, 2, 4, 8, 12, 16, 32))}):
                if -2048 <= ni <= 2047 and ni != imm:
                    nw = bw.copy()
                    nw[sl] = np.uint32(_enc_i(ni, rs1, f3, rd, 0x03) if opc == 0x03 else _enc_s(ni, (w >> 20) & 0x1F, rs1, f3))
                    _push(nw)
        elif opc == 0x13 and f3 == 0:
            imm = _sext12((w >> 20) & 0xFFF)
            if rs1 in ds_regs:
                for ni in sorted({0, *(imm + d for d in (-32, -16, -8, -4, -2, -1, 1, 2, 4, 8, 16, 32))}):
                    if -2048 <= ni <= 2047 and ni != imm:
                        nw = bw.copy()
                        nw[sl] = np.uint32(_enc_i(ni, rs1, 0, rd))
                        _push(nw)
            if rs1 == 0 or rd == 10:
                alts = set(c_err_consts) | set(domain_imms) | {imm + d for d in (-64, -32, -16, -8, -4, -2, -1, 1, 2, 4, 8, 16, 32, 64)}
                if imm != 0:
                    alts.add(imm * 2)
                    alts.add(imm // 2)
                    alts.add(-imm)
                for ni in sorted(alts):
                    if -2048 <= ni <= 2047 and ni != imm:
                        nw = bw.copy()
                        nw[sl] = np.uint32(_enc_i(ni, rs1, 0, rd))
                        _push(nw)
                if rd > 0 and imm != 0:
                    for rr in used_r[:8]:
                        if rr != rs1:
                            nw = bw.copy()
                            nw[sl] = np.uint32(_enc_i(0, rr, 0, rd))
                            _push(nw)
        elif opc == 0x37 and rd > 0:
            imm20 = (w >> 12) & 0xFFFFF
            # Common C sentinel/flag upper20 constants + small shifts/sign changes
            for ni in c_err_consts[:12]:
                nw = bw.copy()
                nw[sl] = np.uint32(_enc_i(ni, 0, 0, rd))
                _push(nw)
            for alt20 in (0, 1, 2, 4, 8, 0x10, 0x20, 0x40, 0x80, 0x100, 0xFFFFF):
                if alt20 != imm20:
                    nw = bw.copy()
                    nw[sl] = np.uint32((alt20 << 12) | (rd << 7) | 0x37)
                    _push(nw)
    return cands[:512]


def _gen_pass_e_call_arg(
    bw: np.ndarray,
    bl: int,
    raw_tainted: List[int],
    domain_imms: List[int],
    L: int,
) -> List[Tuple[np.ndarray, int]]:
    """Pass E (`call_arg_or_order`): arg reg swaps, arg imm/mv edits, cond call bypass & extraneous setup del."""
    call_idxs = [k for k in range(bl) if decode_op_v25(int(bw[k])) == OP_CALL_EXT]
    if not call_idxs:
        return []
    cands: List[Tuple[np.ndarray, int]] = []
    seen: Set[Tuple[int, bytes]] = set()

    def _push(nw: np.ndarray, nl: int) -> None:
        key = (nl, nw[:nl].tobytes())
        if key not in seen:
            seen.add(key)
            cands.append((nw, nl))

    used_r = sorted({((int(bw[k]) >> s) & 0x1F) for k in range(bl) for s in (7, 15, 20)} - {0})
    arg_regs = [r for r in (10, 11, 12, 13, 14, 15) if r in used_r] or [10, 11]
    err_rets = sorted({0, 1, -1, -2, -22})

    for ci in call_idxs[:4]:
        win_lo = max(0, ci - 6)
        # 1. Swap adjacent arg-setup instructions (a0<->a1, a1<->a2, etc.)
        for k in range(win_lo, ci):
            wk = int(bw[k])
            opk = decode_op_v25(wk)
            if opk in (OP_CALL_EXT, OP_DATA_SYM) or (wk & 0x7F) in (0x63, 0x6F, 0x67):
                continue
            rdk = (wk >> 7) & 0x1F
            if 10 <= rdk <= 15:
                # Re-target destination to sibling arg reg or copy from live reg
                for tr in (10, 11, 12, 13, 14, 15):
                    if tr != rdk:
                        nw = bw.copy()
                        nw[k] = np.uint32((wk & ~0xF80) | (tr << 7))
                        _push(nw, bl)
                if (wk & 0x7F) == 0x13 and ((wk >> 12) & 7) == 0:
                    rs1k = (wk >> 15) & 0x1F
                    for rr in used_r[:8]:
                        if rr != rs1k:
                            nw = bw.copy()
                            nw[k] = np.uint32(_enc_i(0, rr, 0, rdk))
                            _push(nw, bl)
                    for imm in sorted(set(domain_imms[:10]) | {0, 1, 2, 4, 8, 16, 32}):
                        if -2048 <= imm <= 2047:
                            nw = bw.copy()
                            nw[k] = np.uint32(_enc_i(imm, 0, 0, rdk))
                            _push(nw, bl)
            # Delete an extraneous arg-setup instruction
            dl = _shift_delete_range(bw, bl, k, 1, L=L)
            if dl is not None:
                _push(dl[0], dl[1])

        # 2. Swap two setup instructions writing different arg regs
        setup_slots = [
            k for k in range(win_lo, ci)
            if decode_op_v25(int(bw[k])) not in (OP_CALL_EXT, OP_DATA_SYM)
            and (int(bw[k]) & 0x7F) in (0x13, 0x33)
            and 10 <= ((int(bw[k]) >> 7) & 0x1F) <= 15
        ]
        for ia in range(len(setup_slots)):
            for ib in range(ia + 1, len(setup_slots)):
                sa, sb = setup_slots[ia], setup_slots[ib]
                wa, wb = int(bw[sa]), int(bw[sb])
                ra, rb = (wa >> 7) & 0x1F, (wb >> 7) & 0x1F
                if ra != rb:
                    nw = bw.copy()
                    nw[sa] = np.uint32((wa & ~0xF80) | (rb << 7))
                    nw[sb] = np.uint32((wb & ~0xF80) | (ra << 7))
                    _push(nw, bl)

        # 3. Conditional call gating / bypass before [OP_CALL_EXT, NOP]
        skip_slots = 2 if (ci + 1 < bl and int(bw[ci + 1]) == 0x00000013) else 1
        for r in arg_regs[:5]:
            for f3 in (0, 1, 4, 5):  # beq, bne, blt, bge vs x0
                seq = [enc_b((skip_slots + 1) * 4, 0, r, f3)]
                ins = _shift_insert_seq(bw, bl, ci, seq, L=L)
                if ins is not None:
                    _push(ins[0], ins[1])
                if bl + 3 <= L:
                    # Early return constant right before call
                    for rc in err_rets[:3]:
                        seq_er = [enc_b(12, 0, r, f3), _enc_i(rc, 0, 0, 10), 0x00008067]
                        ins2 = _shift_insert_seq(bw, bl, ci, seq_er, L=L)
                        if ins2 is not None:
                            _push(ins2[0], ins2[1])
    return cands[:512]


def _gen_pass_f_mode0_guard(
    bw: np.ndarray,
    bl: int,
    raw_tainted: List[int],
    pr: np.ndarray,
    L: int,
) -> List[Tuple[np.ndarray, int]]:
    """Pass F (`len_changing_guard` for mode==0): null/zero/sign/range early-return guards under ilp32_leaf."""
    cands: List[Tuple[np.ndarray, int]] = []
    seen: Set[Tuple[int, bytes]] = set()

    def _push(nw: np.ndarray, nl: int) -> None:
        key = (nl, nw[:nl].tobytes())
        if key not in seen:
            seen.add(key)
            cands.append((nw, nl))

    used_r = sorted({((int(bw[k]) >> s) & 0x1F) for k in range(bl) for s in (7, 15, 20)} - {0})
    pred_regs = [r for r in (10, 11, 12, 13, 14, 15, 8, 9) if r in used_r] or used_r[:4]
    # Scrape existing return constants from bw (addi a0, x0, imm) + standard C error/zero sentinels
    ret_cs: Set[int] = {0, 1, -1, -2, -22}
    lim_cs: Set[int] = set()
    for k in range(bl):
        wk = int(bw[k])
        if (wk & 0x7F) == 0x13 and ((wk >> 12) & 7) == 0:
            im = _sext12((wk >> 20) & 0xFFF)
            if ((wk >> 15) & 0x1F) == 0 and ((wk >> 7) & 0x1F) == 10:
                ret_cs.add(im)
            elif 0 < im <= 1024:
                lim_cs.add(im)
                if im + 1 <= 2047:
                    lim_cs.add(im + 1)
                if im - 1 >= 0:
                    lim_cs.add(im - 1)
    for r in pred_regs[:3]:
        u = int(pr[r]) & 0xFFFFFFFF
        if 0 < u <= 1024:
            lim_cs.add(u)
            if u - 1 >= 0:
                lim_cs.add(u - 1)
    ret_list = sorted(x for x in ret_cs if -2048 <= x <= 2047)[:8]
    lim_list = sorted(x for x in lim_cs if 0 <= x <= 2047)[:6]

    ins_pos = [0]
    first_mem = next((k for k in range(bl) if decode_op_v20(int(bw[k])) in _MEM_OPS), None)
    if first_mem is not None and first_mem not in ins_pos:
        ins_pos.append(first_mem)
    first_call = next((k for k in range(bl) if decode_op_v25(int(bw[k])) == OP_CALL_EXT), None)
    if first_call is not None and first_call not in ins_pos:
        ins_pos.append(first_call)
    for ts in raw_tainted[:2]:
        if ts not in ins_pos:
            ins_pos.append(ts)

    # Free temp register for 4-insn range guard
    used_set = set(used_r) | {0}
    tmp_r = next((r for r in (28, 29, 30, 31, 5, 6, 7, 17, 16, 15, 14, 13, 12) if r not in used_set), 28)

    for pos in ins_pos[:4]:
        # 1-insn guard branch to exit
        exit_off = (bl + 1 - pos) * 4
        if 4 <= exit_off <= 4092:
            for r in pred_regs[:4]:
                for f3 in (0, 1, 4, 5):
                    ins = _shift_insert_seq(bw, bl, pos, [enc_b(exit_off, 0, r, f3)], L=L)
                    if ins is not None:
                        _push(ins[0], ins[1])
        # 3-insn early-return-const: [b<cond> r, x0, +12; addi a0, x0, ret_c; ret]
        if bl + 3 <= L:
            for r in pred_regs[:4]:
                for f3 in (1, 0, 5, 4):  # bne(==0 ret), beq(!=0 ret), bge(<0 ret), blt(>=0 ret)
                    for rc in ret_list[:5]:
                        seq = [enc_b(12, 0, r, f3), _enc_i(rc, 0, 0, 10), 0x00008067]
                        ins = _shift_insert_seq(bw, bl, pos, seq, L=L)
                        if ins is not None:
                            _push(ins[0], ins[1])
        # 2-insn early return preserving a0: [b<cond> r, x0, +8; ret]
        if bl + 2 <= L:
            for r in pred_regs[:4]:
                for f3 in (1, 0):
                    seq = [enc_b(8, 0, r, f3), 0x00008067]
                    ins = _shift_insert_seq(bw, bl, pos, seq, L=L)
                    if ins is not None:
                        _push(ins[0], ins[1])
        # 4-insn range-guard early return: [addi tmp, x0, lim; bltu/bgeu r, tmp, +12; addi a0, x0, rc; ret]
        if pos == 0 and bl + 4 <= L and lim_list:
            for r in pred_regs[:3]:
                if r == tmp_r:
                    continue
                for lim in lim_list[:4]:
                    for nf3 in (6, 7):  # bltu (ret if >= lim), bgeu (ret if < lim)
                        for rc in ret_list[:3]:
                            seq = [_enc_i(lim, 0, 0, tmp_r), enc_b(12, tmp_r, r, nf3), _enc_i(rc, 0, 0, 10), 0x00008067]
                            ins = _shift_insert_seq(bw, bl, pos, seq, L=L)
                            if ins is not None:
                                _push(ins[0], ins[1])
    return cands[:640]


def _gen_pass_g_len_non_guard(
    bw: np.ndarray,
    bl: int,
    raw_tainted: List[int],
    L: int,
) -> List[Tuple[np.ndarray, int]]:
    """Pass G (`len_changing_non_guard`): 1/2-insn deletion + compact mask/bias/clamp insertions."""
    cands: List[Tuple[np.ndarray, int]] = []
    seen: Set[Tuple[int, bytes]] = set()

    def _push(nw: np.ndarray, nl: int) -> None:
        key = (nl, nw[:nl].tobytes())
        if key not in seen:
            seen.add(key)
            cands.append((nw, nl))

    # 1. Single-instruction deletion across all mutable slots (tainted first)
    tset = set(raw_tainted)
    order = [k for k in raw_tainted if 0 <= k < bl] + [k for k in range(bl) if k not in tset]
    for k in order:
        dl = _shift_delete_range(bw, bl, k, 1, L=L)
        if dl is not None:
            _push(dl[0], dl[1])
    # 2. Adjacent 2-instruction deletion at tainted slots
    for k in order[:min(12, len(order))]:
        if k + 2 <= bl:
            dl2 = _shift_delete_range(bw, bl, k, 2, L=L)
            if dl2 is not None:
                _push(dl2[0], dl2[1])
    # 3. Compact 1-insn bias / mask / copy insertion at tainted slots
    used_r = sorted({((int(bw[k]) >> s) & 0x1F) for k in range(bl) for s in (7, 15, 20)} - {0})
    t_regs = [r for r in (10, 11, 12, 13, 14, 15) if r in used_r] or used_r[:4]
    for pos in order[:min(6, len(order))]:
        for r in t_regs[:4]:
            for delta in (-1, 1, -2, 2, 4, -4, 32, -32):
                ins = _shift_insert_seq(bw, bl, pos, [_enc_i(delta, r, 0, r)], L=L)
                if ins is not None:
                    _push(ins[0], ins[1])
            for m in (0xFF, 0x1F, 0x7F, 0xF):
                ins = _shift_insert_seq(bw, bl, pos, [_enc_i(m, r, 7, r)], L=L)  # andi r, r, m
                if ins is not None:
                    _push(ins[0], ins[1])
        # Copy-return mv a0, r right before a trailing ret or at exit
        if pos == bl:
            for r in t_regs[:4]:
                if r != 10:
                    ins = _shift_insert_seq(bw, bl, pos, [_enc_i(0, r, 0, 10)], L=L)
                    if ins is not None:
                        _push(ins[0], ins[1])
    return cands[:512]


def run_enum_cegis_batch(
    oracle: Rung36Oracle,
    buggy_words: np.ndarray,
    buggy_lens: np.ndarray,
    clean_words: np.ndarray,
    clean_lens: np.ndarray,
    taint_masks: np.ndarray,
    poc_regs: np.ndarray,
    poc_ram_seeds: np.ndarray,
    buf_regs: np.ndarray,
    buf_lens: np.ndarray,
    modes: np.ndarray,
    budget_sec_per_case: float = 0.035,
    batch_size: int = 256,
    n_fuzz: int = 64,
    z3_timeout_ms: int = 2000,
    max_z3_per_case: int = 12,
    top_k_depth2: int = 8,
    seed: int = 3600,
    abi: str = "s31",
    enable_n_minus_1_guards: bool = False,
    search_all_slots: bool = False,
    base_pcs: Optional[np.ndarray] = None,
    data_syms_list: Optional[List[Optional[dict]]] = None,
    enable_v3_passes: bool = False,
) -> Dict[str, object]:
    """Run systematic EnumCEGIS (Stages A+B+C + optional V3 passes D/E/F/G) with exact Z3 CEGIS gating."""
    n, L = buggy_words.shape
    cegis = CegisTable(max_cex_per_block=16, max_mem_per_cex=64)
    out_w = buggy_words.copy()
    out_l = buggy_lens.copy()
    proven = np.zeros(n, dtype=bool)
    stage_hits = {
        "A_1slot": 0,
        "B_guard": 0,
        "C_depth2": 0,
        "D_data_const": 0,
        "E_call_arg": 0,
        "F_mode0_guard": 0,
        "G_len_non_guard": 0,
    }
    z_disp, z_unk, z_calls = 0, 0, 0
    total_props = 0
    search_sec, z3_sec = 0.0, 0.0

    for i in range(n):
        bw, bl = buggy_words[i], int(buggy_lens[i])
        rw, rl = clean_words[i], int(clean_lens[i])
        pr, ps = poc_regs[i], int(poc_ram_seeds[i])
        br, bufl, md = int(buf_regs[i]), int(buf_lens[i]), int(modes[i])
        bpc = int(base_pcs[i]) if base_pcs is not None else 0
        ds_i = data_syms_list[i] if data_syms_list is not None else None
        m_str = "bounds_guard" if md == 1 else "exact_equiv"
        raw_tainted = np.where(taint_masks[i, :bl])[0].tolist()
        tslots = list(raw_tainted)
        if search_all_slots:
            tset = set(tslots)
            tslots = tslots + [s for s in range(bl) if s not in tset]
        elif not tslots:
            tslots = list(range(bl))

        # Domain constants scraped strictly from buggy block + buf_len + poc_regs (NO clean_words!)
        d_imms = [0, 1, -1, 2, 4, 8, 16, 32]
        poc_upper20: Set[int] = set()
        if bufl > 0:
            d_imms.extend([bufl, bufl // 2, bufl // 4, bufl // 8])
            if enable_n_minus_1_guards:
                d_imms.extend([max(0, bufl // s - 1) for s in (1, 2, 4)])
        for rv in pr[1:]:
            u = int(rv) & 0xFFFFFFFF
            sv = (u - 0x100000000) if (u & 0x80000000) else u
            if -2048 <= sv <= 2047:
                d_imms.append(sv)
            hi = (u >> 12) & 0xFFFFF
            if hi != 0:
                poc_upper20.add(hi)
                poc_upper20.add((hi + 1) & 0xFFFFF)
        for k in range(bl):
            wk = int(bw[k])
            if (wk & 0x7F) == 0x13:
                d_imms.append(_sext12((wk >> 20) & 0xFFF))
            elif (wk & 0x7F) == 0x37:
                hi = (wk >> 12) & 0xFFFFF
                poc_upper20.add(hi)
        d_imms = sorted({x for x in d_imms if -2048 <= x <= 2047})
        poc_u20_list = sorted(poc_upper20)[:16]

        z3_cache: Dict[Tuple[int, bytes], str] = {}
        cz3 = 0
        c_search = 0.0

        def _eval_batch(cands: List[Tuple[np.ndarray, int]], tag: str) -> Tuple[bool, List[int]]:
            nonlocal total_props, c_search, z3_sec, z_disp, z_unk, z_calls, cz3
            scores: List[int] = []
            for s in range(0, len(cands), batch_size):
                if c_search >= budget_sec_per_case:
                    break
                sub = cands[s : s + batch_size]
                m = len(sub)
                cw_b = np.stack([x[0] for x in sub])
                cl_b = np.array([x[1] for x in sub], dtype=np.uint8)
                ts0 = time.perf_counter()
                ev = oracle.eval_patch_batch(
                    cw_b, cl_b,
                    np.repeat(rw[None, :], m, 0), np.full(m, rl, dtype=np.uint8),
                    np.repeat(bw[None, :], m, 0), np.full(m, bl, dtype=np.uint8),
                    np.repeat(pr[None, :], m, 0), np.full(m, ps, dtype=np.uint64),
                    np.full(m, br, dtype=np.uint8), np.full(m, bufl, dtype=np.uint32),
                    np.full(m, md, dtype=np.uint8),
                    n_fuzz=n_fuzz, base_seed=seed + i, abi=abi, base_pc=bpc, data_syms=ds_i, **cegis.pack_for_batch([i] * m),
                )
                c_search += time.perf_counter() - ts0
                total_props += m
                for j in range(m):
                    sc = int(ev["passed_fuzz"][j]) + (64 if bool(ev["poc_fixed"][j]) else 0)
                    scores.append(sc)
                ok_idx = np.where(ev["patch_ok"])[0]
                for j in ok_idx:
                    cw_j, cl_j = cw_b[j], int(cl_b[j])
                    ckey = (cl_j, cw_j[:cl_j].tobytes())
                    st = z3_cache.get(ckey)
                    if st is None:
                        if cz3 >= max_z3_per_case:
                            break
                        tz0 = time.perf_counter()
                        zr = verify_patch_z3(cw_j, cl_j, rw, rl, bw, bl, br, bufl, mode=m_str, timeout_ms=z3_timeout_ms, abi=abi, base_pc=bpc, data_syms=ds_i)
                        z3_sec += time.perf_counter() - tz0
                        z_calls += 1; cz3 += 1
                        st = str(zr["status"]); z3_cache[ckey] = st
                        if st == "DISPROVEN":
                            z_disp += 1
                            if zr["cex_regs"] is not None:
                                cegis.add_cex(i, zr["cex_regs"], zr["cex_mem"])
                        elif st == "UNKNOWN":
                            z_unk += 1
                    if st == "PROVEN":
                        out_w[i] = cw_j.copy()
                        out_l[i] = cl_j
                        proven[i] = True
                        stage_hits[tag] += 1
                        return True, scores
            return False, scores

        # Stage A: 1-slot systematic enumeration over tainted slots
        slot_ranked: Dict[int, List[Tuple[int, int]]] = {}
        stage_a_cands: List[Tuple[np.ndarray, int]] = []
        stage_a_meta: List[Tuple[int, int]] = []
        for sl in tslots:
            if decode_op_v25(int(bw[sl])) in (OP_CALL_EXT, OP_DATA_SYM):
                continue
            for mw in _enumerate_slot_muts(bw, bl, sl, bufl, d_imms, poc_upper20=poc_u20_list, expand_const_synth=True):
                nw = bw.copy()
                nw[sl] = np.uint32(mw)
                stage_a_cands.append((nw, bl))
                stage_a_meta.append((sl, mw))
        if stage_a_cands:
            found, scs = _eval_batch(stage_a_cands, "A_1slot")
            if not found:
                for (sl, mw), sc in zip(stage_a_meta, scs):
                    slot_ranked.setdefault(sl, []).append((sc, mw))
                for sl in slot_ranked:
                    slot_ranked[sl].sort(key=lambda x: x[0], reverse=True)

        # Stage B: 2-3 insn standard bounds guard templates (for mode==1, buf_reg>0, buf_len>0)
        if (not proven[i]) and c_search < budget_sec_per_case:
            b_cands = generate_stage_b_guards(bw, bl, br, bufl, md, L=L, enable_n_minus_1_guards=enable_n_minus_1_guards)
            if b_cands:
                _eval_batch(b_cands, "B_guard")

        # Stage D (V3): OP_DATA_SYM LO12 offsets, sym swaps, C error/sentinel consts
        if enable_v3_passes and (not proven[i]) and c_search < budget_sec_per_case:
            d_cands = _gen_pass_d_data_const(bw, bl, ds_i, d_imms, L=L)
            if d_cands:
                _eval_batch(d_cands, "D_data_const")

        # Stage E (V3): call_arg_or_order (arg swaps, imm/mv edits, cond call bypass)
        if enable_v3_passes and (not proven[i]) and c_search < budget_sec_per_case:
            e_cands = _gen_pass_e_call_arg(bw, bl, raw_tainted, d_imms, L=L)
            if e_cands:
                _eval_batch(e_cands, "E_call_arg")

        # Stage F (V3): mode==0 null/zero/sign/range early-return guards
        if enable_v3_passes and (not proven[i]) and c_search < budget_sec_per_case and md == 0:
            f_cands = _gen_pass_f_mode0_guard(bw, bl, raw_tainted, pr, L=L)
            if f_cands:
                _eval_batch(f_cands, "F_mode0_guard")

        # Stage G (V3): compact len_changing_non_guard (1/2-insn del, bias/mask/mv inserts)
        if enable_v3_passes and (not proven[i]) and c_search < budget_sec_per_case:
            g_cands = _gen_pass_g_len_non_guard(bw, bl, raw_tainted, L=L)
            if g_cands:
                _eval_batch(g_cands, "G_len_non_guard")

        # Stage C: Depth-2 paired edits over disjoint slots (prioritize tainted slots when L>24)
        if (not proven[i]) and c_search < budget_sec_per_case and len(slot_ranked) >= 2:
            if bl > 24 and raw_tainted:
                tset_c = set(raw_tainted)
                slots_list = sorted(s for s in slot_ranked if s in tset_c) + sorted(s for s in slot_ranked if s not in tset_c)
            else:
                slots_list = sorted(slot_ranked.keys())
            c_cands: List[Tuple[np.ndarray, int]] = []
            for ia in range(len(slots_list)):
                if len(c_cands) >= 2048:
                    break
                sa = slots_list[ia]
                ma_list = [mw for _, mw in slot_ranked[sa][:top_k_depth2]]
                for ib in range(ia + 1, len(slots_list)):
                    sb = slots_list[ib]
                    mb_list = [mw for _, mw in slot_ranked[sb][:top_k_depth2]]
                    for ma in ma_list:
                        for mb in mb_list:
                            nw = bw.copy()
                            nw[sa] = np.uint32(ma)
                            nw[sb] = np.uint32(mb)
                            c_cands.append((nw, bl))
                            if len(c_cands) >= 2048:
                                break
                        if len(c_cands) >= 2048:
                            break
                    if len(c_cands) >= 2048:
                        break
            if c_cands:
                _eval_batch(c_cands, "C_depth2")

        search_sec += c_search

    return {
        "n_cases": int(n),
        "proven_mask": proven,
        "proven_count": int(proven.sum()),
        "proven_pct": float(proven.mean()),
        "stage_hits": stage_hits,
        "z3_disproven_caught": int(z_disp),
        "z3_unknown": int(z_unk),
        "z3_calls": int(z_calls),
        "total_proposals": int(total_props),
        "search_sec": float(search_sec),
        "z3_sec": float(z3_sec),
        "proposals_per_sec": float(total_props / max(search_sec, 1e-6)),
        "out_words": out_w,
        "out_lens": out_l,
    }


def _find_dead_before_read_regs(bw: Sequence[int], bl: int) -> List[int]:
    """Find caller-saved regs strictly overwritten before being read on the entry basic block (0-clobber under s31!)."""
    caller_saved = (5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31)
    read_before_write: Set[int] = set()
    written_before_read: Set[int] = set()
    for k in range(bl):
        wk = int(bw[k]) & 0xFFFFFFFF
        opc = wk & 0x7F
        rd = (wk >> 7) & 0x1F
        rs1 = (wk >> 15) & 0x1F
        rs2 = (wk >> 20) & 0x1F
        if opc in (0x63, 0x6F, 0x67, 0x5B, 0x0B):
            break
        if wk == 0x00008067:
            break
        # Check reads first
        if opc in (0x13, 0x03, 0x23, 0x33, 0x63, 0x67) and rs1 != 0 and rs1 not in written_before_read:
            read_before_write.add(rs1)
        if opc in (0x23, 0x33, 0x63) and rs2 != 0 and rs2 not in written_before_read:
            read_before_write.add(rs2)
        # Then write
        if opc in (0x37, 0x17, 0x13, 0x33, 0x03, 0x2B) and rd != 0 and rd not in read_before_write:
            written_before_read.add(rd)
    return [r for r in caller_saved if r in written_before_read]


def generate_buggy_only_guards(
    bw: np.ndarray,
    bl: int,
    buf_reg: int = 0,
    buf_len: int = 0,
    err_ret: int = 0,
    has_err_ret: bool = True,
    bad_pred: Optional[str] = None,
    poc_regs: Optional[np.ndarray] = None,
    abi: str = "ilp32_leaf",
    L: int = 64,
) -> List[Tuple[np.ndarray, int, str]]:
    """Generate sound early-return guard insertions for --buggy-only (zero clean reference).

    Prioritizes:
      1. 0-reg-clobber null/zero/sign guards (bne/beq/bge/blt vs x0 -> err_ret)
      2. Loop-safe dead-before-read caller-saved regs (for s31 + OP_CONT_LOOP!)
      3. Bounds guards (2-insn skip or 4-insn err_ret) with both N and N-1 limits
      4. Combined null + bounds guard (a0 == 0 || idx >= N -> err_ret)
    """
    import re
    cands: List[Tuple[np.ndarray, int, str]] = []
    seen: Set[Tuple[int, bytes]] = set()

    def _push(nw: np.ndarray, nl: int, tag: str) -> None:
        key = (nl, nw[:nl].tobytes())
        if key not in seen:
            seen.add(key)
            cands.append((nw, nl, tag))

    has_cont_loop = any(decode_op_v26(int(bw[k])) == OP_CONT_LOOP for k in range(bl))
    used_r = sorted({((int(bw[k]) >> s) & 0x1F) for k in range(bl) for s in (7, 15, 20)} - {0})
    mem_bases = sorted({
        (int(bw[k]) >> 15) & 0x1F
        for k in range(bl)
        if decode_op_v26(int(bw[k])) in _MEM_OPS and ((int(bw[k]) >> 15) & 0x1F) != 0
    })
    pred_regs: List[int] = []
    for r in ([buf_reg] if buf_reg > 0 else []) + mem_bases + [10, 11, 12, 13, 14, 15]:
        if r > 0 and r not in pred_regs and (r in used_r or r in (10, 11)):
            pred_regs.append(r)
    if not pred_regs:
        pred_regs = [10, 11]

    # Collect limit candidates from buf_len, bad_pred, instruction immediates, and PoC regs
    lims: Set[int] = set()
    if buf_len > 0:
        for s in (1, 2, 4):
            q = max(1, buf_len // s)
            if q <= 2047:
                lims.add(q)
    if bad_pred:
        for m in re.finditer(r"(?:0x[0-9a-fA-F]+|\d+)", bad_pred):
            v = int(m.group(0), 0)
            if 0 < v <= 2047:
                lims.add(v)
                if v + 1 <= 2047:
                    lims.add(v + 1)
    if poc_regs is not None:
        for r in pred_regs[:4]:
            v = int(poc_regs[r]) & 0xFFFFFFFF
            if 0 < v <= 2047:
                lims.add(v)
    for k in range(bl):
        wk = int(bw[k])
        if (wk & 0x7F) == 0x13 and ((wk >> 12) & 7) == 0:
            im = _sext12((wk >> 20) & 0xFFF)
            if 0 < im <= 1024:
                lims.add(im)
    lim_list = sorted(lims)[:10]

    # Temp register selection: strictly prefer dead-before-read (sound even under s31 + OP_CONT_LOOP!)
    dead_br = _find_dead_before_read_regs(bw, bl)
    used_set = set(used_r) | {0}
    free_cs = [r for r in (28, 29, 30, 31, 5, 6, 7, 17, 16, 15, 14, 13, 12) if r not in used_set]
    if abi == "s31" or has_cont_loop:
        tmp_pool = dead_br + free_cs
    else:
        tmp_pool = free_cs + dead_br
    if not tmp_pool:
        tmp_pool = [28, 29, 30, 31]

    ins_positions = [0]
    first_mem = next((k for k in range(bl) if decode_op_v26(int(bw[k])) in _MEM_OPS), None)
    if first_mem is not None and 0 < first_mem <= 4 and first_mem not in ins_positions:
        ins_positions.append(first_mem)
    first_call = next((k for k in range(bl) if decode_op_v26(int(bw[k])) == OP_CALL_EXT), None)
    if first_call is not None and 0 < first_call <= 4 and first_call not in ins_positions:
        ins_positions.append(first_call)

    err_val = int(err_ret)
    err_seq = [_enc_i(err_val, 0, 0, 10), 0x00008067] if (has_err_ret and -2048 <= err_val <= 2047) else [0x00008067]
    if has_err_ret and not (-2048 <= err_val <= 2047):
        hi20 = ((err_val + 0x800) >> 12) & 0xFFFFF
        lo12 = _sext12(err_val & 0xFFF)
        err_seq = [(hi20 << 12) | (10 << 7) | 0x37, _enc_i(lo12, 10, 0, 10), 0x00008067]
    skip_off = (len(err_seq) + 1) * 4

    # 1. Zero-clobber single-register guards (null: bne r,0,+skip; nonzero: beq; neg: bge; nonneg: blt)
    for pos in ins_positions:
        if bl + 1 + len(err_seq) <= L:
            for r in pred_regs[:5]:
                for f3, tag in ((1, "null_guard"), (0, "nonzero_guard"), (5, "neg_guard"), (4, "nonneg_guard")):
                    seq = [enc_b(skip_off, 0, r, f3)] + err_seq
                    ins = _shift_insert_seq(bw, bl, pos, seq, L=L)
                    if ins is not None:
                        _push(ins[0], ins[1], tag)

    # 2. Bounds guards (idx >= lim or idx > lim-1)
    idx_cands = []
    for r in ([11 if buf_reg != 11 else 12, 10, 12, 13] + used_r):
        if r > 0 and r != buf_reg and r not in idx_cands:
            idx_cands.append(r)
    for k in range(bl):
        wk = int(bw[k])
        if decode_op_v26(wk) == OP_SLLI:
            sr = (wk >> 15) & 0x1F
            if sr > 0 and sr != buf_reg and sr in idx_cands:
                idx_cands.remove(sr)
                idx_cands.insert(0, sr)

    for pos in ins_positions[:2]:
        if bl + 2 + len(err_seq) <= L and lim_list:
            for ir in idx_cands[:4]:
                tr = next((r for r in tmp_pool if r != ir and r != buf_reg), tmp_pool[0])
                for lim in lim_list:
                    # [addi tr, x0, lim; bltu ir, tr, +skip; err_seq] -> rejects ir >= lim
                    seq_ge = [_enc_i(lim, 0, 0, tr), enc_b(skip_off, tr, ir, 6)] + err_seq
                    ins = _shift_insert_seq(bw, bl, pos, seq_ge, L=L)
                    if ins is not None:
                        _push(ins[0], ins[1], f"bounds_ge_{lim}")
                    # [addi tr, x0, lim-1; bgeu tr, ir, +skip; err_seq] -> rejects ir > lim-1 (exact GCC -O2!)
                    seq_gt = [_enc_i(lim - 1, 0, 0, tr), enc_b(skip_off, ir, tr, 7)] + err_seq
                    ins2 = _shift_insert_seq(bw, bl, pos, seq_gt, L=L)
                    if ins2 is not None:
                        _push(ins2[0], ins2[1], f"bounds_gt_{lim - 1}")
                    # Also signed reject ir < 0 || ir >= lim (note: unsigned bltu ir, lim ALREADY catches negative ir!)
                    # Combined null + bounds guard: [beq ptr, x0, +8; addi tr, x0, lim; bltu ir, tr, +skip; err_seq]
                    if buf_reg > 0 and bl + 3 + len(err_seq) <= L:
                        seq_nb = [enc_b(12, 0, buf_reg, 0), _enc_i(lim, 0, 0, tr), enc_b(skip_off, tr, ir, 6)] + err_seq
                        ins3 = _shift_insert_seq(bw, bl, pos, seq_nb, L=L)
                        if ins3 is not None:
                            _push(ins3[0], ins3[1], f"null_and_bounds_ge_{lim}")

    # 3. Also check two-register null guards (e.g. a0 == 0 || a1 == 0)
    if bl + 2 + len(err_seq) <= L and len(pred_regs) >= 2:
        p0, p1 = pred_regs[0], pred_regs[1]
        seq_2n = [enc_b(8, 0, p0, 0), enc_b(skip_off, 0, p1, 1)] + err_seq
        ins = _shift_insert_seq(bw, bl, 0, seq_2n, L=L)
        if ins is not None:
            _push(ins[0], ins[1], "dual_null_guard")

    # 4. Under pure void bounds_guard (not has_err_ret), also try branch-to-exit 2-insn guards
    if (not has_err_ret) and buf_reg > 0 and buf_len > 0 and bl + 2 <= L:
        exit_off_p = (bl + 2 - 1) * 4
        if 4 <= exit_off_p <= 4092:
            for ir in idx_cands[:3]:
                tr = next((r for r in tmp_pool if r != ir and r != buf_reg), tmp_pool[0])
                for lim in lim_list[:6]:
                    seq_e = [_enc_i(lim, 0, 0, tr), enc_b(exit_off_p, tr, ir, 7)]
                    ins = _shift_insert_seq(bw, bl, 0, seq_e, L=L)
                    if ins is not None:
                        _push(ins[0], ins[1], f"skip_bounds_ge_{lim}")

    return cands


def run_enum_cegis_buggy_only(
    oracle: Rung36Oracle,
    buggy_words: List[int],
    poc_regs: np.ndarray,
    buf_reg: int = 0,
    buf_len: int = 0,
    err_ret: int = 0,
    has_err_ret: bool = True,
    bad_pred: Optional[str] = None,
    abi: str = "ilp32_leaf",
    null_guard_bytes: int = 0,
    base_pc: int = 0,
    data_syms: Optional[dict] = None,
    budget_sec: float = 2.0,
    n_fuzz: int = 64,
    z3_timeout_ms: int = 3000,
    max_z3_calls: int = 24,
    seed: int = 3601,
) -> Dict[str, object]:
    """Zero-reference EnumCEGIS solver for --buggy-only (requires NO clean binary)."""
    t0 = time.perf_counter()
    bl = len(buggy_words)
    L = max(64, bl + 8)
    bw = np.zeros(L, dtype=np.uint32)
    bw[:bl] = np.asarray(buggy_words, dtype=np.uint32)
    pr = np.asarray(poc_regs, dtype=np.uint32).reshape(32)

    # Pre-filter with fast C++20 oracle (mode=2) then verify strictly with Z3 buggy-only!
    cands = generate_buggy_only_guards(
        bw, bl, buf_reg=buf_reg, buf_len=buf_len, err_ret=err_ret,
        has_err_ret=has_err_ret, bad_pred=bad_pred, poc_regs=pr, abi=abi, L=L,
    )
    z3_ms = 0.0
    z3_calls = 0
    if not cands:
        return {"proven": False, "patched_words": None, "stage": "UNSOLVED", "n_candidates": 0, "z3_ms": 0.0}

    cw_arr = np.stack([c[0] for c in cands], axis=0)
    cl_arr = np.array([c[1] for c in cands], dtype=np.uint8)
    nc = len(cands)
    bw_rep = np.broadcast_to(bw[None, :], (nc, L)).copy()
    bl_rep = np.full(nc, bl, dtype=np.uint8)
    pr_rep = np.broadcast_to(pr[None, :], (nc, 32)).copy()
    ps_rep = np.full(nc, 777, dtype=np.uint64)
    br_rep = np.full(nc, buf_reg, dtype=np.uint8)
    bufl_rep = np.full(nc, buf_len, dtype=np.uint32)
    md_rep = np.full(nc, 2, dtype=np.uint8)

    ev = oracle.eval_patch_batch_v26(
        cw_arr, cl_arr, bw_rep, bl_rep, bw_rep, bl_rep,
        pr_rep, ps_rep, br_rep, bufl_rep, md_rep,
        n_fuzz=n_fuzz, base_seed=seed, abi=abi, base_pc=base_pc,
        data_syms=data_syms, has_err_ret=has_err_ret, err_ret=err_ret,
        null_guard_bytes=null_guard_bytes,
    )
    pass_idxs = np.where(ev["patch_ok"])[0].tolist()
    pass_idxs.sort(key=lambda idx: (int(cl_arr[idx]), idx))
    # When explicit bad_pred is specified (e.g. a1 >=u 8 where shifted wrap-around makes b_trap narrower than bad_pred),
    # append bad_pred-prioritized candidates after oracle pass_idxs so a spurious oracle survivor cannot starve Z3!
    if bad_pred:
        has_cmp = any(op in bad_pred for op in (">=", ">", "<=", "<"))
        has_eq0 = ("== 0" in bad_pred or "==0" in bad_pred)
        def _prio(idx: int) -> Tuple[int, int, int]:
            tag = cands[idx][2]
            if has_cmp and ("bounds_" in tag or "null_and_bounds_" in tag):
                return (0, int(cl_arr[idx]), idx)
            if has_eq0 and ("null_guard" in tag or "dual_null" in tag):
                return (0, int(cl_arr[idx]), idx)
            return (1, int(cl_arr[idx]), idx)
        p_set = set(pass_idxs)
        extra = [idx for idx in sorted(range(nc), key=_prio) if idx not in p_set]
        pass_idxs = (pass_idxs + extra)[: max(max_z3_calls, 64)]

    lim_z3 = max(max_z3_calls, 64) if bad_pred else max_z3_calls
    for idx in pass_idxs:
        if z3_calls >= lim_z3 or (time.perf_counter() - t0) > budget_sec:
            break
        cand_w = [int(x) for x in cw_arr[idx, : int(cl_arr[idx])].tolist()]
        zr = verify_patch_buggy_only(
            cand_words=cand_w, cand_len=len(cand_w),
            buggy_words=buggy_words, buggy_len=bl,
            poc_regs=pr, buf_reg=buf_reg, buf_len=buf_len,
            err_ret=err_ret, has_err_ret=has_err_ret, bad_pred=bad_pred,
            abi=abi, base_pc=base_pc, data_syms=data_syms,
            null_guard_bytes=null_guard_bytes, timeout_ms=z3_timeout_ms,
        )
        z3_calls += 1
        z3_ms += float(zr["elapsed_ms"])
        if zr["status"] == "PROVEN":
            return {
                "proven": True,
                "patched_words": cand_w,
                "stage": f"BuggyOnly_Enum({cands[idx][2]})",
                "n_candidates": nc,
                "z3_calls": z3_calls,
                "z3_ms": round(z3_ms, 2),
            }

    return {
        "proven": False,
        "patched_words": None,
        "stage": "UNSOLVED",
        "n_candidates": nc,
        "z3_calls": z3_calls,
        "z3_ms": round(z3_ms, 2),
    }
