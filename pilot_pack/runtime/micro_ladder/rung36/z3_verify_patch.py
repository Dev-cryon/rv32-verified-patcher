"""Sound Z3 QF_BV / QF_ABV Dual-Theorem Patch Verifier for Rung 3.6 (Forward-DAG RV32I, L<=24).

Fixes the Rung 3.5 idx=280 soundness gap:
  - Base pointers (buf_reg and ALL memory base regs) are UNCONSTRAINED 32-bit BitVecs!
  - ZERO hardcoded [0x100, 0xFF00] upper-bit-zero sandbox precondition.
  - Constrained ONLY by no-wraparound (base + len <= 0xFFFFFFFF) and alignment.

Supports all 35 RV32I opcodes including forward-only conditional branches (BEQ..BGEU) merged
symbolically in a single topological pass over the DAG (100% decidable in ms).

Dual-Theorem Verification:
  - mode="bounds_guard" (CWE-787/125):
      * Theorem 1 (Safety): Across ALL inputs, candidate NEVER traps; on exploit inputs where
        buggy traps, candidate does NOT modify memory (cand_mem == mem0).
      * Theorem 2 (Benign Preservation): On all benign inputs where buggy does NOT trap,
        candidate matches clean bit-for-bit on all 31 regs & memory.
  - mode="exact_equiv" (CWE-840, CWE-190, CWE-208, Multi-Hole):
      * Candidate NEVER traps and matches clean bit-for-bit on all 31 regs & memory across ALL 2^32 inputs.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import z3

from .codec import (
    CALLER_SAVED_REGS,
    OP_ADD, OP_ADDI, OP_AND, OP_ANDI, OP_AUIPC,
    OP_BEQ, OP_BGE, OP_BGEU, OP_BLT, OP_BLTU, OP_BNE,
    OP_CALL_EXT,
    OP_CONT_LOOP,
    OP_DATA_SYM,
    OP_DIV, OP_DIVU, OP_JAL_FWD,
    OP_LB, OP_LBU, OP_LH, OP_LHU, OP_LUI, OP_LW,
    OP_MASK, OP_MUL, OP_MULH, OP_MULHSU, OP_MULHU, OP_OR, OP_ORI, OP_PAD,
    OP_REM, OP_REMU, OP_RET,
    OP_SB, OP_SH, OP_SLL, OP_SLLI, OP_SLT, OP_SLTI, OP_SLTIU, OP_SLTU,
    OP_SRA, OP_SRAI, OP_SRL, OP_SRLI, OP_SUB, OP_SW, OP_XOR, OP_XORI,
    dec_b_imm,
    dec_call_ext_sym,
    dec_cont_loop_id,
    dec_data_sym_id,
    dec_j_imm,
    decode_op_v15,
)
from .oracle import data_sym_sandbox_addr

_MEM_OPS = {OP_LW, OP_LH, OP_LHU, OP_LB, OP_LBU, OP_SW, OP_SH, OP_SB}
_BR_OPS = {OP_BEQ, OP_BNE, OP_BLT, OP_BGE, OP_BLTU, OP_BGEU}
_MEM_BYTES = {OP_LW: 4, OP_SW: 4, OP_LH: 2, OP_LHU: 2, OP_SH: 2, OP_LB: 1, OP_LBU: 1, OP_SB: 1}
# RV32I ilp32 leaf-function preserved registers:
#   {ra(1), sp(2), gp(3), tp(4), s0..s1(8..9), a0..a1(10..11), s2..s11(18..27)}
# Free caller-saved scratch: {t0..t2(5..7), a2..a7(12..17), t3..t6(28..31)}
ILP32_LEAF_PRESERVED = (1, 2, 3, 4, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27)
# Callee-saved regs + ra/sp/gp/tp preserved even on rejected exploit early-return paths
CALLEE_SAVED_PRESERVED = (1, 2, 3, 4, 8, 9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27)

_ABI_NAME_TO_IDX = {
    "zero": 0, "ra": 1, "sp": 2, "gp": 3, "tp": 4,
    "t0": 5, "t1": 6, "t2": 7,
    "s0": 8, "fp": 8, "s1": 9,
    "a0": 10, "a1": 11, "a2": 12, "a3": 13, "a4": 14, "a5": 15, "a6": 16, "a7": 17,
    "s2": 18, "s3": 19, "s4": 20, "s5": 21, "s6": 22, "s7": 23,
    "s8": 24, "s9": 25, "s10": 26, "s11": 27,
    "t3": 28, "t4": 29, "t5": 30, "t6": 31,
}
for _ri in range(32):
    _ABI_NAME_TO_IDX[f"x{_ri}"] = _ri


def _sext(val: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (val - (1 << bits)) if (val & sign) else val


def _decode_insn(w: int) -> Tuple[int, int, int, int, int]:
    w = int(w) & 0xFFFFFFFF
    op = decode_op_v15(w)
    rd = (w >> 7) & 0x1F
    rs1 = (w >> 15) & 0x1F
    rs2 = (w >> 20) & 0x1F
    if op in (OP_LUI, OP_AUIPC):
        imm = _sext(w & 0xFFFFF000, 32)
    elif op in (OP_ADDI, OP_SLTI, OP_SLTIU, OP_XORI, OP_ORI, OP_ANDI, OP_LW, OP_LH, OP_LHU, OP_LB, OP_LBU):
        imm = _sext((w >> 20) & 0xFFF, 12)
    elif op in (OP_SLLI, OP_SRLI, OP_SRAI):
        imm = rs2
    elif op in (OP_SW, OP_SH, OP_SB):
        imm = _sext((((w >> 25) & 0x7F) << 5) | ((w >> 7) & 0x1F), 12)
    elif op in _BR_OPS:
        imm = dec_b_imm(w)
    elif op == OP_CALL_EXT:
        imm = dec_call_ext_sym(w)
    elif op == OP_DATA_SYM:
        imm = dec_data_sym_id(w)
    elif op == OP_CONT_LOOP:
        imm = dec_cont_loop_id(w)
    elif op == OP_JAL_FWD:
        imm = dec_j_imm(w)
    else:
        imm = 0
    return op, rd, rs1, rs2, imm


def _has_mem(words: Sequence[int], length: int) -> bool:
    return any(decode_op_v15(int(words[i])) in _MEM_OPS for i in range(int(length)))


def count_calls(words: Sequence[int], length: int) -> int:
    return sum(1 for i in range(int(length)) if decode_op_v15(int(words[i])) == OP_CALL_EXT)


def collect_data_sym_ids(words: Sequence[int], length: int) -> List[int]:
    return sorted({dec_data_sym_id(int(words[i])) for i in range(int(length)) if decode_op_v15(int(words[i])) == OP_DATA_SYM})


def make_data_sym_env(
    solver: z3.Solver,
    sym_ids: Sequence[int],
    data_syms: Optional[Dict[int, Dict[str, object]]],
    mem0: Optional[z3.ArrayRef],
    init_regs: List[z3.BitVecRef],
    buf_reg: int,
    buf_len: int,
    uses_sp_mem: bool = False,
) -> Tuple[Dict[int, z3.BitVecRef], List[Tuple[z3.BitVecRef, bytes]]]:
    """Create disjoint symbolic base pointers for OP_DATA_SYM + strict .rodata bindings ONLY for is_ro=True.

    Soundness Guard #2:
      - Read-only sections (is_ro=True, non-NOBITS) bind concrete bytes onto mem0.
      - Writable globals (.data/.bss, is_ro=False) get ZERO byte constraints (unconstrained symbolic QF_ABV RAM).
    """
    env: Dict[int, z3.BitVecRef] = {}
    ro_constraints: List[Tuple[z3.BitVecRef, bytes]] = []
    if not sym_ids:
        return env, ro_constraints
    meta_map = data_syms or {}
    spans: List[Tuple[z3.BitVecRef, int]] = []
    for sid in sym_ids:
        meta = meta_map.get(sid) or meta_map.get(str(sid)) or {}  # type: ignore[arg-type]
        ro_hex = str(meta.get("ro_bytes", "")) if meta.get("is_ro") else ""
        ro_raw = bytes.fromhex(ro_hex) if ro_hex else b""
        span = max(256, int(meta.get("size", 64)), len(ro_raw))
        bv = z3.BitVec(f"dsym_{sid}", 32)
        solver.add((bv & z3.BitVecVal(3, 32)) == z3.BitVecVal(0, 32))
        solver.add(z3.ZeroExt(32, bv) + z3.BitVecVal(span, 64) <= z3.BitVecVal(0x100000000, 64))
        env[int(sid)] = bv
        spans.append((bv, span))
        if ro_raw and mem0 is not None:
            for off, byte_v in enumerate(ro_raw):
                solver.add(z3.Select(mem0, bv + z3.BitVecVal(off, 32)) == z3.BitVecVal(byte_v, 8))
            ro_constraints.append((bv, ro_raw))

    # Pairwise disjointness across all data symbols
    for i in range(len(spans)):
        b_i, s_i = spans[i]
        lo_i = z3.ZeroExt(32, b_i)
        hi_i = lo_i + z3.BitVecVal(s_i, 64)
        for j in range(i + 1, len(spans)):
            b_j, s_j = spans[j]
            lo_j = z3.ZeroExt(32, b_j)
            hi_j = lo_j + z3.BitVecVal(s_j, 64)
            solver.add(z3.Or(hi_i <= lo_j, hi_j <= lo_i))
        # Disjoint from buf_reg interval (if used)
        if buf_reg > 0 and buf_reg < 32 and buf_len > 0:
            bl = z3.ZeroExt(32, init_regs[buf_reg])
            bh = bl + z3.BitVecVal(buf_len, 64)
            solver.add(z3.Or(hi_i <= bl, bh <= lo_i))
        # Disjoint from stack window [sp-512, sp+512) if sp is used as a memory base
        if uses_sp_mem:
            sp64 = z3.ZeroExt(32, init_regs[2])
            solver.add(z3.Or(hi_i + z3.BitVecVal(512, 64) <= sp64, sp64 + z3.BitVecVal(512, 64) <= lo_i))
    return env, ro_constraints


def make_call_env(max_calls: int, use_mem: bool) -> Dict[str, object]:
    """Shared unconstrained symbolic return values/mem for CALL_EXT lockstep verification."""
    k = int(max_calls)
    ret_regs = [
        {r: z3.BitVec(f"call{j}_ret_x{r}", 32) for r in CALLER_SAVED_REGS}
        for j in range(k)
    ]
    ret_mem = [
        z3.Array(f"call{j}_ret_mem", z3.BitVecSort(32), z3.BitVecSort(8))
        for j in range(k)
    ] if use_mem else []
    return {"max_calls": k, "use_mem": use_mem, "ret_regs": ret_regs, "ret_mem": ret_mem}


def _empty_call_slots(max_calls: int, use_mem: bool, mem0: Optional[z3.ArrayRef]):
    z0 = z3.BitVecVal(0, 32)
    slots = []
    for _ in range(max_calls):
        slots.append((
            z3.BoolVal(False),
            z3.BitVecVal(0, 32),
            [z0] * 8,
            mem0 if use_mem else None,
        ))
    return slots


def call_trace_eq_expr(r_trace, c_trace, use_mem: bool) -> z3.BoolRef:
    r_cnt, r_slots = r_trace
    c_cnt, c_slots = c_trace
    parts = [c_cnt == r_cnt]
    for (ru, rs, rargs, rm), (cu, cs, cargs, cm) in zip(r_slots, c_slots):
        parts.append(cu == ru)
        match = [cs == rs] + [cargs[k] == rargs[k] for k in range(8)]
        if use_mem and rm is not None and cm is not None:
            match.append(cm == rm)
        parts.append(z3.Implies(ru, z3.And(match)))
    return z3.And(parts)


def _sym_exec_dag(
    words: Sequence[int],
    length: int,
    init_regs: List[z3.BitVecRef],
    init_mem: Optional[z3.ArrayRef],
    buf_reg: int,
    buf_len: int,
    base_pc: int = 0,
    call_env: Optional[Dict[str, object]] = None,
    out_call_trace: Optional[List] = None,
    dsym_env: Optional[Dict[int, z3.BitVecRef]] = None,
    null_guard_bytes: int = 0,
    out_cont_loop: Optional[List] = None,
) -> Tuple[bool, List[z3.BitVecRef], Optional[z3.ArrayRef], z3.BoolRef, List[Tuple[z3.BitVecRef, int]]]:
    """Topological symbolic execution of a forward-branch DAG (Scope v2.6: RV32IM + mid-ret + CALL_EXT + JAL_FWD + DATA_SYM + CONT_LOOP + L<=64).

    Returns (syntax_ok, out_regs, out_mem, trapped_bool_expr, touched_addrs).
    State at each node i is represented as (reach_i, regs_i, mem_i, trap_i, ccnt_i, cslots_i, cloop_i), merged
    from incoming edges via z3.If. Unconstrained 32-bit pointers — NO upper-bit cheat!
    """
    n = int(length)
    if n <= 0:
        return False, list(init_regs), init_mem, z3.BoolVal(True), []

    # Check syntax & forward-branch bounds first
    decoded = [_decode_insn(int(words[i])) for i in range(n)]
    for i, (op, _rd, _rs1, _rs2, imm) in enumerate(decoded):
        if op == OP_MASK or op == OP_PAD:
            return False, list(init_regs), init_mem, z3.BoolVal(True), []
        if op in _BR_OPS or op == OP_JAL_FWD:
            if imm <= 0 or (imm & 3) != 0 or i + (imm // 4) > n:
                return False, list(init_regs), init_mem, z3.BoolVal(True), []
        if op == OP_CONT_LOOP and imm <= 0:
            return False, list(init_regs), init_mem, z3.BoolVal(True), []

    zero = z3.BitVecVal(0, 32)
    one = z3.BitVecVal(1, 32)
    m1 = z3.BitVecVal(0xFFFFFFFF, 32)
    int_min = z3.BitVecVal(0x80000000, 32)
    sh_mask = z3.BitVecVal(31, 32)
    use_buf = (buf_reg > 0 and buf_reg < 32 and buf_len > 0)
    buf_lo64 = z3.ZeroExt(32, init_regs[buf_reg]) if use_buf else z3.BitVecVal(int(null_guard_bytes), 64)
    buf_hi64 = (buf_lo64 + z3.BitVecVal(buf_len, 64)) if use_buf else z3.BitVecVal(0x100000000, 64)

    max_calls = int(call_env["max_calls"]) if call_env is not None else 0
    use_call_mem = bool(call_env["use_mem"]) if call_env is not None else False
    ret_regs_tbl = call_env["ret_regs"] if call_env is not None else []
    ret_mem_tbl = call_env["ret_mem"] if call_env is not None else []

    # incoming[node] holds list of (cond, regs, mem, trap, call_cnt, call_slots, cont_loop)
    init_slots = _empty_call_slots(max_calls, use_call_mem, init_mem)
    incoming: List[List[tuple]] = [[] for _ in range(n + 1)]
    incoming[0].append((z3.BoolVal(True), list(init_regs), init_mem, z3.BoolVal(False), zero, init_slots, zero))
    touched: List[Tuple[z3.BitVecRef, int]] = []

    def _merge(edges):
        if len(edges) == 1:
            return edges[0]
        reach = z3.Or([e[0] for e in edges])
        regs = list(edges[0][1])
        mem = edges[0][2]
        trap = edges[0][3]
        ccnt = edges[0][4]
        cslots = [(u, s, list(ar), mm) for (u, s, ar, mm) in edges[0][5]]
        cloop = edges[0][6]
        for c, r_e, m_e, t_e, cnt_e, sl_e, lp_e in edges[1:]:
            for ri in range(1, 32):
                if not regs[ri].eq(r_e[ri]):
                    regs[ri] = z3.If(c, r_e[ri], regs[ri])
            if mem is not None and m_e is not None and not mem.eq(m_e):
                mem = z3.If(c, m_e, mem)
            trap = z3.If(c, t_e, trap)
            if not cloop.eq(lp_e):
                cloop = z3.If(c, lp_e, cloop)
            if max_calls > 0:
                if not ccnt.eq(cnt_e):
                    ccnt = z3.If(c, cnt_e, ccnt)
                for j in range(max_calls):
                    u0, s0, ar0, mm0 = cslots[j]
                    u1, s1, ar1, mm1 = sl_e[j]
                    nu = u0 if u0.eq(u1) else z3.If(c, u1, u0)
                    ns = s0 if s0.eq(s1) else z3.If(c, s1, s0)
                    nar = [ar0[k] if ar0[k].eq(ar1[k]) else z3.If(c, ar1[k], ar0[k]) for k in range(8)]
                    nmm = mm0
                    if mm0 is not None and mm1 is not None and not mm0.eq(mm1):
                        nmm = z3.If(c, mm1, mm0)
                    cslots[j] = (nu, ns, nar, nmm)
        regs[0] = zero
        return reach, regs, mem, trap, ccnt, cslots, cloop

    for i in range(n):
        if not incoming[i]:
            continue
        reach, regs, mem, trap, ccnt, cslots, cloop = _merge(incoming[i])
        op, rd, rs1, rs2, imm = decoded[i]
        v1 = regs[rs1]
        v2 = regs[rs2]
        pc = z3.BitVecVal((int(base_pc) + i * 4) & 0xFFFFFFFF, 32)
        imm_bv = z3.BitVecVal(imm & 0xFFFFFFFF, 32)

        if op == OP_RET:
            incoming[n].append((reach, regs, mem, trap, ccnt, cslots, cloop))
            continue

        if op == OP_CONT_LOOP:
            new_cloop = z3.If(z3.Not(trap), z3.BitVecVal(imm & 0xFFFFFFFF, 32), cloop)
            incoming[n].append((reach, regs, mem, trap, ccnt, cslots, new_cloop))
            continue

        if op == OP_JAL_FWD:
            tgt = i + (imm // 4)
            incoming[tgt].append((reach, regs, mem, trap, ccnt, cslots, cloop))
            continue

        if op in _BR_OPS:
            tgt = i + (imm // 4)
            if op == OP_BEQ: taken = (v1 == v2)
            elif op == OP_BNE: taken = (v1 != v2)
            elif op == OP_BLT: taken = (v1 < v2)
            elif op == OP_BGE: taken = (v1 >= v2)
            elif op == OP_BLTU: taken = z3.ULT(v1, v2)
            else: taken = z3.UGE(v1, v2)
            c_take = z3.And(reach, z3.Not(trap), taken)
            c_fall = z3.And(reach, z3.Not(trap), z3.Not(taken))
            c_trap = z3.And(reach, trap)
            incoming[tgt].append((c_take, regs, mem, trap, ccnt, cslots, cloop))
            incoming[i + 1].append((z3.Or(c_fall, c_trap), regs, mem, trap, ccnt, cslots, cloop))
            continue

        new_regs = list(regs)
        new_mem = mem
        new_trap = trap
        new_ccnt = ccnt
        new_cslots = cslots
        new_cloop = cloop

        if op == OP_CALL_EXT:
            if max_calls == 0:
                return False, list(init_regs), init_mem, z3.BoolVal(True), []
            not_t = z3.Not(trap)
            cur_args = [regs[10 + k] for k in range(8)]
            upd_slots = list(cslots)
            for j in range(max_calls):
                is_j = z3.And(not_t, ccnt == z3.BitVecVal(j, 32))
                u0, s0, ar0, mm0 = cslots[j]
                nu = z3.If(is_j, z3.BoolVal(True), u0)
                ns = z3.If(is_j, imm_bv, s0)
                nar = [z3.If(is_j, cur_args[k], ar0[k]) for k in range(8)]
                nmm = z3.If(is_j, mem, mm0) if (use_call_mem and mem is not None and mm0 is not None) else mm0
                upd_slots[j] = (nu, ns, nar, nmm)
            new_cslots = upd_slots
            # Havoc ALL RV32I ilp32 caller-saved regs (shared by call_cnt j across clean & cand)
            for r in CALLER_SAVED_REGS:
                rv = ret_regs_tbl[max_calls - 1][r]
                for j in range(max_calls - 2, -1, -1):
                    rv = z3.If(ccnt == z3.BitVecVal(j, 32), ret_regs_tbl[j][r], rv)
                new_regs[r] = z3.If(not_t, rv, regs[r])
            if use_call_mem and mem is not None:
                rm = ret_mem_tbl[max_calls - 1]
                for j in range(max_calls - 2, -1, -1):
                    rm = z3.If(ccnt == z3.BitVecVal(j, 32), ret_mem_tbl[j], rm)
                new_mem = z3.If(not_t, rm, mem)
            new_ccnt = z3.If(not_t, ccnt + one, ccnt)
            new_regs[0] = zero
            incoming[i + 1].append((reach, new_regs, new_mem, new_trap, new_ccnt, new_cslots, new_cloop))
            continue

        if op == OP_LUI: new_regs[rd] = imm_bv
        elif op == OP_DATA_SYM:
            if dsym_env is None or imm not in dsym_env:
                return False, list(init_regs), init_mem, z3.BoolVal(True), []
            if rd != 0:
                new_regs[rd] = dsym_env[imm]
        elif op == OP_AUIPC: new_regs[rd] = pc + imm_bv
        elif op == OP_ADDI: new_regs[rd] = v1 + imm_bv
        elif op == OP_SLTI: new_regs[rd] = z3.If(v1 < imm_bv, one, zero)
        elif op == OP_SLTIU: new_regs[rd] = z3.If(z3.ULT(v1, imm_bv), one, zero)
        elif op == OP_XORI: new_regs[rd] = v1 ^ imm_bv
        elif op == OP_ORI: new_regs[rd] = v1 | imm_bv
        elif op == OP_ANDI: new_regs[rd] = v1 & imm_bv
        elif op == OP_SLLI: new_regs[rd] = v1 << (imm & 31)
        elif op == OP_SRLI: new_regs[rd] = z3.LShR(v1, imm & 31)
        elif op == OP_SRAI: new_regs[rd] = v1 >> (imm & 31)
        elif op == OP_ADD: new_regs[rd] = v1 + v2
        elif op == OP_SUB: new_regs[rd] = v1 - v2
        elif op == OP_SLL: new_regs[rd] = v1 << (v2 & sh_mask)
        elif op == OP_SLT: new_regs[rd] = z3.If(v1 < v2, one, zero)
        elif op == OP_SLTU: new_regs[rd] = z3.If(z3.ULT(v1, v2), one, zero)
        elif op == OP_XOR: new_regs[rd] = v1 ^ v2
        elif op == OP_SRL: new_regs[rd] = z3.LShR(v1, v2 & sh_mask)
        elif op == OP_SRA: new_regs[rd] = v1 >> (v2 & sh_mask)
        elif op == OP_OR: new_regs[rd] = v1 | v2
        elif op == OP_AND: new_regs[rd] = v1 & v2
        elif op == OP_MUL: new_regs[rd] = v1 * v2
        elif op == OP_MULH:
            new_regs[rd] = z3.Extract(63, 32, z3.SignExt(32, v1) * z3.SignExt(32, v2))
        elif op == OP_MULHSU:
            new_regs[rd] = z3.Extract(63, 32, z3.SignExt(32, v1) * z3.ZeroExt(32, v2))
        elif op == OP_MULHU:
            new_regs[rd] = z3.Extract(63, 32, z3.ZeroExt(32, v1) * z3.ZeroExt(32, v2))
        elif op == OP_DIV:
            new_regs[rd] = z3.If(v2 == zero, m1, z3.If(z3.And(v1 == int_min, v2 == m1), int_min, v1 / v2))
        elif op == OP_DIVU:
            new_regs[rd] = z3.If(v2 == zero, m1, z3.UDiv(v1, v2))
        elif op == OP_REM:
            new_regs[rd] = z3.If(v2 == zero, v1, z3.If(z3.And(v1 == int_min, v2 == m1), zero, z3.SRem(v1, v2)))
        elif op == OP_REMU:
            new_regs[rd] = z3.If(v2 == zero, v1, z3.URem(v1, v2))
        elif op in _MEM_OPS:
            assert mem is not None
            nb = _MEM_BYTES[op]
            addr64 = z3.ZeroExt(32, v1) + z3.BitVecVal(imm, 64)
            addr32 = z3.Extract(31, 0, addr64)
            in_b = z3.And(addr64 >= buf_lo64, addr64 + z3.BitVecVal(nb, 64) <= buf_hi64)
            if nb > 1:
                in_b = z3.And(in_b, (addr32 & z3.BitVecVal(nb - 1, 32)) == zero)
            step_ok = z3.And(z3.Not(trap), in_b)
            new_trap = z3.Or(trap, z3.Not(in_b))
            touched.append((addr32, nb))

            if op in (OP_LW, OP_LH, OP_LHU, OP_LB, OP_LBU):
                if nb == 4:
                    val = z3.Concat(
                        z3.Select(mem, addr32 + z3.BitVecVal(3, 32)),
                        z3.Select(mem, addr32 + z3.BitVecVal(2, 32)),
                        z3.Select(mem, addr32 + z3.BitVecVal(1, 32)),
                        z3.Select(mem, addr32),
                    )
                elif nb == 2:
                    h = z3.Concat(z3.Select(mem, addr32 + z3.BitVecVal(1, 32)), z3.Select(mem, addr32))
                    val = z3.SignExt(16, h) if op == OP_LH else z3.ZeroExt(16, h)
                else:
                    b0 = z3.Select(mem, addr32)
                    val = z3.SignExt(24, b0) if op == OP_LB else z3.ZeroExt(24, b0)
                if rd != 0:
                    new_regs[rd] = z3.If(step_ok, val, regs[rd])
            else:
                m_next = mem
                for b in range(nb):
                    bv = z3.Extract(8 * b + 7, 8 * b, v2)
                    ab = addr32 if b == 0 else (addr32 + z3.BitVecVal(b, 32))
                    m_next = z3.Store(m_next, ab, bv)
                new_mem = z3.If(step_ok, m_next, mem)
        else:
            return False, list(init_regs), init_mem, z3.BoolVal(True), []

        new_regs[0] = zero
        incoming[i + 1].append((reach, new_regs, new_mem, new_trap, new_ccnt, new_cslots, new_cloop))

    if not incoming[n]:
        return False, list(init_regs), init_mem, z3.BoolVal(True), touched
    _, out_regs, out_mem, out_trap, out_ccnt, out_cslots, out_cloop = _merge(incoming[n])
    if out_call_trace is not None:
        out_call_trace.extend([out_ccnt, out_cslots])
    if out_cont_loop is not None:
        out_cont_loop.append(out_cloop)
    return True, out_regs, out_mem, out_trap, touched


def verify_patch_z3(
    cand_words: Sequence[int],
    cand_len: int,
    clean_words: Sequence[int],
    clean_len: int,
    buggy_words: Optional[Sequence[int]] = None,
    buggy_len: int = 0,
    buf_reg: int = 0,
    buf_len: int = 0,
    mode: str = "exact_equiv",  # "exact_equiv" or "bounds_guard"
    timeout_ms: int = 2000,
    abi: str = "s31",           # "s31" (all x1..x31) or "ilp32_leaf"
    base_pc: int = 0,
    data_syms: Optional[Dict[int, Dict[str, object]]] = None,
    null_guard_bytes: int = 0,
) -> Dict[str, object]:
    """Dual-theorem Z3 verifier with UNCONSTRAINED 32-bit pointers (fixes idx=280!)."""
    if abi == "s31":
        pres_regs = range(1, 32)
    elif abi == "ilp32_leaf":
        pres_regs = ILP32_LEAF_PRESERVED
    else:
        raise ValueError(f"Unknown abi={abi!r}; expected 's31' or 'ilp32_leaf'")
    t0 = time.perf_counter()
    cl, rl = int(cand_len), int(clean_len)
    if rl <= 0:
        return {"status": "UNKNOWN", "cex_regs": None, "cex_mem": [], "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
    if cl <= 0:
        return {"status": "DISPROVEN", "cex_regs": np.zeros(32, dtype=np.uint32), "cex_mem": [], "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    if mode == "exact_equiv" and cl == rl and all((int(cand_words[i]) & 0xFFFFFFFF) == (int(clean_words[i]) & 0xFFFFFFFF) for i in range(rl)):
        return {"status": "PROVEN", "cex_regs": None, "cex_mem": [], "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    dsym_ids = sorted(set(
        collect_data_sym_ids(clean_words, rl)
        + collect_data_sym_ids(cand_words, cl)
        + (collect_data_sym_ids(buggy_words, buggy_len) if (buggy_words is not None and buggy_len > 0) else [])
    ))
    has_ro_bytes = any(
        bool(((data_syms or {}).get(sid) or (data_syms or {}).get(str(sid)) or {}).get("is_ro"))  # type: ignore[arg-type]
        and bool(((data_syms or {}).get(sid) or (data_syms or {}).get(str(sid)) or {}).get("ro_bytes"))  # type: ignore[arg-type]
        for sid in dsym_ids
    )
    use_mem = _has_mem(clean_words, rl) or _has_mem(cand_words, cl) or (buggy_words is not None and _has_mem(buggy_words, buggy_len)) or has_ro_bytes
    max_calls = max(
        count_calls(clean_words, rl),
        count_calls(cand_words, cl),
        count_calls(buggy_words, buggy_len) if (buggy_words is not None and buggy_len > 0) else 0,
    )
    call_env = make_call_env(max_calls, use_mem) if max_calls > 0 else None

    solver = z3.SolverFor("QF_ABV" if use_mem else "QF_BV")
    solver.set("timeout", int(timeout_ms))

    init_regs = [z3.BitVecVal(0, 32)] + [z3.BitVec(f"x{r}", 32) for r in range(1, 32)]
    mem0 = z3.Array("mem0", z3.BitVecSort(32), z3.BitVecSort(8)) if use_mem else None

    # UNCONSTRAINED 32-bit pointer precondition ONLY: no-wraparound & 4B alignment
    if buf_reg > 0 and buf_reg < 32 and buf_len > 0:
        base = init_regs[buf_reg]
        solver.add(z3.ZeroExt(32, base) + z3.BitVecVal(buf_len, 64) <= z3.BitVecVal(0x100000000, 64))
        solver.add((base & z3.BitVecVal(3, 32)) == z3.BitVecVal(0, 32))

    def _uses_sp_mem(ws, ln):
        return any(decode_op_v15(int(ws[i])) in _MEM_OPS and ((int(ws[i]) >> 15) & 0x1F) == 2 for i in range(int(ln)))

    sp_mem = _uses_sp_mem(clean_words, rl) or _uses_sp_mem(cand_words, cl) or (buggy_words is not None and _uses_sp_mem(buggy_words, buggy_len))
    dsym_env, ro_constraints = make_data_sym_env(solver, dsym_ids, data_syms, mem0, init_regs, buf_reg, buf_len, uses_sp_mem=sp_mem)
    if call_env is not None and ro_constraints:
        # Preserve strictly read-only .rodata bytes across external calls!
        for rm in call_env["ret_mem"]:  # type: ignore[union-attr]
            for bv, ro_raw in ro_constraints:
                for off, byte_v in enumerate(ro_raw):
                    solver.add(z3.Select(rm, bv + z3.BitVecVal(off, 32)) == z3.BitVecVal(byte_v, 8))

    r_tr: List = []
    c_tr: List = []
    r_lp: List = []
    c_lp: List = []
    r_ok, r_regs, r_mem, r_trap, r_addrs = _sym_exec_dag(
        clean_words, rl, init_regs, mem0, buf_reg, buf_len,
        base_pc=base_pc, call_env=call_env, out_call_trace=r_tr, dsym_env=dsym_env,
        null_guard_bytes=null_guard_bytes, out_cont_loop=r_lp,
    )
    if not r_ok:
        return {"status": "UNKNOWN", "cex_regs": None, "cex_mem": [], "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
    c_ok, c_regs, c_mem, c_trap, c_addrs = _sym_exec_dag(
        cand_words, cl, init_regs, mem0, buf_reg, buf_len,
        base_pc=base_pc, call_env=call_env, out_call_trace=c_tr, dsym_env=dsym_env,
        null_guard_bytes=null_guard_bytes, out_cont_loop=c_lp,
    )
    if not c_ok:
        return {"status": "DISPROVEN", "cex_regs": np.zeros(32, dtype=np.uint32), "cex_mem": [], "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    r_loop = r_lp[0]
    c_loop = c_lp[0]
    extra_s31 = [r for r in range(1, 32) if r not in pres_regs]
    has_loop_sym = any(decode_op_v15(int(clean_words[i])) == OP_CONT_LOOP for i in range(rl)) or any(
        decode_op_v15(int(cand_words[i])) == OP_CONT_LOOP for i in range(cl)
    )

    if mode == "bounds_guard" and buggy_words is not None and buggy_len > 0:
        b_ok, _b_regs, _b_mem, b_trap, b_addrs = _sym_exec_dag(
            buggy_words, int(buggy_len), init_regs, mem0, buf_reg, buf_len,
            base_pc=base_pc, call_env=call_env, dsym_env=dsym_env,
            null_guard_bytes=null_guard_bytes,
        )
        if not b_ok:
            return {"status": "UNKNOWN", "cex_regs": None, "cex_mem": [], "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
        # Theorem 1 (Safety): never trap; on exploit inputs (b_trap), never modify memory, call external funcs, or enter loop
        no_exploit_side = z3.And(
            (c_mem == mem0) if use_mem else z3.BoolVal(True),
            (c_tr[0] == z3.BitVecVal(0, 32)) if max_calls > 0 else z3.BoolVal(True),
            (c_loop == z3.BitVecVal(0, 32)) if has_loop_sym else z3.BoolVal(True),
        )
        safety = z3.And(z3.Not(c_trap), z3.Implies(b_trap, no_exploit_side))
        # Theorem 2 (Benign Preservation): bit-exact pres_regs, mem, call trace & loop continuation
        # On OP_CONT_LOOP entry (r_loop != 0), ALWAYS enforce strict s31 all-31-regs equality!
        eq_parts = [c_regs[r] == r_regs[r] for r in pres_regs]
        if has_loop_sym:
            eq_parts.append(c_loop == r_loop)
            if extra_s31:
                eq_parts.append(z3.Implies(r_loop != z3.BitVecVal(0, 32), z3.And([c_regs[r] == r_regs[r] for r in extra_s31])))
        if use_mem:
            assert c_mem is not None and r_mem is not None
            eq_parts.append(c_mem == r_mem)
        if max_calls > 0:
            eq_parts.append(call_trace_eq_expr(r_tr, c_tr, use_mem))
        pres = z3.Implies(z3.And(z3.Not(b_trap), z3.Not(r_trap)), z3.And(eq_parts))
        solver.add(z3.Not(z3.And(safety, pres)))
        all_addrs = r_addrs + c_addrs + b_addrs
    else:
        # Exact equivalence across ALL 2^32 inputs where clean does not trap (unconstrained pointers!)
        solver.add(z3.Not(r_trap))
        eq_parts = [z3.Not(c_trap)] + [c_regs[r] == r_regs[r] for r in pres_regs]
        if has_loop_sym:
            eq_parts.append(c_loop == r_loop)
            if extra_s31:
                eq_parts.append(z3.Implies(r_loop != z3.BitVecVal(0, 32), z3.And([c_regs[r] == r_regs[r] for r in extra_s31])))
        if use_mem:
            assert c_mem is not None and r_mem is not None
            eq_parts.append(c_mem == r_mem)
        if max_calls > 0:
            eq_parts.append(call_trace_eq_expr(r_tr, c_tr, use_mem))
        solver.add(z3.Not(z3.And(eq_parts)))
        all_addrs = r_addrs + c_addrs

    res = solver.check()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if res == z3.unsat:
        return {"status": "PROVEN", "cex_regs": None, "cex_mem": [], "elapsed_ms": dt_ms}
    if res == z3.sat:
        m = solver.model()
        cex_regs = np.zeros(32, dtype=np.uint32)
        for r in range(1, 32):
            cex_regs[r] = np.uint32(m.eval(init_regs[r], model_completion=True).as_long() & 0xFFFFFFFF)
        cex_mem: List[Tuple[int, int]] = []
        if use_mem and mem0 is not None:
            dsym_models = [
                (sid, int(m.eval(bv, model_completion=True).as_long()) & 0xFFFFFFFF)
                for sid, bv in dsym_env.items()
            ]
            seen_a = set()
            for a_bv, nb in all_addrs:
                a_val = int(m.eval(a_bv, model_completion=True).as_long())
                for b in range(nb):
                    ab = (a_val + b) & 0xFFFFFFFF
                    if ab not in seen_a and len(cex_mem) < 64:
                        seen_a.add(ab)
                        bv = int(m.eval(z3.Select(mem0, z3.BitVecVal(ab, 32)), model_completion=True).as_long()) & 0xFF
                        # Remap data-sym addresses into sandbox [0xA000..0xF000) for C++20 oracle CEGIS replay!
                        out_ab = ab
                        for sid, base_m in dsym_models:
                            if base_m <= ab < base_m + 512:
                                out_ab = data_sym_sandbox_addr(sid) + (ab - base_m)
                                break
                        cex_mem.append((out_ab, bv))
        return {"status": "DISPROVEN", "cex_regs": cex_regs, "cex_mem": cex_mem, "elapsed_ms": dt_ms}
    return {"status": "UNKNOWN", "cex_regs": None, "cex_mem": [], "elapsed_ms": dt_ms}


def _tokenize_bad_pred(expr: str) -> List[Tuple[str, str]]:
    tokens: List[Tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if expr.startswith("&&", i) or expr.startswith("||", i):
            tokens.append(("OP", expr[i : i + 2]))
            i += 2
            continue
        for op in ("<=u", ">=u", "<=s", ">=s", "<u", ">u", "<s", ">s", "==", "!=", "<=", ">="):
            if expr.startswith(op, i):
                tokens.append(("CMP", op))
                i += len(op)
                break
        else:
            if ch in "<>":
                tokens.append(("CMP", ch))
                i += 1
            elif ch == "!":
                tokens.append(("OP", "!"))
                i += 1
            elif ch in "()":
                tokens.append((ch, ch))
                i += 1
            elif ch == "-" or ch.isdigit():
                j = i + (1 if ch == "-" else 0)
                if j < n - 1 and expr[j : j + 2].lower() == "0x":
                    j += 2
                    while j < n and expr[j] in "0123456789abcdefABCDEF":
                        j += 1
                else:
                    while j < n and expr[j].isdigit():
                        j += 1
                tokens.append(("NUM", expr[i:j]))
                i = j
            elif ch.isalpha() or ch == "_":
                j = i
                while j < n and (expr[j].isalnum() or expr[j] == "_"):
                    j += 1
                w = expr[i:j]
                wl = w.lower()
                if wl in ("and", "or", "not"):
                    tokens.append(("OP", {"and": "&&", "or": "||", "not": "!"}[wl]))
                else:
                    tokens.append(("ID", w))
                i = j
            else:
                raise ValueError(f"Unexpected character {ch!r} in bad_pred: {expr!r}")
    return tokens


def _parse_bad_pred_z3(
    bad_pred: str,
    init_regs: List[z3.BitVecRef],
    buf_reg: int = 0,
    buf_len: int = 0,
) -> z3.BoolRef:
    """Parse safe boolean predicate over RV32I entry registers (e.g. 'a0 == 0 || a1 >= 16')."""
    toks = _tokenize_bad_pred(bad_pred)
    pos = [0]

    def _peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def _take():
        t = toks[pos[0]]
        pos[0] += 1
        return t

    def _parse_or() -> z3.BoolRef:
        left = _parse_and()
        while _peek() == ("OP", "||"):
            _take()
            left = z3.Or(left, _parse_and())
        return left

    def _parse_and() -> z3.BoolRef:
        left = _parse_not()
        while _peek() == ("OP", "&&"):
            _take()
            left = z3.And(left, _parse_not())
        return left

    def _parse_not() -> z3.BoolRef:
        if _peek() == ("OP", "!"):
            _take()
            return z3.Not(_parse_not())
        return _parse_atom()

    def _parse_val() -> Tuple[z3.BitVecRef, bool]:
        t = _take()
        if t[0] == "NUM":
            v = int(t[1], 0)
            return z3.BitVecVal(v & 0xFFFFFFFF, 32), v < 0
        if t[0] == "ID":
            nm = t[1]
            if nm == "N" and buf_len > 0:
                return z3.BitVecVal(int(buf_len) & 0xFFFFFFFF, 32), False
            if nm.lower() in _ABI_NAME_TO_IDX:
                idx = _ABI_NAME_TO_IDX[nm.lower()]
                return init_regs[idx], False
            raise ValueError(f"Unknown register/symbol {nm!r} in bad_pred: {bad_pred!r}")
        raise ValueError(f"Expected register or integer in bad_pred, got {t!r}")

    def _parse_atom() -> z3.BoolRef:
        if _peek() == ("(", "("):
            _take()
            e = _parse_or()
            if _take()[0] != ")":
                raise ValueError(f"Unclosed '(' in bad_pred: {bad_pred!r}")
            return e
        lv, lneg = _parse_val()
        ct = _take()
        if ct[0] != "CMP":
            raise ValueError(f"Expected comparison operator in bad_pred, got {ct!r}")
        rv, rneg = _parse_val()
        op = ct[1]
        if op == "==":
            return lv == rv
        if op == "!=":
            return lv != rv
        signed = op.endswith("s") or ((not op.endswith("u")) and (lneg or rneg))
        base = op[:-1] if op[-1] in "su" else op
        if base == "<":
            return (lv < rv) if signed else z3.ULT(lv, rv)
        if base == "<=":
            return (lv <= rv) if signed else z3.ULE(lv, rv)
        if base == ">":
            return (lv > rv) if signed else z3.UGT(lv, rv)
        if base == ">=":
            return (lv >= rv) if signed else z3.UGE(lv, rv)
        raise ValueError(f"Unsupported comparison {op!r} in bad_pred: {bad_pred!r}")

    out = _parse_or()
    if pos[0] != len(toks):
        raise ValueError(f"Trailing tokens in bad_pred: {toks[pos[0]:]!r}")
    return out


def build_buggy_only_solver(
    cand_words: Sequence[int],
    cand_len: int,
    buggy_words: Sequence[int],
    buggy_len: int,
    poc_regs: Optional[Sequence[int]] = None,
    buf_reg: int = 0,
    buf_len: int = 0,
    err_ret: int = 0,
    has_err_ret: bool = True,
    bad_pred: Optional[str] = None,
    abi: str = "ilp32_leaf",
    base_pc: int = 0,
    data_syms: Optional[Dict[int, Dict[str, object]]] = None,
    null_guard_bytes: int = 0,
    timeout_ms: int = 3000,
) -> Tuple[Optional[z3.Solver], Dict[str, object]]:
    """Build sound zero-reference QF_ABV/QF_BV Z3 solver for --buggy-only hot-patching.

    Condition A (Zero Regression on ALL Safe Inputs):
      (!Trap(buggy) && !bad_expr) =>
        (!Trap(cand) && ABI_Out(cand)==ABI_Out(buggy) && Mem(cand)==Mem(buggy)
         && CallTrace(cand)==CallTrace(buggy) && LoopCont(cand)==LoopCont(buggy)
         && (LoopCont(buggy)!=0 => All31Regs(cand)==All31Regs(buggy)))
    Condition B (Exploit Neutralization & Clean Error Return):
      bad_expr =>
        (!Trap(cand) && (a0_out(cand)==err_ret if has_err_ret) && Mem(cand)==mem0
         && CallTrace(cand)==[] && LoopCont(cand)==0 && CalleeSaved(cand)==CalleeSaved(init))
    """
    if abi == "s31":
        pres_regs = tuple(range(1, 32))
    elif abi == "ilp32_leaf":
        pres_regs = ILP32_LEAF_PRESERVED
    else:
        raise ValueError(f"Unknown abi={abi!r}; expected 's31' or 'ilp32_leaf'")

    cl, bl = int(cand_len), int(buggy_len)
    if bl <= 0:
        return None, {"status": "UNKNOWN", "reason": "empty_buggy"}
    if cl <= 0:
        return None, {"status": "DISPROVEN", "reason": "empty_cand"}

    dsym_ids = sorted(set(collect_data_sym_ids(buggy_words, bl) + collect_data_sym_ids(cand_words, cl)))
    has_ro_bytes = any(
        bool(((data_syms or {}).get(sid) or (data_syms or {}).get(str(sid)) or {}).get("is_ro"))  # type: ignore[arg-type]
        and bool(((data_syms or {}).get(sid) or (data_syms or {}).get(str(sid)) or {}).get("ro_bytes"))  # type: ignore[arg-type]
        for sid in dsym_ids
    )
    use_mem = _has_mem(buggy_words, bl) or _has_mem(cand_words, cl) or has_ro_bytes
    max_calls = max(count_calls(buggy_words, bl), count_calls(cand_words, cl))
    call_env = make_call_env(max_calls, use_mem) if max_calls > 0 else None
    has_loop_sym = any(decode_op_v15(int(buggy_words[i])) == OP_CONT_LOOP for i in range(bl)) or any(
        decode_op_v15(int(cand_words[i])) == OP_CONT_LOOP for i in range(cl)
    )

    logic = "QF_ABV" if use_mem else "QF_BV"
    solver = z3.SolverFor(logic)
    solver.set("timeout", int(timeout_ms))

    init_regs = [z3.BitVecVal(0, 32)] + [z3.BitVec(f"x{r}", 32) for r in range(1, 32)]
    mem0 = z3.Array("mem0", z3.BitVecSort(32), z3.BitVecSort(8)) if use_mem else None

    if buf_reg > 0 and buf_reg < 32 and buf_len > 0:
        base = init_regs[buf_reg]
        solver.add(z3.ZeroExt(32, base) + z3.BitVecVal(buf_len, 64) <= z3.BitVecVal(0x100000000, 64))
        solver.add((base & z3.BitVecVal(3, 32)) == z3.BitVecVal(0, 32))

    def _uses_sp_mem(ws, ln):
        return any(decode_op_v15(int(ws[i])) in _MEM_OPS and ((int(ws[i]) >> 15) & 0x1F) == 2 for i in range(int(ln)))

    sp_mem = _uses_sp_mem(buggy_words, bl) or _uses_sp_mem(cand_words, cl)
    dsym_env, ro_constraints = make_data_sym_env(solver, dsym_ids, data_syms, mem0, init_regs, buf_reg, buf_len, uses_sp_mem=sp_mem)
    if call_env is not None and ro_constraints:
        for rm in call_env["ret_mem"]:  # type: ignore[union-attr]
            for bv, ro_raw in ro_constraints:
                for off, byte_v in enumerate(ro_raw):
                    solver.add(z3.Select(rm, bv + z3.BitVecVal(off, 32)) == z3.BitVecVal(byte_v, 8))

    b_tr: List = []
    c_tr: List = []
    b_lp: List = []
    c_lp: List = []
    b_ok, b_regs, b_mem, b_trap, b_addrs = _sym_exec_dag(
        buggy_words, bl, init_regs, mem0, buf_reg, buf_len,
        base_pc=base_pc, call_env=call_env, out_call_trace=b_tr, dsym_env=dsym_env,
        null_guard_bytes=null_guard_bytes, out_cont_loop=b_lp,
    )
    if not b_ok:
        return None, {"status": "UNKNOWN", "reason": "buggy_sym_exec_fail"}
    c_ok, c_regs, c_mem, c_trap, c_addrs = _sym_exec_dag(
        cand_words, cl, init_regs, mem0, buf_reg, buf_len,
        base_pc=base_pc, call_env=call_env, out_call_trace=c_tr, dsym_env=dsym_env,
        null_guard_bytes=null_guard_bytes, out_cont_loop=c_lp,
    )
    if not c_ok:
        return None, {"status": "DISPROVEN", "reason": "cand_sym_exec_fail"}

    b_loop = b_lp[0]
    c_loop = c_lp[0]
    extra_s31 = [r for r in range(1, 32) if r not in pres_regs]

    if bad_pred:
        bad_expr = _parse_bad_pred_z3(bad_pred, init_regs, buf_reg=buf_reg, buf_len=buf_len)
        # Non-vacuity check: reject unsatisfiable bad_pred
        nv = z3.SolverFor(logic)
        nv.set("timeout", min(1000, int(timeout_ms)))
        nv.add(solver.assertions())
        nv.add(bad_expr)
        if nv.check() == z3.unsat:
            return None, {"status": "UNKNOWN", "reason": "vacuous_bad_pred"}
    else:
        bad_expr = b_trap

    # Condition A: Zero regression on ALL safe inputs (!b_trap && !bad_expr)
    cond_a_parts = [z3.Not(c_trap)] + [c_regs[r] == b_regs[r] for r in pres_regs]
    if has_loop_sym:
        cond_a_parts.append(c_loop == b_loop)
        if extra_s31:
            cond_a_parts.append(z3.Implies(b_loop != z3.BitVecVal(0, 32), z3.And([c_regs[r] == b_regs[r] for r in extra_s31])))
    if use_mem:
        assert c_mem is not None and b_mem is not None
        cond_a_parts.append(c_mem == b_mem)
    if max_calls > 0:
        cond_a_parts.append(call_trace_eq_expr(b_tr, c_tr, use_mem))
    cond_a = z3.Implies(z3.And(z3.Not(b_trap), z3.Not(bad_expr)), z3.And(cond_a_parts))

    # Condition B: Exploit neutralization & clean error return on bad_expr
    cond_b_parts = [z3.Not(c_trap)]
    if has_err_ret:
        cond_b_parts.append(c_regs[10] == z3.BitVecVal(int(err_ret) & 0xFFFFFFFF, 32))
    if use_mem:
        assert c_mem is not None and mem0 is not None
        cond_b_parts.append(c_mem == mem0)
    if max_calls > 0:
        cond_b_parts.append(c_tr[0] == z3.BitVecVal(0, 32))
    if has_loop_sym:
        cond_b_parts.append(c_loop == z3.BitVecVal(0, 32))
    for r in CALLEE_SAVED_PRESERVED:
        cond_b_parts.append(c_regs[r] == init_regs[r])
    cond_b = z3.Implies(bad_expr, z3.And(cond_b_parts))

    solver.add(z3.Not(z3.And(cond_a, cond_b)))
    return solver, {
        "logic": logic,
        "init_regs": init_regs,
        "mem0": mem0,
        "use_mem": use_mem,
        "all_addrs": b_addrs + c_addrs,
        "dsym_env": dsym_env,
        "bad_pred_used": bad_pred if bad_pred else "b_trap",
        "null_guard_bytes": int(null_guard_bytes),
        "abi": abi,
        "has_err_ret": bool(has_err_ret),
        "err_ret": int(err_ret),
    }


def verify_patch_buggy_only(
    cand_words: Sequence[int],
    cand_len: int,
    buggy_words: Sequence[int],
    buggy_len: int,
    poc_regs: Optional[Sequence[int]] = None,
    buf_reg: int = 0,
    buf_len: int = 0,
    err_ret: int = 0,
    has_err_ret: bool = True,
    bad_pred: Optional[str] = None,
    abi: str = "ilp32_leaf",
    base_pc: int = 0,
    data_syms: Optional[Dict[int, Dict[str, object]]] = None,
    null_guard_bytes: int = 0,
    timeout_ms: int = 3000,
    include_smt2: bool = False,
) -> Dict[str, object]:
    """Zero-reference Z3 verifier: proves safe-input zero regression + bad-input clean error return."""
    t0 = time.perf_counter()
    solver, meta = build_buggy_only_solver(
        cand_words, cand_len, buggy_words, buggy_len,
        poc_regs=poc_regs, buf_reg=buf_reg, buf_len=buf_len,
        err_ret=err_ret, has_err_ret=has_err_ret, bad_pred=bad_pred,
        abi=abi, base_pc=base_pc, data_syms=data_syms,
        null_guard_bytes=null_guard_bytes, timeout_ms=timeout_ms,
    )
    if solver is None:
        return {
            "status": str(meta.get("status", "UNKNOWN")),
            "cex_regs": np.zeros(32, dtype=np.uint32) if meta.get("status") == "DISPROVEN" else None,
            "cex_mem": [],
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "reason": str(meta.get("reason", "")),
        }

    res = solver.check()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if res == z3.unsat:
        out: Dict[str, object] = {
            "status": "PROVEN",
            "cex_regs": None,
            "cex_mem": [],
            "elapsed_ms": dt_ms,
            "logic": meta["logic"],
            "bad_pred_used": meta["bad_pred_used"],
        }
        if include_smt2:
            out["smt2"] = solver.to_smt2()
        return out
    if res == z3.sat:
        m = solver.model()
        init_regs = meta["init_regs"]
        cex_regs = np.zeros(32, dtype=np.uint32)
        for r in range(1, 32):
            cex_regs[r] = np.uint32(m.eval(init_regs[r], model_completion=True).as_long() & 0xFFFFFFFF)
        cex_mem: List[Tuple[int, int]] = []
        if meta["use_mem"] and meta["mem0"] is not None:
            mem0 = meta["mem0"]
            dsym_models = [
                (sid, int(m.eval(bv, model_completion=True).as_long()) & 0xFFFFFFFF)
                for sid, bv in meta["dsym_env"].items()
            ]
            seen_a = set()
            for a_bv, nb in meta["all_addrs"]:
                a_val = int(m.eval(a_bv, model_completion=True).as_long())
                for b in range(nb):
                    ab = (a_val + b) & 0xFFFFFFFF
                    if ab not in seen_a and len(cex_mem) < 64:
                        seen_a.add(ab)
                        bv = int(m.eval(z3.Select(mem0, z3.BitVecVal(ab, 32)), model_completion=True).as_long()) & 0xFF
                        out_ab = ab
                        for sid, base_m in dsym_models:
                            if base_m <= ab < base_m + 512:
                                out_ab = data_sym_sandbox_addr(sid) + (ab - base_m)
                                break
                        cex_mem.append((out_ab, bv))
        return {"status": "DISPROVEN", "cex_regs": cex_regs, "cex_mem": cex_mem, "elapsed_ms": dt_ms, "logic": meta["logic"]}
    return {"status": "UNKNOWN", "cex_regs": None, "cex_mem": [], "elapsed_ms": dt_ms, "logic": meta["logic"]}


class CegisTable:
    """Stores per-case concrete Z3 SAT counterexamples (uint32 regs + packed addr16/byte overrides)."""

    def __init__(self, max_cex_per_block: int = 16, max_mem_per_cex: int = 64):
        self.max_cex = int(max_cex_per_block)
        self.max_mem = int(max_mem_per_cex)
        self._entries: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
        self._seen: Dict[int, set] = {}

    def add_cex(self, case_id: int, cex_regs: np.ndarray, cex_mem: Optional[Sequence[Tuple[int, int]]] = None) -> bool:
        cid = int(case_id)
        if cex_regs is None:
            return False
        regs = np.asarray(cex_regs, dtype=np.uint32).copy()
        regs[0] = 0
        packed = np.full(self.max_mem, 0xFFFFFFFF, dtype=np.uint32)
        items = sorted((int(a), int(b)) for a, b in (cex_mem or []) if 0 <= int(a) < 65536)
        for idx, (a16, bval) in enumerate(items[: self.max_mem]):
            packed[idx] = np.uint32(((a16 & 0xFFFF) << 8) | (bval & 0xFF))
        key = (regs.tobytes(), packed.tobytes())
        s = self._seen.setdefault(cid, set())
        if key in s:
            return False
        lst = self._entries.setdefault(cid, [])
        if len(lst) >= self.max_cex:
            lst.pop(0)
        lst.append((regs, packed))
        s.add(key)
        return True

    def total_cex(self) -> int:
        return sum(len(v) for v in self._entries.values())

    def pack_for_batch(self, case_ids: Sequence[int]) -> Dict[str, Optional[np.ndarray]]:
        n = len(case_ids)
        counts = np.zeros(n, dtype=np.uint16)
        max_c = max((len(self._entries.get(int(cid), ())) for cid in case_ids), default=0)
        if max_c == 0:
            return {"cex_counts": None, "cex_regs": None, "cex_ram_seeds": None, "cex_mem": None}
        regs_arr = np.zeros((n, max_c, 32), dtype=np.uint32)
        seeds_arr = np.zeros((n, max_c), dtype=np.uint64)
        mem_arr = np.full((n, max_c, self.max_mem), 0xFFFFFFFF, dtype=np.uint32)
        for i, cid in enumerate(case_ids):
            lst = self._entries.get(int(cid), ())
            counts[i] = np.uint16(len(lst))
            for c, (r, pm) in enumerate(lst):
                regs_arr[i, c] = r
                mem_arr[i, c] = pm
        return {"cex_counts": counts, "cex_regs": regs_arr, "cex_ram_seeds": seeds_arr, "cex_mem": mem_arr}
