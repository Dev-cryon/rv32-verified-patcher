"""Lossless 1-Slot RV32I Codec for Rung 3.6 ('Surgical Binary Bug & Vulnerability Patching').

  - 35 RV32I opcodes: 29 straight-line (LUI..SB) + 6 forward-only conditional branches (BEQ..BGEU)
  - OP_PAD = 0, OP_MASK = 36, NUM_OPS = 37
  - Full 32 registers (x0..x31; REG_UNUSED=32, REG_VOCAB=33)
  - 5 LSB-first immediate nibbles (IMM_UNUSED=16, IMM_VOCAB=17; B-type stores forward byte offset in im0..im1)
  - Exact legal composite skeleton table SKEL_TABLE: 24,159 legal (op, rd, rs1) triples
  - 0.00%-FP static Contradiction-Boundary Harvester for L<=24 forward-DAG RV32I functions
"""

from __future__ import annotations

from typing import Tuple

try:
    import numpy as np  # Optional: only needed for tensor/batch helpers, not pure-Python DAG checks
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
try:
    import torch  # Optional: only needed for neural model training/sampling
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

OP_PAD   = 0
OP_LUI   = 1;  OP_AUIPC = 2
OP_ADDI  = 3;  OP_SLTI  = 4;  OP_SLTIU = 5;  OP_XORI = 6;  OP_ORI  = 7;  OP_ANDI = 8
OP_SLLI  = 9;  OP_SRLI  = 10; OP_SRAI  = 11
OP_ADD   = 12; OP_SUB   = 13; OP_SLL   = 14; OP_SLT  = 15; OP_SLTU = 16
OP_XOR   = 17; OP_SRL   = 18; OP_SRA   = 19; OP_OR   = 20; OP_AND  = 21
OP_LW    = 22; OP_LH    = 23; OP_LHU   = 24; OP_LB   = 25; OP_LBU  = 26
OP_SW    = 27; OP_SH    = 28; OP_SB    = 29
OP_BEQ   = 30; OP_BNE   = 31; OP_BLT   = 32; OP_BGE  = 33; OP_BLTU = 34; OP_BGEU = 35
OP_MASK  = 36
NUM_OPS  = 37  # Frozen 35-op neural model vocab size (DO NOT CHANGE!)

# Scope Expansion v1a opcodes appended ABOVE OP_MASK so frozen 7.5M checkpoint stays 100% compatible
OP_MUL    = 37; OP_MULH   = 38; OP_MULHSU = 39; OP_MULHU = 40
OP_DIV    = 41; OP_DIVU   = 42; OP_REM    = 43; OP_REMU  = 44
OP_RET    = 45
# Scope Expansion v2.0 opcodes (reloc-lifted external calls + intra-function forward JAL x0 + L<=64)
OP_CALL_EXT = 46
OP_JAL_FWD  = 47
# Scope Expansion v2.5 opcodes (symbolic .rodata/.data/.bss reloc base pointer via custom-1 opc=0x2B)
OP_DATA_SYM = 48
# Scope Expansion v2.6 opcodes (terminal pre-loop continuation summary via custom-2 opc=0x5B, rd=0)
OP_CONT_LOOP = 49
NUM_OPS_V15 = 46
NUM_OPS_V20 = 48
NUM_OPS_V25 = 49
NUM_OPS_V26 = 50
MAX_L_V15   = 48
MAX_L_V20   = 64
M_EXT_OPS   = (OP_MUL, OP_MULH, OP_MULHSU, OP_MULHU, OP_DIV, OP_DIVU, OP_REM, OP_REMU)
V1A_EXTRA_OPS = M_EXT_OPS + (OP_RET,)
V20_EXTRA_OPS = M_EXT_OPS + (OP_RET, OP_CALL_EXT, OP_JAL_FWD)
V25_EXTRA_OPS = V20_EXTRA_OPS + (OP_DATA_SYM,)
V26_EXTRA_OPS = V25_EXTRA_OPS + (OP_CONT_LOOP,)
CALLER_SAVED_REGS = (1, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31)
_M_NAMES = ("mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu")


def enc_call_ext(sym_id: int) -> int:
    return (((int(sym_id) & 0xFFFFF) << 12) | (1 << 7) | 0x0B) & 0xFFFFFFFF


def dec_call_ext_sym(w: int) -> int:
    return (int(w) >> 12) & 0xFFFFF


def enc_data_sym(rd: int, sym_id: int) -> int:
    """Custom-1 (opc=0x2B) U-type encoding for OP_DATA_SYM loading symbolic &sym + addend_hi into rd (!= 0)."""
    rd_i = int(rd) & 0x1F
    if rd_i == 0:
        raise ValueError("OP_DATA_SYM rd must be non-zero")
    return (((int(sym_id) & 0xFFFFF) << 12) | (rd_i << 7) | 0x2B) & 0xFFFFFFFF


def dec_data_sym_id(w: int) -> int:
    return (int(w) >> 12) & 0xFFFFF


def enc_cont_loop(loop_id: int) -> int:
    """Custom-2 (opc=0x5B, rd=0) terminal encoding for OP_CONT_LOOP(loop_id > 0)."""
    lid = int(loop_id) & 0xFFFFF
    if lid <= 0:
        raise ValueError("OP_CONT_LOOP loop_id must be >= 1")
    return ((lid << 12) | 0x5B) & 0xFFFFFFFF


def dec_cont_loop_id(w: int) -> int:
    return (int(w) >> 12) & 0xFFFFF


def enc_jal_fwd(imm_bytes: int, rd: int = 0) -> int:
    im = int(imm_bytes) & 0x1FFFFF
    b20 = (im >> 20) & 1
    b10_1 = (im >> 1) & 0x3FF
    b11 = (im >> 11) & 1
    b19_12 = (im >> 12) & 0xFF
    return ((b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | ((rd & 0x1F) << 7) | 0x6F) & 0xFFFFFFFF


def dec_j_imm(w: int) -> int:
    u = (((w >> 31) & 1) << 20) | (w & 0x000FF000) | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3FF) << 1)
    return (u - 0x200000) if (u & 0x100000) else u

REG_UNUSED = 32
REG_VOCAB  = 33
IMM_UNUSED = 16
IMM_VOCAB  = 17
NUM_FIELDS = 9  # [op, rd, rs1, rs2, im0, im1, im2, im3, im4]
F_OP, F_RD, F_RS1, F_RS2, F_IM0, F_IM1, F_IM2, F_IM3, F_IM4 = range(NUM_FIELDS)

if np is not None:
    _FA = np.zeros((NUM_OPS, NUM_FIELDS), dtype=bool)
    _FA[:, F_OP] = True
    _FA[1:27, F_RD] = True            # LUI..LBU
    _FA[3:36, F_RS1] = True           # ADDI..BGEU
    _FA[12:22, F_RS2] = True          # ADD..AND
    _FA[27:36, F_RS2] = True          # SW..SB, BEQ..BGEU
    _FA[OP_LUI:OP_AUIPC + 1, F_IM0 : F_IM4 + 1] = True
    _FA[OP_ADDI:OP_ANDI + 1, F_IM0 : F_IM2 + 1] = True
    _FA[OP_LW:OP_SB + 1, F_IM0 : F_IM2 + 1] = True
    _FA[OP_SLLI:OP_SRAI + 1, F_IM0 : F_IM1 + 1] = True
    _FA[OP_BEQ:OP_BGEU + 1, F_IM0 : F_IM1 + 1] = True  # byte offset 4..96 (fits in 8 bits!)
    FIELD_ACTIVE_NP = _FA
    FIELD_ACTIVE_TORCH = torch.from_numpy(_FA.copy()) if torch is not None else None
else:
    _FA = None  # type: ignore[assignment]
    FIELD_ACTIVE_NP = None  # type: ignore[assignment]
    FIELD_ACTIVE_TORCH = None  # type: ignore[assignment]

_I_ALU_F3 = {OP_ADDI: 0, OP_SLTI: 2, OP_SLTIU: 3, OP_XORI: 4, OP_ORI: 6, OP_ANDI: 7}
_SH_F3_F7 = {OP_SLLI: (1, 0x00), OP_SRLI: (5, 0x00), OP_SRAI: (5, 0x20)}
_R_F3_F7 = {
    OP_ADD: (0, 0x00), OP_SUB: (0, 0x20), OP_SLL: (1, 0x00), OP_SLT: (2, 0x00), OP_SLTU: (3, 0x00),
    OP_XOR: (4, 0x00), OP_SRL: (5, 0x00), OP_SRA: (5, 0x20), OP_OR: (6, 0x00), OP_AND: (7, 0x00),
}
_LD_F3 = {OP_LW: 2, OP_LH: 1, OP_LHU: 5, OP_LB: 0, OP_LBU: 4}
_ST_F3 = {OP_SW: 2, OP_SH: 1, OP_SB: 0}
_BR_F3 = {OP_BEQ: 0, OP_BNE: 1, OP_BLT: 4, OP_BGE: 5, OP_BLTU: 6, OP_BGEU: 7}

_ABI_REGS = (
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2",
    "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
    "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7",
    "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
)


def _build_skel_table() -> Tuple[np.ndarray, np.ndarray]:
    rows = [(OP_PAD, REG_UNUSED, REG_UNUSED)]
    for op in (OP_LUI, OP_AUIPC):
        for rd in range(1, 32):
            rows.append((op, rd, REG_UNUSED))
    for op in list(range(OP_ADDI, OP_AND + 1)) + list(range(OP_LW, OP_LBU + 1)):
        for rd in range(1, 32):
            for rs1 in range(32):
                rows.append((op, rd, rs1))
    for op in (OP_SW, OP_SH, OP_SB, OP_BEQ, OP_BNE, OP_BLT, OP_BGE, OP_BLTU, OP_BGEU):
        for rs1 in range(32):
            rows.append((op, REG_UNUSED, rs1))
    tbl = np.array(rows, dtype=np.int64)
    lut = np.full((NUM_OPS, REG_VOCAB, REG_VOCAB), -1, dtype=np.int64)
    for idx, (op, rd, rs1) in enumerate(rows):
        lut[op, rd, rs1] = idx
    return tbl, lut


if np is not None:
    SKEL_TABLE_NP, SKEL_LUT_NP = _build_skel_table()
    NUM_SKELS = int(len(SKEL_TABLE_NP))  # 24,159
    SKEL_TABLE_TORCH = torch.from_numpy(SKEL_TABLE_NP.copy()) if torch is not None else None
    SKEL_LUT_TORCH = torch.from_numpy(SKEL_LUT_NP.copy()) if torch is not None else None
else:
    SKEL_TABLE_NP = None  # type: ignore[assignment]
    SKEL_LUT_NP = None  # type: ignore[assignment]
    NUM_SKELS = 24159
    SKEL_TABLE_TORCH = None  # type: ignore[assignment]
    SKEL_LUT_TORCH = None  # type: ignore[assignment]


def enc_b(imm_bytes: int, rs2: int, rs1: int, f3: int) -> int:
    im = int(imm_bytes) & 0x1FFE
    b12 = (im >> 12) & 1
    b11 = (im >> 11) & 1
    b10_5 = (im >> 5) & 0x3F
    b4_1 = (im >> 1) & 0xF
    return ((b12 << 31) | (b10_5 << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | ((f3 & 7) << 12) | (b4_1 << 8) | (b11 << 7) | 0x63) & 0xFFFFFFFF


def dec_b_imm(w: int) -> int:
    u = (((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3F) << 5) | (((w >> 8) & 0xF) << 1)
    return (u - 0x2000) if (u & 0x1000) else u


def empty_tuple_np(shape_prefix: Tuple[int, ...]) -> np.ndarray:
    out = np.full(shape_prefix + (NUM_FIELDS,), IMM_UNUSED, dtype=np.uint8)
    out[..., F_OP] = OP_PAD
    out[..., F_RD : F_RS2 + 1] = REG_UNUSED
    return out


def decode_op_single(w: int) -> int:
    w = int(w) & 0xFFFFFFFF
    opc = w & 0x7F
    f3 = (w >> 12) & 0x7
    f7 = (w >> 25) & 0x7F
    if opc == 0x37: return OP_LUI
    if opc == 0x17: return OP_AUIPC
    if opc == 0x13:
        if f3 == 0: return OP_ADDI
        if f3 == 2: return OP_SLTI
        if f3 == 3: return OP_SLTIU
        if f3 == 4: return OP_XORI
        if f3 == 6: return OP_ORI
        if f3 == 7: return OP_ANDI
        if f3 == 1 and f7 == 0x00: return OP_SLLI
        if f3 == 5 and f7 == 0x00: return OP_SRLI
        if f3 == 5 and f7 == 0x20: return OP_SRAI
        return OP_MASK
    if opc == 0x33:
        if f3 == 0 and f7 == 0x00: return OP_ADD
        if f3 == 0 and f7 == 0x20: return OP_SUB
        if f3 == 1 and f7 == 0x00: return OP_SLL
        if f3 == 2 and f7 == 0x00: return OP_SLT
        if f3 == 3 and f7 == 0x00: return OP_SLTU
        if f3 == 4 and f7 == 0x00: return OP_XOR
        if f3 == 5 and f7 == 0x00: return OP_SRL
        if f3 == 5 and f7 == 0x20: return OP_SRA
        if f3 == 6 and f7 == 0x00: return OP_OR
        if f3 == 7 and f7 == 0x00: return OP_AND
        return OP_MASK
    if opc == 0x03:
        if f3 == 2: return OP_LW
        if f3 == 1: return OP_LH
        if f3 == 5: return OP_LHU
        if f3 == 0: return OP_LB
        if f3 == 4: return OP_LBU
        return OP_MASK
    if opc == 0x23:
        if f3 == 2: return OP_SW
        if f3 == 1: return OP_SH
        if f3 == 0: return OP_SB
        return OP_MASK
    if opc == 0x63:
        if f3 == 0: return OP_BEQ
        if f3 == 1: return OP_BNE
        if f3 == 4: return OP_BLT
        if f3 == 5: return OP_BGE
        if f3 == 6: return OP_BLTU
        if f3 == 7: return OP_BGEU
        return OP_MASK
    return OP_MASK


def decode_op_v15(w: int) -> int:
    """Extended decoder for Scope v1a / v2.0 / v2.5 (35 RV32I + 8 RV32M + RET + CALL_EXT + JAL_FWD + DATA_SYM).

    Keeps decode_op_single() strictly 35-op so frozen neural callers/tests remain 100% unchanged.
    """
    w = int(w) & 0xFFFFFFFF
    if w == 0x00008067:
        return OP_RET
    opc = w & 0x7F
    if opc == 0x0B and ((w >> 7) & 0x1F) == 1:
        return OP_CALL_EXT
    if opc == 0x2B and ((w >> 7) & 0x1F) != 0:
        return OP_DATA_SYM
    if opc == 0x5B and ((w >> 7) & 0x1F) == 0:
        return OP_CONT_LOOP
    if opc == 0x6F and ((w >> 7) & 0x1F) == 0:
        return OP_JAL_FWD
    if opc == 0x33:
        f3 = (w >> 12) & 0x7
        f7 = (w >> 25) & 0x7F
        if f7 == 0x01:
            return OP_MUL + f3
    return decode_op_single(w)


decode_op_v20 = decode_op_v15
decode_op_v25 = decode_op_v15
decode_op_v26 = decode_op_v15


def is_v1a_op(op: int) -> bool:
    return (1 <= op <= 35) or (op in V1A_EXTRA_OPS)


def is_v20_op(op: int) -> bool:
    return (1 <= op <= 35) or (op in V20_EXTRA_OPS)


def is_v25_op(op: int) -> bool:
    return (1 <= op <= 35) or (op in V25_EXTRA_OPS)


def is_v26_op(op: int) -> bool:
    return (1 <= op <= 35) or (op in V26_EXTRA_OPS)


def is_v20_dag_ok(
    words,
    max_len: int = MAX_L_V20,
    allow_mid_ret: bool = True,
    allow_m_ext: bool = True,
    allow_calls: bool = True,
    allow_jal_fwd: bool = True,
    allow_data_sym: bool = False,
    allow_cont_loop: bool = False,
) -> bool:
    """Check whether a word sequence is a valid loop-free forward DAG in Scope v2.0 / v2.5 / v2.6."""
    n = len(words)
    if n <= 0 or n > max_len:
        return False
    for i, w in enumerate(words):
        wi = int(w)
        op = decode_op_v15(wi)
        if op == OP_MASK or op == OP_PAD:
            return False
        if op == OP_RET and not allow_mid_ret:
            return False
        if op in M_EXT_OPS and not allow_m_ext:
            return False
        if op == OP_CALL_EXT and not allow_calls:
            return False
        if op == OP_DATA_SYM and not allow_data_sym:
            return False
        if op == OP_CONT_LOOP:
            if not allow_cont_loop or dec_cont_loop_id(wi) <= 0:
                return False
        if op == OP_JAL_FWD:
            if not allow_jal_fwd:
                return False
            imm = dec_j_imm(wi)
            if imm <= 0 or (imm & 3) != 0 or i + (imm // 4) > n:
                return False
        if OP_BEQ <= op <= OP_BGEU:
            imm = dec_b_imm(wi)
            if imm <= 0 or (imm & 3) != 0 or i + (imm // 4) > n:
                return False
    return True


def is_v25_dag_ok(
    words,
    max_len: int = MAX_L_V20,
    allow_mid_ret: bool = True,
    allow_m_ext: bool = True,
    allow_calls: bool = True,
    allow_jal_fwd: bool = True,
    allow_data_sym: bool = True,
) -> bool:
    return is_v20_dag_ok(
        words, max_len=max_len, allow_mid_ret=allow_mid_ret, allow_m_ext=allow_m_ext,
        allow_calls=allow_calls, allow_jal_fwd=allow_jal_fwd, allow_data_sym=allow_data_sym,
        allow_cont_loop=False,
    )


def is_v26_dag_ok(
    words,
    max_len: int = MAX_L_V20,
    allow_mid_ret: bool = True,
    allow_m_ext: bool = True,
    allow_calls: bool = True,
    allow_jal_fwd: bool = True,
    allow_data_sym: bool = True,
    allow_cont_loop: bool = True,
) -> bool:
    return is_v20_dag_ok(
        words, max_len=max_len, allow_mid_ret=allow_mid_ret, allow_m_ext=allow_m_ext,
        allow_calls=allow_calls, allow_jal_fwd=allow_jal_fwd, allow_data_sym=allow_data_sym,
        allow_cont_loop=allow_cont_loop,
    )


def is_v1a_dag_ok(words, max_len: int = MAX_L_V15, allow_mid_ret: bool = True, allow_m_ext: bool = True) -> bool:
    """Backwards-compatible Scope v1a check (disallows CALL_EXT and JAL_FWD by default)."""
    return is_v20_dag_ok(
        words, max_len=max_len, allow_mid_ret=allow_mid_ret, allow_m_ext=allow_m_ext,
        allow_calls=False, allow_jal_fwd=False,
    )


def words_to_tuples_np(words: np.ndarray, lens: np.ndarray, L: int = 24) -> np.ndarray:
    b = words.shape[0]
    w = words[:, :L].astype(np.uint32)
    out = empty_tuple_np((b, L))
    active = np.arange(L, dtype=np.int32)[None, :] < lens[:, None]

    opc = w & 0x7F
    rd = (w >> 7) & 0x1F
    f3 = (w >> 12) & 0x7
    rs1 = (w >> 15) & 0x1F
    rs2 = (w >> 20) & 0x1F
    f7 = (w >> 25) & 0x7F

    op = np.full((b, L), OP_PAD, dtype=np.uint8)
    op = np.where(active & (opc == 0x37), OP_LUI, op)
    op = np.where(active & (opc == 0x17), OP_AUIPC, op)
    for opid, ff3 in _I_ALU_F3.items():
        op = np.where(active & (opc == 0x13) & (f3 == ff3), opid, op)
    for opid, (ff3, ff7) in _SH_F3_F7.items():
        op = np.where(active & (opc == 0x13) & (f3 == ff3) & (f7 == ff7), opid, op)
    for opid, (ff3, ff7) in _R_F3_F7.items():
        op = np.where(active & (opc == 0x33) & (f3 == ff3) & (f7 == ff7), opid, op)
    for opid, ff3 in _LD_F3.items():
        op = np.where(active & (opc == 0x03) & (f3 == ff3), opid, op)
    for opid, ff3 in _ST_F3.items():
        op = np.where(active & (opc == 0x23) & (f3 == ff3), opid, op)
    for opid, ff3 in _BR_F3.items():
        op = np.where(active & (opc == 0x63) & (f3 == ff3), opid, op)

    if np.any(active & (op == OP_PAD)):
        raise ValueError("Unsupported opcode in Rung 3.6 words_to_tuples_np!")

    out[:, :, F_OP] = op
    out[:, :, F_RD] = np.where(_FA[op, F_RD], rd.astype(np.uint8), REG_UNUSED)
    out[:, :, F_RS1] = np.where(_FA[op, F_RS1], rs1.astype(np.uint8), REG_UNUSED)
    out[:, :, F_RS2] = np.where(_FA[op, F_RS2], rs2.astype(np.uint8), REG_UNUSED)

    imm_u = (w >> 12) & 0xFFFFF
    imm_i = (w >> 20) & 0xFFF
    imm_s = (((w >> 25) & 0x7F) << 5) | ((w >> 7) & 0x1F)
    shamt = (w >> 20) & 0x1F
    imm_b = (
        (((w >> 31) & 1) << 12)
        | (((w >> 7) & 1) << 11)
        | (((w >> 25) & 0x3F) << 5)
        | (((w >> 8) & 0xF) << 1)
    )
    is_b = (op >= OP_BEQ) & (op <= OP_BGEU)
    if np.any(is_b & ((imm_b == 0) | (imm_b > 255) | ((imm_b & 3) != 0))):
        raise ValueError("Non-forward or out-of-range B-type offset in Rung 3.6 words_to_tuples_np!")

    is_u = (op == OP_LUI) | (op == OP_AUIPC)
    is_i = ((op >= OP_ADDI) & (op <= OP_ANDI)) | ((op >= OP_LW) & (op <= OP_LBU))
    is_sh = (op >= OP_SLLI) & (op <= OP_SRAI)
    is_s = (op >= OP_SW) & (op <= OP_SB)

    imm_val = np.where(
        is_u, imm_u,
        np.where(is_i, imm_i, np.where(is_sh, shamt, np.where(is_s, imm_s, np.where(is_b, imm_b, 0)))),
    ).astype(np.uint32)
    for k in range(5):
        fk = F_IM0 + k
        nib = ((imm_val >> (4 * k)) & 0xF).astype(np.uint8)
        out[:, :, fk] = np.where(_FA[op, fk], nib, IMM_UNUSED)
    return out


def tuples_to_words_np(tuples: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    b, L, _ = tuples.shape
    op = tuples[:, :, F_OP].astype(np.int32)
    rd = tuples[:, :, F_RD].astype(np.uint32) & 0x1F
    rs1 = tuples[:, :, F_RS1].astype(np.uint32) & 0x1F
    rs2 = tuples[:, :, F_RS2].astype(np.uint32) & 0x1F
    im = [tuples[:, :, F_IM0 + k].astype(np.uint32) for k in range(5)]

    imm20 = (im[0] & 0xF) | ((im[1] & 0xF) << 4) | ((im[2] & 0xF) << 8) | ((im[3] & 0xF) << 12) | ((im[4] & 0xF) << 16)
    imm12 = (im[0] & 0xF) | ((im[1] & 0xF) << 4) | ((im[2] & 0xF) << 8)
    sh5 = (im[0] & 0xF) | ((im[1] & 0x1) << 4)
    imm_b = (im[0] & 0xF) | ((im[1] & 0xF) << 4)

    w = np.zeros((b, L), dtype=np.uint32)
    w = np.where(op == OP_LUI, (imm20 << 12) | (rd << 7) | 0x37, w)
    w = np.where(op == OP_AUIPC, (imm20 << 12) | (rd << 7) | 0x17, w)
    for opid, f3 in _I_ALU_F3.items():
        w = np.where(op == opid, (imm12 << 20) | (rs1 << 15) | (np.uint32(f3) << 12) | (rd << 7) | 0x13, w)
    for opid, (f3, f7) in _SH_F3_F7.items():
        w = np.where(op == opid, (np.uint32(f7) << 25) | (sh5 << 20) | (rs1 << 15) | (np.uint32(f3) << 12) | (rd << 7) | 0x13, w)
    for opid, (f3, f7) in _R_F3_F7.items():
        w = np.where(op == opid, (np.uint32(f7) << 25) | (rs2 << 20) | (rs1 << 15) | (np.uint32(f3) << 12) | (rd << 7) | 0x33, w)
    for opid, f3 in _LD_F3.items():
        w = np.where(op == opid, (imm12 << 20) | (rs1 << 15) | (np.uint32(f3) << 12) | (rd << 7) | 0x03, w)
    for opid, f3 in _ST_F3.items():
        sw = (((imm12 >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (np.uint32(f3) << 12) | ((imm12 & 0x1F) << 7) | 0x23
        w = np.where(op == opid, sw, w)
    for opid, f3 in _BR_F3.items():
        bw = (
            (((imm_b >> 12) & 1) << 31)
            | (((imm_b >> 5) & 0x3F) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (np.uint32(f3) << 12)
            | (((imm_b >> 1) & 0xF) << 8)
            | (((imm_b >> 11) & 1) << 7)
            | 0x63
        )
        w = np.where(op == opid, bw, w)

    is_pad = op == OP_PAD
    has_pad = is_pad.any(axis=1)
    first_pad = np.where(has_pad, is_pad.argmax(axis=1), L).astype(np.uint8)
    bad = (op == OP_MASK) | (op > OP_MASK)
    safe_op = np.clip(op, 0, NUM_OPS - 1)
    bad |= ((op >= 1) & (op <= 35)) & (
        (_FA[safe_op, F_RD] & (tuples[:, :, F_RD] >= 32))
        | (_FA[safe_op, F_RS1] & (tuples[:, :, F_RS1] >= 32))
        | (_FA[safe_op, F_RS2] & (tuples[:, :, F_RS2] >= 32))
    )
    for k in range(5):
        bad |= ((op >= 1) & (op <= 35)) & _FA[safe_op, F_IM0 + k] & (tuples[:, :, F_IM0 + k] >= 16)
    bad |= ((op >= OP_SLLI) & (op <= OP_SRAI)) & (im[1] > 1)
    # Forward-branch validity: imm_b > 0, 4-byte aligned, target <= L
    pos = np.arange(L, dtype=np.int32)[None, :]
    is_br = (op >= OP_BEQ) & (op <= OP_BGEU)
    bad |= is_br & ((imm_b == 0) | ((imm_b & 3) != 0) | (pos + (imm_b.astype(np.int32) // 4) > L))

    w = np.where(bad, np.uint32(0xFFFFFFFF), np.where(is_pad, np.uint32(0), w))
    return w, first_pad


if torch is not None:
    @torch.no_grad()
    def check_rung36_contradictions_torch(tuples: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """0.00%-FP Static Contradiction-Boundary Harvester for L<=24 forward-DAG RV32I functions."""
        b, L, _ = tuples.shape
        dev = tuples.device
        op = tuples[:, :, F_OP].long()
        rd = tuples[:, :, F_RD].long()
        rs1 = tuples[:, :, F_RS1].long()
        im0 = tuples[:, :, F_IM0].long()
        im1 = tuples[:, :, F_IM1].long()
        im2 = tuples[:, :, F_IM2].long()

        is_mask = op == OP_MASK
        is_pad = op == OP_PAD
        is_act = (op >= 1) & (op <= 35)
        has_rd = (op >= 1) & (op <= 26)
        is_br = (op >= OP_BEQ) & (op <= OP_BGEU)

        seen_pad = torch.cumsum(is_pad.to(torch.int32), dim=1) > 0
        pos = torch.arange(L, device=dev).unsqueeze(0)
        err_pad = (is_act & seen_pad) | (is_pad & (pos == 0))

        fa = FIELD_ACTIVE_TORCH.to(dev)[op.clamp(0, NUM_OPS - 1)]
        bad_r = (fa[:, :, F_RD : F_RS2 + 1] & (tuples[:, :, F_RD : F_RS2 + 1].long() >= 32)).any(dim=-1)
        bad_i = (fa[:, :, F_IM0:] & (tuples[:, :, F_IM0:].long() >= 16)).any(dim=-1)
        bad_sh = ((op >= OP_SLLI) & (op <= OP_SRAI)) & (im1 > 1)
        err_field = is_act & (bad_r | bad_i | bad_sh)

        is_nop = (op == OP_ADDI) & (rd == 0) & (rs1 == 0) & (im0 == 0) & (im1 == 0) & (im2 == 0)
        err_x0 = is_act & (~err_field) & has_rd & (rd == 0) & (~is_nop)

        imm12_u = (im0 & 0xF) | ((im1 & 0xF) << 4) | ((im2 & 0xF) << 8)
        imm12_s = torch.where(imm12_u >= 2048, imm12_u - 4096, imm12_u)
        is_mem4 = (op == OP_LW) | (op == OP_SW)
        is_mem2 = (op == OP_LH) | (op == OP_LHU) | (op == OP_SH)
        is_mem1 = (op == OP_LB) | (op == OP_LBU) | (op == OP_SB)
        err_mem = is_act & (~err_field) & (rs1 == 0) & (
            (is_mem4 & (((imm12_s & 3) != 0) | (imm12_s < 0) | (imm12_s > 65532)))
            | (is_mem2 & (((imm12_s & 1) != 0) | (imm12_s < 0) | (imm12_s > 65534)))
            | (is_mem1 & ((imm12_s < 0) | (imm12_s > 65535)))
        )

        imm_b = (im0 & 0xF) | ((im1 & 0xF) << 4)
        err_br = is_br & (~err_field) & ((imm_b == 0) | ((imm_b & 3) != 0) | (pos + (imm_b // 4) > L))

        contra = (~is_mask) & (err_pad | err_field | err_x0 | err_mem | err_br)
        return contra, ~contra
else:
    def check_rung36_contradictions_torch(tuples):  # type: ignore[misc]
        raise ImportError("PyTorch is required for check_rung36_contradictions_torch()")


def _sext(val: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (val - (1 << bits)) if (val & sign) else val


def disasm_insn(w: int, idx: int = -1) -> str:
    w = int(w) & 0xFFFFFFFF
    if w == 0:
        return "pad"
    if w == 0x00000013:
        return "nop"
    opc = w & 0x7F
    rd = (w >> 7) & 0x1F
    f3 = (w >> 12) & 0x7
    rs1 = (w >> 15) & 0x1F
    rs2 = (w >> 20) & 0x1F
    f7 = (w >> 25) & 0x7F
    rn = lambda r: f"x{r}({_ABI_REGS[r]})"
    if opc == 0x37: return f"lui   {rn(rd)}, 0x{(w >> 12) & 0xFFFFF:x}"
    if opc == 0x17: return f"auipc {rn(rd)}, 0x{(w >> 12) & 0xFFFFF:x}"
    if opc == 0x13:
        imm = _sext((w >> 20) & 0xFFF, 12)
        if f3 == 0: return f"addi  {rn(rd)}, {rn(rs1)}, {imm}"
        if f3 == 2: return f"slti  {rn(rd)}, {rn(rs1)}, {imm}"
        if f3 == 3: return f"sltiu {rn(rd)}, {rn(rs1)}, {imm}"
        if f3 == 4: return f"xori  {rn(rd)}, {rn(rs1)}, {imm}"
        if f3 == 6: return f"ori   {rn(rd)}, {rn(rs1)}, {imm}"
        if f3 == 7: return f"andi  {rn(rd)}, {rn(rs1)}, {imm}"
        sh = (w >> 20) & 0x1F
        if f3 == 1 and f7 == 0x00: return f"slli  {rn(rd)}, {rn(rs1)}, {sh}"
        if f3 == 5 and f7 == 0x00: return f"srli  {rn(rd)}, {rn(rs1)}, {sh}"
        if f3 == 5 and f7 == 0x20: return f"srai  {rn(rd)}, {rn(rs1)}, {sh}"
    if opc == 0x33:
        if f7 == 0x01:
            return f"{_M_NAMES[f3]:<5} {rn(rd)}, {rn(rs1)}, {rn(rs2)}"
        m = {
            (0, 0x00): "add", (0, 0x20): "sub", (1, 0x00): "sll", (2, 0x00): "slt", (3, 0x00): "sltu",
            (4, 0x00): "xor", (5, 0x00): "srl", (5, 0x20): "sra", (6, 0x00): "or", (7, 0x00): "and",
        }.get((f3, f7))
        if m: return f"{m:<5} {rn(rd)}, {rn(rs1)}, {rn(rs2)}"
    if w == 0x00008067:
        return "ret"
    if opc == 0x0B and rd == 1:
        return f"call_ext sym#{dec_call_ext_sym(w)}"
    if opc == 0x2B and rd != 0:
        return f"data_sym {rn(rd)}, dsym#{dec_data_sym_id(w)}"
    if opc == 0x5B and rd == 0:
        return f"cont_loop #{dec_cont_loop_id(w)}"
    if opc == 0x6F and rd == 0:
        imm = dec_j_imm(w)
        tgt = f" -> slot {idx + imm // 4}" if idx >= 0 else ""
        return f"jal   x0(zero), +{imm}{tgt}" if imm >= 0 else f"jal   x0(zero), {imm}{tgt}"
    if opc == 0x03:
        imm = _sext((w >> 20) & 0xFFF, 12)
        m = {0: "lb", 1: "lh", 2: "lw", 4: "lbu", 5: "lhu"}.get(f3)
        if m: return f"{m:<5} {rn(rd)}, {imm}({rn(rs1)})"
    if opc == 0x23:
        imm = _sext((((w >> 25) & 0x7F) << 5) | ((w >> 7) & 0x1F), 12)
        m = {0: "sb", 1: "sh", 2: "sw"}.get(f3)
        if m: return f"{m:<5} {rn(rs2)}, {imm}({rn(rs1)})"
    if opc == 0x63:
        imm = dec_b_imm(w)
        m = {0: "beq", 1: "bne", 4: "blt", 5: "bge", 6: "bltu", 7: "bgeu"}.get(f3)
        if m:
            tgt = f" -> slot {idx + imm // 4}" if idx >= 0 else ""
            return f"{m:<5} {rn(rs1)}, {rn(rs2)}, +{imm}{tgt}" if imm >= 0 else f"{m:<5} {rn(rs1)}, {rn(rs2)}, {imm}{tgt}"
    return f".word 0x{w:08x}"


def disasm_block(words: np.ndarray, length: int) -> str:
    return "\n".join(f"  {i:2d}: 0x{int(words[i]):08x}  {disasm_insn(int(words[i]), i)}" for i in range(int(length)))
