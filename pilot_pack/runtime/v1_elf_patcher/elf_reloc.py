"""RISC-V ELF32 .rela.text Relocation Parser, Classifier & Hard-Guarded Call Lifter (Milestone V2.0).

Uses pyelftools to extract exact per-instruction relocations for every STT_FUNC
in any 32-bit LE RV32I/RV32IM object (.o) or linked executable (.elf).

Hard Guard:
  - ANY instruction carrying an unhandled data/address relocation
    (R_RISCV_HI20, R_RISCV_LO12_I/S, R_RISCV_PCREL_HI20, R_RISCV_PCREL_LO12_I/S,
    GOT, or unknown type) is explicitly flagged and REJECTED by lift_function_words()
    — NEVER silently treated as literal AUIPC imm=0 or LUI imm=0.
"""

from __future__ import annotations

import struct
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from elftools.elf.elffile import ELFFile
from elftools.elf.relocation import RelocationSection
from elftools.elf.sections import SymbolTableSection

R_RISCV_NONE = 0
R_RISCV_32 = 1
R_RISCV_BRANCH = 16
R_RISCV_JAL = 17
R_RISCV_CALL = 18
R_RISCV_CALL_PLT = 19
R_RISCV_GOT_HI20 = 20
R_RISCV_TLS_GOT_HI20 = 21
R_RISCV_TLS_GD_HI20 = 22
R_RISCV_PCREL_HI20 = 23
R_RISCV_PCREL_LO12_I = 24
R_RISCV_PCREL_LO12_S = 25
R_RISCV_HI20 = 26
R_RISCV_LO12_I = 27
R_RISCV_LO12_S = 28
R_RISCV_ALIGN = 43
R_RISCV_RVC_BRANCH = 44
R_RISCV_RVC_JUMP = 45
R_RISCV_RELAX = 51

RELOC_NAMES: Dict[int, str] = {
    R_RISCV_NONE: "R_RISCV_NONE",
    R_RISCV_32: "R_RISCV_32",
    R_RISCV_BRANCH: "R_RISCV_BRANCH",
    R_RISCV_JAL: "R_RISCV_JAL",
    R_RISCV_CALL: "R_RISCV_CALL",
    R_RISCV_CALL_PLT: "R_RISCV_CALL_PLT",
    R_RISCV_GOT_HI20: "R_RISCV_GOT_HI20",
    R_RISCV_TLS_GOT_HI20: "R_RISCV_TLS_GOT_HI20",
    R_RISCV_TLS_GD_HI20: "R_RISCV_TLS_GD_HI20",
    R_RISCV_PCREL_HI20: "R_RISCV_PCREL_HI20",
    R_RISCV_PCREL_LO12_I: "R_RISCV_PCREL_LO12_I",
    R_RISCV_PCREL_LO12_S: "R_RISCV_PCREL_LO12_S",
    R_RISCV_HI20: "R_RISCV_HI20",
    R_RISCV_LO12_I: "R_RISCV_LO12_I",
    R_RISCV_LO12_S: "R_RISCV_LO12_S",
    R_RISCV_ALIGN: "R_RISCV_ALIGN",
    R_RISCV_RVC_BRANCH: "R_RISCV_RVC_BRANCH",
    R_RISCV_RVC_JUMP: "R_RISCV_RVC_JUMP",
    R_RISCV_RELAX: "R_RISCV_RELAX",
}

METADATA_RELOCS = {R_RISCV_NONE, R_RISCV_ALIGN, R_RISCV_RELAX}
CALL_RELOCS = {R_RISCV_CALL, R_RISCV_CALL_PLT}
DATA_ADDR_RELOCS = {
    R_RISCV_32,
    R_RISCV_GOT_HI20,
    R_RISCV_TLS_GOT_HI20,
    R_RISCV_TLS_GD_HI20,
    R_RISCV_PCREL_HI20,
    R_RISCV_PCREL_LO12_I,
    R_RISCV_PCREL_LO12_S,
    R_RISCV_HI20,
    R_RISCV_LO12_I,
    R_RISCV_LO12_S,
}

SUPPORTED_DATA_RELOCS = {
    R_RISCV_HI20,
    R_RISCV_LO12_I,
    R_RISCV_LO12_S,
    R_RISCV_PCREL_HI20,
    R_RISCV_PCREL_LO12_I,
    R_RISCV_PCREL_LO12_S,
}

SHF_WRITE = 0x1
SHF_ALLOC = 0x2
SHF_STRINGS = 0x20
SHT_NOBITS = 8
MAX_RO_BYTES = 256

NOP_WORD = 0x00000013
RET_WORD = 0x00008067


def enc_call_ext(sym_id: int) -> int:
    """Custom-0 32-bit encoding for OP_CALL_EXT carrying 20-bit sym_id (rd=1, opc=0x0B)."""
    return (((int(sym_id) & 0xFFFFF) << 12) | (1 << 7) | 0x0B) & 0xFFFFFFFF


def dec_call_ext_sym(w: int) -> int:
    return (int(w) >> 12) & 0xFFFFF


def enc_data_sym(rd: int, sym_id: int) -> int:
    """Custom-1 32-bit encoding for OP_DATA_SYM loading symbolic &sym + addend_hi into rd (opc=0x2B)."""
    rd_i = int(rd) & 0x1F
    if rd_i == 0:
        raise ValueError("OP_DATA_SYM rd must be non-zero")
    return (((int(sym_id) & 0xFFFFF) << 12) | (rd_i << 7) | 0x2B) & 0xFFFFFFFF


def dec_data_sym_id(w: int) -> int:
    return (int(w) >> 12) & 0xFFFFF


def _rewrite_i_imm(w: int, imm12: int) -> int:
    return ((int(w) & 0x000FFFFF) | ((int(imm12) & 0xFFF) << 20)) & 0xFFFFFFFF


def _rewrite_s_imm(w: int, imm12: int) -> int:
    im = int(imm12) & 0xFFF
    return ((int(w) & 0x01FFF07F) | (((im >> 5) & 0x7F) << 25) | ((im & 0x1F) << 7)) & 0xFFFFFFFF


def _insn_def_rd(w: int) -> int:
    opc = int(w) & 0x7F
    if opc in (0x37, 0x17, 0x13, 0x33, 0x03, 0x6F, 0x67, 0x2B):
        return (int(w) >> 7) & 0x1F
    if opc == 0x0B:
        # OP_CALL_EXT clobbers all RV32I ilp32 caller-saved regs (handled separately)
        return -1
    return 0


def _reaching_defs_cfg(words: Sequence[int]) -> Optional[List[Optional[List[frozenset[int]]]]]:
    """Compute exact iterative CFG reaching-def slot sets for x0..x31 across forward AND backward branches.

    Uses entry sentinel {-1} so any path from entry bypassing a HI20/PCREL_HI20 definition
    introduces -1 into the reaching-def set, enforcing strict dominance.

    Returns None only if indirect JALR (non-RET), un-lifted internal JAL (rd!=0), or misaligned
    branch/jump immediate prevents exact static CFG construction.
    """
    n = len(words)
    if n == 0:
        return []
    _CALLER_SAVED = (1, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31)

    succs: List[List[int]] = [[] for _ in range(n)]
    for i in range(n):
        w = int(words[i]) & 0xFFFFFFFF
        opc = w & 0x7F
        if w == RET_WORD:
            continue
        if opc == 0x67:  # non-ret indirect JALR
            return None
        if opc == 0x63:  # B-type (forward or backward)
            imm = _dec_b_imm(w)
            if (imm & 3) != 0:
                return None
            tgt = i + (imm // 4)
            if 0 <= tgt < n:
                succs[i].append(tgt)
            if i + 1 < n and tgt != i + 1:
                succs[i].append(i + 1)
            continue
        if opc == 0x6F:
            rd_j = (w >> 7) & 0x1F
            if rd_j != 0:  # un-lifted internal JAL with rd != 0
                return None
            imm = _dec_j_imm(w)
            if (imm & 3) != 0:
                return None
            tgt = i + (imm // 4)
            if 0 <= tgt < n:
                succs[i].append(tgt)
            continue
        if i + 1 < n:
            succs[i].append(i + 1)

    in_sets: List[Optional[List[set[int]]]] = [None] * n
    in_sets[0] = [{-1} for _ in range(32)]
    q: deque[int] = deque([0])
    in_q: set[int] = {0}

    while q:
        i = q.popleft()
        in_q.discard(i)
        st = in_sets[i]
        if st is None:
            continue
        w = int(words[i]) & 0xFFFFFFFF
        if w == RET_WORD:
            continue
        out_st = [set(s) for s in st]
        rd = _insn_def_rd(w)
        if rd == -1:  # OP_CALL_EXT clobbers caller-saved regs
            for cr in _CALLER_SAVED:
                out_st[cr] = {i}
        elif rd > 0:
            out_st[rd] = {i}
        for dst in succs[i]:
            cur = in_sets[dst]
            if cur is None:
                in_sets[dst] = [set(s) for s in out_st]
                if dst not in in_q:
                    q.append(dst)
                    in_q.add(dst)
            else:
                changed = False
                for r in range(1, 32):
                    if not out_st[r].issubset(cur[r]):
                        cur[r].update(out_st[r])
                        changed = True
                if changed and dst not in in_q:
                    q.append(dst)
                    in_q.add(dst)

    return [([frozenset(s) for s in st] if st is not None else None) for st in in_sets]


def _reaching_defs_fwd_dag(words: Sequence[int]) -> Optional[List[Optional[List[frozenset[int]]]]]:
    """Backwards-compatible alias delegating to exact iterative CFG reaching-def dominator analysis."""
    return _reaching_defs_cfg(words)


def _linear_bb_unique_def(words: Sequence[int], hi_slot: int, lo_slot: int, rd_hi: int) -> bool:
    """Fallback strict check for functions with loops outside [hi_slot, lo_slot]."""
    if not (0 <= hi_slot < lo_slot < len(words)):
        return False
    # Reject if any branch/jump lies between hi_slot and lo_slot (inclusive of targets)
    for k in range(hi_slot + 1, lo_slot):
        wk = int(words[k]) & 0xFFFFFFFF
        opc = wk & 0x7F
        if opc in (0x63, 0x6F, 0x67):
            return False
        rd = _insn_def_rd(wk)
        if rd == rd_hi:
            return False
        if rd == -1 and rd_hi in (1, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31):
            return False
    # Also ensure no external branch targets strictly into (hi_slot, lo_slot]
    for k, wk_raw in enumerate(words):
        wk = int(wk_raw) & 0xFFFFFFFF
        opc = wk & 0x7F
        if opc == 0x63:
            tgt = k + (_dec_b_imm(wk) // 4)
            if hi_slot < tgt <= lo_slot:
                return False
        elif opc == 0x6F and ((wk >> 7) & 0x1F) == 0:
            tgt = k + (_dec_j_imm(wk) // 4)
            if hi_slot < tgt <= lo_slot:
                return False
    return True


@dataclass
class RelocEntry:
    offset_bytes: int
    slot: int
    rtype: int
    rname: str
    sym_name: str
    addend: int
    sym_shndx: object = None
    sym_value: int = 0
    sym_sec_name: str = ""
    sym_is_ro: bool = False
    sym_ro_bytes: bytes = b""
    sym_sec_size: int = 0


@dataclass
class ElfFuncReloc:
    name: str
    section: str
    shndx: int
    vaddr: int
    size: int
    words: List[int]
    relocs_by_slot: Dict[int, List[RelocEntry]] = field(default_factory=dict)
    rel_off: int = 0
    raw_bytes: bytes = b""
    slot_byte_offsets: List[int] = field(default_factory=list)
    byte_off_to_slot: Dict[int, int] = field(default_factory=dict)
    n_rvc_expanded: int = 0
    rvc_error: Optional[str] = None
    ext_jump_targets: Dict[int, int] = field(default_factory=dict)


def _sext(val: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (val - (1 << bits)) if (val & sign) else val


def _dec_b_imm(w: int) -> int:
    u = (((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3F) << 5) | (((w >> 8) & 0xF) << 1)
    return _sext(u, 13)


def _dec_j_imm(w: int) -> int:
    u = (((w >> 31) & 1) << 20) | (w & 0x000FF000) | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3FF) << 1)
    return _sext(u, 21)


def parse_elf_functions_with_relocs(elf_or_obj_path: Path | str) -> Dict[str, ElfFuncReloc]:
    """Parse all STT_FUNC symbols and attach exact per-slot .rela.* relocations."""
    p = Path(elf_or_obj_path)
    out: Dict[str, ElfFuncReloc] = {}
    with p.open("rb") as f:
        ef = ELFFile(f)
        if ef.elfclass != 32 or not ef.little_endian or ef.header["e_machine"] != "EM_RISCV":
            raise ValueError(f"Expected 32-bit LE RISC-V ELF/obj: {p}")

        sec_info: Dict[int, Tuple[str, bool, bool, int, bytes]] = {}
        for s_idx, sec in enumerate(ef.iter_sections()):
            s_flags = int(sec["sh_flags"])
            s_type = sec["sh_type"]
            s_size = int(sec["sh_size"])
            is_ro = bool((s_flags & SHF_ALLOC) and not (s_flags & SHF_WRITE) and s_type != "SHT_NOBITS" and s_type != SHT_NOBITS)
            is_strings = bool(s_flags & SHF_STRINGS)
            s_data = sec.data() if (is_ro and s_size > 0) else b""
            sec_info[s_idx] = (sec.name or "", is_ro, is_strings, s_size, s_data)

        sec_relocs: Dict[int, List[RelocEntry]] = {}
        for sec in ef.iter_sections():
            if not isinstance(sec, RelocationSection):
                continue
            target_idx = int(sec["sh_info"])
            symtab = ef.get_section(int(sec["sh_link"]))
            if not isinstance(symtab, SymbolTableSection):
                continue
            rlist: List[RelocEntry] = sec_relocs.setdefault(target_idx, [])
            for rel in sec.iter_relocations():
                rt = int(rel["r_info_type"])
                if rt in METADATA_RELOCS:
                    continue
                off = int(rel["r_offset"])
                sym = symtab.get_symbol(int(rel["r_info_sym"]))
                sname = sym.name or ""
                shndx_s = sym["st_shndx"]
                sval = int(sym["st_value"])
                sym_size = int(sym["st_size"])
                add = int(rel["r_addend"]) if "r_addend" in rel.entry else 0
                s_sec_name, s_is_ro, s_sec_size, ro_bytes = "", False, 0, b""
                if isinstance(shndx_s, int) and shndx_s in sec_info:
                    s_sec_name, s_is_ro, s_is_strings, s_sec_size, s_data = sec_info[shndx_s]
                    if s_is_ro and s_data and rt in (R_RISCV_HI20, R_RISCV_PCREL_HI20):
                        so_off = sval + add
                        if 0 <= so_off < len(s_data):
                            cap_end = min(len(s_data), so_off + MAX_RO_BYTES)
                            if s_is_strings:
                                # Case A: SHF_STRINGS (.rodata.str*) -> read strictly up to & including NUL
                                nul = s_data.find(b"\x00", so_off, cap_end)
                                ro_bytes = s_data[so_off : (nul + 1)] if nul != -1 else s_data[so_off:cap_end]
                            elif sym_size > 0:
                                # Case B: named symbol with st_size > 0 -> read strictly object-scoped bytes
                                rem = (sym_size - add) if (0 <= add < sym_size) else sym_size
                                ro_bytes = s_data[so_off : min(len(s_data), so_off + min(rem, MAX_RO_BYTES))]
                            else:
                                # Case C: section anchor with st_size == 0 (e.g. .LANCHOR0)
                                ro_bytes = s_data[so_off:cap_end]
                rlist.append(RelocEntry(
                    offset_bytes=off,
                    slot=off // 4,
                    rtype=rt,
                    rname=RELOC_NAMES.get(rt, f"R_RISCV_{rt}"),
                    sym_name=sname,
                    addend=add,
                    sym_shndx=shndx_s,
                    sym_value=sval,
                    sym_sec_name=s_sec_name,
                    sym_is_ro=s_is_ro,
                    sym_ro_bytes=ro_bytes,
                    sym_sec_size=s_sec_size,
                ))

        for sec in ef.iter_sections():
            if not isinstance(sec, SymbolTableSection):
                continue
            for sym in sec.iter_symbols():
                if sym["st_info"]["type"] != "STT_FUNC":
                    continue
                name = sym.name
                shndx = sym["st_shndx"]
                if not name or not isinstance(shndx, int):
                    continue
                target_sec = ef.get_section(shndx)
                if not (int(target_sec["sh_flags"]) & 0x4):  # SHF_EXECINSTR
                    continue
                sv = int(sym["st_value"])
                ssz = int(sym["st_size"])
                if ssz <= 0 or (ssz % 2) != 0:
                    continue
                sec_addr = int(target_sec["sh_addr"])
                rel_off = sv - sec_addr if sec_addr > 0 else sv
                sec_data = target_sec.data()
                if rel_off < 0 or rel_off + ssz > len(sec_data):
                    continue
                fn_raw = bytes(sec_data[rel_off : rel_off + ssz])
                rmap_by_byte: Dict[int, List[RelocEntry]] = {}
                for re_ent in sec_relocs.get(shndx, ()):
                    if rel_off <= re_ent.offset_bytes < rel_off + ssz:
                        boff = re_ent.offset_bytes - rel_off
                        rmap_by_byte.setdefault(boff, []).append(RelocEntry(
                            offset_bytes=boff,
                            slot=boff // 4,
                            rtype=re_ent.rtype,
                            rname=re_ent.rname,
                            sym_name=re_ent.sym_name,
                            addend=re_ent.addend,
                            sym_shndx=re_ent.sym_shndx,
                            sym_value=re_ent.sym_value,
                            sym_sec_name=re_ent.sym_sec_name,
                            sym_is_ro=re_ent.sym_is_ro,
                            sym_ro_bytes=re_ent.sym_ro_bytes,
                            sym_sec_size=re_ent.sym_sec_size,
                        ))
                from v1_elf_patcher.rvc_expand import expand_rvc_stream
                exp = expand_rvc_stream(fn_raw, relocs_by_byte_off=rmap_by_byte, fn_vaddr=sv)
                if exp["ok"]:
                    words = list(exp["words"])  # type: ignore[arg-type]
                    rmap = dict(exp["relocs_by_slot"])  # type: ignore[arg-type]
                    rvc_err = None
                else:
                    words = []
                    rmap = {}
                    rvc_err = str(exp["error"] or "rvc_reserved")
                out[name] = ElfFuncReloc(
                    name=name,
                    section=target_sec.name,
                    shndx=shndx,
                    vaddr=sv,
                    size=ssz,
                    words=words,
                    relocs_by_slot=rmap,
                    rel_off=rel_off,
                    raw_bytes=fn_raw,
                    slot_byte_offsets=list(exp["slot_byte_offsets"]),  # type: ignore[arg-type]
                    byte_off_to_slot=dict(exp["byte_off_to_slot"]),  # type: ignore[arg-type]
                    n_rvc_expanded=int(exp["n_rvc_expanded"]),
                    rvc_error=rvc_err,
                    ext_jump_targets=dict(exp["ext_jump_targets"]),  # type: ignore[arg-type]
                )
    return out


def classify_func_relocs(fn: ElfFuncReloc) -> Dict[str, object]:
    """Classify all relocations attached to a function; flags any unhandled data/addr reloc."""
    n = len(fn.words)
    call_slots: List[int] = []
    call_syms: List[str] = []
    branch_slots: List[int] = []
    jal_slots: List[int] = []
    unhandled: List[Tuple[int, str, str]] = []
    has_data_reloc = False
    has_call_reloc = False

    for sl in sorted(fn.relocs_by_slot):
        for r in fn.relocs_by_slot[sl]:
            if r.rtype in CALL_RELOCS:
                has_call_reloc = True
                call_slots.append(sl)
                call_syms.append(r.sym_name or f"<sym_{sl}>")
            elif r.rtype == R_RISCV_BRANCH:
                branch_slots.append(sl)
                w = fn.words[sl] if sl < n else 0
                imm = _dec_b_imm(w)
                tgt = sl + (imm // 4)
                if tgt < 0 or tgt > n:
                    unhandled.append((sl, r.rname, f"oob_branch_tgt_{tgt}"))
            elif r.rtype == R_RISCV_JAL:
                jal_slots.append(sl)
                w = fn.words[sl] if sl < n else 0
                rd = (w >> 7) & 0x1F
                if rd == 0:
                    imm = _dec_j_imm(w)
                    tgt = sl + (imm // 4)
                    if tgt < 0 or tgt > n:
                        # Tail-call JAL x0 to external symbol
                        has_call_reloc = True
                        call_slots.append(sl)
                        call_syms.append(r.sym_name or f"<tail_{sl}>")
                elif rd == 1:
                    has_call_reloc = True
                    call_slots.append(sl)
                    call_syms.append(r.sym_name or f"<jal_{sl}>")
                else:
                    unhandled.append((sl, r.rname, r.sym_name))
            elif r.rtype in DATA_ADDR_RELOCS:
                has_data_reloc = True
                unhandled.append((sl, r.rname, r.sym_name))
            else:
                unhandled.append((sl, r.rname, r.sym_name))

    return {
        "n_reloc_slots": len(fn.relocs_by_slot),
        "has_call_reloc": has_call_reloc,
        "has_data_reloc": has_data_reloc,
        "has_unhandled_reloc": bool(unhandled),
        "call_slots": call_slots,
        "call_syms": call_syms,
        "branch_slots": branch_slots,
        "jal_slots": jal_slots,
        "unhandled": unhandled,
        "is_reloc_free": (not has_call_reloc and not has_data_reloc and not unhandled),
    }


def lift_function_words(
    words: Sequence[int],
    relocs_by_slot: Dict[int, List[RelocEntry]],
    sym_registry: Dict[str, int],
    strip_trailing_ret: bool = True,
    sym_addrs: Optional[Dict[int, str]] = None,
    fn_vaddr: int = 0,
    allow_calls: bool = True,
    allow_data_syms: bool = False,
    data_sym_registry: Optional[Dict[Tuple[str, int], int]] = None,
    data_sym_meta: Optional[Dict[int, Dict[str, object]]] = None,
    fn_shndx: Optional[int] = None,
    fn_rel_off: int = 0,
    byte_off_to_slot: Optional[Dict[int, int]] = None,
    ext_jump_targets: Optional[Dict[int, int]] = None,
) -> Tuple[Optional[List[int]], Optional[str]]:
    """Lift raw RV32IM words + .rela.* relocations into clean words (OP_CALL_EXT + optional OP_DATA_SYM).

    Hard Guard:
      - When allow_data_syms=False (default), ANY data reloc returns (None, "unhandled_data_reloc").
      - When allow_data_syms=True, strictly enforces:
          * Unique forward-DAG reaching HI20/PCREL_HI20 definition for every LO12_I/S consumer
          * Signed 12-bit delta = addend_lo - addend_hi in [-2048, 2047]
          * No orphan HI20/PCREL_HI20, no GOT/TLS/R_RISCV_32
          * Cross-version consistency of is_ro & concrete .rodata bytes
    """
    n = len(words)
    out = [int(w) & 0xFFFFFFFF for w in words]
    consumed: set[int] = set()

    def _reg_sym(name: str) -> int:
        if name not in sym_registry:
            sym_registry[name] = len(sym_registry) + 1
        return sym_registry[name]

    dsym_reg = data_sym_registry if data_sym_registry is not None else {}
    dsym_meta = data_sym_meta if data_sym_meta is not None else {}

    def _reg_data_sym(r_hi: RelocEntry) -> Tuple[Optional[int], Optional[str]]:
        sec_label = r_hi.sym_sec_name or f"shndx{r_hi.sym_shndx}"
        sym_key = f"{sec_label}:{r_hi.sym_name}" if r_hi.sym_name else f"{sec_label}:0x{r_hi.sym_value:x}"
        reg_key = (sym_key, int(r_hi.addend))
        if reg_key not in dsym_reg:
            sid = len(dsym_reg) + 1
            dsym_reg[reg_key] = sid
            ro_hex = r_hi.sym_ro_bytes.hex() if (r_hi.sym_is_ro and r_hi.sym_ro_bytes) else ""
            dsym_meta[sid] = {
                "sym_id": sid,
                "name": sym_key,
                "sec": sec_label,
                "addend": int(r_hi.addend),
                "is_ro": bool(r_hi.sym_is_ro),
                "ro_bytes": ro_hex,
                "size": max(len(r_hi.sym_ro_bytes), 64),
            }
            return sid, None
        sid = dsym_reg[reg_key]
        prev = dsym_meta.get(sid)
        if prev is not None:
            cur_ro = bool(r_hi.sym_is_ro)
            cur_hex = r_hi.sym_ro_bytes.hex() if (cur_ro and r_hi.sym_ro_bytes) else ""
            if bool(prev["is_ro"]) != cur_ro or str(prev["ro_bytes"]) != cur_hex:
                return None, "rodata_table_changed"
        return sid, None

    # Check linked 1-insn direct calls (jal ra, <callee> or jal x0, <external>) when sym_addrs provided
    if sym_addrs is not None and not relocs_by_slot:
        for i in range(n):
            w = out[i]
            if (w & 0x7F) == 0x6F:
                rd = (w >> 7) & 0x1F
                if ext_jump_targets and i in ext_jump_targets:
                    tgt_addr = ext_jump_targets[i] & 0xFFFFFFFF
                    is_external = True
                else:
                    tgt_addr = (fn_vaddr + i * 4 + _dec_j_imm(w)) & 0xFFFFFFFF
                    is_external = not (fn_vaddr <= tgt_addr < fn_vaddr + n * 4)
                if rd == 1 and tgt_addr in sym_addrs:
                    if not allow_calls:
                        return None, "call_reloc_disallowed"
                    out[i] = enc_call_ext(_reg_sym(sym_addrs[tgt_addr]))
                elif rd == 0 and tgt_addr in sym_addrs and is_external:
                    if not allow_calls:
                        return None, "call_reloc_disallowed"
                    out[i] = enc_call_ext(_reg_sym(sym_addrs[tgt_addr]))

    # Pass 1: Lift calls, branches, JALs; collect data reloc slots for Pass 2
    hi20_slots: Dict[int, RelocEntry] = {}
    lo12_slots: List[Tuple[int, RelocEntry]] = []
    for i in sorted(relocs_by_slot):
        if i in consumed or i >= n:
            continue
        for r in relocs_by_slot[i]:
            if r.rtype in DATA_ADDR_RELOCS:
                if not allow_data_syms:
                    return None, "unhandled_data_reloc"
                if r.rtype not in SUPPORTED_DATA_RELOCS:
                    return None, "unhandled_got_tls_reloc"
                if r.rtype in (R_RISCV_HI20, R_RISCV_PCREL_HI20):
                    if i in hi20_slots:
                        return None, "ambiguous_hi20_multi_reloc"
                    hi20_slots[i] = r
                else:
                    lo12_slots.append((i, r))
                continue
            if r.rtype in CALL_RELOCS:
                if not allow_calls:
                    return None, "call_reloc_disallowed"
                if i + 1 >= n:
                    return None, "truncated_call_pair"
                w0, w1 = out[i], out[i + 1]
                opc0, rd0 = w0 & 0x7F, (w0 >> 7) & 0x1F
                opc1, rd1, rs1_1 = w1 & 0x7F, (w1 >> 7) & 0x1F, (w1 >> 15) & 0x1F
                if opc0 != 0x17 or opc1 != 0x67:
                    return None, "malformed_call_pair"
                sym_name = r.sym_name or f"ext_{r.slot}"
                sid = _reg_sym(sym_name)
                if rd0 == 1 and rd1 == 1 and rs1_1 == 1:
                    out[i] = enc_call_ext(sid)
                    out[i + 1] = NOP_WORD
                    consumed.add(i + 1)
                elif rd0 in (6, 5, 28, 29, 30, 31) and rd1 == 0 and rs1_1 == rd0:
                    out[i] = enc_call_ext(sid)
                    out[i + 1] = RET_WORD
                    consumed.add(i + 1)
                else:
                    return None, "malformed_call_regs"
            elif r.rtype in (R_RISCV_BRANCH, R_RISCV_RVC_BRANCH):
                imm = _dec_b_imm(out[i])
                tgt = i + (imm // 4)
                if tgt < 0 or tgt > n:
                    return None, "oob_branch_reloc"
            elif r.rtype in (R_RISCV_JAL, R_RISCV_RVC_JUMP):
                w = out[i]
                rd = (w >> 7) & 0x1F
                imm = _dec_j_imm(w)
                tgt = i + (imm // 4)
                is_ext = (ext_jump_targets is not None and i in ext_jump_targets) or (tgt < 0 or tgt > n)
                if rd == 1:
                    if not allow_calls:
                        return None, "call_reloc_disallowed"
                    sym_name = r.sym_name or f"ext_jal_{i}"
                    out[i] = enc_call_ext(_reg_sym(sym_name))
                elif rd == 0 and is_ext:
                    if not allow_calls:
                        return None, "call_reloc_disallowed"
                    sym_name = r.sym_name or f"ext_tail_{i}"
                    out[i] = enc_call_ext(_reg_sym(sym_name))
                elif rd != 0:
                    return None, "unhandled_jal_rd"
            else:
                return None, f"unhandled_reloc_{r.rname}"

    # Pass 2: Sound HI20/PCREL_HI20 + LO12_I/S pairing & lifting to OP_DATA_SYM
    if hi20_slots or lo12_slots:
        if not lo12_slots:
            return None, "orphan_hi20_reloc"
        rdefs = _reaching_defs_fwd_dag(out)
        used_hi: set[int] = set()
        # Validate every HI20 slot is a clean LUI/AUIPC with rd != 0
        for hi_sl, r_hi in hi20_slots.items():
            wh = out[hi_sl]
            opc_h, rd_h = wh & 0x7F, (wh >> 7) & 0x1F
            if rd_h == 0:
                return None, "malformed_hi20_rd0"
            if r_hi.rtype == R_RISCV_HI20 and opc_h != 0x37:
                return None, "malformed_hi20_opc"
            if r_hi.rtype == R_RISCV_PCREL_HI20 and opc_h != 0x17:
                return None, "malformed_pcrel_hi20_opc"

        for lo_sl, r_lo in lo12_slots:
            if lo_sl in consumed:
                return None, "ambiguous_lo12_in_call"
            wl = out[lo_sl]
            opc_l = wl & 0x7F
            rs1_l = (wl >> 15) & 0x1F
            is_lo_i = r_lo.rtype in (R_RISCV_LO12_I, R_RISCV_PCREL_LO12_I)
            if is_lo_i:
                if opc_l not in (0x13, 0x03):
                    return None, "unhandled_lo12_insn"
                if opc_l == 0x13 and ((wl >> 12) & 7) != 0:
                    return None, "unhandled_lo12_insn"
            else:
                if opc_l != 0x23:
                    return None, "unhandled_lo12_insn"

            if r_lo.rtype in (R_RISCV_PCREL_LO12_I, R_RISCV_PCREL_LO12_S):
                # Soundness Guard #1: resolve PCREL_LO12 target label -> unique reaching PCREL_HI20 AUIPC
                if fn_shndx is not None and r_lo.sym_shndx != fn_shndx:
                    return None, "ambiguous_pcrel_lo12"
                lbl_rel = (int(r_lo.sym_value) + int(r_lo.addend)) - int(fn_rel_off)
                if byte_off_to_slot is not None:
                    if lbl_rel not in byte_off_to_slot:
                        return None, "ambiguous_pcrel_lo12"
                    hi_sl = byte_off_to_slot[lbl_rel]
                else:
                    if lbl_rel < 0 or (lbl_rel % 4) != 0:
                        return None, "ambiguous_pcrel_lo12"
                    hi_sl = lbl_rel // 4
                if hi_sl not in hi20_slots:
                    return None, "ambiguous_pcrel_lo12"
                r_hi = hi20_slots[hi_sl]
                if r_hi.rtype != R_RISCV_PCREL_HI20:
                    return None, "ambiguous_pcrel_lo12"
                rd_h = (out[hi_sl] >> 7) & 0x1F
                if rs1_l != rd_h:
                    return None, "ambiguous_pcrel_lo12"
                if rdefs is not None:
                    if rdefs[lo_sl] is None or rdefs[lo_sl][rs1_l] != frozenset({hi_sl}):
                        return None, "ambiguous_pcrel_lo12"
                elif not _linear_bb_unique_def(out, hi_sl, lo_sl, rd_h):
                    return None, "ambiguous_pcrel_lo12"
                delta = 0
            else:
                # R_RISCV_LO12_I / R_RISCV_LO12_S paired with R_RISCV_HI20
                if rdefs is not None:
                    if rdefs[lo_sl] is None:
                        return None, "ambiguous_hi20_lo12"
                    defs_here = rdefs[lo_sl][rs1_l]
                    if len(defs_here) != 1:
                        return None, "ambiguous_hi20_lo12"
                    hi_sl = next(iter(defs_here))
                else:
                    # Strict fallback when indirect JALR prevents CFG construction: single candidate HI20 in linear BB
                    cands_hi = [h for h, rh in hi20_slots.items() if rh.rtype == R_RISCV_HI20 and ((out[h] >> 7) & 0x1F) == rs1_l and _linear_bb_unique_def(out, h, lo_sl, rs1_l)]
                    if len(cands_hi) != 1:
                        return None, "ambiguous_hi20_lo12"
                    hi_sl = cands_hi[0]
                if hi_sl not in hi20_slots:
                    return None, "ambiguous_hi20_lo12"
                r_hi = hi20_slots[hi_sl]
                if r_hi.rtype != R_RISCV_HI20:
                    return None, "ambiguous_hi20_lo12"
                if r_hi.sym_shndx != r_lo.sym_shndx or r_hi.sym_name != r_lo.sym_name:
                    return None, "ambiguous_hi20_lo12"
                delta = int(r_lo.addend) - int(r_hi.addend)
                if delta < -2048 or delta > 2047:
                    return None, "hi20_lo12_delta_overflow"

            used_hi.add(hi_sl)
            out[lo_sl] = _rewrite_i_imm(wl, delta) if is_lo_i else _rewrite_s_imm(wl, delta)

        # Reject orphan HI20/PCREL_HI20 with zero LO12 consumers
        if len(used_hi) != len(hi20_slots):
            return None, "orphan_hi20_reloc"

        for hi_sl in sorted(used_hi):
            r_hi = hi20_slots[hi_sl]
            rd_h = (out[hi_sl] >> 7) & 0x1F
            sid, d_err = _reg_data_sym(r_hi)
            if d_err is not None or sid is None:
                return None, d_err or "data_sym_reg_error"
            out[hi_sl] = enc_data_sym(rd_h, sid)

    if strip_trailing_ret and out and out[-1] == RET_WORD:
        # Careful: do NOT strip RET if it is the 2nd word of a tail-call pair when caller wants full pair
        # Wait: for tail call `[CALL_EXT, RET]`, trailing RET is fine to keep OR strip since CALL_EXT is the last real op!
        # Keep trailing RET ONLY if preceded by CALL_EXT (so elf_splicer knows it's a tail call), else strip!
        if not (len(out) >= 2 and (out[-2] & 0x7F) == 0x0B and ((out[-2] >> 7) & 0x1F) == 1):
            out.pop()
    if not out:
        return None, "empty_after_strip"
    return out, None


def enc_cont_loop(loop_id: int) -> int:
    """Custom-2 32-bit encoding for OP_CONT_LOOP(loop_id > 0) (opc=0x5B, rd=0)."""
    lid = int(loop_id) & 0xFFFFF
    if lid <= 0:
        raise ValueError("OP_CONT_LOOP loop_id must be >= 1")
    return ((lid << 12) | 0x5B) & 0xFFFFFFFF


def _enc_b_reloc(imm_bytes: int, rs2: int, rs1: int, f3: int) -> int:
    im = int(imm_bytes) & 0x1FFE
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


def _enc_jal_reloc(imm_bytes: int, rd: int = 0) -> int:
    im = int(imm_bytes) & 0x1FFFFF
    return (
        (((im >> 20) & 1) << 31)
        | (((im >> 1) & 0x3FF) << 21)
        | (((im >> 11) & 1) << 20)
        | (((im >> 12) & 0xFF) << 12)
        | ((rd & 0x1F) << 7)
        | 0x6F
    ) & 0xFFFFFFFF


def analyze_cfg_scc(words: Sequence[int]) -> Dict[str, object]:
    """Build exact intra-function CFG and run iterative Tarjan SCC from slot 0.

    Distinguishes true CFG cycles (non-trivial SCCs: size >= 2 or self-loop) from
    acyclic backward jumps (e.g. cold-block epilogue jumps with target < pc and NO cycle).
    """
    n = len(words)
    if n <= 0:
        return {
            "ok": False, "error": "empty_func", "succs": [], "has_ext_exit": [],
            "reachable": set(), "loop_nodes": set(), "sccs_nontrivial": [],
            "has_backward_edge": False,
        }
    ws = [int(w) & 0xFFFFFFFF for w in words]

    succs: List[List[int]] = [[] for _ in range(n)]
    has_ext_exit: List[bool] = [False] * n
    has_backward_edge = False
    for i, w in enumerate(ws):
        opc = w & 0x7F
        if w == RET_WORD:
            continue
        if opc == 0x67:
            return {
                "ok": False, "error": "indirect_jalr", "succs": [], "has_ext_exit": [],
                "reachable": set(), "loop_nodes": set(), "sccs_nontrivial": [],
                "has_backward_edge": has_backward_edge,
            }
        if opc == 0x63:
            imm = _dec_b_imm(w)
            if (imm & 3) != 0:
                return {
                    "ok": False, "error": "bad_branch_imm", "succs": [], "has_ext_exit": [],
                    "reachable": set(), "loop_nodes": set(), "sccs_nontrivial": [],
                    "has_backward_edge": has_backward_edge,
                }
            tgt = i + (imm // 4)
            if imm <= 0:
                has_backward_edge = True
            if tgt < 0 or tgt > n:
                return {
                    "ok": False, "error": "oob_branch_or_jal", "succs": [], "has_ext_exit": [],
                    "reachable": set(), "loop_nodes": set(), "sccs_nontrivial": [],
                    "has_backward_edge": has_backward_edge,
                }
            if tgt < n:
                succs[i].append(tgt)
            else:
                has_ext_exit[i] = True
            if i + 1 < n and tgt != i + 1:
                succs[i].append(i + 1)
            continue
        if opc == 0x6F:
            rd_j = (w >> 7) & 0x1F
            if rd_j != 0:
                return {
                    "ok": False, "error": "unhandled_jal_rd", "succs": [], "has_ext_exit": [],
                    "reachable": set(), "loop_nodes": set(), "sccs_nontrivial": [],
                    "has_backward_edge": has_backward_edge,
                }
            imm = _dec_j_imm(w)
            if (imm & 3) != 0:
                return {
                    "ok": False, "error": "bad_jal_imm", "succs": [], "has_ext_exit": [],
                    "reachable": set(), "loop_nodes": set(), "sccs_nontrivial": [],
                    "has_backward_edge": has_backward_edge,
                }
            tgt = i + (imm // 4)
            if imm <= 0:
                has_backward_edge = True
            if tgt < 0 or tgt > n:
                return {
                    "ok": False, "error": "oob_branch_or_jal", "succs": [], "has_ext_exit": [],
                    "reachable": set(), "loop_nodes": set(), "sccs_nontrivial": [],
                    "has_backward_edge": has_backward_edge,
                }
            if tgt < n:
                succs[i].append(tgt)
            else:
                has_ext_exit[i] = True
            continue
        if i + 1 < n:
            succs[i].append(i + 1)

    # Iterative Tarjan SCC starting from slot 0
    index_ctr = [0]
    indices: Dict[int, int] = {}
    lowlink: Dict[int, int] = {}
    on_stack: set[int] = set()
    stack: List[int] = []
    loop_nodes: set[int] = set()
    sccs_nontrivial: List[List[int]] = []

    call_stk: List[Tuple[int, int]] = [(0, 0)]
    indices[0] = lowlink[0] = index_ctr[0]
    index_ctr[0] += 1
    stack.append(0)
    on_stack.add(0)
    while call_stk:
        v, ei = call_stk[-1]
        if ei < len(succs[v]):
            call_stk[-1] = (v, ei + 1)
            w_n = succs[v][ei]
            if w_n not in indices:
                indices[w_n] = lowlink[w_n] = index_ctr[0]
                index_ctr[0] += 1
                stack.append(w_n)
                on_stack.add(w_n)
                call_stk.append((w_n, 0))
            elif w_n in on_stack:
                lowlink[v] = min(lowlink[v], indices[w_n])
        else:
            call_stk.pop()
            if call_stk:
                parent = call_stk[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[v])
            if lowlink[v] == indices[v]:
                scc: List[int] = []
                while True:
                    x = stack.pop()
                    on_stack.discard(x)
                    scc.append(x)
                    if x == v:
                        break
                if len(scc) >= 2 or (len(scc) == 1 and scc[0] in succs[scc[0]]):
                    sccs_nontrivial.append(sorted(scc))
                    loop_nodes.update(scc)

    return {
        "ok": True,
        "error": None,
        "succs": succs,
        "has_ext_exit": has_ext_exit,
        "reachable": set(indices.keys()),
        "loop_nodes": loop_nodes,
        "sccs_nontrivial": sccs_nontrivial,
        "has_backward_edge": has_backward_edge,
    }


def lift_acyclic_dag_topo(
    words: Sequence[int],
    max_len: int = 64,
    strip_trailing_ret: bool = False,
) -> Tuple[Optional[List[int]], Optional[str]]:
    """Lift ANY cycle-free RV32IM function (including backward-branch acyclic epilogue jumps!) into a forward DAG.

    Uses exact Tarjan SCC (`analyze_cfg_scc`) + Kahn topological ordering with `jal_bridge` fixups
    for non-adjacent fallthroughs. Returns (lifted_words, err_reason).
    """
    import sys as _sys
    _root = str(Path(__file__).resolve().parent.parent)
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from micro_ladder.rung36.codec import is_v25_dag_ok

    n = len(words)
    ws = [int(w) & 0xFFFFFFFF for w in words]
    if n <= 0:
        return None, "empty_func"

    cfg = analyze_cfg_scc(ws)
    if not cfg["ok"]:
        return None, str(cfg["error"])
    if cfg["loop_nodes"]:
        return None, "has_loop"

    has_bwd = bool(cfg["has_backward_edge"])
    reachable: set[int] = cfg["reachable"]  # type: ignore[assignment]
    succs: List[List[int]] = cfg["succs"]  # type: ignore[assignment]
    has_ext_exit: List[bool] = cfg["has_ext_exit"]  # type: ignore[assignment]

    # Fast path: already strictly forward, no backward edges, fits in max_len
    if not has_bwd and n <= max_len:
        cand = ws[:-1] if (strip_trailing_ret and len(ws) > 1 and ws[-1] == RET_WORD and not any(has_ext_exit)) else ws
        if cand and is_v25_dag_ok(cand, max_len=max_len, allow_calls=True, allow_jal_fwd=True, allow_data_sym=True):
            return list(cand), None

    # Reject raw un-lifted AUIPC before topological reordering (PC changes invalidate raw imm20)
    if any((ws[u] & 0x7F) == 0x17 for u in reachable):
        return None, "auipc_cannot_reorder"

    # Kahn topological sort over reachable nodes (tie-break by original slot ascending)
    import heapq
    indeg: Dict[int, int] = {u: 0 for u in reachable}
    for u in reachable:
        for v in succs[u]:
            if v in reachable:
                indeg[v] += 1
    heap = [u for u in reachable if indeg[u] == 0]
    heapq.heapify(heap)
    topo: List[int] = []
    while heap:
        u = heapq.heappop(heap)
        topo.append(u)
        for v in succs[u]:
            if v in reachable:
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(heap, v)
    if len(topo) != len(reachable):
        return None, "has_loop"

    # If a node falls through to slot n or branches to n, emit a trailing exit RET stub
    need_exit_ret = any(has_ext_exit[u] for u in reachable)
    out_specs: List[Tuple[str, int]] = []
    orig_pos: Dict[int, int] = {}

    # Compute positions in a first pass; bridges are placed immediately after non-adjacent fallthroughs
    for k, u in enumerate(topo):
        orig_pos[u] = len(out_specs)
        out_specs.append(("orig", u))
        w = ws[u]
        opc = w & 0x7F
        falls_through = (w != RET_WORD) and not (opc == 0x6F and ((w >> 7) & 0x1F) == 0)
        if not falls_through:
            continue
        if u + 1 < n and (u + 1) in reachable:
            ft = u + 1
            nxt_topo = topo[k + 1] if (k + 1 < len(topo)) else None
            if nxt_topo != ft:
                out_specs.append(("jal_bridge", ft))
        elif u + 1 == n and k + 1 < len(topo):
            # Fallthrough past end from a non-last topological node -> emit RET right here
            out_specs.append(("inline_ret", -1))

    exit_stub_pos = None
    if need_exit_ret:
        exit_stub_pos = len(out_specs)
        out_specs.append(("inline_ret", -1))

    if len(out_specs) > max_len:
        return None, "len_gt_64"

    # Re-index orig_pos accurately (already exact because out_specs appended sequentially)
    out_words: List[int] = []
    for pos_i, (kind, val) in enumerate(out_specs):
        if kind == "inline_ret":
            out_words.append(RET_WORD)
            continue
        if kind == "jal_bridge":
            tgt_p = orig_pos[val]
            off = (tgt_p - pos_i) * 4
            if off <= 0 or off > 1048572:
                return None, "non_fwd_bridge"
            out_words.append(_enc_jal_reloc(off, rd=0))
            continue
        w = ws[val]
        opc = w & 0x7F
        if opc == 0x63:
            tgt_orig = val + (_dec_b_imm(w) // 4)
            tgt_p = exit_stub_pos if (tgt_orig == n and exit_stub_pos is not None) else orig_pos[tgt_orig]
            off = (tgt_p - pos_i) * 4
            if off <= 0 or off > 4092:
                return None, "branch_rewrite_oob"
            out_words.append(_enc_b_reloc(off, (w >> 20) & 0x1F, (w >> 15) & 0x1F, (w >> 12) & 7))
        elif opc == 0x6F and ((w >> 7) & 0x1F) == 0:
            tgt_orig = val + (_dec_j_imm(w) // 4)
            tgt_p = exit_stub_pos if (tgt_orig == n and exit_stub_pos is not None) else orig_pos[tgt_orig]
            off = (tgt_p - pos_i) * 4
            if off <= 0 or off > 1048572:
                return None, "jal_rewrite_oob"
            out_words.append(_enc_jal_reloc(off, rd=0))
        else:
            out_words.append(w)

    if strip_trailing_ret and len(out_words) > 1 and out_words[-1] == RET_WORD:
        # Only strip trailing RET if no branch/JAL targets it explicitly (or safe because fallthrough==exit)
        if not any(
            ((w & 0x7F) == 0x63 and i + (_dec_b_imm(w) // 4) == len(out_words) - 1)
            or ((w & 0x7F) == 0x6F and ((w >> 7) & 0x1F) == 0 and i + (_dec_j_imm(w) // 4) == len(out_words) - 1)
            for i, w in enumerate(out_words[:-1])
        ):
            out_words.pop()

    if not is_v25_dag_ok(out_words, max_len=max_len, allow_calls=True, allow_jal_fwd=True, allow_data_sym=True):
        return None, "unmapped_op"
    return out_words, None


def extract_pre_loop_dag(
    words: Sequence[int],
    max_len: int = 64,
    strip_trailing_ret_in_pre: bool = False,
) -> Tuple[Optional[List[int]], Optional[Dict[int, int]], Optional[str]]:
    """Extract the acyclic pre-loop prefix DAG of a loop-containing RV32IM function using Tarjan SCC.

    Returns (pre_dag_words, loop_id_to_orig_slot, err_reason).
    Hard-rejects:
      - 'no_loop' (function is already acyclic)
      - 'loop_at_entry_slot0' (a cycle includes slot 0, so slot 0 cannot be overwritten with a trampoline)
      - 'indirect_jalr' (non-RET jalr)
      - 'unhandled_jal_rd' (un-lifted internal jal with rd != 0)
      - 'oob_branch_or_jal' / 'pre_loop_too_long' / 'pre_loop_syntax_err'
    """
    n = len(words)
    if n <= 0:
        return None, None, "empty_func"
    ws = [int(w) & 0xFFFFFFFF for w in words]

    cfg = analyze_cfg_scc(ws)
    if not cfg["ok"]:
        return None, None, str(cfg["error"])
    succs: List[List[int]] = cfg["succs"]  # type: ignore[assignment]
    has_ext_exit: List[bool] = cfg["has_ext_exit"]  # type: ignore[assignment]
    loop_nodes: set[int] = cfg["loop_nodes"]  # type: ignore[assignment]

    if not loop_nodes:
        return None, None, "no_loop"
    if 0 in loop_nodes:
        return None, None, "loop_at_entry_slot0"

    # BFS from slot 0 stopping at loop_nodes
    pre_set: set[int] = set()
    loop_entries: set[int] = set()
    q: deque[int] = deque([0])
    pre_set.add(0)
    while q:
        u = q.popleft()
        for v in succs[u]:
            if v in loop_nodes:
                loop_entries.add(v)
            elif v not in pre_set:
                pre_set.add(v)
                q.append(v)

    if not loop_entries:
        return None, None, "no_reachable_loop_entry"

    # Check if any pre-loop branch targets slot n (fallthrough past end of function -> reject if ambiguous)
    for u in pre_set:
        if has_ext_exit[u]:
            return None, None, "pre_loop_exit_past_end"

    # Kahn topological sort of pre_set (tie-break by original slot ascending)
    import heapq
    indeg: Dict[int, int] = {u: 0 for u in pre_set}
    for u in pre_set:
        for v in succs[u]:
            if v in pre_set:
                indeg[v] += 1
    heap = [u for u in pre_set if indeg[u] == 0]
    heapq.heapify(heap)
    topo: List[int] = []
    while heap:
        u = heapq.heappop(heap)
        topo.append(u)
        for v in succs[u]:
            if v in pre_set:
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(heap, v)
    if len(topo) != len(pre_set):
        return None, None, "cycle_in_pre_loop"

    loop_id_to_slot: Dict[int, int] = {idx + 1: le for idx, le in enumerate(sorted(loop_entries))}
    slot_to_loop_id: Dict[int, int] = {le: lid for lid, le in loop_id_to_slot.items()}

    # Build layout: each topo node, plus synthetic stub for fallthrough to a loop entry or non-adjacent pre node
    out_specs: List[Tuple[str, int]] = []  # ("orig", slot) | ("loop_stub", le) | ("jal_bridge", pre_slot)
    orig_pos: Dict[int, int] = {}
    need_loop_stub: set[int] = set()

    for k, u in enumerate(topo):
        orig_pos[u] = len(out_specs)
        out_specs.append(("orig", u))
        w = ws[u]
        opc = w & 0x7F
        falls_through = (w != RET_WORD) and not (opc == 0x6F and ((w >> 7) & 0x1F) == 0)
        if falls_through and u + 1 < n:
            ft = u + 1
            if ft in loop_entries:
                # Emit inline OP_CONT_LOOP right after fallthrough into loop header
                out_specs.append(("loop_inline", ft))
            elif ft in pre_set:
                nxt_topo = topo[k + 1] if (k + 1 < len(topo)) else None
                if nxt_topo != ft:
                    out_specs.append(("jal_bridge", ft))
        if opc == 0x63:
            tgt = u + (_dec_b_imm(w) // 4)
            if tgt in loop_entries:
                need_loop_stub.add(tgt)
        elif opc == 0x6F and ((w >> 7) & 0x1F) == 0:
            tgt = u + (_dec_j_imm(w) // 4)
            if tgt in loop_entries:
                need_loop_stub.add(tgt)

    loop_stub_pos: Dict[int, int] = {}
    for le in sorted(need_loop_stub):
        loop_stub_pos[le] = len(out_specs)
        out_specs.append(("loop_stub", le))

    if len(out_specs) > max_len:
        return None, None, "pre_loop_too_long"

    # Emit exact words and rewrite forward branch / JAL offsets
    out_words: List[int] = []
    for pos_i, (kind, val) in enumerate(out_specs):
        if kind in ("loop_inline", "loop_stub"):
            out_words.append(enc_cont_loop(slot_to_loop_id[val]))
            continue
        if kind == "jal_bridge":
            tgt_p = orig_pos[val]
            off = (tgt_p - pos_i) * 4
            if off <= 0 or off > 1048572:
                return None, None, "non_fwd_bridge"
            out_words.append(_enc_jal_reloc(off, rd=0))
            continue
        w = ws[val]
        opc = w & 0x7F
        if opc == 0x63:
            tgt_orig = val + (_dec_b_imm(w) // 4)
            tgt_p = orig_pos[tgt_orig] if tgt_orig in orig_pos else loop_stub_pos[tgt_orig]
            off = (tgt_p - pos_i) * 4
            if off <= 0 or off > 4092:
                return None, None, "branch_rewrite_oob"
            out_words.append(_enc_b_reloc(off, (w >> 20) & 0x1F, (w >> 15) & 0x1F, (w >> 12) & 7))
        elif opc == 0x6F and ((w >> 7) & 0x1F) == 0:
            tgt_orig = val + (_dec_j_imm(w) // 4)
            tgt_p = orig_pos[tgt_orig] if tgt_orig in orig_pos else loop_stub_pos[tgt_orig]
            off = (tgt_p - pos_i) * 4
            if off <= 0 or off > 1048572:
                return None, None, "jal_rewrite_oob"
            out_words.append(_enc_jal_reloc(off, rd=0))
        else:
            out_words.append(w)

    # Validate DAG syntax with OP_CONT_LOOP allowed
    import sys as _sys
    _root = str(Path(__file__).resolve().parent.parent)
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from micro_ladder.rung36.codec import is_v26_dag_ok
    if not is_v26_dag_ok(out_words, max_len=max_len, allow_cont_loop=True):
        return None, None, "pre_loop_syntax_err"

    return out_words, loop_id_to_slot, None


def lift_cfg_tarjan(
    words: Sequence[int],
    max_len: int = 64,
    strip_trailing_ret: bool = False,
) -> Dict[str, object]:
    """Unified Tarjan SCC CFG router: acyclic DAG (incl. backward epilogue jumps) vs OP_CONT_LOOP pre-loop prefix."""
    cfg = analyze_cfg_scc(words)
    if not cfg["ok"]:
        return {
            "kind": "refused",
            "words": None,
            "loop_id_to_slot": None,
            "reordered": False,
            "has_backward_edge": bool(cfg["has_backward_edge"]),
            "has_loop": False,
            "error": str(cfg["error"]),
        }
    if not cfg["loop_nodes"]:
        lifted, err = lift_acyclic_dag_topo(words, max_len=max_len, strip_trailing_ret=strip_trailing_ret)
        return {
            "kind": "acyclic" if (err is None and lifted is not None) else "refused",
            "words": lifted,
            "loop_id_to_slot": None,
            "reordered": bool(cfg["has_backward_edge"]),
            "has_backward_edge": bool(cfg["has_backward_edge"]),
            "has_loop": False,
            "error": err,
        }
    pre, lmap, err = extract_pre_loop_dag(words, max_len=max_len)
    return {
        "kind": "pre_loop" if (err is None and pre is not None) else "refused",
        "words": pre,
        "loop_id_to_slot": lmap,
        "reordered": True,
        "has_backward_edge": bool(cfg["has_backward_edge"]),
        "has_loop": True,
        "error": err,
    }


def _self_test() -> None:
    import subprocess
    import tempfile

    root = Path(__file__).resolve().parent.parent
    gcc = root / "phase2_extractor" / "toolchain" / "xpack-riscv-none-elf-gcc-15.2.0-1" / "bin" / "riscv-none-elf-gcc.exe"
    c_src = """#include <stdint.h>
extern uint32_t ext_foo(uint32_t x, uint32_t y);
static const uint32_t kTab[4] = {11, 22, 33, 44};
uint32_t test_call(uint32_t a, uint32_t b) {
    if (a == 0) return 0;
    return ext_foo(a + 1, b) + 7u;
}
uint32_t test_tail(uint32_t a, uint32_t b) {
    return ext_foo(a ^ 3u, b);
}
uint32_t test_data(uint32_t i) {
    return kTab[i & 3u];
}
uint32_t test_pure(uint32_t a, uint32_t b) {
    return (a + b) ^ (a << 2);
}
"""
    with tempfile.TemporaryDirectory() as td:
        cp, op = Path(td) / "t.c", Path(td) / "t.o"
        cp.write_text(c_src, encoding="utf-8")
        subprocess.run(
            [str(gcc), "-march=rv32im", "-mabi=ilp32", "-fno-jump-tables",
             "-ffreestanding", "-fno-stack-protector", "-ffunction-sections", "-O2",
             "-c", str(cp), "-o", str(op)],
            check=True,
        )
        fns = parse_elf_functions_with_relocs(op)
        assert set(fns) >= {"test_call", "test_tail", "test_data", "test_pure"}

        # 1. test_call: R_RISCV_CALL_PLT + R_RISCV_BRANCH, zero unhandled data relocs
        c_cls = classify_func_relocs(fns["test_call"])
        assert c_cls["has_call_reloc"] and not c_cls["has_data_reloc"] and not c_cls["has_unhandled_reloc"]
        assert "ext_foo" in c_cls["call_syms"]
        syms: Dict[str, int] = {}
        lifted, err = lift_function_words(fns["test_call"].words, fns["test_call"].relocs_by_slot, syms)
        assert err is None and lifted is not None and syms == {"ext_foo": 1}
        assert any((w & 0x7F) == 0x0B and dec_call_ext_sym(w) == 1 for w in lifted)

        # 2. test_tail: tail-call auipc t1, 0; jalr zero, 0(t1) -> [CALL_EXT, RET]
        t_syms: Dict[str, int] = {}
        t_lifted, t_err = lift_function_words(fns["test_tail"].words, fns["test_tail"].relocs_by_slot, t_syms)
        assert t_err is None and t_lifted is not None and t_lifted[-1] == RET_WORD and (t_lifted[-2] & 0x7F) == 0x0B

        # 3. test_data: MUST BE HARD-REJECTED for R_RISCV_HI20 / R_RISCV_LO12_I!
        d_cls = classify_func_relocs(fns["test_data"])
        assert d_cls["has_data_reloc"] and d_cls["has_unhandled_reloc"]
        d_lifted, d_err = lift_function_words(fns["test_data"].words, fns["test_data"].relocs_by_slot, {})
        assert d_lifted is None and d_err == "unhandled_data_reloc"

        # 4. test_pure: 100% reloc-free
        p_cls = classify_func_relocs(fns["test_pure"])
        assert p_cls["is_reloc_free"]

        print("[elf_reloc] Self-test PASSED: CALL_PLT lifted, tail-call lifted, HI20/LO12_I hard-rejected, pure clean!")


if __name__ == "__main__":
    _self_test()
