"""Real 32-bit LE RV32I ELF Binary Splicer — In-Place AND Length-Changing .patch_cave Trampoline."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

NOP_WORD = 0x00000013
C_NOP_HALF = 0x0001
RET_WORD = 0x00008067
PT_LOAD = 1
PF_R = 4
PF_X = 1
SHT_PROGBITS = 1
SHF_ALLOC = 0x2
SHF_EXECINSTR = 0x4


def _align_up(x: int, align: int) -> int:
    return (x + align - 1) & ~(align - 1)


def enc_jal(rd: int, imm: int) -> int:
    """Encode RV32I JAL rd, imm (21-bit signed byte offset, even)."""
    if imm < -1048576 or imm > 1048574 or (imm & 1) != 0:
        raise ValueError(f"JAL offset out of range: {imm}")
    u = imm & 0x1FFFFF
    b20 = (u >> 20) & 0x1
    b10_1 = (u >> 1) & 0x3FF
    b11 = (u >> 11) & 0x1
    b19_12 = (u >> 12) & 0xFF
    return ((b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | ((rd & 0x1F) << 7) | 0x6F) & 0xFFFFFFFF


def _sext12(v: int) -> int:
    v &= 0xFFF
    return (v - 0x1000) if (v & 0x800) else v


def _enc_auipc_jalr_call(delta: int, tail: bool = False) -> Tuple[int, int]:
    """Encode exact 32-bit PC-relative call pair targeting pc + delta."""
    lo12 = _sext12(delta & 0xFFF)
    hi20 = ((delta - lo12) >> 12) & 0xFFFFF
    if tail:
        # auipc t1(x6), hi20 ; jalr zero(x0), lo12(t1)
        w0 = ((hi20 << 12) | (6 << 7) | 0x17) & 0xFFFFFFFF
        w1 = (((lo12 & 0xFFF) << 20) | (6 << 15) | (0 << 7) | 0x67) & 0xFFFFFFFF
    else:
        # auipc ra(x1), hi20 ; jalr ra(x1), lo12(ra)
        w0 = ((hi20 << 12) | (1 << 7) | 0x17) & 0xFFFFFFFF
        w1 = (((lo12 & 0xFFF) << 20) | (1 << 15) | (1 << 7) | 0x67) & 0xFFFFFFFF
    return w0, w1


def _sext32(v: int) -> int:
    v &= 0xFFFFFFFF
    return (v - 0x100000000) if (v & 0x80000000) else v


def _dec_b_imm(w: int) -> int:
    u = (((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3F) << 5) | (((w >> 8) & 0xF) << 1)
    return (u - 0x2000) if (u & 0x1000) else u


def _dec_j_imm(w: int) -> int:
    u = (((w >> 31) & 1) << 20) | (w & 0x000FF000) | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3FF) << 1)
    return (u - 0x200000) if (u & 0x100000) else u


def _enc_auipc(rd: int, hi20: int) -> int:
    return (((hi20 & 0xFFFFF) << 12) | ((rd & 0x1F) << 7) | 0x17) & 0xFFFFFFFF


def _rewrite_i_imm(w: int, imm12: int) -> int:
    return ((int(w) & 0x000FFFFF) | ((int(imm12) & 0xFFF) << 20)) & 0xFFFFFFFF


def _rewrite_s_imm(w: int, imm12: int) -> int:
    im = int(imm12) & 0xFFF
    return ((int(w) & 0x01FFF07F) | (((im >> 5) & 0x7F) << 25) | ((im & 0x1F) << 7)) & 0xFFFFFFFF


def _find_data_sym_consumers(words: List[int], hi_slot: int, rd_hi: int) -> List[int]:
    """Find all forward-DAG consumers of OP_DATA_SYM(rd_hi) at hi_slot before rd_hi is redefined.

    Raises ValueError if rd_hi reaches any consumer through an ambiguous multi-def merge.
    """
    n = len(words)
    # Build forward-DAG reaching-def sets for rd_hi only: values are slot ids, -1 = external/other def
    in_sets: List[Optional[set[int]]] = [None] * n
    in_sets[0] = {-1}
    _CALLER_SAVED = {1, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31}

    def _prop(dst: int, s: set[int]) -> None:
        if 0 <= dst < n:
            if in_sets[dst] is None:
                in_sets[dst] = set(s)
            else:
                in_sets[dst].update(s)

    consumers: List[int] = []
    for i in range(n):
        st = in_sets[i] if in_sets[i] is not None else {-1}
        w = int(words[i]) & 0xFFFFFFFF
        opc = w & 0x7F
        rd = (w >> 7) & 0x1F
        rs1 = (w >> 15) & 0x1F
        rs2 = (w >> 20) & 0x1F
        if hi_slot in st and i != hi_slot:
            uses_rs1 = opc in (0x13, 0x03, 0x23, 0x33, 0x63, 0x67) and rs1 == rd_hi
            uses_rs2 = opc in (0x23, 0x33, 0x63) and rs2 == rd_hi
            if uses_rs1 or uses_rs2:
                if len(st) != 1:
                    raise ValueError(f"Ambiguous multi-def reaching OP_DATA_SYM x{rd_hi} at slot {i}: defs={sorted(st)}")
                if uses_rs2 or opc not in (0x13, 0x03, 0x23):
                    raise ValueError(f"Unsupported consumer opcode 0x{opc:02x} for OP_DATA_SYM x{rd_hi} at slot {i}")
                if opc == 0x13 and ((w >> 12) & 7) != 0:
                    raise ValueError(f"Unsupported I-ALU funct3 for OP_DATA_SYM x{rd_hi} at slot {i}")
                consumers.append(i)
        if w == RET_WORD:
            continue
        if opc == 0x63:
            imm = _dec_b_imm(w)
            if imm <= 0 or (imm & 3) != 0:
                raise ValueError(f"Backward/unaligned branch at slot {i} while lowering OP_DATA_SYM")
            _prop(i + imm // 4, st)
            _prop(i + 1, st)
            continue
        if opc == 0x6F and rd == 0:
            imm = _dec_j_imm(w)
            if imm <= 0 or (imm & 3) != 0:
                raise ValueError(f"Backward/unaligned JAL at slot {i} while lowering OP_DATA_SYM")
            _prop(i + imm // 4, st)
            continue
        nxt = set(st)
        if i == hi_slot:
            nxt = {hi_slot}
        elif opc == 0x0B and rd == 1:
            if rd_hi in _CALLER_SAVED:
                nxt = {-1}
        elif opc in (0x37, 0x17, 0x13, 0x33, 0x03, 0x6F, 0x67, 0x2B) and rd == rd_hi:
            nxt = {-1}
        _prop(i + 1, nxt)
    return consumers


def _lower_data_sym_words(words: List[int], base_vaddr: int, data_sym_addrs: Optional[Dict[int, int]]) -> Tuple[List[int], set[int]]:
    """Lower OP_DATA_SYM (opc=0x2B) into PC-relative AUIPC + verified signed-12-bit LO12 consumers.

    Soundness Guard #3:
      - Verifies every paired/multi-use consumer's adjusted offset fits strictly in [-2048, 2047].
      - Raises ValueError on ANY 4KB-boundary signed-12-bit overflow — never wraps silently!
    Returns (lowered_words, lowered_auipc_slots).
    """
    out = list(words)
    lowered_auipcs: set[int] = set()
    for hi_slot in range(len(out)):
        w = out[hi_slot]
        if (w & 0x7F) != 0x2B:
            continue
        rd_hi = (w >> 7) & 0x1F
        if rd_hi == 0:
            raise ValueError(f"Malformed OP_DATA_SYM rd=0 at slot {hi_slot}")
        sym_id = (w >> 12) & 0xFFFFF
        if not data_sym_addrs or sym_id not in data_sym_addrs:
            raise ValueError(f"Missing data symbol virtual address for OP_DATA_SYM dsym#{sym_id}")
        target_addr = int(data_sym_addrs[sym_id]) & 0xFFFFFFFF
        pc_hi = (int(base_vaddr) + hi_slot * 4) & 0xFFFFFFFF
        delta = _sext32(target_addr - pc_hi)

        consumers = _find_data_sym_consumers(out, hi_slot, rd_hi)
        if not consumers:
            raise ValueError(f"No reachable LO12 consumer found for OP_DATA_SYM dsym#{sym_id} at slot {hi_slot}")

        orig_imms: List[Tuple[int, int, int]] = []
        for ci in consumers:
            wc = out[ci]
            opc_c = wc & 0x7F
            if opc_c in (0x13, 0x03):
                oi = _sext12((wc >> 20) & 0xFFF)
            elif opc_c == 0x23:
                oi = _sext12((((wc >> 25) & 0x7F) << 5) | ((wc >> 7) & 0x1F))
            else:
                raise ValueError(f"Unexpected consumer opcode 0x{opc_c:02x} at slot {ci}")
            orig_imms.append((ci, opc_c, oi))

        lo12_std = _sext12(delta & 0xFFF)
        hi20_std = ((delta - lo12_std) >> 12) & 0xFFFFF
        chosen = None
        for hi20_cand in (hi20_std, (hi20_std + 1) & 0xFFFFF, (hi20_std - 1) & 0xFFFFF):
            auipc_res = (pc_hi + _sext32(hi20_cand << 12)) & 0xFFFFFFFF
            base_diff = _sext32(target_addr - auipc_res)
            adj = [(ci, opc_c, base_diff + oi) for (ci, opc_c, oi) in orig_imms]
            if all(-2048 <= new_im <= 2047 for (_, _, new_im) in adj):
                chosen = (hi20_cand, adj)
                break
        if chosen is None:
            raise ValueError(
                f"Signed 12-bit overflow lowering OP_DATA_SYM dsym#{sym_id} (target=0x{target_addr:x}, pc=0x{pc_hi:x}): "
                f"consumer offsets {[x[2] for x in orig_imms]} cannot all fit in [-2048, 2047]"
            )
        hi20_use, adj_list = chosen
        out[hi_slot] = _enc_auipc(rd_hi, hi20_use)
        lowered_auipcs.add(hi_slot)
        for ci, opc_c, new_im in adj_list:
            out[ci] = _rewrite_i_imm(out[ci], new_im) if opc_c in (0x13, 0x03) else _rewrite_s_imm(out[ci], new_im)
    return out, lowered_auipcs


def _lower_call_ext_words(words: List[int], base_vaddr: int, call_sym_addrs: Optional[Dict[int, int]]) -> Tuple[List[int], set[int]]:
    """Lower OP_CALL_EXT pseudo-ops into exact PC-relative RV32IM call instructions at base_vaddr."""
    out = list(words)
    lowered_auipcs: set[int] = set()
    i = 0
    n = len(out)
    while i < n:
        w = out[i]
        if (w & 0x7F) == 0x0B and ((w >> 7) & 0x1F) == 1:
            sym_id = (w >> 12) & 0xFFFFF
            if not call_sym_addrs or sym_id not in call_sym_addrs:
                raise ValueError(f"Missing callee virtual address for OP_CALL_EXT sym#{sym_id}")
            delta = int(call_sym_addrs[sym_id]) - (int(base_vaddr) + i * 4)
            if i + 1 < n and out[i + 1] == NOP_WORD:
                w0, w1 = _enc_auipc_jalr_call(delta, tail=False)
                out[i], out[i + 1] = w0, w1
                lowered_auipcs.add(i)
                i += 2
                continue
            if i + 1 < n and out[i + 1] == RET_WORD:
                w0, w1 = _enc_auipc_jalr_call(delta, tail=True)
                out[i], out[i + 1] = w0, w1
                lowered_auipcs.add(i)
                i += 2
                continue
            out[i] = enc_jal(1, delta)
        i += 1
    return out, lowered_auipcs


def _lower_cont_loop_words(words: List[int], base_vaddr: int, cont_loop_addrs: Optional[Dict[int, int]]) -> Tuple[List[int], set[int]]:
    """Lower OP_CONT_LOOP (custom-2, opc=0x5B, rd=0) into PC-relative jal x0, <orig_loop_vaddr>."""
    out = list(words)
    lowered_slots: set[int] = set()
    for i, w in enumerate(out):
        if (w & 0x7F) == 0x5B and ((w >> 7) & 0x1F) == 0:
            loop_id = (w >> 12) & 0xFFFFF
            if not cont_loop_addrs or loop_id not in cont_loop_addrs:
                raise ValueError(f"Missing target virtual address for OP_CONT_LOOP #{loop_id}")
            target_vaddr = int(cont_loop_addrs[loop_id])
            delta = target_vaddr - (int(base_vaddr) + i * 4)
            out[i] = enc_jal(0, delta)
            lowered_slots.add(i)
    return out, lowered_slots


def splice_elf(
    in_elf_path: Path | str,
    out_elf_path: Path | str,
    sym_vaddr: int,
    sym_foff: int,
    sym_size: int,
    patched_body: Sequence[int],
    append_ret: bool = True,
    call_sym_addrs: Optional[Dict[int, int]] = None,
    data_sym_addrs: Optional[Dict[int, int]] = None,
    cont_loop_addrs: Optional[Dict[int, int]] = None,
    orig_raw_bytes: Optional[bytes] = None,
) -> Dict[str, object]:
    """Splice patched RV32I instructions into a real 32-bit LE ELF.

    - In-place (with nop padding) if len(patched_full)*4 <= sym_size AND no OP_CONT_LOOP
    - Appends executable .patch_cave PT_LOAD segment + jal x0 trampoline if longer OR OP_CONT_LOOP
      (for OP_CONT_LOOP, overwrites ONLY slot 0 at sym_foff so the original loop body stays byte-for-byte intact!).
    """
    src = Path(in_elf_path)
    dst = Path(out_elf_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = bytearray(src.read_bytes())

    full_words: List[int] = [int(w) & 0xFFFFFFFF for w in patched_body]
    has_cont_loop = bool(cont_loop_addrs) or any((w & 0x7F) == 0x5B and ((w >> 7) & 0x1F) == 0 for w in full_words)
    last_is_term = bool(full_words) and (
        full_words[-1] == RET_WORD or ((full_words[-1] & 0x7F) == 0x5B and ((full_words[-1] >> 7) & 0x1F) == 0)
    )
    if (append_ret or has_cont_loop) and (not last_is_term):
        full_words.append(RET_WORD)
    patched_bytes_len = len(full_words) * 4

    if sym_size < 4:
        raise ValueError(f"Function too small (<4 bytes, size={sym_size}) for 32-bit trampoline/patch")

    # Mode 1: In-place patch + nop-pad (never used for OP_CONT_LOOP so original loop body stays intact)
    if (not has_cont_loop) and patched_bytes_len <= sym_size and ((sym_size - patched_bytes_len) % 2) == 0:
        lowered, _ = _lower_data_sym_words(full_words, sym_vaddr, data_sym_addrs)
        lowered, _ = _lower_call_ext_words(lowered, sym_vaddr, call_sym_addrs)
        rem_bytes = sym_size - patched_bytes_len
        n_nop32 = rem_bytes // 4
        n_cnop16 = (rem_bytes % 4) // 2
        patch_buf = bytearray(struct.pack(f"<{len(lowered)}I", *lowered))
        if n_nop32:
            patch_buf.extend(struct.pack(f"<{n_nop32}I", *([NOP_WORD] * n_nop32)))
        if n_cnop16:
            patch_buf.extend(struct.pack("<H", C_NOP_HALF))
        data[sym_foff : sym_foff + sym_size] = patch_buf
        dst.write_bytes(data)
        return {
            "mode": "in_place",
            "sym_vaddr": hex(sym_vaddr),
            "orig_size_bytes": sym_size,
            "patched_size_bytes": patched_bytes_len,
            "cave_vaddr": None,
            "trampoline_delta": None,
            "n_nop_pad": n_nop32,
            "n_cnop_pad": n_cnop16,
            "out_elf": str(dst),
        }

    # Mode 2: Length-changing patch -> .patch_cave PT_LOAD + jal x0 trampoline
    # Reject raw unhandled AUIPC before lowering CALL_EXT / DATA_SYM (both get exact PC-relative fixups!)
    if any((w & 0x7F) == 0x17 for w in full_words):
        raise ValueError("Cannot relocate raw AUIPC into .patch_cave without PC-relative fixup")
    (
        e_ident, e_type, e_machine, e_version, e_entry,
        e_phoff, e_shoff, e_flags, e_ehsize, e_phentsize, e_phnum,
        e_shentsize, e_shnum, e_shstrndx,
    ) = struct.unpack_from("<16sHHIIIIIHHHHHH", data, 0)
    if e_ident[:4] != b"\x7fELF" or e_ident[4] != 1 or e_ident[5] != 1:
        raise ValueError(f"Unsupported ELF format: {src}")
    if e_phentsize != 32 or e_shentsize != 40:
        raise ValueError(f"Unexpected Phdr/Shdr size: {e_phentsize}/{e_shentsize}")

    phdrs = [list(struct.unpack_from("<8I", data, e_phoff + i * 32)) for i in range(e_phnum)]
    shdrs = [list(struct.unpack_from("<10I", data, e_shoff + i * 40)) for i in range(e_shnum)]

    max_load_end = 0
    for p in phdrs:
        if p[0] == PT_LOAD:
            max_load_end = max(max_load_end, p[2] + p[5])  # p_vaddr + p_memsz
    cave_vaddr = _align_up(max_load_end, 0x1000)
    delta = cave_vaddr - sym_vaddr
    tramp = enc_jal(0, delta)

    # Maintain p_offset % 0x1000 == p_vaddr % 0x1000 == 0
    cave_foff = _align_up(len(data), 0x1000)
    if cave_foff > len(data):
        data.extend(b"\x00" * (cave_foff - len(data)))
    lowered_cave, _ = _lower_data_sym_words(full_words, cave_vaddr, data_sym_addrs)
    lowered_cave, _ = _lower_call_ext_words(lowered_cave, cave_vaddr, call_sym_addrs)
    lowered_cave, cont_slots = _lower_cont_loop_words(lowered_cave, cave_vaddr, cont_loop_addrs)
    cave_payload = struct.pack(f"<{len(lowered_cave)}I", *lowered_cave)
    data.extend(cave_payload)
    cave_size = len(cave_payload)

    # Append updated .shstrtab copy containing ".patch_cave\0"
    shstr_sh = shdrs[e_shstrndx]
    old_shstr = bytes(data[shstr_sh[4] : shstr_sh[4] + shstr_sh[5]])
    new_name_off = len(old_shstr)
    new_shstr = old_shstr + b".patch_cave\x00"
    new_shstr_off = len(data)
    data.extend(new_shstr)
    shstr_sh[4] = new_shstr_off
    shstr_sh[5] = len(new_shstr)

    # Align and append relocated Program Header Table (+1 PT_LOAD for .patch_cave)
    while (len(data) % 4) != 0:
        data.append(0)
    new_phoff = len(data)
    new_phdr = [PT_LOAD, cave_foff, cave_vaddr, cave_vaddr, cave_size, cave_size, PF_R | PF_X, 0x1000]
    phdrs.append(new_phdr)
    for p in phdrs:
        data.extend(struct.pack("<8I", *p))

    # Align and append relocated Section Header Table (+1 SHT_PROGBITS for .patch_cave)
    while (len(data) % 4) != 0:
        data.append(0)
    new_shoff = len(data)
    cave_shdr = [
        new_name_off, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR,
        cave_vaddr, cave_foff, cave_size, 0, 0, 4, 0,
    ]
    shdrs.append(cave_shdr)
    for s in shdrs:
        data.extend(struct.pack("<10I", *s))

    # Update ELF header with relocated tables & incremented counts
    struct.pack_into("<I", data, 28, new_phoff)
    struct.pack_into("<I", data, 32, new_shoff)
    struct.pack_into("<H", data, 44, len(phdrs))
    struct.pack_into("<H", data, 48, len(shdrs))

    # Overwrite original function entry with jal x0, <cave_vaddr>
    # For OP_CONT_LOOP, overwrite ONLY exact instruction boundary prefix (>=4 bytes, 6 bytes with C.NOP if RVC splits a 32-bit insn!)
    n_cnop_pad = 0
    if has_cont_loop:
        cover_bytes = 4
        if orig_raw_bytes is not None and len(orig_raw_bytes) >= 4:
            off_c = 0
            while off_c < 4:
                h_c = struct.unpack_from("<H", orig_raw_bytes, off_c)[0]
                step_c = 2 if (h_c & 3) != 3 else 4
                off_c += step_c
                if off_c > len(orig_raw_bytes):
                    raise ValueError("rvc_trampoline_boundary_conflict: truncated entry instruction")
            cover_bytes = off_c
        if cover_bytes > sym_size:
            raise ValueError(f"rvc_trampoline_boundary_conflict: cover_bytes={cover_bytes} > sym_size={sym_size}")
        if cont_loop_addrs:
            for lid, lv in cont_loop_addrs.items():
                if int(lv) < int(sym_vaddr) + cover_bytes:
                    raise ValueError(
                        f"rvc_trampoline_boundary_conflict: OP_CONT_LOOP #{lid} target 0x{int(lv):x} "
                        f"overlaps entry trampoline [0x{sym_vaddr:x}, 0x{sym_vaddr + cover_bytes:x})"
                    )
        struct.pack_into("<I", data, sym_foff, tramp)
        if cover_bytes > 4:
            rem_c = cover_bytes - 4
            if (rem_c % 2) != 0:
                raise ValueError(f"rvc_trampoline_boundary_conflict: odd pad {rem_c}")
            for p_off in range(4, cover_bytes, 2):
                struct.pack_into("<H", data, sym_foff + p_off, C_NOP_HALF)
                n_cnop_pad += 1
        n_nop_pad = 0
    else:
        rem_bytes = sym_size - 4
        n_nop_pad = rem_bytes // 4
        n_cnop_pad = (rem_bytes % 4) // 2
        entry_buf = bytearray(struct.pack("<I", tramp))
        if n_nop_pad:
            entry_buf.extend(struct.pack(f"<{n_nop_pad}I", *([NOP_WORD] * n_nop_pad)))
        if n_cnop_pad:
            entry_buf.extend(struct.pack("<H", C_NOP_HALF))
        data[sym_foff : sym_foff + sym_size] = entry_buf

    dst.write_bytes(data)
    return {
        "mode": "trampoline_patch_cave_cont_loop" if has_cont_loop else "trampoline_patch_cave",
        "sym_vaddr": hex(sym_vaddr),
        "orig_size_bytes": sym_size,
        "patched_size_bytes": cave_size,
        "cave_vaddr": hex(cave_vaddr),
        "cave_foff": hex(cave_foff),
        "trampoline_delta": delta,
        "trampoline_word": hex(tramp),
        "n_nop_pad": n_nop_pad,
        "n_cnop_pad": n_cnop_pad,
        "cont_loop_slots": sorted(cont_slots),
        "cont_loop_addrs": {str(k): hex(v) for k, v in (cont_loop_addrs or {}).items()},
        "out_elf": str(dst),
    }
