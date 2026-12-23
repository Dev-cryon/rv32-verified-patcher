"""Real 32-bit LE RV32I ELF Loader, Runner (C++20 elf_vm.dll) & Taint Localizer."""

from __future__ import annotations

import ctypes
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from elftools.elf.elffile import ELFFile
from elftools.elf.sections import SymbolTableSection

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from micro_ladder.rung36.oracle import Rung36Oracle

RET_WORD = 0x00008067
DEFAULT_BUF_BASE = 0x00200000
DEFAULT_SP = 0x0004F000
ST_OK = 0
ST_OOB_TRAP = 7

STATUS_NAMES = {
    0: "OK",
    1: "TIMEOUT",
    2: "BAD_INSN",
    3: "UNALIGNED_PC",
    4: "EXEC_FAULT",
    7: "OOB_TRAP",
}


@dataclass
class ElfSegment:
    vaddr: int
    memsz: int
    filesz: int
    flags: int
    data: bytes


@dataclass
class ElfFunction:
    name: str
    vaddr: int
    size: int
    file_offset: int
    raw_words: List[int]
    body_words: List[int]
    has_ret: bool
    raw_bytes: bytes = b""
    slot_byte_offsets: List[int] = field(default_factory=list)
    byte_off_to_slot: Dict[int, int] = field(default_factory=dict)
    has_rvc: bool = False
    n_rvc_expanded: int = 0
    rvc_error: Optional[str] = None


@dataclass
class LoadedElf:
    path: Path
    segments: List[ElfSegment]
    symbols: Dict[str, ElfFunction]
    entry: int


_DLL_CACHE: Optional[ctypes.CDLL] = None


def _get_vm_dll() -> ctypes.CDLL:
    global _DLL_CACHE
    if _DLL_CACHE is not None:
        return _DLL_CACHE
    if sys.platform == "win32":
        names = ("elf_vm.dll",)
    elif sys.platform == "darwin":
        names = ("libelf_vm.dylib", "elf_vm.dylib")
    else:
        names = ("libelf_vm.so", "elf_vm.so")
    search_dirs = (
        Path(__file__).resolve().parent / "cpp",
        Path(__file__).resolve().parent.parent / "cpp",
    )
    dll_p: Optional[Path] = None
    for d in search_dirs:
        for nm in names:
            cand = d / nm
            if cand.exists():
                dll_p = cand
                break
        if dll_p is not None:
            break
    if dll_p is None:
        hint = (
            "Build with v1_elf_patcher/cpp/build_win.bat"
            if sys.platform == "win32"
            else "Run: bash runtime/build_native.sh (note: audit_elf.py and verify_cert.py work without building anything)"
        )
        raise FileNotFoundError(
            f"Native elf_vm shared library ({'/'.join(names)}) not found in "
            f"{[str(d) for d in search_dirs]}. {hint}"
        )
    lib = ctypes.CDLL(str(dll_p))
    lib.evm_run_one.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.evm_run_one.restype = ctypes.c_int32
    _DLL_CACHE = lib
    return lib


def _vaddr_to_foff(segments: List[Tuple[int, int, int, int]], vaddr: int) -> Optional[int]:
    for sv, sm, sf, soff in segments:
        if sv <= vaddr < sv + sf:
            return soff + (vaddr - sv)
    return None


def load_elf(elf_path: Path | str) -> LoadedElf:
    p = Path(elf_path)
    raw = p.read_bytes()
    segs: List[ElfSegment] = []
    seg_meta: List[Tuple[int, int, int, int]] = []
    syms: Dict[str, ElfFunction] = {}

    with p.open("rb") as f:
        ef = ELFFile(f)
        if ef.elfclass != 32 or not ef.little_endian or ef.header["e_machine"] != "EM_RISCV":
            raise ValueError(f"Expected 32-bit LE RV32I ELF: {p}")
        entry = int(ef.header["e_entry"])
        for seg in ef.iter_segments():
            if seg["p_type"] != "PT_LOAD":
                continue
            vaddr = int(seg["p_vaddr"])
            memsz = int(seg["p_memsz"])
            filesz = int(seg["p_filesz"])
            flags = int(seg["p_flags"])
            foff = int(seg["p_offset"])
            data = raw[foff : foff + filesz]
            segs.append(ElfSegment(vaddr=vaddr, memsz=memsz, filesz=filesz, flags=flags, data=data))
            seg_meta.append((vaddr, memsz, filesz, foff))

        for sec in ef.iter_sections():
            if not isinstance(sec, SymbolTableSection):
                continue
            for sym in sec.iter_symbols():
                if sym["st_info"]["type"] != "STT_FUNC":
                    continue
                name = sym.name
                sv = int(sym["st_value"])
                ssz = int(sym["st_size"])
                if not name or ssz <= 0 or (ssz % 2) != 0:
                    continue
                foff = _vaddr_to_foff(seg_meta, sv)
                if foff is None or foff + ssz > len(raw):
                    continue
                fn_raw = raw[foff : foff + ssz]
                from v1_elf_patcher.rvc_expand import expand_rvc_stream
                exp = expand_rvc_stream(fn_raw, fn_vaddr=sv)
                if exp["ok"]:
                    words = list(exp["words"])  # type: ignore[arg-type]
                    rvc_err = None
                else:
                    words = []
                    rvc_err = str(exp["error"] or "rvc_reserved")
                has_ret = bool(words and words[-1] == RET_WORD)
                body = words[:-1] if has_ret else list(words)
                syms[name] = ElfFunction(
                    name=name, vaddr=sv, size=ssz, file_offset=foff,
                    raw_words=words, body_words=body, has_ret=has_ret,
                    raw_bytes=fn_raw,
                    slot_byte_offsets=list(exp["slot_byte_offsets"]),  # type: ignore[arg-type]
                    byte_off_to_slot=dict(exp["byte_off_to_slot"]),  # type: ignore[arg-type]
                    has_rvc=bool(exp["has_rvc"]),
                    n_rvc_expanded=int(exp["n_rvc_expanded"]),
                    rvc_error=rvc_err,
                )

    return LoadedElf(path=p, segments=segs, symbols=syms, entry=entry)


def get_function(elf: LoadedElf, sym_name: str) -> ElfFunction:
    if sym_name not in elf.symbols:
        raise KeyError(f"Function {sym_name!r} not found in {elf.path}; available={sorted(elf.symbols)[:20]}")
    return elf.symbols[sym_name]


def run_elf_function(
    elf: LoadedElf,
    sym_name: str,
    init_regs: np.ndarray,
    buf_bytes: Optional[bytes] = None,
    buf_base: int = DEFAULT_BUF_BASE,
    buf_len: int = 0,
    max_cycles: int = 4096,
) -> Dict[str, object]:
    lib = _get_vm_dll()
    fn = get_function(elf, sym_name)
    n_segs = len(elf.segments)
    seg_vaddr = np.array([s.vaddr for s in elf.segments], dtype=np.uint32)
    seg_memsz = np.array([s.memsz for s in elf.segments], dtype=np.uint32)
    seg_filesz = np.array([s.filesz for s in elf.segments], dtype=np.uint32)
    seg_flags = np.array([s.flags for s in elf.segments], dtype=np.uint32)
    offs = []
    chunks = []
    cur = 0
    for s in elf.segments:
        offs.append(cur)
        chunks.append(s.data if s.data else b"\x00")
        cur += len(chunks[-1])
    blob = np.frombuffer(b"".join(chunks), dtype=np.uint8).copy()
    seg_off = np.array(offs, dtype=np.uint32)

    ir = np.zeros(32, dtype=np.uint32)
    ir[: min(32, len(init_regs))] = np.asarray(init_regs, dtype=np.uint32)[:32]
    if ir[2] == 0:
        ir[2] = np.uint32(DEFAULT_SP)

    if buf_len > 0:
        buf_arr = np.zeros(buf_len, dtype=np.uint8)
        if buf_bytes:
            nb = min(buf_len, len(buf_bytes))
            buf_arr[:nb] = np.frombuffer(buf_bytes[:nb], dtype=np.uint8)
        buf_ptr = buf_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    else:
        buf_arr = np.zeros(1, dtype=np.uint8)
        buf_ptr = buf_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    out_regs = np.zeros(32, dtype=np.uint32)
    out_cyc = ctypes.c_int32(0)
    out_tpc = ctypes.c_uint32(0)
    out_taddr = ctypes.c_uint32(0)
    out_bw = ctypes.c_uint32(0)

    st = int(lib.evm_run_one(
        n_segs,
        seg_vaddr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        seg_memsz.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        seg_filesz.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        seg_flags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        blob.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        seg_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_uint32(fn.vaddr),
        ir.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_uint32(buf_base),
        ctypes.c_uint32(buf_len),
        buf_ptr,
        ctypes.c_int32(max_cycles),
        out_regs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.byref(out_cyc),
        ctypes.byref(out_tpc),
        ctypes.byref(out_taddr),
        ctypes.byref(out_bw),
    ))
    return {
        "status": st,
        "status_name": STATUS_NAMES.get(st, f"ERR_{st}"),
        "cycles": int(out_cyc.value),
        "trap_pc": int(out_tpc.value),
        "trap_addr": int(out_taddr.value),
        "out_regs": out_regs,
        "buf_data": buf_arr.tobytes() if buf_len > 0 else b"",
        "buf_written": bool(out_bw.value),
    }


def compute_poc_taint(
    oracle: Rung36Oracle,
    buggy_body: List[int],
    ref_body: List[int],
    poc_regs: np.ndarray,
    buf_reg: int = 0,
    buf_len: int = 0,
    mode: int = 0,
    poc_seed: int = 777,
    data_syms: Optional[dict] = None,
) -> Dict[str, object]:
    L = 64 if max(len(buggy_body), len(ref_body)) > 48 else (48 if max(len(buggy_body), len(ref_body)) > 24 else 24)
    bw_a = np.zeros((1, L), dtype=np.uint32)
    cw_a = np.zeros((1, L), dtype=np.uint32)
    bw_a[0, : len(buggy_body)] = buggy_body
    cw_a[0, : len(ref_body)] = ref_body
    pr = np.asarray(poc_regs, dtype=np.uint32).copy()
    loc = oracle.localize_poc_taint_batch(
        bw_a, np.array([len(buggy_body)], dtype=np.uint8),
        cw_a, np.array([len(ref_body)], dtype=np.uint8),
        pr[None, :], np.array([poc_seed], dtype=np.uint64),
        np.array([buf_reg], dtype=np.uint8),
        np.array([buf_len], dtype=np.uint32),
        np.array([mode], dtype=np.uint8),
        data_syms=data_syms,
    )
    return {
        "buggy_fails": bool(loc["buggy_fails"][0]),
        "taint_mask": loc["taint_mask"][0].copy(),
    }
