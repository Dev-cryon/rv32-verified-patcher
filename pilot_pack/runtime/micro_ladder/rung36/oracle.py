"""ctypes wrapper around Rung 3.6 C++20 DAG patch oracle (35 RV32I ops, OOB_TRAP, data+control taint, CEGIS)."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np


# Preserved register bitmasks (bit r = register x_r):
#   s31:        x1..x31 (all non-zero regs) = 0xFFFFFFFE
#   ilp32_leaf: {ra(1), sp(2), gp(3), tp(4), s0..s1(8..9), a0..a1(10..11), s2..s11(18..27)} = 0x0FFC0F1E
#               Free scratch: {t0..t2(5..7), a2..a7(12..17), t3..t6(28..31)}
ABI_REG_MASKS = {
    "s31": 0xFFFFFFFE,
    "ilp32_leaf": 0x0FFC0F1E,
}

DATA_SYM_BASE = 0xA000
DATA_SYM_STRIDE = 0x200
DATA_SYM_SLOTS = 40


def data_sym_sandbox_addr(sym_id: int) -> int:
    sid = int(sym_id)
    slot_idx = ((sid - 1) % DATA_SYM_SLOTS) if sid > 0 else 0
    return DATA_SYM_BASE + slot_idx * DATA_SYM_STRIDE


def pack_rodata_overrides(data_syms: Optional[dict]) -> tuple:
    """Convert data_sym_meta dict -> (ro_addrs uint32, ro_vals uint8) for strictly read-only symbols."""
    if not data_syms:
        return None, None
    addrs = []
    vals = []
    for k, meta in sorted(data_syms.items(), key=lambda kv: int(kv[0])):
        if not meta.get("is_ro"):
            continue
        hex_s = str(meta.get("ro_bytes", ""))
        if not hex_s:
            continue
        raw = bytes.fromhex(hex_s)
        base = data_sym_sandbox_addr(int(meta.get("sym_id", k)))
        for off, bv in enumerate(raw[:DATA_SYM_STRIDE]):
            addrs.append(base + off)
            vals.append(bv)
    if not addrs:
        return None, None
    import numpy as _np
    return _np.array(addrs, dtype=_np.uint32), _np.array(vals, dtype=_np.uint8)


class Rung36Oracle:
    def __init__(self, dll_path: Optional[Path] = None):
        if dll_path is not None:
            p: Optional[Path] = Path(dll_path)
            if not p.exists():
                raise FileNotFoundError(f"rung36_oracle library not found at {p}")
        else:
            if sys.platform == "win32":
                names = ("rung36_oracle.dll",)
            elif sys.platform == "darwin":
                names = ("librung36_oracle.dylib", "rung36_oracle.dylib")
            else:
                names = ("librung36_oracle.so", "rung36_oracle.so")
            search_dirs = (
                Path(__file__).resolve().parent / "cpp",
                Path(__file__).resolve().parent.parent.parent / "cpp",
            )
            p = None
            for d in search_dirs:
                for nm in names:
                    cand = d / nm
                    if cand.exists():
                        p = cand
                        break
                if p is not None:
                    break
            if p is None:
                hint = (
                    "Build with micro_ladder/rung36/cpp/build_win.bat"
                    if sys.platform == "win32"
                    else "Run: bash runtime/build_native.sh (note: audit_elf.py and verify_cert.py work without building anything)"
                )
                raise FileNotFoundError(
                    f"Native rung36_oracle shared library ({'/'.join(names)}) not found in "
                    f"{[str(d) for d in search_dirs]}. {hint}"
                )
        self._lib = ctypes.CDLL(str(p))
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        u16_p = ctypes.POINTER(ctypes.c_uint16)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i32_p = ctypes.POINTER(ctypes.c_int32)

        self._lib.rung36_exec_one_batch.argtypes = [
            ctypes.c_int32, ctypes.c_int32, u32_p, u8_p,
            u32_p, u64_p, u8_p, u32_p,
            i32_p, i32_p, u32_p, u8_p,
        ]
        self._lib.rung36_exec_one_batch.restype = None

        self._lib.rung36_localize_poc_taint_batch.argtypes = [
            ctypes.c_int32, ctypes.c_int32,
            u32_p, u8_p, u32_p, u8_p,
            u32_p, u64_p, u8_p, u32_p, u8_p,
            u8_p, i32_p, u8_p,
        ]
        self._lib.rung36_localize_poc_taint_batch.restype = None

        self._lib.rung36_eval_patch_batch_cex.argtypes = [
            ctypes.c_int32, ctypes.c_int32,
            u32_p, u8_p, u32_p, u8_p, u32_p, u8_p,
            u32_p, u64_p, u8_p, u32_p, u8_p,
            ctypes.c_int32, ctypes.c_uint64,
            ctypes.c_int32, u16_p, u32_p, u64_p,
            ctypes.c_int32, u32_p,
            u8_p, u16_p, u16_p, u8_p, u16_p, u8_p,
        ]
        self._lib.rung36_eval_patch_batch_cex.restype = None

        self._lib.rung36_eval_patch_batch_cex_abi.argtypes = [
            ctypes.c_int32, ctypes.c_int32,
            u32_p, u8_p, u32_p, u8_p, u32_p, u8_p,
            u32_p, u64_p, u8_p, u32_p, u8_p,
            ctypes.c_int32, ctypes.c_uint64,
            ctypes.c_int32, u16_p, u32_p, u64_p,
            ctypes.c_int32, u32_p,
            ctypes.c_uint32,
            u8_p, u16_p, u16_p, u8_p, u16_p, u8_p,
        ]
        self._lib.rung36_eval_patch_batch_cex_abi.restype = None

        self._lib.rung36_exec_one_batch_pc.argtypes = [
            ctypes.c_int32, ctypes.c_int32, u32_p, u8_p,
            u32_p, u64_p, u8_p, u32_p, ctypes.c_uint32,
            i32_p, i32_p, u32_p, u8_p,
        ]
        self._lib.rung36_exec_one_batch_pc.restype = None

        self._lib.rung36_eval_patch_batch_cex_abi_pc.argtypes = [
            ctypes.c_int32, ctypes.c_int32,
            u32_p, u8_p, u32_p, u8_p, u32_p, u8_p,
            u32_p, u64_p, u8_p, u32_p, u8_p,
            ctypes.c_int32, ctypes.c_uint64,
            ctypes.c_int32, u16_p, u32_p, u64_p,
            ctypes.c_int32, u32_p,
            ctypes.c_uint32, ctypes.c_uint32,
            u8_p, u16_p, u16_p, u8_p, u16_p, u8_p,
        ]
        self._lib.rung36_eval_patch_batch_cex_abi_pc.restype = None

        self._lib.rung36_exec_one_batch_pc_ro.argtypes = [
            ctypes.c_int32, ctypes.c_int32, u32_p, u8_p,
            u32_p, u64_p, u8_p, u32_p, ctypes.c_uint32,
            ctypes.c_int32, u32_p, u8_p,
            i32_p, i32_p, u32_p, u8_p,
        ]
        self._lib.rung36_exec_one_batch_pc_ro.restype = None

        self._lib.rung36_localize_poc_taint_batch_ro.argtypes = [
            ctypes.c_int32, ctypes.c_int32,
            u32_p, u8_p, u32_p, u8_p,
            u32_p, u64_p, u8_p, u32_p, u8_p,
            ctypes.c_int32, u32_p, u8_p,
            u8_p, i32_p, u8_p,
        ]
        self._lib.rung36_localize_poc_taint_batch_ro.restype = None

        self._lib.rung36_eval_patch_batch_cex_abi_pc_ro.argtypes = [
            ctypes.c_int32, ctypes.c_int32,
            u32_p, u8_p, u32_p, u8_p, u32_p, u8_p,
            u32_p, u64_p, u8_p, u32_p, u8_p,
            ctypes.c_int32, ctypes.c_uint64,
            ctypes.c_int32, u16_p, u32_p, u64_p,
            ctypes.c_int32, u32_p,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int32, u32_p, u8_p,
            u8_p, u16_p, u16_p, u8_p, u16_p, u8_p,
        ]
        self._lib.rung36_eval_patch_batch_cex_abi_pc_ro.restype = None

        self._lib.rung36_exec_one_batch_v26.argtypes = [
            ctypes.c_int32, ctypes.c_int32, u32_p, u8_p,
            u32_p, u64_p, u8_p, u32_p, ctypes.c_uint32,
            ctypes.c_int32, u32_p, u8_p, ctypes.c_uint32,
            i32_p, i32_p, u32_p, u32_p, u8_p,
        ]
        self._lib.rung36_exec_one_batch_v26.restype = None

        self._lib.rung36_eval_patch_batch_v26.argtypes = [
            ctypes.c_int32, ctypes.c_int32,
            u32_p, u8_p, u32_p, u8_p, u32_p, u8_p,
            u32_p, u64_p, u8_p, u32_p, u8_p,
            ctypes.c_int32, ctypes.c_uint64,
            ctypes.c_int32, u16_p, u32_p, u64_p,
            ctypes.c_int32, u32_p,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int32, u32_p, u8_p,
            ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
            u8_p, u16_p, u16_p, u8_p, u16_p, u8_p,
        ]
        self._lib.rung36_eval_patch_batch_v26.restype = None

    def exec_one_batch(
        self,
        words: np.ndarray,
        lens: np.ndarray,
        init_regs: np.ndarray,
        ram_seeds: np.ndarray,
        buf_regs: Optional[np.ndarray] = None,
        buf_lens: Optional[np.ndarray] = None,
        compute_taint: bool = False,
        base_pc: int = 0,
        data_syms: Optional[dict] = None,
    ) -> Dict[str, np.ndarray]:
        w_c = np.ascontiguousarray(words, dtype=np.uint32)
        n, L = w_c.shape
        l_c = np.ascontiguousarray(lens, dtype=np.uint8)
        ir_c = np.ascontiguousarray(init_regs, dtype=np.uint32)
        rs_c = np.ascontiguousarray(ram_seeds, dtype=np.uint64)
        br_c = np.ascontiguousarray(buf_regs, dtype=np.uint8) if buf_regs is not None else np.zeros(n, dtype=np.uint8)
        bl_c = np.ascontiguousarray(buf_lens, dtype=np.uint32) if buf_lens is not None else np.zeros(n, dtype=np.uint32)
        st = np.zeros(n, dtype=np.int32)
        tpc = np.zeros(n, dtype=np.int32)
        out_r = np.zeros((n, 32), dtype=np.uint32)
        tm = np.zeros((n, L), dtype=np.uint8) if compute_taint else None
        ro_a, ro_v = pack_rodata_overrides(data_syms)
        n_ro = int(len(ro_a)) if ro_a is not None else 0
        self._lib.rung36_exec_one_batch_pc_ro(
            n, L,
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            l_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ir_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            rs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            br_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_uint32(int(base_pc) & 0xFFFFFFFF),
            n_ro,
            ro_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if ro_a is not None else ctypes.POINTER(ctypes.c_uint32)(),
            ro_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if ro_v is not None else ctypes.POINTER(ctypes.c_uint8)(),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tpc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            tm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if tm is not None else ctypes.POINTER(ctypes.c_uint8)(),
        )
        out = {"status": st, "trap_pc": tpc, "out_regs": out_r}
        if tm is not None:
            out["taint_mask"] = tm == 1
        return out

    def localize_poc_taint_batch(
        self,
        buggy_words: np.ndarray,
        buggy_lens: np.ndarray,
        clean_words: np.ndarray,
        clean_lens: np.ndarray,
        poc_regs: np.ndarray,
        poc_ram_seeds: np.ndarray,
        buf_regs: np.ndarray,
        buf_lens: np.ndarray,
        modes: np.ndarray,
        data_syms: Optional[dict] = None,
    ) -> Dict[str, np.ndarray]:
        bw_c = np.ascontiguousarray(buggy_words, dtype=np.uint32)
        n, L = bw_c.shape
        bl_c = np.ascontiguousarray(buggy_lens, dtype=np.uint8)
        cw_c = np.ascontiguousarray(clean_words, dtype=np.uint32)
        cl_c = np.ascontiguousarray(clean_lens, dtype=np.uint8)
        pr_c = np.ascontiguousarray(poc_regs, dtype=np.uint32)
        ps_c = np.ascontiguousarray(poc_ram_seeds, dtype=np.uint64)
        br_c = np.ascontiguousarray(buf_regs, dtype=np.uint8)
        bufl_c = np.ascontiguousarray(buf_lens, dtype=np.uint32)
        m_c = np.ascontiguousarray(modes, dtype=np.uint8)
        fails = np.zeros(n, dtype=np.uint8)
        bst = np.zeros(n, dtype=np.int32)
        tm = np.zeros((n, L), dtype=np.uint8)
        ro_a, ro_v = pack_rodata_overrides(data_syms)
        n_ro = int(len(ro_a)) if ro_a is not None else 0
        self._lib.rung36_localize_poc_taint_batch_ro(
            n, L,
            bw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            bl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            cw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            cl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ps_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            br_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bufl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            m_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_ro,
            ro_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if ro_a is not None else ctypes.POINTER(ctypes.c_uint32)(),
            ro_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if ro_v is not None else ctypes.POINTER(ctypes.c_uint8)(),
            fails.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return {"buggy_fails": fails == 1, "buggy_status": bst, "taint_mask": tm == 1}

    def eval_patch_batch(
        self,
        cand_words: np.ndarray,
        cand_lens: np.ndarray,
        clean_words: np.ndarray,
        clean_lens: np.ndarray,
        buggy_words: np.ndarray,
        buggy_lens: np.ndarray,
        poc_regs: np.ndarray,
        poc_ram_seeds: np.ndarray,
        buf_regs: np.ndarray,
        buf_lens: np.ndarray,
        modes: np.ndarray,
        n_fuzz: int = 64,
        base_seed: int = 12345,
        compute_taint: bool = False,
        cex_counts: Optional[np.ndarray] = None,
        cex_regs: Optional[np.ndarray] = None,
        cex_ram_seeds: Optional[np.ndarray] = None,
        cex_mem: Optional[np.ndarray] = None,
        abi: str = "s31",
        base_pc: int = 0,
        data_syms: Optional[dict] = None,
    ) -> Dict[str, object]:
        if abi not in ABI_REG_MASKS:
            raise ValueError(f"Unknown abi={abi!r}; expected one of {tuple(ABI_REG_MASKS)}")
        reg_mask = ctypes.c_uint32(ABI_REG_MASKS[abi])
        cw_c = np.ascontiguousarray(cand_words, dtype=np.uint32)
        n, L = cw_c.shape
        cl_c = np.ascontiguousarray(cand_lens, dtype=np.uint8)
        rw_c = np.ascontiguousarray(clean_words, dtype=np.uint32)
        rl_c = np.ascontiguousarray(clean_lens, dtype=np.uint8)
        bw_c = np.ascontiguousarray(buggy_words, dtype=np.uint32)
        bl_c = np.ascontiguousarray(buggy_lens, dtype=np.uint8)
        pr_c = np.ascontiguousarray(poc_regs, dtype=np.uint32)
        ps_c = np.ascontiguousarray(poc_ram_seeds, dtype=np.uint64)
        br_c = np.ascontiguousarray(buf_regs, dtype=np.uint8)
        bufl_c = np.ascontiguousarray(buf_lens, dtype=np.uint32)
        m_c = np.ascontiguousarray(modes, dtype=np.uint8)

        poc_ok = np.zeros(n, dtype=np.uint8)
        pf = np.zeros(n, dtype=np.uint16)
        vf = np.zeros(n, dtype=np.uint16)
        ok = np.zeros(n, dtype=np.uint8)
        tr = np.zeros(n, dtype=np.uint16)
        tm = np.zeros((n, L), dtype=np.uint8) if compute_taint else None

        if cex_counts is not None and cex_regs is not None and cex_regs.shape[1] > 0:
            cc_c = np.ascontiguousarray(cex_counts, dtype=np.uint16)
            cr_c = np.ascontiguousarray(cex_regs, dtype=np.uint32)
            max_cex = int(cr_c.shape[1])
            cs_c = np.ascontiguousarray(cex_ram_seeds, dtype=np.uint64) if cex_ram_seeds is not None else np.zeros((n, max_cex), dtype=np.uint64)
            if cex_mem is not None and cex_mem.shape[2] > 0:
                cm_c = np.ascontiguousarray(cex_mem, dtype=np.uint32)
                max_cm = int(cm_c.shape[2])
                cm_p = cm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
            else:
                max_cm = 0
                cm_p = ctypes.POINTER(ctypes.c_uint32)()
        else:
            max_cex = 0
            cc_c = None
            cr_c = None
            cs_c = None
            max_cm = 0
            cm_p = ctypes.POINTER(ctypes.c_uint32)()

        ro_a, ro_v = pack_rodata_overrides(data_syms)
        n_ro = int(len(ro_a)) if ro_a is not None else 0
        self._lib.rung36_eval_patch_batch_cex_abi_pc_ro(
            n, L,
            cw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            cl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            rw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            rl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            bl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ps_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            br_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bufl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            m_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(n_fuzz), ctypes.c_uint64(base_seed),
            max_cex,
            cc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if cc_c is not None else ctypes.POINTER(ctypes.c_uint16)(),
            cr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if cr_c is not None else ctypes.POINTER(ctypes.c_uint32)(),
            cs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if cs_c is not None else ctypes.POINTER(ctypes.c_uint64)(),
            max_cm, cm_p,
            reg_mask,
            ctypes.c_uint32(int(base_pc) & 0xFFFFFFFF),
            n_ro,
            ro_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if ro_a is not None else ctypes.POINTER(ctypes.c_uint32)(),
            ro_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if ro_v is not None else ctypes.POINTER(ctypes.c_uint8)(),
            poc_ok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            vf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            tm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if tm is not None else ctypes.POINTER(ctypes.c_uint8)(),
        )
        out = {
            "poc_fixed": poc_ok == 1,
            "passed_fuzz": pf,
            "valid_fuzz": vf,
            "patch_ok": ok == 1,
            "cand_traps": tr,
        }
        if tm is not None:
            out["taint_mask"] = tm == 1
        return out

    def exec_one_batch_v26(
        self,
        words: np.ndarray,
        lens: np.ndarray,
        init_regs: np.ndarray,
        ram_seeds: np.ndarray,
        buf_regs: Optional[np.ndarray] = None,
        buf_lens: Optional[np.ndarray] = None,
        compute_taint: bool = False,
        base_pc: int = 0,
        data_syms: Optional[dict] = None,
        null_guard_bytes: int = 0,
    ) -> Dict[str, np.ndarray]:
        w_c = np.ascontiguousarray(words, dtype=np.uint32)
        n, L = w_c.shape
        l_c = np.ascontiguousarray(lens, dtype=np.uint8)
        ir_c = np.ascontiguousarray(init_regs, dtype=np.uint32)
        rs_c = np.ascontiguousarray(ram_seeds, dtype=np.uint64)
        br_c = np.ascontiguousarray(buf_regs, dtype=np.uint8) if buf_regs is not None else np.zeros(n, dtype=np.uint8)
        bl_c = np.ascontiguousarray(buf_lens, dtype=np.uint32) if buf_lens is not None else np.zeros(n, dtype=np.uint32)
        st = np.zeros(n, dtype=np.int32)
        tpc = np.zeros(n, dtype=np.int32)
        out_r = np.zeros((n, 32), dtype=np.uint32)
        cloop = np.zeros(n, dtype=np.uint32)
        tm = np.zeros((n, L), dtype=np.uint8) if compute_taint else None
        ro_a, ro_v = pack_rodata_overrides(data_syms)
        n_ro = int(len(ro_a)) if ro_a is not None else 0
        self._lib.rung36_exec_one_batch_v26(
            n, L,
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            l_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ir_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            rs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            br_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_uint32(int(base_pc) & 0xFFFFFFFF),
            n_ro,
            ro_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if ro_a is not None else ctypes.POINTER(ctypes.c_uint32)(),
            ro_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if ro_v is not None else ctypes.POINTER(ctypes.c_uint8)(),
            ctypes.c_uint32(int(null_guard_bytes) & 0xFFFFFFFF),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tpc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            cloop.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            tm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if tm is not None else ctypes.POINTER(ctypes.c_uint8)(),
        )
        out = {"status": st, "trap_pc": tpc, "out_regs": out_r, "cont_loop": cloop}
        if tm is not None:
            out["taint_mask"] = tm == 1
        return out

    def eval_patch_batch_v26(
        self,
        cand_words: np.ndarray,
        cand_lens: np.ndarray,
        clean_words: np.ndarray,
        clean_lens: np.ndarray,
        buggy_words: np.ndarray,
        buggy_lens: np.ndarray,
        poc_regs: np.ndarray,
        poc_ram_seeds: np.ndarray,
        buf_regs: np.ndarray,
        buf_lens: np.ndarray,
        modes: np.ndarray,
        n_fuzz: int = 64,
        base_seed: int = 12345,
        compute_taint: bool = False,
        cex_counts: Optional[np.ndarray] = None,
        cex_regs: Optional[np.ndarray] = None,
        cex_ram_seeds: Optional[np.ndarray] = None,
        cex_mem: Optional[np.ndarray] = None,
        abi: str = "s31",
        base_pc: int = 0,
        data_syms: Optional[dict] = None,
        has_err_ret: bool = True,
        err_ret: int = 0,
        null_guard_bytes: int = 0,
    ) -> Dict[str, object]:
        if abi not in ABI_REG_MASKS:
            raise ValueError(f"Unknown abi={abi!r}; expected one of {tuple(ABI_REG_MASKS)}")
        reg_mask = ctypes.c_uint32(ABI_REG_MASKS[abi])
        cw_c = np.ascontiguousarray(cand_words, dtype=np.uint32)
        n, L = cw_c.shape
        cl_c = np.ascontiguousarray(cand_lens, dtype=np.uint8)
        rw_c = np.ascontiguousarray(clean_words, dtype=np.uint32)
        rl_c = np.ascontiguousarray(clean_lens, dtype=np.uint8)
        bw_c = np.ascontiguousarray(buggy_words, dtype=np.uint32)
        bl_c = np.ascontiguousarray(buggy_lens, dtype=np.uint8)
        pr_c = np.ascontiguousarray(poc_regs, dtype=np.uint32)
        ps_c = np.ascontiguousarray(poc_ram_seeds, dtype=np.uint64)
        br_c = np.ascontiguousarray(buf_regs, dtype=np.uint8)
        bufl_c = np.ascontiguousarray(buf_lens, dtype=np.uint32)
        m_c = np.ascontiguousarray(modes, dtype=np.uint8)

        poc_ok = np.zeros(n, dtype=np.uint8)
        pf = np.zeros(n, dtype=np.uint16)
        vf = np.zeros(n, dtype=np.uint16)
        ok = np.zeros(n, dtype=np.uint8)
        tr = np.zeros(n, dtype=np.uint16)
        tm = np.zeros((n, L), dtype=np.uint8) if compute_taint else None

        if cex_counts is not None and cex_regs is not None and cex_regs.shape[1] > 0:
            cc_c = np.ascontiguousarray(cex_counts, dtype=np.uint16)
            cr_c = np.ascontiguousarray(cex_regs, dtype=np.uint32)
            max_cex = int(cr_c.shape[1])
            cs_c = np.ascontiguousarray(cex_ram_seeds, dtype=np.uint64) if cex_ram_seeds is not None else np.zeros((n, max_cex), dtype=np.uint64)
            if cex_mem is not None and cex_mem.shape[2] > 0:
                cm_c = np.ascontiguousarray(cex_mem, dtype=np.uint32)
                max_cm = int(cm_c.shape[2])
                cm_p = cm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
            else:
                max_cm = 0
                cm_p = ctypes.POINTER(ctypes.c_uint32)()
        else:
            max_cex = 0
            cc_c = None
            cr_c = None
            cs_c = None
            max_cm = 0
            cm_p = ctypes.POINTER(ctypes.c_uint32)()

        ro_a, ro_v = pack_rodata_overrides(data_syms)
        n_ro = int(len(ro_a)) if ro_a is not None else 0
        self._lib.rung36_eval_patch_batch_v26(
            n, L,
            cw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            cl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            rw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            rl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            bl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ps_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            br_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bufl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            m_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(n_fuzz), ctypes.c_uint64(base_seed),
            max_cex,
            cc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if cc_c is not None else ctypes.POINTER(ctypes.c_uint16)(),
            cr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if cr_c is not None else ctypes.POINTER(ctypes.c_uint32)(),
            cs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if cs_c is not None else ctypes.POINTER(ctypes.c_uint64)(),
            max_cm, cm_p,
            reg_mask,
            ctypes.c_uint32(int(base_pc) & 0xFFFFFFFF),
            n_ro,
            ro_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if ro_a is not None else ctypes.POINTER(ctypes.c_uint32)(),
            ro_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if ro_v is not None else ctypes.POINTER(ctypes.c_uint8)(),
            1 if has_err_ret else 0,
            ctypes.c_uint32(int(err_ret) & 0xFFFFFFFF),
            ctypes.c_uint32(int(null_guard_bytes) & 0xFFFFFFFF),
            poc_ok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            vf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            tm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if tm is not None else ctypes.POINTER(ctypes.c_uint8)(),
        )
        out = {
            "poc_fixed": poc_ok == 1,
            "passed_fuzz": pf,
            "valid_fuzz": vf,
            "patch_ok": ok == 1,
            "cand_traps": tr,
        }
        if tm is not None:
            out["taint_mask"] = tm == 1
        return out
