"""Standalone CLI: Real RV32I ELF Binary Patcher (Milestone V1).

Usage:
  python v1_elf_patcher/patch_elf.py --elf in.elf --func <sym> --poc poc.json --tests tests.json --out patched.elf
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v1_elf_patcher.abi_gate import AbiRefusalError, validate_abi_assumptions
from v1_elf_patcher.elf_reloc import _dec_b_imm, _dec_j_imm, analyze_cfg_scc, extract_pre_loop_dag, lift_acyclic_dag_topo
from v1_elf_patcher.elf_runner import DEFAULT_BUF_BASE, ST_OK, compute_poc_taint, get_function, load_elf, run_elf_function
from v1_elf_patcher.elf_splicer import splice_elf
from v1_elf_patcher.unified_solver import (
    emit_buggy_only_proof_certificate,
    emit_proof_certificate,
    format_disclaimer_comments,
    solve_patch,
    solve_patch_buggy_only,
)
from micro_ladder.rung36.oracle import Rung36Oracle

def _find_binutils(tool_name: str) -> Optional[Path]:
    cands = [
        ROOT / "phase2_extractor" / "toolchain" / "xpack-riscv-none-elf-gcc-15.2.0-1" / "bin" / f"{tool_name}.exe",
        ROOT / "phase2_extractor" / "toolchain" / "xpack-riscv-none-elf-gcc-15.2.0-1" / "bin" / tool_name,
        ROOT.parent.parent / "phase2_extractor" / "toolchain" / "xpack-riscv-none-elf-gcc-15.2.0-1" / "bin" / f"{tool_name}.exe",
    ]
    for c in cands:
        if c.exists():
            return c
    found = shutil.which(tool_name)
    return Path(found) if found else None


OBJDUMP = _find_binutils("riscv-none-elf-objdump")
READELF = _find_binutils("riscv-none-elf-readelf")
RET_WORD = 0x00008067


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_atomic_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(str(tmp), str(dst))


def _write_rollback_sidecars(
    in_elf_path: Path,
    out_elf_path: Path,
    sym_name: str,
    splice_mode: str,
) -> Dict[str, str]:
    orig_bytes = in_elf_path.read_bytes()
    pat_bytes = out_elf_path.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    pat_sha = hashlib.sha256(pat_bytes).hexdigest()
    bak_path = Path(str(out_elf_path) + ".orig.bak")
    rb_path = Path(str(out_elf_path) + ".rollback.json")
    _write_atomic_bytes(bak_path, orig_bytes)
    meta = {
        "schema_version": "1.0",
        "utc_timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "func": sym_name,
        "splice_mode": splice_mode,
        "orig_elf": str(in_elf_path.resolve()),
        "patched_elf": str(out_elf_path.resolve()),
        "backup_file": str(bak_path.resolve()),
        "orig_sha256": orig_sha,
        "patched_sha256": pat_sha,
        "orig_size_bytes": len(orig_bytes),
        "patched_size_bytes": len(pat_bytes),
    }
    _write_atomic_bytes(rb_path, json.dumps(meta, indent=2).encode("utf-8"))
    return {"backup_file": str(bak_path), "rollback_file": str(rb_path)}


def perform_rollback(rollback_json: Path, target_elf: Optional[Path] = None) -> Dict[str, object]:
    """Verify sidecar backup hash and atomically restore the exact byte-for-byte original ELF."""
    if not rollback_json.exists():
        raise FileNotFoundError(f"Rollback manifest not found: {rollback_json}")
    meta = json.loads(rollback_json.read_text(encoding="utf-8"))
    bak_path = Path(str(meta["backup_file"]))
    if not bak_path.exists():
        raise FileNotFoundError(f"Backup file missing: {bak_path}")
    exp_sha = str(meta["orig_sha256"])
    actual_bak_sha = _sha256_file(bak_path)
    if actual_bak_sha != exp_sha:
        raise RuntimeError(
            f"backup_hash_mismatch: expected {exp_sha}, got {actual_bak_sha} for {bak_path}"
        )
    dst = target_elf if target_elf is not None else Path(str(meta["patched_elf"]))
    orig_bytes = bak_path.read_bytes()
    _write_atomic_bytes(dst, orig_bytes)
    restored_sha = _sha256_file(dst)
    if restored_sha != exp_sha:
        raise RuntimeError(
            f"restored_hash_mismatch: expected {exp_sha}, got {restored_sha} for {dst}"
        )
    return {
        "status": "ROLLED_BACK",
        "restored_elf": str(dst),
        "backup_file": str(bak_path),
        "orig_sha256": exp_sha,
        "restored_sha256": restored_sha,
        "func": meta.get("func"),
    }


def _disasm_func(elf_path: Path, sym_name: str) -> str:
    if OBJDUMP is None or not OBJDUMP.exists():
        return f"; (objdump unavailable in standalone environment for {sym_name})"
    dump = subprocess.check_output([str(OBJDUMP), "-d", "-M", "no-aliases", str(elf_path)], text=True)
    lines = dump.splitlines()
    out: List[str] = []
    cap = False
    pending_cave = False
    for ln in lines:
        if "section .patch_cave:" in ln:
            cap = False
            pending_cave = True
            out.append(ln)
            continue
        if pending_cave:
            out.append(ln)
            if ln.strip():
                pending_cave = False
                cap = True
            continue
        if f"<{sym_name}>:" in ln:
            cap = True
            out.append(ln)
            continue
        if cap:
            if not ln.strip():
                cap = False
                out.append("")
            else:
                out.append(ln)
    return "\n".join(out).strip()


def run_patch_pipeline(
    elf_path: Path,
    sym_name: str,
    poc_cfg: Dict[str, object],
    tests_cfg: List[Dict[str, object]],
    out_elf: Path,
    mode: str = "bounds_guard",
    abi: Optional[str] = None,
    cert_dir: Optional[Path] = None,
    ref_body: Optional[List[int]] = None,
    skip_tier1: bool = False,
    oracle: Optional[Rung36Oracle] = None,
    diff_model=None,
    dev=None,
    bystander_sym: str = "helper_checksum",
    call_sym_addrs: Optional[Dict[int, int]] = None,
    buggy_body_override: Optional[List[int]] = None,
    data_syms: Optional[dict] = None,
    data_sym_addrs: Optional[Dict[int, int]] = None,
    enable_v3_passes: bool = False,
    budget_sec: float = 0.40,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    if oracle is None:
        oracle = Rung36Oracle()
    if abi is None:
        abi = "s31" if mode == "superopt" else "ilp32_leaf"
    if cert_dir is None:
        cert_dir = out_elf.parent / "certs"
    stem = out_elf.stem

    in_elf = load_elf(elf_path)
    fn = get_function(in_elf, sym_name)
    if fn.rvc_error is not None:
        raise AbiRefusalError(
            f"Refusing to patch {elf_path.name}:{sym_name}: RVC expansion failed ({fn.rvc_error})",
            detail={"issues": [fn.rvc_error]},
            refusal_reason="unmapped_op",
        )
    if fn.size < 4:
        raise AbiRefusalError(
            f"Refusing to patch {elf_path.name}:{sym_name}: function too small ({fn.size} bytes < 4)",
            detail={"issues": [f"func_size_lt_4:{fn.size}"]},
            refusal_reason="abi_assumption_unverified",
        )
    abi_ok, abi_err, abi_detail = validate_abi_assumptions(fn.raw_words, abi=abi, has_cont_loop=False)
    if not abi_ok:
        raise AbiRefusalError(
            f"Refusing to patch {elf_path.name}:{sym_name} under abi={abi!r}: {abi_detail['issues']}",
            detail=abi_detail,
            refusal_reason=abi_err or "abi_assumption_unverified",
        )
    fn_body = list(buggy_body_override) if buggy_body_override is not None else list(fn.body_words)
    buf_base = int(poc_cfg.get("buf_base", DEFAULT_BUF_BASE))
    buf_reg = int(poc_cfg.get("buf_reg", 0))
    buf_len = int(poc_cfg.get("buf_len", 0))
    poc_regs = np.array(poc_cfg["regs"], dtype=np.uint32)
    poc_buf = bytes.fromhex(str(poc_cfg.get("buf_hex", ""))) if buf_len > 0 else b""

    # Reference behavior: for superopt, original function IS the reference
    if mode == "superopt" or ref_body is None:
        ref_body_use = list(fn_body)
    else:
        ref_body_use = list(ref_body)
    uses_auipc = any((int(w) & 0x7F) == 0x17 for w in fn_body) or any((int(w) & 0x7F) == 0x17 for w in ref_body_use)
    base_pc = int(fn.vaddr) if uses_auipc else 0

    # Confirm original PoC behavior on input ELF
    orig_poc_res = run_elf_function(in_elf, sym_name, poc_regs, poc_buf, buf_base=buf_base, buf_len=buf_len)

    # Build benign summary vectors for solver conditioning
    bi_list = [np.array(tc["regs"], dtype=np.uint32) for tc in tests_cfg[:4]]
    bo_list = [np.array(tc["expected_regs"], dtype=np.uint32) for tc in tests_cfg[:4]]
    while len(bi_list) < 4:
        bi_list.append(bi_list[0])
        bo_list.append(bo_list[0])

    # Dynamic backward taint (using safe sandbox base 0x4000 for taint localization if buf_len > 0)
    poc_taint_r = poc_regs.copy()
    if buf_reg > 0 and buf_len > 0:
        poc_taint_r[buf_reg] = np.uint32(0x4000)
    taint_info = compute_poc_taint(oracle, fn_body, ref_body_use, poc_taint_r, buf_reg, buf_len, 1 if mode == "bounds_guard" else 0, data_syms=data_syms)

    # Solve patch using frozen 3-tier engine (+ v1a/v2.0/v2.5 symbolic support)
    sol = solve_patch(
        buggy_body=fn_body,
        ref_body=ref_body_use,
        taint_mask=taint_info["taint_mask"],
        poc_regs=poc_taint_r,
        benign_in=np.stack(bi_list),
        benign_out=np.stack(bo_list),
        buf_reg=buf_reg, buf_len=buf_len, mode=mode, abi=abi,
        dev=dev, diff_model=diff_model, oracle=oracle, skip_tier1=skip_tier1,
        budget_sec=budget_sec, base_pc=base_pc, data_syms=data_syms,
        enable_v3_passes=enable_v3_passes,
    )
    if not sol["solved"] or sol["patched_body"] is None:
        raise RuntimeError(f"Failed to synthesize Z3-proven patch for {elf_path.name}:{sym_name}")
    patched_body: List[int] = sol["patched_body"]

    # Emit machine-checkable .smt2 + .cert.json proof certificate (independent unsat recheck!)
    cert = emit_proof_certificate(
        cert_dir=cert_dir, stem=stem, tier=str(sol["tier"]), mode=mode, abi=abi,
        orig_words=fn_body, clean_words=ref_body_use, patched_words=patched_body,
        buf_reg=buf_reg, buf_len=buf_len, base_pc=base_pc, data_syms=data_syms,
    )

    # Splice real ELF on disk (in-place or .patch_cave trampoline, lowering OP_CALL_EXT + OP_DATA_SYM)
    splice_info = splice_elf(
        in_elf_path=elf_path, out_elf_path=out_elf,
        sym_vaddr=fn.vaddr, sym_foff=fn.file_offset, sym_size=fn.size,
        patched_body=patched_body, append_ret=True, call_sym_addrs=call_sym_addrs,
        data_sym_addrs=data_sym_addrs, orig_raw_bytes=fn.raw_bytes,
    )
    rb_info = _write_rollback_sidecars(elf_path, out_elf, sym_name, str(splice_info["mode"]))

    # Independent reload & verification from disk (graceful skip when binutils absent in standalone pilot_pack)!
    if OBJDUMP is not None and OBJDUMP.exists():
        r_obj = subprocess.run([str(OBJDUMP), "-d", "-M", "no-aliases", str(out_elf)], capture_output=True, text=True)
        objdump_ok = (r_obj.returncode == 0)
        assert objdump_ok, f"objdump failed on {out_elf}: {r_obj.stderr}"
    else:
        objdump_ok = None
    if READELF is not None and READELF.exists():
        r_rel = subprocess.run([str(READELF), "-l", "-S", str(out_elf)], capture_output=True, text=True)
        readelf_ok = (r_rel.returncode == 0)
        assert readelf_ok, f"readelf failed on {out_elf}: {r_rel.stderr}"
    else:
        readelf_ok = None

    reloaded = load_elf(out_elf)
    patched_poc_res = run_elf_function(reloaded, sym_name, poc_regs, poc_buf, buf_base=buf_base, buf_len=buf_len)
    if mode == "superopt":
        poc_killed = bool(patched_poc_res["status"] == ST_OK and patched_poc_res["cycles"] < orig_poc_res["cycles"])
    else:
        poc_killed = bool(patched_poc_res["status"] == ST_OK)
        if buf_len > 0 and orig_poc_res["status"] != ST_OK:
            # Exploit originally trapped -> must now exit cleanly AND not corrupt buffer
            poc_killed = poc_killed and (not patched_poc_res["buf_written"])
        if "expected_poc_a0" in poc_cfg:
            exp_a0 = int(poc_cfg["expected_poc_a0"]) & 0xFFFFFFFF
            orig_a0 = int(orig_poc_res["out_regs"][10]) & 0xFFFFFFFF
            pat_a0 = int(patched_poc_res["out_regs"][10]) & 0xFFFFFFFF
            orig_failed = (orig_poc_res["status"] != ST_OK) or (orig_a0 != exp_a0)
            poc_killed = poc_killed and orig_failed and (pat_a0 == exp_a0)
        if "expected_poc_regs" in poc_cfg:
            exp_r = [int(v) & 0xFFFFFFFF for v in poc_cfg["expected_poc_regs"]]
            orig_r = [int(v) & 0xFFFFFFFF for v in orig_poc_res["out_regs"].tolist()]
            pat_r = [int(v) & 0xFFFFFFFF for v in patched_poc_res["out_regs"].tolist()]
            check_idx = range(1, 32) if abi == "s31" else (1, 2, 3, 4, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27)
            orig_failed = (orig_poc_res["status"] != ST_OK) or any(orig_r[k] != exp_r[k] for k in check_idx)
            pat_match = all(pat_r[k] == exp_r[k] for k in check_idx)
            poc_killed = poc_killed and orig_failed and pat_match

    # Run all 100+ benign whole-function tests on RELOADED patched.elf
    benign_pass = 0
    for tc in tests_cfg:
        tr = np.array(tc["regs"], dtype=np.uint32)
        tb = bytes.fromhex(str(tc.get("buf_hex", ""))) if buf_len > 0 else b""
        res_p = run_elf_function(reloaded, sym_name, tr, tb, buf_base=buf_base, buf_len=buf_len)
        ok_st = (res_p["status"] == ST_OK)
        ok_a0 = (int(res_p["out_regs"][10]) == int(tc["expected_a0"]))
        ok_buf = (res_p["buf_data"] == bytes.fromhex(str(tc["expected_buf_hex"]))) if ("expected_buf_hex" in tc and buf_len > 0) else True
        if ok_st and ok_a0 and ok_buf:
            benign_pass += 1

    # Verify bystander function untouched & bit-exact
    bystander_ok = True
    if bystander_sym in in_elf.symbols and bystander_sym in reloaded.symbols:
        bs_r = np.zeros(32, dtype=np.uint32)
        bs_r[10], bs_r[11] = 0x1234, 0x5678
        b_orig = run_elf_function(in_elf, bystander_sym, bs_r)
        b_pat = run_elf_function(reloaded, bystander_sym, bs_r)
        bystander_ok = (b_pat["status"] == ST_OK and int(b_pat["out_regs"][10]) == int(b_orig["out_regs"][10]))

    # Save before/after disassembly diff with explicit proof-scope disclaimer
    diff_path = cert_dir / f"{stem}.diff.txt"
    disc_hdr = format_disclaimer_comments(cert["proof_scope_disclaimer"], prefix="# ")
    diff_text = (
        f"=== {stem} ({sym_name}) | {splice_info['mode']} | {sol['tier']} ===\n"
        f"{disc_hdr}"
        f"--- BEFORE ---\n{_disasm_func(elf_path, sym_name)}\n\n"
        f"--- AFTER ---\n{_disasm_func(out_elf, sym_name)}\n"
    )
    diff_path.write_text(diff_text, encoding="utf-8")

    return {
        "name": stem,
        "func": sym_name,
        "mode": mode,
        "abi": abi,
        "tier": sol["tier"],
        "splice_mode": splice_info["mode"],
        "orig_insns": len(fn_body),
        "patched_insns": len(patched_body),
        "cave_vaddr": splice_info["cave_vaddr"],
        "orig_poc_status": orig_poc_res["status_name"],
        "patched_poc_status": patched_poc_res["status_name"],
        "orig_cycles": orig_poc_res["cycles"],
        "patched_cycles": patched_poc_res["cycles"],
        "poc_killed": poc_killed,
        "benign_passed": benign_pass,
        "benign_total": len(tests_cfg),
        "bystander_ok": bystander_ok,
        "objdump_ok": objdump_ok,
        "readelf_ok": readelf_ok,
        "z3_proof_ms": cert["z3_proof_ms"],
        "solve_ms": sol["solve_ms"],
        "total_patch_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "proof_scope_disclaimer": cert["proof_scope_disclaimer"],
        "smt2_file": cert["smt2_file"],
        "cert_file": str(cert_dir / f"{stem}.cert.json"),
        "diff_file": str(diff_path),
        "backup_file": rb_info["backup_file"],
        "rollback_file": rb_info["rollback_file"],
        "out_elf": str(out_elf),
    }


def run_buggy_only_pipeline(
    elf_path: Path,
    sym_name: str,
    poc_cfg: Dict[str, object],
    out_elf: Path,
    tests_cfg: Optional[List[Dict[str, object]]] = None,
    err_ret: int = 0,
    has_err_ret: bool = True,
    bad_pred: Optional[str] = None,
    loop_prefix: bool = False,
    null_guard_bytes: Optional[int] = None,
    abi: Optional[str] = None,
    cert_dir: Optional[Path] = None,
    oracle: Optional[Rung36Oracle] = None,
    bystander_sym: str = "helper_checksum",
    call_sym_addrs: Optional[Dict[int, int]] = None,
    buggy_body_override: Optional[List[int]] = None,
    data_syms: Optional[dict] = None,
    data_sym_addrs: Optional[Dict[int, int]] = None,
    budget_sec: float = 2.0,
) -> Dict[str, object]:
    """Zero-reference hot-patching pipeline (--buggy-only): requires NO clean binary!"""
    t0 = time.perf_counter()
    if oracle is None:
        oracle = Rung36Oracle()
    if cert_dir is None:
        cert_dir = out_elf.parent / "certs"
    stem = out_elf.stem

    in_elf = load_elf(elf_path)
    fn = get_function(in_elf, sym_name)
    if fn.rvc_error is not None:
        raise AbiRefusalError(
            f"Refusing to patch {elf_path.name}:{sym_name}: RVC expansion failed ({fn.rvc_error})",
            detail={"issues": [fn.rvc_error]},
            refusal_reason="unmapped_op",
        )
    if fn.size < 4:
        raise AbiRefusalError(
            f"Refusing to patch {elf_path.name}:{sym_name}: function too small ({fn.size} bytes < 4)",
            detail={"issues": [f"func_size_lt_4:{fn.size}"]},
            refusal_reason="abi_assumption_unverified",
        )
    if buggy_body_override is not None:
        raw_body = list(buggy_body_override)
    elif loop_prefix:
        raw_body = list(fn.raw_words)
    else:
        raw_body = list(fn.body_words)

    cont_loop_addrs: Optional[Dict[int, int]] = None
    loop_id_to_slot: Optional[Dict[int, int]] = None
    if loop_prefix:
        if abi is None:
            abi = "s31"
        abi_ok, abi_err, abi_detail = validate_abi_assumptions(fn.raw_words, abi=abi, has_cont_loop=True)
        if not abi_ok:
            raise AbiRefusalError(
                f"Refusing to patch {elf_path.name}:{sym_name} under abi={abi!r}: {abi_detail['issues']}",
                detail=abi_detail,
                refusal_reason=abi_err or "abi_assumption_unverified",
            )
        pre_dag, loop_id_to_slot, lp_err = extract_pre_loop_dag(raw_body, max_len=64)
        if lp_err is not None or pre_dag is None or loop_id_to_slot is None:
            raise RuntimeError(f"extract_pre_loop_dag failed for {elf_path.name}:{sym_name}: {lp_err}")
        fn_body = pre_dag
        cont_loop_addrs = {
            int(lid): int(fn.vaddr) + (int(fn.slot_byte_offsets[int(sl)]) if fn.slot_byte_offsets and int(sl) < len(fn.slot_byte_offsets) else int(sl) * 4)
            for lid, sl in loop_id_to_slot.items()
        }
    else:
        if abi is None:
            abi = "ilp32_leaf"
        abi_ok, abi_err, abi_detail = validate_abi_assumptions(fn.raw_words, abi=abi, has_cont_loop=False)
        if not abi_ok:
            raise AbiRefusalError(
                f"Refusing to patch {elf_path.name}:{sym_name} under abi={abi!r}: {abi_detail['issues']}",
                detail=abi_detail,
                refusal_reason=abi_err or "abi_assumption_unverified",
            )
        cfg_info = analyze_cfg_scc(fn.raw_words if buggy_body_override is None else raw_body)
        if cfg_info["ok"] and cfg_info["has_backward_edge"] and not cfg_info["loop_nodes"]:
            src_words = list(fn.raw_words) if buggy_body_override is None else raw_body
            lifted_dag, l_err = lift_acyclic_dag_topo(src_words, max_len=64, strip_trailing_ret=True)
            if l_err is not None or lifted_dag is None:
                raise RuntimeError(f"lift_acyclic_dag_topo failed for {elf_path.name}:{sym_name}: {l_err}")
            fn_body = lifted_dag
        else:
            fn_body = raw_body

    buf_base = int(poc_cfg.get("buf_base", DEFAULT_BUF_BASE))
    buf_reg = int(poc_cfg.get("buf_reg", 0))
    buf_len = int(poc_cfg.get("buf_len", 0))
    poc_regs = np.array(poc_cfg["regs"], dtype=np.uint32)
    poc_buf = bytes.fromhex(str(poc_cfg.get("buf_hex", ""))) if buf_len > 0 else b""
    if null_guard_bytes is None:
        null_guard_bytes = int(poc_cfg.get("null_guard_bytes", 0 if buf_len > 0 else 4096))
    if bad_pred is None and "bad_pred" in poc_cfg:
        bad_pred = str(poc_cfg["bad_pred"])

    uses_auipc = any((int(w) & 0x7F) == 0x17 for w in fn_body)
    base_pc = int(fn.vaddr) if uses_auipc else 0

    orig_poc_res = run_elf_function(in_elf, sym_name, poc_regs, poc_buf, buf_base=buf_base, buf_len=buf_len)

    # Zero clean reference passed to solver!
    poc_solver_r = poc_regs.copy()
    if buf_reg > 0 and buf_len > 0:
        poc_solver_r[buf_reg] = np.uint32(0x4000)

    sol = solve_patch_buggy_only(
        buggy_body=fn_body,
        poc_regs=poc_solver_r,
        buf_reg=buf_reg,
        buf_len=buf_len,
        err_ret=err_ret,
        has_err_ret=has_err_ret,
        bad_pred=bad_pred,
        abi=abi,
        null_guard_bytes=null_guard_bytes,
        oracle=oracle,
        budget_sec=budget_sec,
        base_pc=base_pc,
        data_syms=data_syms,
    )
    if not sol["solved"] or sol["patched_body"] is None:
        raise RuntimeError(f"Buggy-only patch synthesis failed for {elf_path.name}:{sym_name} (cands={sol.get('n_candidates')})")
    patched_body: List[int] = sol["patched_body"]

    cert = emit_buggy_only_proof_certificate(
        cert_dir=cert_dir,
        stem=stem,
        tier=str(sol["tier"]),
        abi=abi,
        orig_words=fn_body,
        patched_words=patched_body,
        buf_reg=buf_reg,
        buf_len=buf_len,
        err_ret=err_ret,
        has_err_ret=has_err_ret,
        bad_pred=bad_pred,
        null_guard_bytes=null_guard_bytes,
        base_pc=base_pc,
        data_syms=data_syms,
    )

    splice_info = splice_elf(
        in_elf_path=elf_path,
        out_elf_path=out_elf,
        sym_vaddr=fn.vaddr,
        sym_foff=fn.file_offset,
        sym_size=fn.size,
        patched_body=patched_body,
        append_ret=not loop_prefix,
        call_sym_addrs=call_sym_addrs,
        data_sym_addrs=data_sym_addrs,
        cont_loop_addrs=cont_loop_addrs,
        orig_raw_bytes=fn.raw_bytes,
    )
    rb_info = _write_rollback_sidecars(elf_path, out_elf, sym_name, str(splice_info["mode"]))

    if OBJDUMP is not None and OBJDUMP.exists():
        r_obj = subprocess.run([str(OBJDUMP), "-d", "-M", "no-aliases", str(out_elf)], capture_output=True, text=True)
        objdump_ok = (r_obj.returncode == 0)
        assert objdump_ok, f"objdump failed on {out_elf}: {r_obj.stderr}"
    else:
        objdump_ok = None
    if READELF is not None and READELF.exists():
        r_rel = subprocess.run([str(READELF), "-l", "-S", str(out_elf)], capture_output=True, text=True)
        readelf_ok = (r_rel.returncode == 0)
        assert readelf_ok, f"readelf failed on {out_elf}: {r_rel.stderr}"
    else:
        readelf_ok = None

    reloaded = load_elf(out_elf)
    patched_poc_res = run_elf_function(reloaded, sym_name, poc_regs, poc_buf, buf_base=buf_base, buf_len=buf_len)
    poc_killed = bool(patched_poc_res["status"] == ST_OK)
    if buf_len > 0 and orig_poc_res["status"] != ST_OK:
        poc_killed = poc_killed and (not patched_poc_res["buf_written"])
    if has_err_ret:
        poc_killed = poc_killed and ((int(patched_poc_res["out_regs"][10]) & 0xFFFFFFFF) == (int(err_ret) & 0xFFFFFFFF))

    benign_pass = 0
    benign_total = len(tests_cfg) if tests_cfg else 0
    if tests_cfg:
        for tc in tests_cfg:
            tr = np.array(tc["regs"], dtype=np.uint32)
            tb = bytes.fromhex(str(tc.get("buf_hex", ""))) if tc.get("buf_hex") else b""
            t_blen = buf_len if buf_len > 0 else len(tb)
            res_p = run_elf_function(reloaded, sym_name, tr, tb, buf_base=buf_base, buf_len=t_blen)
            ok_st = (res_p["status"] == ST_OK)
            ok_a0 = (int(res_p["out_regs"][10]) == int(tc["expected_a0"]))
            ok_buf = (res_p["buf_data"] == bytes.fromhex(str(tc["expected_buf_hex"]))) if ("expected_buf_hex" in tc and t_blen > 0) else True
            if ok_st and ok_a0 and ok_buf:
                benign_pass += 1

    bystander_ok = True
    if bystander_sym in in_elf.symbols and bystander_sym in reloaded.symbols:
        bs_r = np.zeros(32, dtype=np.uint32)
        bs_r[10], bs_r[11] = 0x1234, 0x5678
        b_orig = run_elf_function(in_elf, bystander_sym, bs_r)
        b_pat = run_elf_function(reloaded, bystander_sym, bs_r)
        bystander_ok = (b_pat["status"] == ST_OK and int(b_pat["out_regs"][10]) == int(b_orig["out_regs"][10]))

    # For OP_CONT_LOOP, verify untouched loop body bytes in .text match original byte-for-byte!
    loop_body_intact = None
    if loop_prefix and loop_id_to_slot:
        orig_bytes = elf_path.read_bytes()
        pat_bytes = out_elf.read_bytes()
        min_le = min(loop_id_to_slot.values())
        le_boff = int(fn.slot_byte_offsets[min_le]) if (fn.slot_byte_offsets and min_le < len(fn.slot_byte_offsets)) else (min_le * 4)
        off_start = fn.file_offset + le_boff
        off_end = fn.file_offset + fn.size
        loop_body_intact = (orig_bytes[off_start:off_end] == pat_bytes[off_start:off_end])

    diff_path = cert_dir / f"{stem}.diff.txt"
    disc_hdr = format_disclaimer_comments(cert["proof_scope_disclaimer"], prefix="# ")
    diff_text = (
        f"=== {stem} ({sym_name}) | buggy-only | {splice_info['mode']} | {sol['tier']} ===\n"
        f"{disc_hdr}"
        f"--- BEFORE ---\n{_disasm_func(elf_path, sym_name)}\n\n"
        f"--- AFTER ---\n{_disasm_func(out_elf, sym_name)}\n"
    )
    diff_path.write_text(diff_text, encoding="utf-8")

    return {
        "name": stem,
        "func": sym_name,
        "mode": "buggy_only_cont_loop" if loop_prefix else "buggy_only",
        "abi": abi,
        "tier": sol["tier"],
        "splice_mode": splice_info["mode"],
        "orig_insns": len(raw_body),
        "pre_loop_insns": len(fn_body) if loop_prefix else None,
        "patched_insns": len(patched_body),
        "cave_vaddr": splice_info["cave_vaddr"],
        "cont_loop_addrs": splice_info.get("cont_loop_addrs"),
        "loop_body_intact": loop_body_intact,
        "err_ret": err_ret if has_err_ret else None,
        "bad_pred": cert["bad_pred"],
        "orig_poc_status": orig_poc_res["status_name"],
        "patched_poc_status": patched_poc_res["status_name"],
        "patched_poc_a0": int(patched_poc_res["out_regs"][10]),
        "poc_killed": poc_killed,
        "benign_passed": benign_pass,
        "benign_total": benign_total,
        "bystander_ok": bystander_ok,
        "objdump_ok": objdump_ok,
        "readelf_ok": readelf_ok,
        "independent_smt2_recheck": cert["independent_smt2_recheck"],
        "z3_proof_ms": cert["z3_proof_ms"],
        "solve_ms": sol["solve_ms"],
        "total_patch_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "proof_scope_disclaimer": cert["proof_scope_disclaimer"],
        "smt2_file": cert["smt2_file"],
        "cert_file": str(cert_dir / f"{stem}.cert.json"),
        "diff_file": str(diff_path),
        "backup_file": rb_info["backup_file"],
        "rollback_file": rb_info["rollback_file"],
        "out_elf": str(out_elf),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Milestone V2.7 Z3-Verified RV32I ELF Binary Patcher")
    ap.add_argument("--elf", default=None)
    ap.add_argument("--func", default=None)
    ap.add_argument("--poc", default=None)
    ap.add_argument("--tests", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", default="bounds_guard", choices=["bounds_guard", "exact_equiv", "superopt"])
    ap.add_argument("--abi", default=None, choices=["s31", "ilp32_leaf"], help="Default: s31 for superopt/loop-prefix, ilp32_leaf otherwise")
    ap.add_argument("--cert-dir", default=None)
    ap.add_argument("--buggy-only", action="store_true", help="Zero-reference mode: requires NO clean binary")
    ap.add_argument("--err-ret", type=int, default=0, help="Error return value in a0 on rejected exploit inputs (default: 0)")
    ap.add_argument("--no-err-ret", action="store_true", help="Do not constrain a0 on rejected exploit inputs (void functions)")
    ap.add_argument("--bad-pred", default=None, help="Optional symbolic exploit predicate, e.g. 'a0 == 0 || a1 >= 16'")
    ap.add_argument("--loop-prefix", action="store_true", help="Extract acyclic pre-loop prefix with OP_CONT_LOOP continuation")
    ap.add_argument("--null-guard-bytes", type=int, default=None, help="Null-page guard bytes when no buf_len (default: 4096)")
    ap.add_argument("--rollback", default=None, help="Restore original ELF byte-for-byte from a *.rollback.json manifest")
    ap.add_argument("--rollback-target", default=None, help="Optional override target path for --rollback")
    args = ap.parse_args()

    if args.rollback:
        try:
            rep = perform_rollback(
                Path(args.rollback),
                target_elf=Path(args.rollback_target) if args.rollback_target else None,
            )
            print(json.dumps(rep, indent=2))
            return
        except Exception as exc:
            print(json.dumps({"status": "ROLLBACK_FAILED", "error": str(exc)}, indent=2))
            sys.exit(3)

    if not (args.elf and args.func and args.poc and args.out):
        ap.error("--elf, --func, --poc, and --out are required unless --rollback is used")

    poc_cfg = json.loads(Path(args.poc).read_text(encoding="utf-8"))
    tests_cfg = json.loads(Path(args.tests).read_text(encoding="utf-8")) if args.tests else None
    try:
        if args.buggy_only:
            rep = run_buggy_only_pipeline(
                elf_path=Path(args.elf),
                sym_name=args.func,
                poc_cfg=poc_cfg,
                out_elf=Path(args.out),
                tests_cfg=tests_cfg,
                err_ret=args.err_ret,
                has_err_ret=not args.no_err_ret,
                bad_pred=args.bad_pred,
                loop_prefix=args.loop_prefix,
                null_guard_bytes=args.null_guard_bytes,
                abi=args.abi,
                cert_dir=Path(args.cert_dir) if args.cert_dir else None,
            )
        else:
            if not tests_cfg:
                raise ValueError("--tests is required unless --buggy-only is set")
            ref_body = poc_cfg.get("ref_body")
            rep = run_patch_pipeline(
                elf_path=Path(args.elf), sym_name=args.func, poc_cfg=poc_cfg, tests_cfg=tests_cfg,
                out_elf=Path(args.out), mode=args.mode, abi=args.abi,
                cert_dir=Path(args.cert_dir) if args.cert_dir else None, ref_body=ref_body,
            )
    except AbiRefusalError as exc:
        print(json.dumps({
            "status": "REFUSED",
            "refusal_reason": exc.refusal_reason,
            "message": str(exc),
            "detail": exc.detail,
        }, indent=2))
        sys.exit(2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
