"""Milestone V1 Unified 3-Tier Solver + Machine-Checkable Z3 SMT2 Proof Certificates.

Reuses the FROZEN Rung 3.6C engine library (zero retraining, 0 A100 units):
  - Tier 1: EnumCEGIS (+N-1 Stage B, all-slot)
  - Tier 2: NeuralPrior_C++20 (1 ms frozen R36JointSkelTwoPhaseDiff prior + Z3-CEX recond)
  - Tier 3: Direct R36JointSkelTwoPhaseDiff fallback sampling
  - Superopt mode: Strictly shorter equivalent rewrite (1-insn deletion / peephole / MCMC)

Emits standalone .smt2 + .cert.json certificates and independently re-verifies every
emitted SMT-LIB2 string via Z3 from_string() -> unsat (0 timeouts).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import z3

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from micro_ladder.rung36.enum_cegis import run_enum_cegis_batch
from micro_ladder.rung36.oracle import Rung36Oracle
from micro_ladder.rung36.z3_verify_patch import (
    ILP32_LEAF_PRESERVED,
    _has_mem,
    _sym_exec_dag,
    build_buggy_only_solver,
    call_trace_eq_expr,
    collect_data_sym_ids,
    count_calls,
    make_call_env,
    make_data_sym_env,
    verify_patch_buggy_only,
    verify_patch_z3,
)
from micro_ladder.rung36.codec import OP_CONT_LOOP, V25_EXTRA_OPS, decode_op_v15, words_to_tuples_np


def _enc_i(imm: int, rs1: int, f3: int, rd: int, opc: int = 0x13) -> int:
    return (((int(imm) & 0xFFF) << 20) | ((int(rs1) & 0x1F) << 15) | ((int(f3) & 7) << 12) | ((int(rd) & 0x1F) << 7) | (int(opc) & 0x7F)) & 0xFFFFFFFF


def _build_z3_solver_for_patch(
    cand_words: Sequence[int],
    clean_words: Sequence[int],
    buggy_words: Sequence[int],
    buf_reg: int,
    buf_len: int,
    mode: str,
    abi: str,
    timeout_ms: int = 4000,
    base_pc: int = 0,
    data_syms: Optional[Dict[int, Dict[str, object]]] = None,
) -> Tuple[z3.Solver, str]:
    pres_regs = range(1, 32) if abi == "s31" else ILP32_LEAF_PRESERVED
    dsym_ids = sorted(set(
        collect_data_sym_ids(clean_words, len(clean_words))
        + collect_data_sym_ids(cand_words, len(cand_words))
        + collect_data_sym_ids(buggy_words, len(buggy_words))
    ))
    has_ro_bytes = any(
        bool(((data_syms or {}).get(sid) or (data_syms or {}).get(str(sid)) or {}).get("is_ro"))  # type: ignore[arg-type]
        and bool(((data_syms or {}).get(sid) or (data_syms or {}).get(str(sid)) or {}).get("ro_bytes"))  # type: ignore[arg-type]
        for sid in dsym_ids
    )
    use_mem = _has_mem(clean_words, len(clean_words)) or _has_mem(cand_words, len(cand_words)) or _has_mem(buggy_words, len(buggy_words)) or has_ro_bytes
    max_calls = max(count_calls(clean_words, len(clean_words)), count_calls(cand_words, len(cand_words)), count_calls(buggy_words, len(buggy_words)))
    call_env = make_call_env(max_calls, use_mem) if max_calls > 0 else None
    logic = "QF_ABV" if use_mem else "QF_BV"
    solver = z3.SolverFor(logic)
    solver.set("timeout", int(timeout_ms))

    init_regs = [z3.BitVecVal(0, 32)] + [z3.BitVec(f"x{r}", 32) for r in range(1, 32)]
    mem0 = z3.Array("mem0", z3.BitVecSort(32), z3.BitVecSort(8)) if use_mem else None
    if buf_reg > 0 and buf_reg < 32 and buf_len > 0:
        base = init_regs[buf_reg]
        solver.add(z3.ZeroExt(32, base) + z3.BitVecVal(buf_len, 64) <= z3.BitVecVal(0x100000000, 64))
        solver.add((base & z3.BitVecVal(3, 32)) == z3.BitVecVal(0, 32))

    sp_mem = any(
        ((int(w) & 0x7F) in (0x03, 0x23)) and (((int(w) >> 15) & 0x1F) == 2)
        for w in (list(clean_words) + list(cand_words) + list(buggy_words))
    )
    dsym_env, ro_constraints = make_data_sym_env(solver, dsym_ids, data_syms, mem0, init_regs, buf_reg, buf_len, uses_sp_mem=sp_mem)
    if call_env is not None and ro_constraints:
        for rm in call_env["ret_mem"]:  # type: ignore[union-attr]
            for bv, ro_raw in ro_constraints:
                for off, byte_v in enumerate(ro_raw):
                    solver.add(z3.Select(rm, bv + z3.BitVecVal(off, 32)) == z3.BitVecVal(byte_v, 8))

    r_tr: List = []
    c_tr: List = []
    r_ok, r_regs, r_mem, r_trap, _ = _sym_exec_dag(clean_words, len(clean_words), init_regs, mem0, buf_reg, buf_len, base_pc=base_pc, call_env=call_env, out_call_trace=r_tr, dsym_env=dsym_env)
    c_ok, c_regs, c_mem, c_trap, _ = _sym_exec_dag(cand_words, len(cand_words), init_regs, mem0, buf_reg, buf_len, base_pc=base_pc, call_env=call_env, out_call_trace=c_tr, dsym_env=dsym_env)
    assert r_ok and c_ok, "Symbolic execution failed on verified patch"

    if mode == "bounds_guard":
        b_ok, _br, _bm, b_trap, _ = _sym_exec_dag(buggy_words, len(buggy_words), init_regs, mem0, buf_reg, buf_len, base_pc=base_pc, call_env=call_env, dsym_env=dsym_env)
        assert b_ok, "Symbolic execution failed on buggy function"
        no_exploit_side = z3.And(
            (c_mem == mem0) if use_mem else z3.BoolVal(True),
            (c_tr[0] == z3.BitVecVal(0, 32)) if max_calls > 0 else z3.BoolVal(True),
        )
        safety = z3.And(z3.Not(c_trap), z3.Implies(b_trap, no_exploit_side))
        eq_parts = [c_regs[r] == r_regs[r] for r in pres_regs]
        if use_mem:
            eq_parts.append(c_mem == r_mem)
        if max_calls > 0:
            eq_parts.append(call_trace_eq_expr(r_tr, c_tr, use_mem))
        pres = z3.Implies(z3.And(z3.Not(b_trap), z3.Not(r_trap)), z3.And(eq_parts))
        solver.add(z3.Not(z3.And(safety, pres)))
    else:
        solver.add(z3.Not(r_trap))
        eq_parts = [z3.Not(c_trap)] + [c_regs[r] == r_regs[r] for r in pres_regs]
        if use_mem:
            eq_parts.append(c_mem == r_mem)
        if max_calls > 0:
            eq_parts.append(call_trace_eq_expr(r_tr, c_tr, use_mem))
        solver.add(z3.Not(z3.And(eq_parts)))
    return solver, logic


def make_proof_scope_disclaimer(
    abi: str,
    mode: str,
    buf_reg: int = 0,
    buf_len: int = 0,
    has_data_syms: bool = False,
    has_calls: bool = False,
    has_cont_loop: bool = False,
) -> Dict[str, object]:
    """Explicit proof-scope disclaimer embedded in .cert.json, .smt2, and .diff.txt."""
    abi_desc = (
        "RISC-V ILP32 leaf-function ABI: preserves {a0, a1, ra, sp, gp, tp, s0..s11} + modeled memory; "
        "treats {t0..t6, a2..a7} as free caller-saved scratch."
        if abi != "s31"
        else "Strict full-register ABI (s31): preserves all 31 GPRs {x1..x31} + modeled memory."
    )
    assumptions = [
        f"ABI assumption: {abi_desc}",
        "Sequential single-threaded RV32IM execution inside the modeled 32-bit address space.",
    ]
    if buf_reg > 0 and buf_len > 0:
        assumptions.append(f"Buffer alignment/non-wrap: x{buf_reg} is 4-byte aligned and x{buf_reg} + {buf_len} <= 2^32.")
    if has_data_syms:
        assumptions.append("Data symbols: .rodata bytes bound to concrete ELF contents; .data/.bss modeled as symbolic memory.")
    if has_calls:
        assumptions.append("External calls modeled via uninterpreted deterministic summaries (no hidden callbacks or aliasing).")
    if has_cont_loop:
        assumptions.append("Pre-loop guard mode: loop body/continuation is untouched and treated as an uninterpreted continuation.")
    not_covered = [
        "interrupts_and_exceptions",
        "concurrency_and_mmio_side_effects",
        "external_callee_internal_bugs",
        "functional_behavior_on_bad_pred_inputs",
    ]
    not_covered_descriptions = {
        "interrupts_and_exceptions": "Does NOT model asynchronous interrupts, hardware traps, or exceptions outside modeled memory bounds.",
        "concurrency_and_mmio_side_effects": "Does NOT prove absence of concurrency races, MMIO side effects, or timing/power side-channels.",
        "external_callee_internal_bugs": "Does NOT verify internal implementations of external callees (modeled as uninterpreted summaries).",
        "functional_behavior_on_bad_pred_inputs": "Does NOT constrain functional behavior on bad-pred inputs beyond clean error return and zero side effects.",
    }
    return {
        "schema_version": "1.0",
        "abi": abi,
        "mode": mode,
        "summary": "Z3 QF_ABV/QF_BV proof holds strictly under the listed ABI, memory, and model assumptions.",
        "assumptions": assumptions,
        "not_covered": not_covered,
        "not_covered_descriptions": not_covered_descriptions,
    }


def format_disclaimer_comments(disclaimer: Dict[str, object], prefix: str = "; ") -> str:
    """Format proof_scope_disclaimer dict as comment header lines for .smt2 or .diff.txt."""
    lines = [
        f"{prefix}PROOF SCOPE DISCLAIMER (schema v{disclaimer.get('schema_version', '1.0')})",
        f"{prefix}{disclaimer.get('summary', '')}",
    ]
    for item in disclaimer.get("assumptions", []):  # type: ignore[union-attr]
        lines.append(f"{prefix}  - ASSUMED: {item}")
    descs = disclaimer.get("not_covered_descriptions", {})  # type: ignore[assignment]
    for key in disclaimer.get("not_covered", []):  # type: ignore[union-attr]
        desc = descs.get(key, key) if isinstance(descs, dict) else key
        lines.append(f"{prefix}  - NOT COVERED [{key}]: {desc}")
    return "\n".join(lines) + "\n"


def emit_proof_certificate(
    cert_dir: Path,
    stem: str,
    tier: str,
    mode: str,
    abi: str,
    orig_words: Sequence[int],
    clean_words: Sequence[int],
    patched_words: Sequence[int],
    buf_reg: int,
    buf_len: int,
    timeout_ms: int = 4000,
    base_pc: int = 0,
    data_syms: Optional[Dict[int, Dict[str, object]]] = None,
) -> Dict[str, object]:
    """Emit standalone .smt2 + .cert.json and independently re-check SMT2 -> unsat."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    solver, logic = _build_z3_solver_for_patch(
        patched_words, clean_words, orig_words, buf_reg, buf_len, mode, abi,
        timeout_ms=timeout_ms, base_pc=base_pc, data_syms=data_syms,
    )
    res = solver.check()
    if res != z3.unsat:
        raise RuntimeError(f"Certificate proof failed for {stem}: Z3 returned {res}")
    smt2_text = solver.to_smt2()
    if "(check-sat)" not in smt2_text:
        smt2_text = smt2_text + "\n(check-sat)\n"
    has_calls = max(count_calls(clean_words, len(clean_words)), count_calls(patched_words, len(patched_words)), count_calls(orig_words, len(orig_words))) > 0
    has_dsyms = bool(
        collect_data_sym_ids(clean_words, len(clean_words))
        or collect_data_sym_ids(patched_words, len(patched_words))
        or collect_data_sym_ids(orig_words, len(orig_words))
    )
    has_cont_loop = any(decode_op_v15(int(w)) == OP_CONT_LOOP for w in orig_words) or any(
        decode_op_v15(int(w)) == OP_CONT_LOOP for w in patched_words
    )
    disclaimer = make_proof_scope_disclaimer(
        abi=abi, mode=mode, buf_reg=buf_reg, buf_len=buf_len,
        has_data_syms=has_dsyms, has_calls=has_calls, has_cont_loop=has_cont_loop,
    )
    smt2_text = format_disclaimer_comments(disclaimer, prefix="; ") + smt2_text

    # Independent roundtrip re-verification from raw SMT-LIB2 string!
    re_solver = z3.Solver()
    re_solver.set("timeout", int(timeout_ms))
    re_solver.from_string(smt2_text)
    re_res = re_solver.check()
    if re_res != z3.unsat:
        raise RuntimeError(f"Independent SMT2 re-check failed for {stem}: {re_res}")
    z3_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    smt2_path = cert_dir / f"{stem}.smt2"
    cert_path = cert_dir / f"{stem}.cert.json"
    smt2_path.write_text(smt2_text, encoding="utf-8")
    smt2_sha = hashlib.sha256(smt2_text.encode("utf-8")).hexdigest()

    cert = {
        "name": stem,
        "status": "PROVEN_UNSAT",
        "independent_smt2_recheck": "UNSAT",
        "logic": logic,
        "abi": abi,
        "mode": mode,
        "tier": tier,
        "z3_proof_ms": z3_ms,
        "buf_reg": buf_reg,
        "buf_len": buf_len,
        "base_pc": hex(int(base_pc) & 0xFFFFFFFF),
        "orig_len": len(orig_words),
        "patched_len": len(patched_words),
        "orig_words": [f"0x{int(w) & 0xFFFFFFFF:08x}" for w in orig_words],
        "patched_words": [f"0x{int(w) & 0xFFFFFFFF:08x}" for w in patched_words],
        "smt2_file": str(smt2_path),
        "smt2_sha256": smt2_sha,
        "proof_scope_disclaimer": disclaimer,
    }
    cert_path.write_text(json.dumps(cert, indent=2), encoding="utf-8")
    return cert


def _solve_superopt(
    buggy_body: List[int],
    buf_reg: int,
    buf_len: int,
    abi: str,
    base_pc: int = 0,
) -> Tuple[Optional[List[int]], str]:
    """Strictly shorter equivalent rewrite gated by exact Z3 (QF_ABV / QF_BV)."""
    n = len(buggy_body)
    # 1. Try deleting each single redundant instruction
    for k in range(n):
        cand = buggy_body[:k] + buggy_body[k + 1 :]
        if not cand:
            continue
        zr = verify_patch_z3(cand, len(cand), buggy_body, n, buggy_body, n, buf_reg, buf_len, mode="exact_equiv", abi=abi, base_pc=base_pc)
        if zr["status"] == "PROVEN":
            return cand, "Tier1_Superopt_DCE"

    # 2. Try adjacent 2-insn constant folding: addi r, x0, 0 ; ori r, r, k -> addi r, x0, k
    for k in range(n - 1):
        w0, w1 = buggy_body[k], buggy_body[k + 1]
        if (w0 & 0x7F) == 0x13 and ((w0 >> 12) & 7) == 0 and ((w0 >> 15) & 0x1F) == 0 and ((w0 >> 20) & 0xFFF) == 0:
            rd0 = (w0 >> 7) & 0x1F
            if (w1 & 0x7F) == 0x13 and ((w1 >> 12) & 7) == 6 and ((w1 >> 15) & 0x1F) == rd0 and ((w1 >> 7) & 0x1F) == rd0:
                imm1 = (w1 >> 20) & 0xFFF
                folded = _enc_i(imm1, 0, 0, rd0)
                cand = buggy_body[:k] + [folded] + buggy_body[k + 2 :]
                zr = verify_patch_z3(cand, len(cand), buggy_body, n, buggy_body, n, buf_reg, buf_len, mode="exact_equiv", abi=abi, base_pc=base_pc)
                if zr["status"] == "PROVEN":
                    return cand, "Tier1_Superopt_ConstFold"

    # 3. General 2-to-1 peephole: replace any (w_k, w_{k+1}) with w_k or w_{k+1}
    for k in range(n - 1):
        for keep in (buggy_body[k], buggy_body[k + 1]):
            cand = buggy_body[:k] + [keep] + buggy_body[k + 2 :]
            zr = verify_patch_z3(cand, len(cand), buggy_body, n, buggy_body, n, buf_reg, buf_len, mode="exact_equiv", abi=abi, base_pc=base_pc)
            if zr["status"] == "PROVEN":
                return cand, "Tier1_Superopt_Peephole"

    return None, "UNSOLVED"


def _load_frozen_diff(dev):
    import torch
    from micro_ladder.rung36.models import R36JointSkelTwoPhaseDiff
    ckpt = ROOT / "micro_ladder" / "rung36" / "runs_r36" / "R36JointSkelTwoPhaseDiff_CEGIS_RLVR_best.pt"
    m = R36JointSkelTwoPhaseDiff(L=24).to(dev).eval()
    m.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["model"])
    return m


def solve_patch(
    buggy_body: List[int],
    ref_body: List[int],
    taint_mask: np.ndarray,
    poc_regs: np.ndarray,
    benign_in: np.ndarray,
    benign_out: np.ndarray,
    buf_reg: int = 0,
    buf_len: int = 0,
    mode: str = "bounds_guard",   # "bounds_guard", "exact_equiv", or "superopt"
    abi: str = "ilp32_leaf",
    dev=None,
    diff_model=None,
    oracle: Optional[Rung36Oracle] = None,
    skip_tier1: bool = False,
    budget_sec: float = 0.40,
    seed: int = 3601,
    base_pc: int = 0,
    data_syms: Optional[dict] = None,
    enable_v3_passes: bool = False,
) -> Dict[str, object]:
    """Run unified 3-tier patcher (zero retraining) returning patched body + tier + timing."""
    t0 = time.perf_counter()
    if mode == "superopt":
        pw, tier = _solve_superopt(buggy_body, buf_reg, buf_len, abi=abi, base_pc=base_pc)
        return {
            "solved": pw is not None,
            "patched_body": pw,
            "tier": tier,
            "solve_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if oracle is None:
        oracle = Rung36Oracle()
    import torch
    from micro_ladder.rung36.neural_prior_search import run_neural_prior_search_batch
    from micro_ladder.rung36.patch_mcmc import run_patch_mcmc_cegis_batch
    from micro_ladder.rung36.run_rung36c_polish import _eval_diff_abi
    if dev is None:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    has_v20_extra = any(decode_op_v15(int(w)) in V25_EXTRA_OPS for w in buggy_body) or any(
        decode_op_v15(int(w)) in V25_EXTRA_OPS for w in ref_body
    )
    use_v15_only = has_v20_extra or len(buggy_body) > 24 or len(ref_body) > 24 or bool(data_syms)
    L = 64 if max(len(buggy_body), len(ref_body)) > 48 else (48 if use_v15_only else 24)

    bw_a = np.zeros((1, L), dtype=np.uint32); bw_a[0, : len(buggy_body)] = buggy_body
    cw_a = np.zeros((1, L), dtype=np.uint32); cw_a[0, : len(ref_body)] = ref_body
    bl_a = np.array([len(buggy_body)], dtype=np.uint8)
    cl_a = np.array([len(ref_body)], dtype=np.uint8)
    tm_a = np.zeros((1, L), dtype=np.uint8)
    tm_src = np.asarray(taint_mask, dtype=np.uint8).reshape(-1)
    tm_a[0, : min(L, len(tm_src))] = tm_src[:L]
    pr_a = np.asarray(poc_regs, dtype=np.uint32).reshape(1, 32)
    ps_a = np.array([777], dtype=np.uint64)
    br_a = np.array([buf_reg], dtype=np.uint8)
    bufl_a = np.array([buf_len], dtype=np.uint32)
    md_int = 1 if mode == "bounds_guard" else 0
    md_a = np.array([md_int], dtype=np.uint8)
    bpc_a = np.array([int(base_pc) & 0xFFFFFFFF], dtype=np.uint32)

    # Tier 1: EnumCEGIS (+N-1 Stage B, all-slot, optional V3 passes + OP_DATA_SYM)
    if not skip_tier1:
        r1 = run_enum_cegis_batch(
            oracle, bw_a, bl_a, cw_a, cl_a, tm_a, pr_a, ps_a, br_a, bufl_a, md_a,
            budget_sec_per_case=budget_sec, seed=seed, abi=abi,
            enable_n_minus_1_guards=True, search_all_slots=True, base_pcs=bpc_a,
            data_syms_list=[data_syms] if data_syms is not None else None,
            enable_v3_passes=enable_v3_passes,
        )
        if bool(r1["proven_mask"][0]):
            ol = int(r1["out_lens"][0])
            pw = [int(x) for x in r1["out_words"][0, :ol].tolist()]
            return {
                "solved": True, "patched_body": pw,
                "tier": f"Tier1_EnumCEGIS({next((k for k,v in r1['stage_hits'].items() if v), 'hit')})",
                "solve_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    # For Scope v1a/v2.5 sequences (>24 slots or RV32M / OP_RET / OP_CALL_EXT / OP_DATA_SYM), use STOKE_MCMC_v3
    if use_v15_only:
        rm = run_patch_mcmc_cegis_batch(
            oracle, bw_a, bl_a, cw_a, cl_a, tm_a, pr_a, ps_a, br_a, bufl_a, md_a,
            budget_sec_per_case=budget_sec, seed=seed, abi=abi, base_pcs=bpc_a,
            data_syms_list=[data_syms] if data_syms is not None else None,
        )
        if bool(rm["proven_mask"][0]):
            ol = int(rm["out_lens"][0])
            pw = [int(x) for x in rm["out_words"][0, :ol].tolist()]
            return {
                "solved": True, "patched_body": pw,
                "tier": "Tier2_STOKE_MCMC_v15",
                "solve_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        return {
            "solved": False, "patched_body": None, "tier": "UNSOLVED",
            "solve_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Tier 2: NeuralPrior_C++20 (1 ms frozen diffusion prior + Z3-CEX recond + shared N-1 Stage B)
    if diff_model is None:
        diff_model = _load_frozen_diff(dev)
    bt = torch.from_numpy(words_to_tuples_np(bw_a, bl_a, L=L)).to(dev, dtype=torch.long)
    tm_t = torch.from_numpy(tm_a).to(dev, dtype=torch.long)
    bi0 = torch.from_numpy(np.asarray(benign_in, dtype=np.uint32)[0].astype(np.int64)).to(dev, dtype=torch.long)[None, :]
    bo0 = torch.from_numpy(np.asarray(benign_out, dtype=np.uint32)[0].astype(np.int64)).to(dev, dtype=torch.long)[None, :]
    io_t = (
        torch.from_numpy(pr_a.astype(np.int64)).to(dev, dtype=torch.long),
        torch.from_numpy(br_a.astype(np.int64)).to(dev, dtype=torch.long),
        torch.from_numpy(bufl_a.astype(np.int64)).to(dev, dtype=torch.long),
        torch.from_numpy(md_a.astype(np.int64)).to(dev, dtype=torch.long),
        bi0, bo0,
    )
    r2 = run_neural_prior_search_batch(
        diff_model, oracle, bt, tm_t, io_t, bw_a, bl_a, cw_a, cl_a, tm_a,
        pr_a, ps_a, br_a, bufl_a, md_a,
        budget_sec_per_case=budget_sec, seed=seed, abi=abi,
        use_uniform_prior=False, enable_stage_b_guards=True, enable_n_minus_1_guards=True,
    )
    if bool(r2["proven_mask"][0]):
        ol = int(r2["out_lens"][0])
        pw = [int(x) for x in r2["out_words"][0, :ol].tolist()]
        return {
            "solved": True, "patched_body": pw,
            "tier": f"Tier2_NeuralPrior({next((k for k,v in r2['stage_hits'].items() if v), 'hit')})",
            "solve_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Tier 3: Direct R36JointSkelTwoPhaseDiff fallback sampling
    r3 = _eval_diff_abi(
        diff_model, oracle, bt, tm_t, io_t, bw_a, bl_a, cw_a, cl_a,
        pr_a, ps_a, br_a, bufl_a, md_a, k_a=24, k_b=16, k_full=16, seed=seed, abi=abi,
    )
    if bool(r3["proven_mask"][0]):
        ol = int(r3["best_l"][0])
        pw = [int(x) for x in r3["best_w"][0, :ol].tolist()]
        return {
            "solved": True, "patched_body": pw,
            "tier": "Tier3_DiffFallback",
            "solve_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    return {
        "solved": False, "patched_body": None, "tier": "UNSOLVED",
        "solve_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def emit_buggy_only_proof_certificate(
    cert_dir: Path,
    stem: str,
    tier: str,
    abi: str,
    orig_words: Sequence[int],
    patched_words: Sequence[int],
    buf_reg: int = 0,
    buf_len: int = 0,
    err_ret: int = 0,
    has_err_ret: bool = True,
    bad_pred: Optional[str] = None,
    null_guard_bytes: int = 0,
    timeout_ms: int = 4000,
    base_pc: int = 0,
    data_syms: Optional[Dict[int, Dict[str, object]]] = None,
) -> Dict[str, object]:
    """Emit standalone .smt2 + .cert.json proof certificate for --buggy-only (independent unsat recheck!)."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    solver, meta = build_buggy_only_solver(
        cand_words=patched_words,
        cand_len=len(patched_words),
        buggy_words=orig_words,
        buggy_len=len(orig_words),
        buf_reg=buf_reg,
        buf_len=buf_len,
        err_ret=err_ret,
        has_err_ret=has_err_ret,
        bad_pred=bad_pred,
        abi=abi,
        base_pc=base_pc,
        data_syms=data_syms,
        null_guard_bytes=null_guard_bytes,
        timeout_ms=timeout_ms,
    )
    if solver is None:
        raise RuntimeError(f"Buggy-only certificate build failed for {stem}: {meta}")
    res = solver.check()
    if res != z3.unsat:
        raise RuntimeError(f"Buggy-only certificate proof failed for {stem}: Z3 returned {res}")
    smt2_text = solver.to_smt2()
    if "(check-sat)" not in smt2_text:
        smt2_text = smt2_text + "\n(check-sat)\n"
    has_cont_loop = any(decode_op_v15(int(w)) == OP_CONT_LOOP for w in orig_words) or any(
        decode_op_v15(int(w)) == OP_CONT_LOOP for w in patched_words
    )
    has_calls = max(count_calls(orig_words, len(orig_words)), count_calls(patched_words, len(patched_words))) > 0
    has_dsyms = bool(
        collect_data_sym_ids(orig_words, len(orig_words))
        or collect_data_sym_ids(patched_words, len(patched_words))
    )
    cert_mode = "buggy_only_cont_loop" if has_cont_loop else "buggy_only"
    disclaimer = make_proof_scope_disclaimer(
        abi=abi, mode=cert_mode, buf_reg=buf_reg, buf_len=buf_len,
        has_data_syms=has_dsyms, has_calls=has_calls, has_cont_loop=has_cont_loop,
    )
    smt2_text = format_disclaimer_comments(disclaimer, prefix="; ") + smt2_text

    # Independent roundtrip re-verification from raw SMT-LIB2 string!
    re_solver = z3.Solver()
    re_solver.set("timeout", int(timeout_ms))
    re_solver.from_string(smt2_text)
    re_res = re_solver.check()
    if re_res != z3.unsat:
        raise RuntimeError(f"Independent buggy-only SMT2 re-check failed for {stem}: {re_res}")
    z3_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    smt2_path = cert_dir / f"{stem}.smt2"
    cert_path = cert_dir / f"{stem}.cert.json"
    smt2_path.write_text(smt2_text, encoding="utf-8")
    smt2_sha = hashlib.sha256(smt2_text.encode("utf-8")).hexdigest()

    cert = {
        "name": stem,
        "status": "PROVEN_UNSAT",
        "independent_smt2_recheck": "UNSAT",
        "logic": meta["logic"],
        "abi": abi,
        "mode": cert_mode,
        "tier": tier,
        "err_ret": err_ret if has_err_ret else None,
        "has_err_ret": bool(has_err_ret),
        "bad_pred": meta["bad_pred_used"],
        "null_guard_bytes": int(null_guard_bytes),
        "has_cont_loop": has_cont_loop,
        "z3_proof_ms": z3_ms,
        "buf_reg": buf_reg,
        "buf_len": buf_len,
        "base_pc": hex(int(base_pc) & 0xFFFFFFFF),
        "orig_len": len(orig_words),
        "patched_len": len(patched_words),
        "orig_words": [f"0x{int(w) & 0xFFFFFFFF:08x}" for w in orig_words],
        "patched_words": [f"0x{int(w) & 0xFFFFFFFF:08x}" for w in patched_words],
        "smt2_file": str(smt2_path),
        "smt2_sha256": smt2_sha,
        "proof_scope_disclaimer": disclaimer,
    }
    cert_path.write_text(json.dumps(cert, indent=2), encoding="utf-8")
    return cert


def solve_patch_buggy_only(
    buggy_body: List[int],
    poc_regs: np.ndarray,
    buf_reg: int = 0,
    buf_len: int = 0,
    err_ret: int = 0,
    has_err_ret: bool = True,
    bad_pred: Optional[str] = None,
    abi: str = "ilp32_leaf",
    null_guard_bytes: int = 0,
    oracle: Optional[Rung36Oracle] = None,
    budget_sec: float = 2.0,
    seed: int = 3601,
    base_pc: int = 0,
    data_syms: Optional[dict] = None,
) -> Dict[str, object]:
    """Zero-reference hot-patch solver (requires NO clean binary)."""
    from micro_ladder.rung36.enum_cegis import run_enum_cegis_buggy_only
    t0 = time.perf_counter()
    if oracle is None:
        oracle = Rung36Oracle()
    res = run_enum_cegis_buggy_only(
        oracle=oracle,
        buggy_words=buggy_body,
        poc_regs=poc_regs,
        buf_reg=buf_reg,
        buf_len=buf_len,
        err_ret=err_ret,
        has_err_ret=has_err_ret,
        bad_pred=bad_pred,
        abi=abi,
        null_guard_bytes=null_guard_bytes,
        base_pc=base_pc,
        data_syms=data_syms,
        budget_sec=budget_sec,
        seed=seed,
    )
    return {
        "solved": bool(res["proven"]),
        "patched_body": res["patched_words"],
        "tier": str(res["stage"]),
        "z3_ms": res["z3_ms"],
        "n_candidates": res["n_candidates"],
        "solve_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
