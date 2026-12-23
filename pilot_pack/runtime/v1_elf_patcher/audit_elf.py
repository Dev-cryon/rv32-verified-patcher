"""Local-First Anonymized Refusal-Funnel Scanner (Milestone V2.8).

Read-only CLI that scans RV32I/RV32IM/RV32IMC object files (.o) or linked executables (.elf),
expands standard 16-bit RVC instructions, runs the exact Tarjan SCC + OP_CALL_EXT + OP_DATA_SYM
+ fail-closed ABI gate, and emits strictly AGGREGATE telemetry JSON by default (--counts-only).

Privacy modes:
  --counts-only   (DEFAULT) Aggregate counts & histograms ONLY (schema v2.8_counts_only).
                  ZERO per-function IDs, ZERO unsalted hashes, ZERO symbol names,
                  ZERO file paths, ZERO binary/source bytes.
  --salted-ids    (OPT-IN)  Per-function IDs salted with a fresh 128-bit local random salt
                  (or --salt-file); the salt is NEVER written into the telemetry JSON.
  --plain-symbols (OPT-IN)  Includes raw symbol & file names for local-only debugging.

Usage:
  python v1_elf_patcher/audit_elf.py in1.elf in2.o --out pilot_telemetry.json [--counts-only | --salted-ids | --plain-symbols]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v1_elf_patcher.elf_reloc import (
    NOP_WORD,
    RET_WORD,
    ElfFuncReloc,
    enc_call_ext,
    lift_cfg_tarjan,
    lift_function_words,
    parse_elf_functions_with_relocs,
)
from v1_elf_patcher.abi_gate import validate_abi_assumptions

REFUSAL_ENUM = {
    "len_gt_64",
    "indirect_jalr",
    "unhandled_data_reloc",
    "unhandled_call_reloc",
    "unmapped_op",
    "abi_frame_unsafe",
    "empty_pre_loop_prefix",
    "other",
}


def _sext12(v: int) -> int:
    v &= 0xFFF
    return (v - 0x1000) if (v & 0x800) else v


def _lift_linked_auipc_jalr_calls(
    words: Sequence[int],
    fn_vaddr: int,
    slot_byte_offsets: Sequence[int],
    sym_addrs: Dict[int, str],
    sym_registry: Dict[str, int],
) -> Tuple[List[int], bool]:
    """Lift linked auipc+jalr direct call pairs into [OP_CALL_EXT, NOP/RET] for read-only auditing."""
    out = [int(w) & 0xFFFFFFFF for w in words]
    n = len(out)
    has_call = False
    i = 0
    while i + 1 < n:
        w0, w1 = out[i], out[i + 1]
        if (w0 & 0x7F) == 0x17 and (w1 & 0x7F) == 0x67 and w1 != RET_WORD:
            rd0 = (w0 >> 7) & 0x1F
            rd1 = (w1 >> 7) & 0x1F
            rs1_1 = (w1 >> 15) & 0x1F
            if rd0 == rs1_1 and rd1 in (0, 1):
                hi = w0 & 0xFFFFF000
                lo = _sext12((w1 >> 20) & 0xFFF)
                boff = slot_byte_offsets[i] if i < len(slot_byte_offsets) else i * 4
                tgt = (fn_vaddr + boff + hi + lo) & 0xFFFFFFFF
                if tgt in sym_addrs:
                    name = sym_addrs[tgt]
                    if name not in sym_registry:
                        sym_registry[name] = len(sym_registry) + 1
                    sid = sym_registry[name]
                    if rd0 == 1 and rd1 == 1:
                        out[i] = enc_call_ext(sid)
                        out[i + 1] = NOP_WORD
                        has_call = True
                        i += 2
                        continue
                    if rd0 in (5, 6, 28, 29, 30, 31) and rd1 == 0:
                        out[i] = enc_call_ext(sid)
                        out[i + 1] = RET_WORD
                        has_call = True
                        i += 2
                        continue
        i += 1
    return out, has_call


def _bucket_len(n: int) -> str:
    if n <= 8:
        return "1_8"
    if n <= 16:
        return "9_16"
    if n <= 32:
        return "17_32"
    if n <= 64:
        return "33_64"
    if n <= 128:
        return "65_128"
    return "129_plus"


def _map_refusal_reason(err: Optional[str]) -> str:
    if not err:
        return "other"
    e = str(err)
    if e in REFUSAL_ENUM:
        return e
    if e in ("pre_loop_too_long", "len_gt_64"):
        return "len_gt_64"
    if e in ("indirect_jalr", "unhandled_jal_rd"):
        return "indirect_jalr"
    if e in (
        "unhandled_data_reloc",
        "unhandled_got_tls_reloc",
        "ambiguous_hi20_multi_reloc",
        "ambiguous_lo12_in_call",
        "ambiguous_pcrel_lo12",
        "ambiguous_hi20_lo12",
        "hi20_lo12_delta_overflow",
        "orphan_hi20_reloc",
        "malformed_hi20_rd0",
        "malformed_hi20_opc",
        "malformed_pcrel_hi20_opc",
        "unhandled_lo12_insn",
        "rodata_table_changed",
        "data_sym_reg_error",
    ):
        return "unhandled_data_reloc"
    if e in (
        "call_reloc_disallowed",
        "truncated_call_pair",
        "malformed_call_pair",
        "malformed_call_regs",
    ) or e.startswith("unhandled_reloc_"):
        return "unhandled_call_reloc"
    if e.startswith("rvc_") or e in (
        "unmapped_op",
        "auipc_cannot_reorder",
        "pre_loop_syntax_err",
        "bad_branch_imm",
        "bad_jal_imm",
        "oob_branch_or_jal",
        "oob_branch_reloc",
        "branch_rewrite_oob",
        "jal_rewrite_oob",
        "non_fwd_bridge",
    ):
        return "unmapped_op"
    if e in ("abi_assumption_unverified", "abi_frame_unsafe"):
        return "abi_frame_unsafe"
    if e in (
        "empty_func",
        "empty_after_strip",
        "loop_at_entry_slot0",
        "no_reachable_loop_entry",
        "pre_loop_exit_past_end",
        "cycle_in_pre_loop",
    ):
        return "empty_pre_loop_prefix"
    return "other"


def _classify_function(
    fn: ElfFuncReloc,
    sym_addrs: Optional[Dict[int, str]],
    privacy_mode: str,
    salt: Optional[str],
    input_label: str,
) -> Dict[str, object]:
    if fn.rvc_error is not None:
        rec_err: Dict[str, object] = {
            "insn_len": max(1, fn.size // 2),
            "status": "refused",
            "refusal_reason": _map_refusal_reason(fn.rvc_error),
            "has_call_ext": False,
            "has_data_sym": False,
            "has_loop": False,
            "n_rvc_expanded": int(fn.n_rvc_expanded),
        }
        if privacy_mode == "salted-ids":
            rec_err["func_id"] = hashlib.sha256(f"{salt}:{fn.name}".encode("utf-8")).hexdigest()[:12]
        elif privacy_mode == "plain-symbols":
            rec_err["func_id"] = hashlib.sha256(fn.name.encode("utf-8")).hexdigest()[:12]
            rec_err["func_name"] = fn.name
            rec_err["input_name"] = input_label
        return rec_err

    n_insns = len(fn.words)
    rec: Dict[str, object] = {
        "insn_len": n_insns,
        "status": "refused",
        "refusal_reason": None,
        "has_call_ext": False,
        "has_data_sym": False,
        "has_loop": False,
        "n_rvc_expanded": int(fn.n_rvc_expanded),
    }
    if privacy_mode == "salted-ids":
        rec["func_id"] = hashlib.sha256(f"{salt}:{fn.name}".encode("utf-8")).hexdigest()[:12]
    elif privacy_mode == "plain-symbols":
        rec["func_id"] = hashlib.sha256(fn.name.encode("utf-8")).hexdigest()[:12]
        rec["func_name"] = fn.name
        rec["input_name"] = input_label

    if n_insns <= 0:
        rec["refusal_reason"] = "empty_pre_loop_prefix"
        return rec

    sym_reg: Dict[str, int] = {}
    dsym_reg: Dict[Tuple[str, int], int] = {}
    dsym_meta: Dict[int, Dict[str, object]] = {}

    words_in = list(fn.words)
    linked_pair_call = False
    if sym_addrs is not None and not fn.relocs_by_slot:
        words_in, linked_pair_call = _lift_linked_auipc_jalr_calls(
            words_in, int(fn.vaddr), fn.slot_byte_offsets, sym_addrs, sym_reg
        )

    lifted, lift_err = lift_function_words(
        words_in,
        fn.relocs_by_slot,
        sym_reg,
        strip_trailing_ret=False,
        sym_addrs=sym_addrs if not fn.relocs_by_slot else None,
        fn_vaddr=int(fn.vaddr),
        allow_calls=True,
        allow_data_syms=True,
        data_sym_registry=dsym_reg,
        data_sym_meta=dsym_meta,
        fn_shndx=fn.shndx,
        fn_rel_off=int(fn.rel_off),
        byte_off_to_slot=fn.byte_off_to_slot if fn.byte_off_to_slot else None,
        ext_jump_targets=fn.ext_jump_targets if fn.ext_jump_targets else None,
    )
    rec["has_call_ext"] = linked_pair_call or bool(sym_reg)
    rec["has_data_sym"] = bool(dsym_reg)

    if lift_err is not None or lifted is None:
        rec["refusal_reason"] = _map_refusal_reason(lift_err)
        return rec

    cfg_res = lift_cfg_tarjan(lifted, max_len=64, strip_trailing_ret=True)
    kind = str(cfg_res["kind"])
    rec["has_loop"] = bool(cfg_res["has_loop"])

    if kind == "refused":
        rec["refusal_reason"] = _map_refusal_reason(str(cfg_res["error"] or "other"))
        return rec

    has_cont_loop = (kind == "pre_loop")
    abi_to_check = "s31" if has_cont_loop else "ilp32_leaf"
    abi_ok, _abi_err, _abi_detail = validate_abi_assumptions(fn.words, abi=abi_to_check, has_cont_loop=has_cont_loop)
    if not abi_ok:
        rec["refusal_reason"] = "abi_frame_unsafe"
        return rec

    if kind == "acyclic":
        rec["status"] = "liftable_acyclic"
        rec["refusal_reason"] = None
    elif kind == "pre_loop":
        rec["status"] = "liftable_pre_loop_guard"
        rec["refusal_reason"] = None
    else:
        rec["refusal_reason"] = "other"
    return rec


def audit_files(
    input_paths: Sequence[Path],
    privacy_mode: str = "counts-only",
    salt: Optional[str] = None,
) -> Dict[str, object]:
    """Audit one or more RV32I/RV32IM/RV32IMC .elf/.o files and return telemetry dict."""
    if privacy_mode not in ("counts-only", "salted-ids", "plain-symbols"):
        raise ValueError(f"Unsupported privacy_mode: {privacy_mode!r}")
    if privacy_mode == "salted-ids" and not salt:
        salt = secrets.token_hex(16)

    records: List[Dict[str, object]] = []
    funnel = Counter({"liftable_acyclic": 0, "liftable_pre_loop_guard": 0, "refused": 0})
    refusals: Counter[str] = Counter()
    len_hist = Counter({"1_8": 0, "9_16": 0, "17_32": 0, "33_64": 0, "65_128": 0, "129_plus": 0})
    total_rvc_expanded = 0

    for inp in input_paths:
        fns = parse_elf_functions_with_relocs(inp)
        sym_addrs: Optional[Dict[int, str]] = None
        if any(f.vaddr != 0 for f in fns.values()) and all(not f.relocs_by_slot for f in fns.values()):
            sym_addrs = {int(f.vaddr): name for name, f in fns.items() if f.vaddr != 0}
        label = inp.name if privacy_mode == "plain-symbols" else ""
        for _name, fn in sorted(fns.items()):
            rec = _classify_function(fn, sym_addrs=sym_addrs, privacy_mode=privacy_mode, salt=salt, input_label=label)
            total_rvc_expanded += int(rec.pop("n_rvc_expanded", 0))
            st = str(rec["status"])
            funnel[st] += 1
            if st == "refused":
                rr = str(rec["refusal_reason"] or "other")
                refusals[rr] += 1
            len_hist[_bucket_len(int(rec["insn_len"]))] += 1
            if privacy_mode != "counts-only":
                records.append(rec)

    total = int(funnel["liftable_acyclic"]) + int(funnel["liftable_pre_loop_guard"]) + int(funnel["refused"])
    liftable_total = int(funnel["liftable_acyclic"]) + int(funnel["liftable_pre_loop_guard"])
    schema_map = {
        "counts-only": "v2.8_counts_only",
        "salted-ids": "v2.8_salted_ids",
        "plain-symbols": "v2.8_plain_symbols",
    }
    out: Dict[str, object] = {
        "schema_version": schema_map[privacy_mode],
        "privacy_mode": privacy_mode,
        "arch": "rv32imc",
        "files_scanned": len(input_paths),
        "functions_total": total,
        "functions_lifted_total": liftable_total,
        "lifted_by_mode": {
            "acyclic": int(funnel["liftable_acyclic"]),
            "pre_loop_guard": int(funnel["liftable_pre_loop_guard"]),
        },
        "refusals_by_reason": dict(sorted(refusals.items(), key=lambda kv: (-kv[1], kv[0]))),
        "insn_len_histogram": {k: int(len_hist[k]) for k in ("1_8", "9_16", "17_32", "33_64", "65_128", "129_plus")},
        "rvc_compressed_insns_expanded": total_rvc_expanded,
        "patch_attempts": 0,
    }
    if privacy_mode != "counts-only":
        out["functions"] = records
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only anonymized RV32IMC refusal-funnel scanner (V2.8).")
    ap.add_argument("inputs", nargs="+", help="One or more RV32I/RV32IM/RV32IMC .elf or .o files")
    ap.add_argument("--out", required=True, help="Output JSON telemetry path")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--counts-only", action="store_true", default=False, help="Aggregate counts & histograms ONLY (DEFAULT ON)")
    grp.add_argument("--salted-ids", action="store_true", default=False, help="Opt-in salted per-function IDs (salt never emitted)")
    grp.add_argument("--plain-symbols", action="store_true", default=False, help="Opt-in raw symbol & file names (local debugging only)")
    ap.add_argument("--salt-file", default=None, help="Optional local file containing salt string for --salted-ids")
    args = ap.parse_args(argv)

    in_paths = [Path(p) for p in args.inputs]
    for p in in_paths:
        if not p.exists():
            print(f"[ERROR] Input not found: {p}", file=sys.stderr)
            return 2

    if args.plain_symbols:
        mode = "plain-symbols"
        salt = None
    elif args.salted_ids:
        mode = "salted-ids"
        if args.salt_file:
            salt = Path(args.salt_file).read_text(encoding="utf-8").strip()
        else:
            salt = secrets.token_hex(16)
    else:
        mode = "counts-only"
        salt = None

    report = audit_files(in_paths, privacy_mode=mode, salt=salt)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "functions"}
    summary["out_file"] = str(out_p)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
