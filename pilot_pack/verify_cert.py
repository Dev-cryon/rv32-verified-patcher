"""Minimal Standalone Third-Party Proof Certificate Verifier (uses ONLY stock z3).

Usage:
  python verify_cert.py path/to/patched.cert.json

Exits 0 on UNSAT / PROVEN (SHA-256 matched + stock Z3 re-check passed).
Exits 1 on any mismatch, missing file, SAT counterexample, or UNKNOWN timeout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import z3


def verify_certificate(cert_path: Path, timeout_ms: int = 10000) -> int:
    if not cert_path.exists():
        print(f"[FAIL] Certificate not found: {cert_path}", file=sys.stderr)
        return 1

    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    smt2_raw = str(cert.get("smt2_file", ""))
    smt2_path = Path(smt2_raw)
    if not smt2_path.exists():
        # Fallback relative to cert directory if moved to another machine
        rel_candidate = cert_path.parent / smt2_path.name
        if rel_candidate.exists():
            smt2_path = rel_candidate
        else:
            print(f"[FAIL] SMT2 proof file not found: {smt2_raw}", file=sys.stderr)
            return 1

    smt2_text = smt2_path.read_text(encoding="utf-8")
    actual_sha = hashlib.sha256(smt2_text.encode("utf-8")).hexdigest()
    expected_sha = str(cert.get("smt2_sha256", ""))
    if expected_sha and actual_sha != expected_sha:
        print(f"[FAIL] SMT2 SHA-256 mismatch: expected {expected_sha}, got {actual_sha}", file=sys.stderr)
        return 1

    solver = z3.Solver()
    solver.set("timeout", int(timeout_ms))
    solver.from_string(smt2_text)
    res = solver.check()

    print(f"Certificate : {cert_path.name}")
    print(f"SMT2 File   : {smt2_path.name} (sha256={actual_sha[:16]}...)")
    print(f"Logic / ABI : {cert.get('logic')} / {cert.get('abi')} (mode={cert.get('mode')})")
    if cert.get("bad_pred"):
        print(f"Bad-Pred    : {cert.get('bad_pred')} -> err_ret={cert.get('err_ret')}")
    disc = cert.get("proof_scope_disclaimer") or {}
    if disc:
        print("Proof Scope :")
        print(f"  Summary   : {disc.get('summary', '')}")
        for a in disc.get("assumptions", []):
            print(f"  ASSUMED   : {a}")
        for nc in disc.get("not_covered", []):
            print(f"  EXCLUDED  : {nc}")

    if res == z3.unsat:
        print("\nVERDICT: UNSAT / PROVEN (independently verified by stock Z3)")
        return 0
    print(f"\nVERDICT: FAILED ({res})", file=sys.stderr)
    return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Standalone stock-Z3 proof certificate verifier.")
    ap.add_argument("cert_json", help="Path to *.cert.json emitted by patch_elf.py")
    ap.add_argument("--timeout-ms", type=int, default=10000, help="Z3 solver timeout in ms")
    args = ap.parse_args(argv)
    return verify_certificate(Path(args.cert_json), timeout_ms=int(args.timeout_ms))


if __name__ == "__main__":
    raise SystemExit(main())
