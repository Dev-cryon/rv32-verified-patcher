"""1-Command 3-Minute Walkthrough (<10s) for `pilot_pack/` (Zero Network, Zero Clean Ref).

Steps:
  1. Counts-only read-only audit (`audit_elf.py`) on included RV32IMC sample ELF.
  2. Zero-reference hot-patch (`patch_elf.py --buggy-only`) into `.patch_cave` with atomic backup.
  3. Independent stock-Z3 proof verification (`verify_cert.py` -> UNSAT / PROVEN).
  4. Atomic one-command rollback (`patch_elf.py --rollback`) verifying exact SHA-256 restore.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PACK_DIR = Path(__file__).resolve().parent
SAMPLE_ELF = PACK_DIR / "samples" / "rv32imc_oob_demo.elf"
SAMPLE_POC = PACK_DIR / "samples" / "rv32imc_oob_poc.json"
AUDIT_CLI = PACK_DIR / "audit_elf.py"
PATCH_CLI = PACK_DIR / "patch_elf.py"
VERIFY_CLI = PACK_DIR / "verify_cert.py"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    t0 = time.perf_counter()
    if not SAMPLE_ELF.exists() or not SAMPLE_POC.exists():
        print(f"[ERROR] Missing sample files in {PACK_DIR / 'samples'}", file=sys.stderr)
        return 1

    orig_sha = _sha256(SAMPLE_ELF)
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        audit_out = td / "telemetry.json"
        patched_elf = td / "rv32imc_oob_patched.elf"
        cert_dir = td / "certs"

        print("=== [1/4] Read-Only Counts-Only Audit (RV32IMC) ===")
        r1 = subprocess.run(
            [sys.executable, str(AUDIT_CLI), str(SAMPLE_ELF), "--out", str(audit_out)],
            capture_output=True, text=True, check=True,
        )
        print(r1.stdout.strip())
        tel = json.loads(audit_out.read_text(encoding="utf-8"))
        assert tel["schema_version"] == "v2.8_counts_only"
        assert "functions" not in tel

        print("\n=== [2/4] Zero-Reference Patch (--buggy-only -> .patch_cave) ===")
        r2 = subprocess.run(
            [
                sys.executable, str(PATCH_CLI),
                "--elf", str(SAMPLE_ELF),
                "--func", "rv32imc_oob_wr",
                "--poc", str(SAMPLE_POC),
                "--out", str(patched_elf),
                "--cert-dir", str(cert_dir),
                "--buggy-only",
                "--abi", "ilp32_leaf",
                "--err-ret", "0",
            ],
            capture_output=True, text=True, check=True,
        )
        rep = json.loads(r2.stdout)
        print(
            f"  Patched: {rep['splice_mode']} | {rep['orig_insns']}->{rep['patched_insns']} insns | "
            f"PoC {rep['orig_poc_status']}->{rep['patched_poc_status']} (a0={rep['patched_poc_a0']}) | "
            f"tier={rep['tier']} | z3={rep['z3_proof_ms']}ms"
        )
        assert rep["poc_killed"] and rep["independent_smt2_recheck"] == "UNSAT"
        assert _sha256(patched_elf) != orig_sha

        print("\n=== [3/4] Independent Stock-Z3 Certificate Verification ===")
        r3 = subprocess.run(
            [sys.executable, str(VERIFY_CLI), str(rep["cert_file"])],
            capture_output=True, text=True, check=True,
        )
        print(r3.stdout.strip())

        print("\n=== [4/4] Atomic SHA-256 Rollback ===")
        r4 = subprocess.run(
            [sys.executable, str(PATCH_CLI), "--rollback", str(rep["rollback_file"])],
            capture_output=True, text=True, check=True,
        )
        rb = json.loads(r4.stdout)
        restored_sha = _sha256(patched_elf)
        assert rb["status"] == "ROLLED_BACK" and restored_sha == orig_sha
        print(f"  Restored SHA-256: {restored_sha[:16]}... == Original ({orig_sha[:16]}...) [EXACT MATCH]")

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\n[DONE] pilot_pack 3-minute walkthrough PASSED in {elapsed}s (0 network calls).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
