# rv32-verified-patcher

**Offline, zero-network, Z3-verified binary hot-patching & refusal-funnel auditing for RV32I / RV32IM / RV32IMC firmware ELFs.**

No source code leaves your machine. No cloud APIs. No opaque model soundness claims: every emitted patch ships with a standalone `.smt2` certificate independently checked by stock `z3` (`verify_cert.py`), explicit exclusions (`SAFETY.md`), fail-closed ABI refusal (`exit 2`), and SHA-256-verified atomic rollback (`--rollback`).

> **Why now (EU CRA):** Mandatory active-vulnerability reporting under **EU Cyber Resilience Act Article 69(3)** went live **September 11, 2026** (including legacy deployed devices), ahead of full enforcement on **December 11, 2027** (minimum 5-year support period). This tool targets EOL/vendor-blob and emergency entry-guard containment when a full source rebuild is unavailable or too slow.

## Quickstart

### Linux / macOS
```bash
cd pilot_pack && pip install -r requirements.txt
python3 audit_elf.py samples/rv32imc_oob_demo.elf --out telemetry.json   # zero build needed
bash runtime/build_native.sh && python3 demo_3min.py                    # builds .so/.dylib for patching
```

### Windows (x64)
```powershell
cd pilot_pack; pip install -r requirements.txt
python audit_elf.py samples\rv32imc_oob_demo.elf --out telemetry.json   # zero build needed
python demo_3min.py                                                     # prebuilt .dlls included
```

*`audit_elf.py` requires **only `pyelftools`** (zero NumPy, Z3, ctypes, or DLLs). `verify_cert.py` requires **only `z3-solver`**.*

## Exact Default Telemetry Schema (`v2.8_counts_only`)
```json
{
  "schema_version": "v2.8_counts_only",
  "privacy_mode": "counts-only",
  "arch": "rv32imc",
  "files_scanned": 13,
  "functions_total": 102,
  "functions_lifted_total": 73,
  "lifted_by_mode": {
    "acyclic": 53,
    "pre_loop_guard": 20
  },
  "refusals_by_reason": {
    "len_gt_64": 16,
    "indirect_jalr": 13
  },
  "insn_len_histogram": {
    "1_8": 36,
    "9_16": 12,
    "17_32": 12,
    "33_64": 16,
    "65_128": 10,
    "129_plus": 16
  },
  "rvc_compressed_insns_expanded": 3837,
  "patch_attempts": 0
}
```
Zero `functions` array, zero unsalted hashes, zero symbol names, zero file paths, and zero binary bytes.

## Balanced Reference Benchmarks (Honest Baseline)

| Benchmark | Measured Result | Honest Boundary / Failure Mode |
| :--- | :---: | :--- |
| **4 Unmodified C Libraries** (`c_algorithms`, `zstd`, `libtomcrypt`, `mbedtls`, `n=102`) | **`73/102` (`71.6%`)** on both `RV32IM` & `RV32IMC` | `3,837` 16-bit RVC insns expanded with exact parity; `29` refused (`16` `len_gt_64`, `13` `indirect_jalr`). |
| **Real GCC Leaf Corpus** (`corpus_scaled`, `n=2,373`) | **`2,290/2,373` (`96.5%`)** liftable | `62` `len_gt_64`, `16` `loop_at_entry_slot0`, `5` `pre_loop_too_long`. |
| **Unselected Real Git Commits** (`CM v4.1`, `__LINE__`-filtered, `n=57`) | **`11/57` (`19.3%`)** Z3-proven | Remaining `46/57`: multi-site/non-guard structural edits and call-arg rewrites; loop-body fixes out of scope today. |
| **Selected E2E ELF Demos** (`9` `--buggy-only` + `4` `OP_CONT_LOOP` + `7` real-commit + `2` RV32IMC) | **`22/22`** verified (`100%` dual-emu, `0` Z3 timeouts) | Proves equivalence outside `--bad-pred` under stated ABI only; stock-`z3` `.smt2` `UNSAT` (`15–90 ms`). |

## Documentation & Safety Contract
- [pilot_pack/README_PILOT.md](pilot_pack/README_PILOT.md) — full CLI reference (`audit_elf.py`, `patch_elf.py --buggy-only`, `verify_cert.py`, `--rollback`).
- [pilot_pack/PILOT_CHARTER.md](pilot_pack/PILOT_CHARTER.md) — local-first design-partner pilot charter.
- [pilot_pack/SAFETY.md](pilot_pack/SAFETY.md) — exact Z3 proof claims vs. exclusions (`interrupts_and_exceptions`, `concurrency_and_mmio_side_effects`, `external_callee_internal_bugs`, `functional_behavior_on_bad_pred_inputs`).

## Commercial Audits & Custom ISA Work
Running EOL or EU CRA-scoped firmware and want a fixed-fee verified patch sprint, custom `ARM Cortex-M (Thumb-2)` front-end, or CI integration?
- Free self-service check: run `audit_elf.py` locally and inspect `telemetry.json`.
- Contact: `natanwitkowski18@gmail.com` · Live overview: https://dev-cryon.github.io/rv32-verified-patcher/ · Repo: https://github.com/Dev-cryon/rv32-verified-patcher

## License
MIT — see [LICENSE](LICENSE).
