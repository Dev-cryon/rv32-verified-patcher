# Local-First Pilot Charter (RV32I / RV32IM / RV32IMC)

## 1. Purpose & Non-Negotiable Privacy Guarantee
This pilot evaluates whether a **local-first, zero-network** verified binary patcher can safely audit and hot-patch real embedded RISC-V (`RV32I` / `RV32IM` / `RV32IMC`, including ESP32-C3 / Zephyr-style compressed code) binaries inside the partner's own environment.

- **100% air-gap capable:** Static AST scans and live runtime socket traps confirm **zero network imports and zero outbound connections**.
- **Default telemetry = `--counts-only`:** Only aggregate integers and bucketed histograms leave the partner machine. Zero source code, zero binary bytes, zero symbol names, zero file paths, and zero unsalted function hashes.

## 2. Exact Shared Telemetry Schema (`v2.8_counts_only`)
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
*No `functions` array, no `func_id`, no file names, and no hex tokens exist in `v2.8_counts_only`.*

## 3. Balanced Empirical Evidence (Honest Baseline — Not Cherry-Picked)

| Metric / Benchmark | Measured Result | Scope & Honest Caveat |
| :--- | :---: | :--- |
| **4-Lib Unmodified Upstream Audit** (`c_algorithms`, `zstd`, `libtomcrypt`, `mbedtls`, `n=102`) | **`73/102` (`71.57%`)** on both `RV32IM` & `RV32IMC` | `3,837` 16-bit RVC insns expanded with exact parity; `29` refused (`16` `len_gt_64`, `13` `indirect_jalr`). |
| **Real GCC Leaf Corpus (`corpus_scaled`, `n=2,373`)** | **`2,290/2,373` (`96.50%`)** liftable | Tarjan SCC: `1,453` acyclic (`61.23%`) + `837` pre-loop guard (`35.27%`). Refused: `62` `len_gt_64`, `16` `loop_at_entry_slot0`, `5` `pre_loop_too_long`. |
| **Clean Commit-Mined Repair Rate (`CM v4.1`, `n=57` excl. 5 `__LINE__` shifts)** | **`11/57` (`19.30%`)** Z3-proven | Real historical git fixes are dominated by loop-body edits (`0/62` sampled loop commits were pre-loop-only). |
| **Zero-Ref `--buggy-only` Demo (`n=9` ELFs)** | **`9/9`** patched & verified (`100%` dual-emu) | Includes `5` unmodified `c_algorithms/src/list.c` functions + `4` OOB missing-guard kernels; `5/5` Z3 negative controls `DISPROVEN`. |
| **Pre-Loop `OP_CONT_LOOP` Demo (`n=4` loop ELFs)** | **`4/4`** patched, loop bodies intact | Includes `2` unmodified `c_algorithms/src/hash-table.c` functions; `4/4` Z3 negative controls `DISPROVEN`. |
| **End-to-End Real Git-Commit ELF Demo (`V2.5c`, `n=7`)** | **`7/7`** verified (`4` `.patch_cave`, `100%` dual-emu) | Across `c_algorithms`, `zstd`, and `libtomcrypt`; `0` Z3 timeouts. |

## 4. What We Ask From a Design Partner
1. Run `python audit_elf.py <your_rv32_elf_or_obj> --out telemetry.json` locally (takes seconds, read-only).
2. Share only `telemetry.json` (`v2.8_counts_only`) if comfortable — helps prioritize our next coverage unlocks (e.g., `len_gt_64`, indirect callbacks, or ARM Cortex-M).
3. Optional Phase 2: pick **1–3 isolated leaf or pre-loop functions** with a concrete crashing PoC, test `patch_elf.py --buggy-only` + `verify_cert.py` + `--rollback` on your own test bench.
