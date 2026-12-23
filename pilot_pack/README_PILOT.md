# RV32IMC Verified Binary Hot-Patcher — Pilot Quickstart (`pilot_pack/`)

A **local-first, zero-network** command-line toolkit for auditing and hot-patching 32-bit RISC-V (`RV32I` / `RV32IM` / `RV32IMC`) firmware ELFs with machine-checkable **Z3 `QF_ABV` proof certificates** and byte-for-byte **atomic rollback**.

> **Zero source code leaves your machine. Zero network calls. Zero cloud accounts.**

## Quickstart

### Linux / macOS
```bash
pip install -r requirements.txt
python3 audit_elf.py samples/rv32imc_oob_demo.elf --out telemetry.json   # zero build needed!
bash runtime/build_native.sh && python3 demo_3min.py                    # builds .so/.dylib for patch_elf.py
```
*Note: `audit_elf.py` (`pyelftools` only) and `verify_cert.py` (`z3-solver` only) are pure-Python and work immediately with **zero native build**.*

### Windows (x64)
```powershell
pip install -r requirements.txt
python audit_elf.py samples\rv32imc_oob_demo.elf --out telemetry.json   # zero build needed!
python demo_3min.py                                                     # prebuilt .dlls included
```

## Verify the Included Sample Certificate (Zero Build, Stock Z3 Only)
```bash
python verify_cert.py samples/sample_rv32imc_oob.cert.json
```

## Dependencies (See `requirements.txt`)
- **`audit_elf.py`**: `pyelftools>=0.30` only (zero DLLs, zero Z3, zero NumPy).
- **`verify_cert.py`**: `z3-solver>=4.12` only (zero DLLs, zero NumPy).
- **`patch_elf.py` & `demo_3min.py`**: `pyelftools`, `z3-solver`, `numpy` + native shared lib (`runtime/build_native.sh` on Linux/macOS; prebuilt `.dll` on Windows).
- *Optional*: `riscv-none-elf-objdump` / `readelf` on `PATH` for disassembly snippets inside `.diff.txt`.

## CLI Reference

### 1. Read-Only Refusal-Funnel Scanner (Privacy Default: `--counts-only`)
```bash
python audit_elf.py path/to/firmware.elf [more.o ...] --out telemetry.json
```
- Default `--counts-only` emits **aggregate counts and histograms only** (`schema_version = "v2.8_counts_only"`).
- Optional opt-in `--salted-ids [--salt-file local.salt]` uses a local salt (never written into JSON).
- Optional opt-in `--plain-symbols` is for local-only debugging.

### 2. Zero-Reference Surgical Patch (`--buggy-only`)
```bash
python patch_elf.py --elf in.elf --func <sym> --poc poc.json --out patched.elf \
  --buggy-only --abi ilp32_leaf --err-ret 0
```
- Fails closed with **exit code `2`** (`refusal_reason: "abi_assumption_unverified"`) if a function violates the requested ABI contract (see [SAFETY.md](SAFETY.md)).
- Automatically writes `patched.elf.orig.bak`, `patched.elf.rollback.json`, `.smt2`, `.cert.json`, and `.diff.txt`.

### 3. Independent Third-Party Proof Verification
```bash
python verify_cert.py path/to/patched.cert.json
```
Uses **only stock `z3`** — exits `0` on `UNSAT / PROVEN` and prints the exact declared proof scope and exclusions.

### 4. Atomic Rollback
```bash
python patch_elf.py --rollback patched.elf.rollback.json
```
Refuses to overwrite the target if the backup's SHA-256 differs by even a single byte.

## Read Next
- [PILOT_CHARTER.md](PILOT_CHARTER.md) — Local-first pilot scope, telemetry schema, and balanced benchmark numbers.
- [SAFETY.md](SAFETY.md) — Exact Z3 proof claims vs. non-claims, ABI rules, and pre-deployment checklist.
