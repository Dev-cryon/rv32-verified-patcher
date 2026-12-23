# Safety Manual & Proof-Scope Contract (`SAFETY.md`)

Read this before deploying any patched binary outside a test bench.

## 1. Exactly What a Z3 `.smt2` Certificate Proves — and Does NOT Prove

Every patch emits a standalone SMT-LIB2 file (`.smt2`) and metadata manifest (`.cert.json`) independently re-checked via stock `z3` (`verify_cert.py`).

### What `UNSAT / PROVEN` **DOES** prove
- Under **sequential, single-threaded RV32IM/RV32IMC execution** inside the modeled 32-bit address space and declared ABI:
  - In `--buggy-only` mode: for all safe inputs where the original function does not trap (`!Trap(buggy)`), the patched function does not trap (`!Trap(cand)`), preserves all ABI-protected registers, produces identical modeled memory state, and emits an identical modeled external call trace.
  - On the declared `--bad-pred` / PoC exploit condition: the patched function does not trap, returns `err_ret` (unless `--no-err-ret`), and performs zero modeled memory writes.
  - In `OP_CONT_LOOP` pre-loop guard mode: the original loop body in `.text` is **untouched byte-for-byte**, and loop entry preserves strict `s31` lockstep across all 31 GPRs.

### What `UNSAT / PROVEN` **DOES NOT** prove
Every `.cert.json`, `.smt2` header, and `.diff.txt` explicitly embeds these 4 exclusions:
1. **`interrupts_and_exceptions`**: Asynchronous interrupts, DMA faults, or hardware traps outside modeled memory bounds.
2. **`concurrency_and_mmio_side_effects`**: Multi-core/ISR races, memory-mapped I/O side effects, or timing/power side-channels.
3. **`external_callee_internal_bugs`**: Internal behavior of external callees (modeled as deterministic uninterpreted summaries).
4. **`functional_behavior_on_bad_pred_inputs`**: Functional behavior on `--bad-pred` inputs beyond clean error return and zero side effects.

Additionally, pre-loop guards do **not** modify or verify bugs *inside* loop bodies (historical loop-body fixes require CHC/invariant synthesis or bounded unrolling).

## 2. Fail-Closed ABI Gate (Exit Code `2`)
Before synthesizing or modifying any byte, `patch_elf.py` validates the target function against the requested ABI:
- **`ilp32_leaf`** *(default for acyclic functions)*: preserves `{a0, a1, ra, sp, gp, tp, s0..s11}` + modeled memory; treats `{t0..t6, a2..a7}` as free caller-saved scratch. Requires:
  - Explicit `ret` / tail-call exit (rejects `ecall`/`ebreak`).
  - No unmodeled indirect `jalr` (linked `auipc+jalr` direct call pairs and `ret` are permitted).
  - Static `addi sp, sp, imm` balance (`net sp_delta == 0` at every exit, no join conflicts).
- **`s31`** *(default for `OP_CONT_LOOP` and `superopt`)*: preserves **all 31 GPRs `{x1..x31}`** + modeled memory.
- Any violation exits **`2`** with `{"status": "REFUSED", "refusal_reason": "abi_assumption_unverified"}` and **leaves the ELF untouched**.
- For **RV32IMC** targets, `patch_elf.py` also refuses:
  - Functions `< 4` bytes (too small for a 32-bit `jal x0, <cave>` trampoline).
  - Any `OP_CONT_LOOP` target overlapping the entry trampoline's instruction-aligned cover (`4` bytes, or `6` bytes padded with `C.NOP = 0x0001` if a leading 16-bit RVC instruction precedes a 32-bit instruction).
  - Unsupported compressed FP (`C.FLD/FLW/FSD/FSW`), reserved/illegal encodings, or mid-instruction branch/reloc targets.

## 3. Atomic Backups & One-Command Rollback
Every successful patch atomically writes (via temp file + `os.replace`):
- `<out>.orig.bak` — exact byte-for-byte copy of the original input ELF.
- `<out>.rollback.json` — manifest storing `orig_sha256`, `patched_sha256`, paths, function name, and splice mode.

To restore the original binary:
```bash
python patch_elf.py --rollback path/to/patched.elf.rollback.json
```
Before overwriting the target, rollback **re-hashes `<out>.orig.bak`**. If even **1 byte** of the backup is corrupted or missing, rollback aborts non-zero and leaves the target untouched.

## 4. Pre-Deployment Checklist
- [ ] Run `verify_cert.py <out>.cert.json` on an independent machine using stock `z3` (expect exit `0`, `UNSAT / PROVEN`).
- [ ] Inspect `<out>.diff.txt` and verify the declared `abi`, `bad_pred`, and `not_covered` list match your threat model.
- [ ] Run your own full firmware integration / HIL regression suite (including ISR/timing checks if real-time).
- [ ] Keep `<out>.orig.bak` and `<out>.rollback.json` archived alongside the deployed image for instant recovery.
