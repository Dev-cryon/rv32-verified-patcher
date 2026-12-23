"""Pure-Python Fail-Closed ABI Assumption Gate (Zero numpy / z3 / ctypes / DLLs).

Shared by both `audit_elf.py` (read-only scanner) and `patch_elf.py` (binary patcher)
so auditing never pulls in native shared libraries or solver dependencies.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

from v1_elf_patcher.elf_reloc import _dec_b_imm, _dec_j_imm

RET_WORD = 0x00008067


class AbiRefusalError(RuntimeError):
    """Fail-closed refusal when a function does not satisfy the requested ABI contract."""

    def __init__(self, message: str, detail: Optional[Dict[str, object]] = None, refusal_reason: str = "abi_assumption_unverified"):
        super().__init__(message)
        self.refusal_reason = refusal_reason
        self.detail = detail or {}


def _sext12(v: int) -> int:
    v &= 0xFFF
    return (v - 0x1000) if (v & 0x800) else v


def validate_abi_assumptions(
    raw_words: Sequence[int],
    abi: str,
    has_cont_loop: bool = False,
) -> Tuple[bool, Optional[str], Dict[str, object]]:
    """Fail-closed static check verifying the function satisfies the requested ABI contract.

    Under `abi="ilp32_leaf"`:
      - Must be non-empty.
      - No unmodeled indirect `jalr` (except `ret` or linked `auipc rd; jalr {0,1}, imm(rd)` pair).
      - Must contain at least one explicit `ret` / tail-call exit (no pure `ebreak`/fall-off-end).
      - No `ecall`/`ebreak` traps (`opc == 0x73`).
      - Static `sp` (`x2`) balance check: only `addi sp, sp, imm` may modify `sp`, no conflicting
        `sp` deltas at CFG joins, and net `sp_delta == 0` at every reachable `ret`/tail-call exit.
    When `has_cont_loop=True`, records `loop_entry_abi = "s31"`.
    """
    n = len(raw_words)
    ws = [int(w) & 0xFFFFFFFF for w in raw_words]
    detail: Dict[str, object] = {
        "abi": abi,
        "n_insns": n,
        "has_cont_loop": bool(has_cont_loop),
        "loop_entry_abi": "s31" if has_cont_loop else None,
        "issues": [],
    }
    issues: List[str] = detail["issues"]  # type: ignore[assignment]
    if n <= 0:
        issues.append("empty_function")
        return False, "abi_assumption_unverified", detail

    def _is_auipc_jalr_pair(idx: int) -> Tuple[bool, int]:
        w = ws[idx]
        if (w & 0x7F) != 0x67 or w == RET_WORD:
            return False, -1
        rd = (w >> 7) & 0x1F
        rs1 = (w >> 15) & 0x1F
        if idx > 0 and (ws[idx - 1] & 0x7F) == 0x17 and ((ws[idx - 1] >> 7) & 0x1F) == rs1 and rd in (0, 1):
            return True, rd
        return False, -1

    # Always reject raw non-call indirect jalr in either ABI
    for i, w in enumerate(ws):
        if (w & 0x7F) == 0x67 and w != RET_WORD:
            ok_pair, _ = _is_auipc_jalr_pair(i)
            if not ok_pair:
                issues.append(f"indirect_jalr_slot_{i}")

    if abi != "ilp32_leaf":
        if issues:
            return False, "abi_assumption_unverified", detail
        return True, None, detail

    # Build CFG + track explicit returns / tail-calls & static sp delta
    succs: List[List[int]] = [[] for _ in range(n)]
    exits: set[int] = set()
    for i, w in enumerate(ws):
        opc = w & 0x7F
        if opc == 0x73:
            issues.append(f"system_trap_insn_slot_{i}")
            continue
        if w == RET_WORD:
            exits.add(i)
            continue
        if opc == 0x67:
            ok_pair, jrd = _is_auipc_jalr_pair(i)
            if ok_pair and jrd == 0:
                exits.add(i)  # tail call
                continue
            if ok_pair and jrd == 1 and i + 1 < n:
                succs[i].append(i + 1)
                continue
            continue
        if opc == 0x63:
            imm = _dec_b_imm(w)
            if (imm & 3) != 0:
                issues.append(f"misaligned_branch_slot_{i}")
                continue
            tgt = i + (imm // 4)
            if 0 <= tgt < n:
                succs[i].append(tgt)
            if i + 1 < n and tgt != i + 1:
                succs[i].append(i + 1)
            continue
        if opc == 0x6F:
            rd_j = (w >> 7) & 0x1F
            imm = _dec_j_imm(w)
            if (imm & 3) != 0:
                issues.append(f"misaligned_jal_slot_{i}")
                continue
            tgt = i + (imm // 4)
            if rd_j == 0:
                if 0 <= tgt < n:
                    succs[i].append(tgt)
                else:
                    exits.add(i)  # external tail-call jal x0
                continue
            if rd_j == 1 and i + 1 < n:
                succs[i].append(i + 1)
                continue
            continue
        if i + 1 < n:
            succs[i].append(i + 1)

    if not exits:
        issues.append("no_ret_or_tail_exit")

    # BFS static sp (x2) balance over reachable instructions
    sp_at: Dict[int, int] = {0: 0}
    q: deque[int] = deque([0])
    while q:
        u = q.popleft()
        cur_sp = sp_at[u]
        w = ws[u]
        opc = w & 0x7F
        rd = (w >> 7) & 0x1F
        rs1 = (w >> 15) & 0x1F
        f3 = (w >> 12) & 7
        nxt_sp = cur_sp
        if opc == 0x13 and f3 == 0 and rd == 2 and rs1 == 2:
            nxt_sp = cur_sp + _sext12((w >> 20) & 0xFFF)
        elif rd == 2 and opc in (0x37, 0x17, 0x13, 0x33, 0x03, 0x6F, 0x67, 0x2B):
            issues.append(f"sp_non_addi_write_slot_{u}")
        if u in exits and nxt_sp != 0:
            issues.append(f"sp_unbalanced_at_exit_slot_{u}_delta_{nxt_sp}")
        for v in succs[u]:
            if v not in sp_at:
                sp_at[v] = nxt_sp
                q.append(v)
            elif sp_at[v] != nxt_sp:
                issues.append(f"sp_delta_conflict_slot_{v}_{sp_at[v]}_vs_{nxt_sp}")

    if issues:
        # Deduplicate while preserving order
        detail["issues"] = list(dict.fromkeys(issues))
        return False, "abi_assumption_unverified", detail
    return True, None, detail
