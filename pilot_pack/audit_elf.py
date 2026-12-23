"""Standalone Pilot CLI Wrapper: Read-Only Counts-Only Refusal-Funnel Scanner."""

from __future__ import annotations

import sys
from pathlib import Path

_RUNTIME = Path(__file__).resolve().parent / "runtime"
if str(_RUNTIME) not in sys.path:
    sys.path.insert(0, str(_RUNTIME))

from v1_elf_patcher.audit_elf import main

if __name__ == "__main__":
    raise SystemExit(main())
