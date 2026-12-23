"""Standalone Pilot CLI Wrapper: Verified RV32I/RV32IM/RV32IMC Binary Hot-Patcher."""

from __future__ import annotations

import sys
from pathlib import Path

_RUNTIME = Path(__file__).resolve().parent / "runtime"
if str(_RUNTIME) not in sys.path:
    sys.path.insert(0, str(_RUNTIME))

from v1_elf_patcher.patch_elf import main

if __name__ == "__main__":
    raise SystemExit(main())
