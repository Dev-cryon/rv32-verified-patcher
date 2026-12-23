#!/usr/bin/env bash
set -euo pipefail

# Build native C++20 shared libraries for pilot_pack on Linux (.so) or macOS (.dylib).
# Note: audit_elf.py and verify_cert.py are pure-Python and work WITHOUT running this script.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPP_DIR="${SCRIPT_DIR}/cpp"

if [[ -n "${CXX:-}" ]]; then
  COMPILER="${CXX}"
elif command -v c++ >/dev/null 2>&1; then
  COMPILER="c++"
elif command -v g++ >/dev/null 2>&1; then
  COMPILER="g++"
elif command -v clang++ >/dev/null 2>&1; then
  COMPILER="clang++"
else
  echo "[ERROR] No C++20 compiler found (tried CXX, c++, g++, clang++)." >&2
  exit 1
fi

UNAME_S="$(uname -s)"
case "${UNAME_S}" in
  Darwin*)
    EXT="dylib"
    SHARED_FLAG="-dynamiclib"
    ;;
  Linux*)
    EXT="so"
    SHARED_FLAG="-shared"
    ;;
  *)
    echo "[ERROR] Unsupported OS '${UNAME_S}'. On Windows, use prebuilt .dll files." >&2
    exit 1
    ;;
esac

VM_OUT="${SCRIPT_DIR}/v1_elf_patcher/cpp/libelf_vm.${EXT}"
ORACLE_OUT="${SCRIPT_DIR}/micro_ladder/rung36/cpp/librung36_oracle.${EXT}"
mkdir -p "$(dirname "${VM_OUT}")" "$(dirname "${ORACLE_OUT}")"

echo "[build_native] OS=${UNAME_S} CXX=${COMPILER}"
"${COMPILER}" -O3 -std=c++20 "${SHARED_FLAG}" -fPIC "${CPP_DIR}/elf_vm.cpp" -o "${VM_OUT}"
echo "[build_native] Built ${VM_OUT}"
"${COMPILER}" -O3 -std=c++20 "${SHARED_FLAG}" -fPIC "${CPP_DIR}/rung36_oracle.cpp" -o "${ORACLE_OUT}"
echo "[build_native] Built ${ORACLE_OUT}"
echo "[build_native] DONE."
