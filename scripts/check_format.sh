#!/usr/bin/env bash
# Check the C++ lines changed since <base> against .clang-format. Changes no file.
# Usage: scripts/check_format.sh [base]      (default: origin/main)
# LLVM_SUFFIX=-18 picks clang-format-18 and git-clang-format-18.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

BASE="${1:-origin/main}"
if ! git rev-parse --verify --quiet "${BASE}^{commit}" > /dev/null; then
    echo "Commit '${BASE}' is not here; checking only the last commit"
    BASE="HEAD~1"
fi
BASE="$(git merge-base "${BASE}" HEAD)"

# Some versions report a difference with the exit status, others only print it.
STATUS=0
OUT="$("git-clang-format${LLVM_SUFFIX:-}" --binary "clang-format${LLVM_SUFFIX:-}" --extensions cpp,hpp --diff "${BASE}")" || STATUS=$?
if grep -q '^diff ' <<< "${OUT}"; then
    printf '%s\n' "${OUT}"
    echo "ERROR: format the changed lines with: git clang-format --extensions cpp,hpp ${BASE}" >&2
    exit 1
elif (( STATUS != 0 )); then
    printf '%s\n' "${OUT}" >&2
    exit "${STATUS}"
fi
echo "ok format since ${BASE}"
