#!/usr/bin/env bash
# Syntax-check the JavaScript of the overlay pages embedded in src/server/web/*_page.hpp, and check
# that the site shows the same gesture reactions.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

TMP_DIR="$(mktemp -d)"
trap 'rm -rf -- "${TMP_DIR}"' EXIT

for page in src/server/web/*_page.hpp; do
    if ! grep -q '<script' "${page}"; then
        echo "ok ${page} (no script)"
        continue
    fi
    js="${TMP_DIR}/$(basename -- "${page}" .hpp).js"
    # Drop the raw-string seams that split long pages, then keep only <script> bodies. Line numbers
    # are preserved so errors point at the right line of the header.
    awk '
        /<\/script>/ { inside = 0 }
        { print (inside && $0 !~ /^(R"HTML\(|\)HTML")/) ? $0 : "" }
        /<script[^>]*>/ { inside = 1 }
    ' "${page}" > "${js}"
    if ! grep -q '[^[:space:]]' "${js}"; then
        echo "ERROR: no script found in ${page}" >&2
        exit 1
    fi
    node --check "${js}"
    echo "ok ${page}"
done

# The two copies of the drawing code differ only in how the art arrives and in the raw-string seams.
reactions_code() {
    sed -n '/--- flat reactions:/,/--- end flat reactions ---/p' "$1" | grep -vE '^ *(let|const) art = |^(R"HTML\(|\)HTML")'
}
reactions_code src/server/web/reactions_page.hpp > "${TMP_DIR}/page"
reactions_code docs/vfx.js > "${TMP_DIR}/site"
if ! diff -u "${TMP_DIR}/page" "${TMP_DIR}/site"; then
    echo "ERROR: docs/vfx.js draws the reactions differently from src/server/web/reactions_page.hpp" >&2
    exit 1
fi
echo "ok docs/vfx.js"
