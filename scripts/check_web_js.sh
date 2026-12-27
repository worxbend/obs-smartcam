#!/usr/bin/env bash
# Syntax-check the JavaScript of the overlay pages in src/server/web/, check that the site shows the
# same gesture reactions, and run the tests of the pages.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

TMP_DIR="$(mktemp -d)"
trap 'rm -rf -- "${TMP_DIR}"' EXIT

# The pages that are built in, so that a renamed or new one cannot go unchecked.
PAGES="$(sed -n 's/^set(SMARTCAM_WEB_PAGES \(.*\))$/\1/p' cmake/embed_web.cmake)"
FOUND="$(find src/server/web -name '*.html' -printf '%f\n' | sed 's/\.html$//' | LC_ALL=C sort | paste -sd ' ')"
if [[ -z "${PAGES}" || "${FOUND}" != "${PAGES}" ]]; then
    echo "ERROR: cmake/embed_web.cmake lists the pages '${PAGES}', but src/server/web has '${FOUND}'" >&2
    exit 1
fi

for name in ${PAGES}; do
    page="src/server/web/${name}.html"
    if [[ "${name}" == all ]]; then
        # Its Content-Security-Policy allows no script.
        if grep -qi '<script' "${page}"; then
            echo "ERROR: ${page} must not contain a script" >&2
            exit 1
        fi
        echo "ok ${page} (no script)"
        continue
    fi
    js="${TMP_DIR}/${name}.js"
    # Keep only <script> bodies. Line numbers are preserved so errors point at the right line of the page.
    awk '
        /<\/script>/ { inside = 0 }
        { print inside ? $0 : "" }
        /<script[^>]*>/ { inside = 1 }
    ' "${page}" > "${js}"
    if ! grep -q '[^[:space:]]' "${js}"; then
        echo "ERROR: no script found in ${page}" >&2
        exit 1
    fi
    node --check "${js}"
    echo "ok ${page}"
done

# The two copies of the drawing code differ only in how the art arrives.
reactions_code() {
    sed -n '/--- flat reactions:/,/--- end flat reactions ---/p' "$1" | grep -vE '^ *(let|const) art = '
}
reactions_code src/server/web/reactions.html > "${TMP_DIR}/page"
reactions_code docs/vfx.js > "${TMP_DIR}/site"
if ! diff -u "${TMP_DIR}/page" "${TMP_DIR}/site"; then
    echo "ERROR: docs/vfx.js draws the reactions differently from src/server/web/reactions.html" >&2
    exit 1
fi
echo "ok docs/vfx.js"

node --test tests/web/pages.test.mjs
