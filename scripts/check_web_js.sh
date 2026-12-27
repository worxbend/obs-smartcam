#!/usr/bin/env bash
# Syntax-check the JavaScript of the overlay pages in src/server/web/ and of the site in docs/, and run
# the tests of the pages.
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

# With the shared scripts in place, as they are built into the app.
cmake "-DPAGES_DIR=${TMP_DIR}" -P cmake/embed_web.cmake
for name in ${PAGES}; do
    page="${TMP_DIR}/${name}.html"
    if [[ "${name}" == all ]]; then
        # Its Content-Security-Policy allows no script.
        if grep -qi '<script' "${page}"; then
            echo "ERROR: ${page} must not contain a script" >&2
            exit 1
        fi
        echo "ok ${name}.html (no script)"
        continue
    fi
    js="${TMP_DIR}/${name}.js"
    # Keep only <script> bodies. Line numbers are preserved so errors point at the right line of the complete page.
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
    echo "ok ${name}.html"
done

# Some of these are links to scripts in src/server/web/; a broken one fails here.
for js in docs/*.js docs/js/*.js; do
    node --check "${js}"
    echo "ok ${js}"
done

node --test tests/web/pages.test.mjs
