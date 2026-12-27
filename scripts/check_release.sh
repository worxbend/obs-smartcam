#!/usr/bin/env bash
# Check that the checked-out commit may be released as <tag>.
# Usage: scripts/check_release.sh v1.2.3
# Needs origin/main with its history, so use fetch-depth: 0 in CI.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if (( $# != 1 )); then
    echo "Usage: scripts/check_release.sh <tag>" >&2
    exit 2
fi
TAG="$1"

TAG_REGEX='^v[0-9]+(\.[0-9]+)*(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?$'
if [[ ! "${TAG}" =~ ${TAG_REGEX} ]]; then
    echo "ERROR: Invalid release tag '${TAG}' (must match ${TAG_REGEX})" >&2
    exit 1
fi
VERSION="${TAG#v}"
VERSION="${VERSION%%-*}"

FAILED=0
fail() {
    echo "ERROR: $*" >&2
    FAILED=1
}

PROJECT_VERSION="$(awk -F'VERSION ' '/project\(obs-smartcam VERSION/ { split($2, a, " "); print a[1]; exit }' CMakeLists.txt)"
if [[ "${VERSION}" != "${PROJECT_VERSION}" ]]; then
    fail "tag ${TAG} does not match project version ${PROJECT_VERSION} in CMakeLists.txt"
fi

if ! git merge-base --is-ancestor HEAD origin/main; then
    fail "the tagged commit is not on origin/main; push main before the tag"
fi

# The site and README name the latest stable release, so prereleases leave them alone.
if [[ "${TAG}" != *-* ]]; then
    expect_text() {
        grep -qF -- "$2" "$1" || fail "$1 does not contain '$2'"
    }
    expect_text docs/index.html "<span class=\"brand-badge\">${TAG}</span>"
    expect_text docs/install.sh "SMARTCAM_VERSION=${TAG} "
    expect_text README.md "obs-smartcam_${VERSION}_amd64.deb"
fi

if (( FAILED )); then
    exit 1
fi
echo "ok ${TAG}"
