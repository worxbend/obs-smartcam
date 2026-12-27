#!/usr/bin/env bash
# Print the "What's new" part of the release notes for <tag> as Markdown.
# Usage: scripts/release_notes.sh v1.2.3 [previous tag]
#
# First comes the message of an annotated tag without its title: the summary for users. Then the commits
# since the previous release, grouped by the type in their subject ("feat: ...", "fix(server): ...").
# Needs the full history with tags, so use fetch-depth: 0 in CI.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if (( $# < 1 || $# > 2 )); then
    echo "Usage: scripts/release_notes.sh <tag> [previous tag]" >&2
    exit 2
fi
TAG="$1"
git rev-parse --verify --quiet "${TAG}^{commit}" > /dev/null || { echo "ERROR: no such tag: ${TAG}" >&2; exit 1; }

# A stable release describes everything since the last stable one.
EXCLUDE=()
[[ "${TAG}" == *-* ]] || EXCLUDE=(--exclude '*-*')
PREVIOUS="${2:-$(git describe --tags --abbrev=0 --match 'v*' "${EXCLUDE[@]}" "${TAG}^")}"

echo "### ✨ What's new since ${PREVIOUS}"
echo
if [[ "$(git cat-file -t "${TAG}")" == tag ]]; then
    git for-each-ref --format='%(contents:body)' "refs/tags/${TAG}"
fi

SUBJECT_REGEX='^([a-z]+)(\(([^)]*)\))?(!?): (.+)$'
declare -A LISTS=()
INTERNAL_COUNT=0
while IFS=$'\t' read -r HASH SUBJECT; do
    TYPE=other SCOPE="" BREAKING="" TEXT="${SUBJECT}"
    if [[ "${SUBJECT}" =~ ${SUBJECT_REGEX} ]]; then
        TYPE="${BASH_REMATCH[1]}" SCOPE="${BASH_REMATCH[3]}" BREAKING="${BASH_REMATCH[4]}" TEXT="${BASH_REMATCH[5]}"
    fi
    [[ "${TYPE}(${SCOPE})" != "chore(release)" ]] || continue
    # Fixes of the tests and tools do not change the program.
    if [[ "${SCOPE}" =~ ^(tests?|bench|ci)$ ]]; then
        TYPE="${SCOPE%s}"
    fi
    case "${TYPE}" in
        feat | fix | perf) ;;
        refactor | test | docs) INTERNAL_COUNT=$((INTERNAL_COUNT + 1)) ;;
        build | ci | bench | chore) TYPE=build INTERNAL_COUNT=$((INTERNAL_COUNT + 1)) ;;
        *) TYPE=other INTERNAL_COUNT=$((INTERNAL_COUNT + 1)) ;;
    esac
    TEXT="${TEXT//</&lt;}"
    LISTS["${TYPE}"]+="- ${BREAKING:+**Breaking:** }${TEXT^} (${HASH})"$'\n'
done < <(git log --no-merges --reverse --abbrev=8 --format='%h%x09%s' "${PREVIOUS}..${TAG}")

section() {
    [[ -z "${LISTS[$2]:-}" ]] || printf '#### %s\n%s\n' "$1" "${LISTS[$2]}"
}
section "🎁 Features" feat
section "🐛 Fixes" fix
section "⚡ Performance" perf
if (( INTERNAL_COUNT > 0 )); then
    printf '<details>\n<summary>%d changes to the code, tests and build</summary>\n\n' "${INTERNAL_COUNT}"
    section "Code" refactor
    section "Tests" test
    section "Build and tools" build
    section "Documentation" docs
    section "Other" other
    echo '</details>'
fi
