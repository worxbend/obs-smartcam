#!/usr/bin/env sh
# obs-smartcam one-line Linux installer
# Usage:
#   curl -fsSL https://worxbend.github.io/obs-smartcam/install.sh | sh
# Optional env vars:
#   SMARTCAM_VERSION=v0.5.0   Pin a specific release tag (default: latest)
#   INSTALL_DIR=/usr/local/bin Target installation directory
{ # With curl | sh, nothing runs until the closing brace on the last line has arrived.
set -eu

REPO="worxbend/obs-smartcam"
BIN_NAME="obs-smartcam"
VERSION="${SMARTCAM_VERSION:-latest}"

log() {
  printf '%s\n' "==> $*"
}

err() {
  printf '%s\n' "Error: $*" >&2
  exit 1
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || err "Required command not found: $1"
}

validate_version() {
  ver="$1"
  label="$2"
  ok="$(printf '%s\n' "${ver}" | LC_ALL=C awk 'NR == 1 && /^[vV]?[0-9][0-9A-Za-z._-]*$/ && $0 !~ /\.\./ { r = 1 } NR > 1 { r = 0 } END { print r + 0 }')"
  if [ "${ok}" -ne 1 ]; then
    err "Invalid ${label}: ${ver}"
  fi
}

validate_sha256() {
  sum="$1"
  label="$2"
  ok="$(printf '%s\n' "${sum}" | LC_ALL=C awk 'NR == 1 && length($0) == 64 && /^[0-9a-f]+$/ { r = 1 } NR > 1 { r = 0 } END { print r + 0 }')"
  if [ "${ok}" -ne 1 ]; then
    err "Invalid ${label}: ${sum}"
  fi
}

OS="$(uname -s)"
if [ "${OS}" != "Linux" ]; then
  err "obs-smartcam currently supports Linux (V4L2). Detected OS: ${OS}"
fi

RAW_ARCH="$(uname -m)"
case "${RAW_ARCH}" in
  x86_64|amd64)  ARCH="amd64" ;;
  aarch64|arm64) ARCH="arm64" ;;
  *) err "Unsupported CPU architecture: ${RAW_ARCH} (supported: x86_64/amd64, aarch64/arm64)" ;;
esac

need_cmd curl
need_cmd mktemp
need_cmd awk

if command -v sha256sum >/dev/null 2>&1; then
  SHA256_TOOL="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
  SHA256_TOOL="shasum"
else
  err "Neither sha256sum nor shasum found to verify checksum"
fi

if [ "${VERSION}" != "latest" ]; then
  validate_version "${VERSION}" "SMARTCAM_VERSION"
fi

if [ "${INSTALL_DIR+set}" = "set" ]; then
  TARGET_DIR="${INSTALL_DIR}"
else
  USER_ID="$(id -u)"
  if [ "${USER_ID}" -eq 0 ]; then
    TARGET_DIR="/usr/local/bin"
  else
    if [ -z "${HOME:-}" ]; then
      err "HOME is unset; set INSTALL_DIR to specify the installation directory"
    fi
    TARGET_DIR="${HOME}/.local/bin"
  fi
fi

if [ -z "${TARGET_DIR}" ]; then
  err "INSTALL_DIR must not be empty"
fi
NL='
'
case "${TARGET_DIR}" in
  *"${NL}"*) err "INSTALL_DIR must not contain newlines" ;;
  *) ;;
esac
while [ "${TARGET_DIR}" != "/" ]; do
  case "${TARGET_DIR}" in
    */) TARGET_DIR="${TARGET_DIR%/}" ;;
    *)  break ;;
  esac
done
if [ -z "${TARGET_DIR}" ] || [ "${TARGET_DIR}" = "/" ]; then
  err "INSTALL_DIR must not resolve to '/'"
fi
case "${TARGET_DIR}" in
  -*) TARGET_DIR="./${TARGET_DIR}" ;;
  *) ;;
esac
TARGET_PREFIX="${TARGET_DIR%/}"
check_target_dir_not_root() {
  RESOLVED_TARGET_DIR="$(CDPATH='' cd -- "${TARGET_DIR}" && pwd -P)" || err "Cannot access installation directory: ${TARGET_DIR}"
  if [ "${RESOLVED_TARGET_DIR}" = "/" ]; then
    err "INSTALL_DIR must not resolve to '/'"
  fi
}

if [ -e "${TARGET_DIR}" ] || [ -L "${TARGET_DIR}" ]; then
  [ -d "${TARGET_DIR}" ] || err "Installation directory path exists and is not a directory: ${TARGET_DIR}"
fi
if [ -d "${TARGET_DIR}" ]; then
  check_target_dir_not_root
  [ -w "${TARGET_DIR}" ] || err "Installation directory is not writable: ${TARGET_DIR} (re-run with sudo or set a writable INSTALL_DIR)"
fi
[ ! -d "${TARGET_PREFIX}/${BIN_NAME}" ] || err "Installation target is an existing directory: ${TARGET_PREFIX}/${BIN_NAME}"

TMP_DIR=""
TMP_TARGET=""
cleanup() {
  if [ -n "${TMP_TARGET}" ]; then
    rm -f -- "${TMP_TARGET}" 2>/dev/null || true
    TMP_TARGET=""
  fi
  if [ -n "${TMP_DIR}" ]; then
    rm -rf -- "${TMP_DIR}" 2>/dev/null || true
    TMP_DIR=""
  fi
}
trap cleanup EXIT
trap 'cleanup; exit 129' HUP
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

ASSET="obs-smartcam-linux-${ARCH}"
if [ "${VERSION}" = "latest" ]; then
  log "Resolving latest release tag..."
  LATEST_URL="$(curl --proto '=https' --tlsv1.2 --connect-timeout 15 --max-time 300 --retry 3 -fsSL -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest")" || err "Failed to resolve latest release tag"
  TAG_PREFIX="https://github.com/${REPO}/releases/tag/"
  case "${LATEST_URL}" in
    "${TAG_PREFIX}"*) ;;
    *) err "Unexpected latest release URL: ${LATEST_URL}" ;;
  esac
  TAG=${LATEST_URL#"${TAG_PREFIX}"}
  validate_version "${TAG}" "resolved release tag"
else
  case "${VERSION}" in
    v*) TAG="${VERSION}" ;;
    V*) TAG="v${VERSION#V}" ;;
    *)  TAG="v${VERSION}" ;;
  esac
fi
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

TMP_DIR="$(mktemp -d)"

log "Downloading ${ASSET} (${TAG})..."
# Gives up on a stalled transfer, not on a slow connection.
curl --proto '=https' --tlsv1.2 --connect-timeout 15 --speed-limit 1024 --speed-time 60 --retry 3 -fL --progress-bar "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}" || err "Failed to download ${ASSET} from ${BASE_URL}/${ASSET}"

log "Verifying SHA-256 checksum..."
if curl --proto '=https' --tlsv1.2 --connect-timeout 15 --max-time 300 --retry 3 -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"; then
  EXPECTED="$(LC_ALL=C awk -v f="${ASSET}" '
    {
      sub(/\r$/, "")
      if (NF == 2 && ($2 == f || $2 == ("*" f))) {
        count++
        sum = tolower($1)
      }
    }
    END {
      if (count == 1) {
        print sum
      } else if (count > 1) {
        print "DUPLICATE"
      }
    }
  ' < "${TMP_DIR}/SHA256SUMS.txt")"
  if [ "${EXPECTED}" = "DUPLICATE" ]; then
    err "Duplicate ${ASSET} entries found in SHA256SUMS.txt"
  fi
  if [ -z "${EXPECTED}" ]; then
    err "Could not find ${ASSET} entry in SHA256SUMS.txt"
  fi
  validate_sha256 "${EXPECTED}" "SHA-256 entry in SHA256SUMS.txt"
  if [ "${SHA256_TOOL}" = "sha256sum" ]; then
    HASH_LINE="$(sha256sum < "${TMP_DIR}/${ASSET}")"
  else
    HASH_LINE="$(shasum -a 256 < "${TMP_DIR}/${ASSET}")"
  fi
  ACTUAL="$(printf '%s\n' "${HASH_LINE}" | LC_ALL=C awk '{ sub(/\r$/, ""); print tolower($1); exit }')"
  validate_sha256 "${ACTUAL}" "computed SHA-256 checksum"
  if [ "${EXPECTED}" != "${ACTUAL}" ]; then
    err "SHA-256 checksum mismatch! expected=${EXPECTED} actual=${ACTUAL}"
  fi
  log "Checksum OK (${ACTUAL})"
else
  err "Failed to download SHA256SUMS.txt from ${BASE_URL}/SHA256SUMS.txt"
fi

mkdir -p -- "${TARGET_DIR}"
check_target_dir_not_root
TMP_TARGET="$(mktemp "${TARGET_PREFIX}/.${BIN_NAME}.XXXXXX")"
cp -- "${TMP_DIR}/${ASSET}" "${TMP_TARGET}"
chmod 0755 -- "${TMP_TARGET}"
# Checked before a working older version is replaced.
VERSION_OUT="$("${TMP_TARGET}" --version 2>&1)" || err "The downloaded program does not run here (it needs glibc 2.35 or newer): ${VERSION_OUT}"
[ ! -d "${TARGET_PREFIX}/${BIN_NAME}" ] || err "Installation target is an existing directory: ${TARGET_PREFIX}/${BIN_NAME}"
mv -f -- "${TMP_TARGET}" "${TARGET_PREFIX}/${BIN_NAME}"
TMP_TARGET=""

log "Installed to ${TARGET_PREFIX}/${BIN_NAME}"
printf '%s\n' "${VERSION_OUT}"

case ":${PATH:-}:" in
  *":${TARGET_DIR}:"*|*":${TARGET_DIR}/:"*|*":${RESOLVED_TARGET_DIR}:"*|*":${RESOLVED_TARGET_DIR}/:"*) ;;
  *)
    printf '\nNote: %s is not in your PATH. Add it with:\n' "${RESOLVED_TARGET_DIR}"
    printf '  export PATH="%s:\044PATH"\n' "${RESOLVED_TARGET_DIR}"
    ;;
esac

printf '\nQuick Start:\n'
printf '  %s --list-devices\n' "${BIN_NAME}"
printf '  %s --device 0 --quiet\n' "${BIN_NAME}"
printf '  OBS Browser Sources: http://127.0.0.1:8787/camera?mirror=1  |  /reactions?mirror=1  |  /emotion\n'
}
