#!/usr/bin/env bash
set -euo pipefail
shopt -s inherit_errexit

usage() {
    cat <<'EOF'
Usage: scripts/package.sh [-h|--help]

Build, test, audit, and package self-contained Linux release artifacts.

Environment variables:
  TARGET_ARCH       Target architecture: amd64 or arm64 (default: host arch)
  SMARTCAM_VERSION  Release version string (default: project VERSION from CMakeLists.txt + "-dev")
  BUILD_DIR         CMake build directory (default: <repo>/build-package)
  DIST_DIR          Output directory for release artifacts (default: <repo>/dist)
EOF
}

if (( $# == 1 )) && [[ "$1" == "-h" || "$1" == "--help" ]]; then
    usage
    exit 0
elif (( $# > 0 )); then
    printf 'ERROR: Unrecognized argument(s): %s\n\n' "$*" >&2
    usage >&2
    exit 2
fi

CALLER_PWD="${PWD}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR-${ROOT_DIR}/build-package}"
DIST_DIR="${DIST_DIR-${ROOT_DIR}/dist}"

canonicalize_dir_var() {
    local var_name="$1"
    local var_value="$2"
    if [[ -z "${var_value}" || "${var_value}" == *$'\n'* ]]; then
        echo "ERROR: ${var_name} must be non-empty and contain no newlines" >&2
        return 1
    fi
    if [[ "${var_value}" != /* ]]; then
        var_value="${CALLER_PWD}/${var_value}"
    fi
    if command -v realpath >/dev/null 2>&1; then
        var_value="$(realpath -m -- "${var_value}")"
    fi
    while [[ "${var_value}" == */ && "${var_value}" != "/" ]]; do
        var_value="${var_value%/}"
    done
    if [[ -z "${var_value}" || "${var_value}" == "/" ]]; then
        echo "ERROR: ${var_name} must not resolve to '/'" >&2
        return 1
    fi
    printf '%s\n' "${var_value}"
}
BUILD_DIR="$(canonicalize_dir_var "BUILD_DIR" "${BUILD_DIR}")"
DIST_DIR="$(canonicalize_dir_var "DIST_DIR" "${DIST_DIR}")"

detect_arch() {
    local machine
    machine="$(uname -m)"
    case "${machine}" in
        x86_64|amd64)  echo "amd64" ;;
        aarch64|arm64) echo "arm64" ;;
        *)
            echo "Unsupported architecture: ${machine}" >&2
            exit 1
            ;;
    esac
}

if [[ -n "${TARGET_ARCH:-}" ]]; then
    ARCH="${TARGET_ARCH}"
else
    ARCH="$(detect_arch)"
fi
case "${ARCH}" in
    amd64)
        EXPECTED_ELF_MACHINE="Advanced Micro Devices X86-64"
        EXPECTED_DYNAMIC_LOADER="ld-linux-x86-64.so.2"
        ;;
    arm64)
        EXPECTED_ELF_MACHINE="AArch64"
        EXPECTED_DYNAMIC_LOADER="ld-linux-aarch64.so.1"
        ;;
    *)
        echo "ERROR: Unsupported architecture '${ARCH}' (expected amd64 or arm64)" >&2
        exit 1
        ;;
esac

if [[ -n "${SMARTCAM_VERSION:-}" ]]; then
    VERSION="${SMARTCAM_VERSION}"
else
    VERSION="$(awk -F'VERSION ' '/project\(obs-smartcam VERSION/ { split($2, a, " "); print a[1]; exit }' "${ROOT_DIR}/CMakeLists.txt")-dev"
fi
VERSION="${VERSION#[vV]}"
VERSION_REGEX='^[0-9]+(\.[0-9]+)*(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?$'
if [[ ! "${VERSION}" =~ ${VERSION_REGEX} ]]; then
    echo "ERROR: Invalid version '${VERSION}' (must match ${VERSION_REGEX})" >&2
    exit 1
fi

PKG_BASE="obs-smartcam-linux-${ARCH}"
STANDALONE_BIN="${DIST_DIR}/${PKG_BASE}"
STAGE_DIR=""
DEB_ROOT=""
ARCHIVE="${DIST_DIR}/${PKG_BASE}.tar.gz"
DEB_PKG="${DIST_DIR}/obs-smartcam_${VERSION}_${ARCH}.deb"
CHECKSUMS_FILE="${DIST_DIR}/SHA256SUMS-${ARCH}.txt"

cleanup() {
    if [[ -n "${STAGE_DIR:-}" ]]; then
        rm -rf -- "${STAGE_DIR}"
        STAGE_DIR=""
    fi
    if [[ -n "${DEB_ROOT:-}" ]]; then
        rm -rf -- "${DEB_ROOT}"
        DEB_ROOT=""
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

cd -- "${ROOT_DIR}"

echo "==> Building obs-smartcam v${VERSION} (${ARCH}, self-contained)"
cmake -S . -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DSMARTCAM_VERSION="${VERSION}" \
    -DSMARTCAM_EMBED_MODELS=ON \
    -DSMARTCAM_STATIC_TURBOJPEG=ON \
    -DSMARTCAM_REQUIRE_STATIC_TURBOJPEG=ON \
    -DSMARTCAM_SANITIZERS=OFF \
    -DSMARTCAM_TSAN=OFF

JOBS="$(nproc)"
cmake --build "${BUILD_DIR}" -j"${JOBS}"
ctest --test-dir "${BUILD_DIR}" --output-on-failure --no-tests=error

mkdir -p -- "${DIST_DIR}"
rm -rf -- "${STANDALONE_BIN}" "${ARCHIVE}" "${CHECKSUMS_FILE}"
shopt -s nullglob
OLD_DEBS=("${DIST_DIR}/obs-smartcam_"*"_${ARCH}.deb")
shopt -u nullglob
if (( ${#OLD_DEBS[@]} > 0 )); then
    rm -rf -- "${OLD_DEBS[@]}"
fi

# 1. Stage and strip single-file binary before auditing or publishing to dist
STAGE_DIR="$(mktemp -d -- "${DIST_DIR}/${PKG_BASE}-stage.XXXXXX")"
mkdir -p -- "${STAGE_DIR}/${PKG_BASE}"
chmod 0755 -- "${STAGE_DIR}/${PKG_BASE}"
STAGED_BIN="${STAGE_DIR}/${PKG_BASE}/obs-smartcam"
cp -- "${BUILD_DIR}/obs-smartcam" "${STAGED_BIN}"
strip --strip-unneeded -- "${STAGED_BIN}"
chmod 0755 -- "${STAGED_BIN}"

# 2. Strict ELF architecture, DT_NEEDED, GLIBC symbol-version, hardening, and version audits on staged binary
echo "==> Auditing ELF Machine header (${STAGED_BIN})"
READELF_HEADER="$(LC_ALL=C readelf -h -- "${STAGED_BIN}")"
ELF_MACHINE="$(awk '/^[[:space:]]*Machine:/ { sub(/^[[:space:]]*Machine:[[:space:]]*/, ""); sub(/[[:space:]]+$/, ""); print; exit }' <<< "${READELF_HEADER}")"
echo "${ELF_MACHINE}"
if [[ "${ELF_MACHINE}" != "${EXPECTED_ELF_MACHINE}" ]]; then
    echo "ERROR: Expected ELF Machine '${EXPECTED_ELF_MACHINE}' for ARCH=${ARCH}, got '${ELF_MACHINE}'" >&2
    exit 1
fi

echo "==> Auditing ELF DT_NEEDED dependencies (${STAGED_BIN})"
READELF_DYNAMIC="$(LC_ALL=C readelf -W -d -- "${STAGED_BIN}")"
NEEDED="$(awk '$2 == "(NEEDED)" { gsub(/[][]/, "", $NF); print $NF }' <<< "${READELF_DYNAMIC}")"
if [[ -z "${NEEDED}" ]]; then
    echo "ERROR: Failed to parse any DT_NEEDED entries from ${STAGED_BIN}" >&2
    exit 1
fi
echo "${NEEDED}"
BAD_DEPS=()
while IFS= read -r lib; do
    [[ -z "${lib}" ]] && continue
    case "${lib}" in
        libc.so.6|libm.so.6|libmvec.so.1|libdl.so.2|libpthread.so.0|librt.so.1|"${EXPECTED_DYNAMIC_LOADER}")
            ;;
        *)
            BAD_DEPS+=("${lib}")
            ;;
    esac
done <<< "${NEEDED}"

if (( ${#BAD_DEPS[@]} > 0 )); then
    echo "ERROR: Non-base shared library dependencies found in self-contained binary:" >&2
    printf '  - %s\n' "${BAD_DEPS[@]}" >&2
    exit 1
fi
echo "==> Dependency audit passed: 100% self-contained (glibc base only)"

echo "==> Auditing ELF GLIBC symbol versions (${STAGED_BIN})"
READELF_VERINFO="$(LC_ALL=C readelf --version-info -- "${STAGED_BIN}")"
if [[ "${READELF_VERINFO}" == *GLIBC_PRIVATE* ]]; then
    echo "ERROR: Binary ${STAGED_BIN} references unsupported GLIBC_PRIVATE symbol version(s)" >&2
    exit 1
fi
GLIBC_VERSIONS="$(awk '
    {
        line = $0
        while (match(line, /GLIBC_[0-9]+(\.[0-9]+)+/)) {
            print substr(line, RSTART + 6, RLENGTH - 6)
            line = substr(line, RSTART + RLENGTH)
        }
    }
' <<< "${READELF_VERINFO}")"
if [[ -z "${GLIBC_VERSIONS}" ]]; then
    echo "ERROR: Failed to parse any GLIBC symbol versions from ${STAGED_BIN}" >&2
    exit 1
fi
MIN_GLIBC="$(printf '2.35\n%s\n' "${GLIBC_VERSIONS}" | awk '/^[0-9]+(\.[0-9]+)+$/' | sort -V | tail -n 1)"
echo "==> GLIBC symbol version audit passed: no GLIBC_PRIVATE (min libc6 >= ${MIN_GLIBC})"

echo "==> Auditing ELF hardening (GNU_STACK, PIE, Full RELRO, no RPATH/RUNPATH) (${STAGED_BIN})"
READELF_SEGMENTS="$(LC_ALL=C readelf -W -l -- "${STAGED_BIN}")"
STACK_FLAGS="$(awk '$1 == "GNU_STACK" { print $7 }' <<< "${READELF_SEGMENTS}")"
if [[ "${STACK_FLAGS}" != "RW" ]]; then
    echo "ERROR: Expected non-executable GNU_STACK flags 'RW', got '${STACK_FLAGS}'" >&2
    exit 1
fi

ELF_TYPE="$(awk '/^[[:space:]]*Type:/ { print $2; exit }' <<< "${READELF_HEADER}")"
HAS_PIE_FLAG="$(awk '
    $2 == "(FLAGS_1)" {
        for (i = 3; i <= NF; i++) {
            if ($i == "PIE") {
                print "1"
                exit
            }
        }
    }
' <<< "${READELF_DYNAMIC}")"
if [[ "${ELF_TYPE}" != "DYN" || "${HAS_PIE_FLAG}" != "1" ]]; then
    echo "ERROR: Expected PIE binary (ELF Type 'DYN' and FLAGS_1 'PIE'), got Type='${ELF_TYPE}' FLAGS_1_PIE='${HAS_PIE_FLAG:-0}'" >&2
    exit 1
fi

HAS_GNU_RELRO="$(awk '$1 == "GNU_RELRO" { print "1"; exit }' <<< "${READELF_SEGMENTS}")"
HAS_BIND_NOW="$(awk '
    $2 == "(BIND_NOW)" { print "1"; exit }
    $2 == "(FLAGS)" {
        for (i = 3; i <= NF; i++) {
            if ($i == "BIND_NOW") {
                print "1"
                exit
            }
        }
    }
    $2 == "(FLAGS_1)" {
        for (i = 3; i <= NF; i++) {
            if ($i == "NOW") {
                print "1"
                exit
            }
        }
    }
' <<< "${READELF_DYNAMIC}")"
if [[ "${HAS_GNU_RELRO}" != "1" || "${HAS_BIND_NOW}" != "1" ]]; then
    echo "ERROR: Expected Full RELRO (GNU_RELRO segment and BIND_NOW/NOW dynamic flag), got GNU_RELRO='${HAS_GNU_RELRO:-0}' BIND_NOW='${HAS_BIND_NOW:-0}'" >&2
    exit 1
fi

RPATH_ENTRIES="$(awk '$2 == "(RPATH)" || $2 == "(RUNPATH)" { print }' <<< "${READELF_DYNAMIC}")"
if [[ -n "${RPATH_ENTRIES}" ]]; then
    echo "ERROR: Unexpected RPATH/RUNPATH dynamic entries found in self-contained binary:" >&2
    printf '%s\n' "${RPATH_ENTRIES}" >&2
    exit 1
fi
echo "==> Hardening audit passed: NX GNU_STACK (RW), PIE, Full RELRO, no RPATH/RUNPATH"

echo "==> Auditing version & embedded models metadata (${STAGED_BIN})"
VER_OUT="$("${STAGED_BIN}" --version)"
echo "${VER_OUT}"
# Count the model list itself: the binary must not be the only source of the number.
MODEL_COUNT="$(awk '/set\(MODEL_NAMES/ { list = 1; next } list && /\)/ { exit } list { n += NF } END { print n + 0 }' "${ROOT_DIR}/cmake/embed_models.cmake")"
EXPECTED_VER_OUT="obs-smartcam ${VERSION} (self-contained, ${MODEL_COUNT} embedded models)"
if [[ "${VER_OUT}" != "${EXPECTED_VER_OUT}" ]]; then
    echo "ERROR: Expected '${EXPECTED_VER_OUT}' in --version output, got: ${VER_OUT}" >&2
    exit 1
fi

# 3. Publish audited standalone single-file binary (zero external libs/models needed)
cp -- "${STAGED_BIN}" "${STANDALONE_BIN}"
chmod 0755 -- "${STANDALONE_BIN}"

# 4. Portable tarball (contains the audited single binary + docs + license)
if [[ -f "${ROOT_DIR}/LICENSE" ]]; then
    cp -- "${ROOT_DIR}/LICENSE" "${STAGE_DIR}/${PKG_BASE}/LICENSE"
    chmod 0644 -- "${STAGE_DIR}/${PKG_BASE}/LICENSE"
fi
cp -- "${ROOT_DIR}/THIRD_PARTY_NOTICES.md" "${STAGE_DIR}/${PKG_BASE}/THIRD_PARTY_NOTICES.md"
chmod 0644 -- "${STAGE_DIR}/${PKG_BASE}/THIRD_PARTY_NOTICES.md"

cat > "${STAGE_DIR}/${PKG_BASE}/README.txt" <<EOF
obs-smartcam v${VERSION} (Linux ${ARCH} self-contained single binary)
====================================================================
This single executable embeds all ncnn AI models directly in read-only memory
(SCRFD_10G_KPS, SCRFD_2.5G_KPS, RetinaFace_mobile320, MediaPipe BlazePalm +
21-pt Hand Landmarks, EmotiEffLib enet_b0_8_best_vgaf, mbf_va_mtl, and PP-HumanSeg) plus
static ncnn (Vulkan GPU + CPU fallback), static libturbojpeg, and built-in
pthread OpenMP. Copy ./obs-smartcam anywhere (e.g. ~/.local/bin) and run.

Quick Start:
  1) List available cameras:
       ./obs-smartcam --list-devices

  2) Start interactively (lists cameras and prompts to select one):
       ./obs-smartcam

  3) Start headlessly with a defined camera (auto-framing + reactions + emotions):
       ./obs-smartcam --device 0 --quiet

  4) Add in OBS Studio (use any combination simultaneously):
       Sources -> '+' -> Browser
       Auto-framed camera: http://127.0.0.1:8787/camera?mirror=1
       Gesture reactions : http://127.0.0.1:8787/reactions?framed=1&mirror=1
       Emotion overlay   : http://127.0.0.1:8787/emotion?track=1&framed=1&mirror=1
       Fluid circle mask : http://127.0.0.1:8787/mask

  Disable any module (unselected embedded models are never paged into RAM):
       ./obs-smartcam --device 0 --no-emotion --no-reactions

  Show only you, on green (add a Chroma Key filter in OBS) or in front of a blurred room:
       ./obs-smartcam --device 0 --remove-background
       ./obs-smartcam --device 0 --background blur

  Docs & Interactive Demo:
       https://worxbend.github.io/obs-smartcam/
EOF
chmod 0644 -- "${STAGE_DIR}/${PKG_BASE}/README.txt"

tar --owner=0 --group=0 --numeric-owner --force-local -C "${STAGE_DIR}" -czf "${ARCHIVE}" -- "${PKG_BASE}"
rm -rf -- "${STAGE_DIR}"
STAGE_DIR=""

# 5. Debian / Ubuntu .deb package (when dpkg-deb is available)
if command -v dpkg-deb >/dev/null 2>&1; then
    DEB_ROOT="$(mktemp -d -- "${DIST_DIR}/deb-stage-${ARCH}.XXXXXX")"
    DEB_PKG_ROOT="${DEB_ROOT}/pkg"
    install -d -m 0755 -- \
        "${DEB_PKG_ROOT}" \
        "${DEB_PKG_ROOT}/DEBIAN" \
        "${DEB_PKG_ROOT}/usr" \
        "${DEB_PKG_ROOT}/usr/bin" \
        "${DEB_PKG_ROOT}/usr/share" \
        "${DEB_PKG_ROOT}/usr/share/doc" \
        "${DEB_PKG_ROOT}/usr/share/doc/obs-smartcam"

    cp -- "${STANDALONE_BIN}" "${DEB_PKG_ROOT}/usr/bin/obs-smartcam"
    chmod 0755 -- "${DEB_PKG_ROOT}/usr/bin/obs-smartcam"
    if [[ -f "${ROOT_DIR}/LICENSE" ]]; then
        cp -- "${ROOT_DIR}/LICENSE" "${DEB_PKG_ROOT}/usr/share/doc/obs-smartcam/copyright"
        chmod 0644 -- "${DEB_PKG_ROOT}/usr/share/doc/obs-smartcam/copyright"
    fi
    cp -- "${ROOT_DIR}/THIRD_PARTY_NOTICES.md" "${DEB_PKG_ROOT}/usr/share/doc/obs-smartcam/THIRD_PARTY_NOTICES.md"
    chmod 0644 -- "${DEB_PKG_ROOT}/usr/share/doc/obs-smartcam/THIRD_PARTY_NOTICES.md"

    DU_OUT="$(du -sk -- "${DEB_PKG_ROOT}/usr")"
    INSTALLED_KB="$(awk '{ print $1 }' <<< "${DU_OUT}")"
    # Debian treats '-' as a revision separator (0.2.0-rc1 > 0.2.0);
    # '~' sorts strictly before the final release (0.2.0~rc1 < 0.2.0).
    DEB_VERSION="${VERSION/-/\~}"

    cat > "${DEB_PKG_ROOT}/DEBIAN/control" <<EOF
Package: obs-smartcam
Version: ${DEB_VERSION}
Section: video
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_KB}
Depends: libc6 (>= ${MIN_GLIBC})
Maintainer: worxbend <https://github.com/worxbend/obs-smartcam>
Homepage: https://worxbend.github.io/obs-smartcam/
Description: Headless Linux AI webcam studio for OBS Studio
 Single self-contained C++20 binary providing gimbal-smooth face auto-framing,
 animated hand gesture reactions and emotion overlays,
 and fluid organic masks over local OBS Browser Sources with Vulkan GPU and
 automatic CPU fallback.
EOF
    chmod 0644 -- "${DEB_PKG_ROOT}/DEBIAN/control"

    dpkg-deb --build --root-owner-group "${DEB_PKG_ROOT}" "${DEB_PKG}"
    rm -rf -- "${DEB_ROOT}"
    DEB_ROOT=""
fi

# 6. Per-architecture SHA-256 checksums
(
    cd -- "${DIST_DIR}"
    FILES=("${PKG_BASE}" "${PKG_BASE}.tar.gz")
    DEB_BASENAME="$(basename -- "${DEB_PKG}")"
    if [[ -f "${DEB_BASENAME}" ]]; then
        FILES+=("${DEB_BASENAME}")
    fi
    sha256sum -- "${FILES[@]}" > "SHA256SUMS-${ARCH}.txt"
)

echo "==> Built release artifacts in ${DIST_DIR}:"
ls -lh -- "${DIST_DIR}"
cat -- "${DIST_DIR}/SHA256SUMS-${ARCH}.txt"
