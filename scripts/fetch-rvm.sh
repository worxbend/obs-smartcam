#!/usr/bin/env bash
# Downloads the better background removal model for --remove-background: Robust Video Matting,
# converted to ncnn. It is licensed under GPL-3.0, so obs-smartcam does not ship it.
{ # With curl | bash, nothing runs until the closing brace on the last line has arrived.
set -euo pipefail

URL="https://github.com/JiPaix/webcam-blur/releases/download/ncnn-models-1"
DIR="${1:-${XDG_DATA_HOME:-${HOME}/.local/share}/obs-smartcam/models}"
NAME="rvm_mobilenetv3.ncnn"

TMP="$(mktemp -d)"
trap 'rm -rf -- "${TMP}"' EXIT
for ext in param bin; do
    curl --proto '=https' --tlsv1.2 -fsSL --retry 3 -o "${TMP}/${NAME}.${ext}" "${URL}/${NAME}.${ext}"
done
(cd -- "${TMP}" && sha256sum --quiet -c - <<'SUMS'
7064b3781bc7652d01e10fc5684349fb4c0df700a4841b032835fbd15275d8d5  rvm_mobilenetv3.ncnn.param
f34dda8b84610850672c2c4c226c74022d9487ae85ac8806ca56952d3b00344f  rvm_mobilenetv3.ncnn.bin
SUMS
)
mkdir -p -- "${DIR}"
install -m 0644 -- "${TMP}/${NAME}.param" "${TMP}/${NAME}.bin" "${DIR}/"
echo "Installed Robust Video Matting (GPL-3.0) in ${DIR}"
}
