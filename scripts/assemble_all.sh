#!/usr/bin/env bash
# Usage: assemble_all.sh [ASM_DIR [OUT_DIR]]
#   ASM_DIR  directory containing the .S files to assemble
#            (default: npu_model/configs/programs/asm)
#   OUT_DIR  directory to write outputs into; .bin files go to OUT_DIR/bin
#            and .hex files to OUT_DIR/hex, created if missing
#            (default: npu_model/configs/programs)
set -euo pipefail

ASM_DIR="${1:-npu_model/configs/programs/asm}"
OUT_DIR="${2:-npu_model/configs/programs}"
BIN_DIR="$OUT_DIR/bin"
HEX_DIR="$OUT_DIR/hex"

if [[ ! -d "$ASM_DIR" ]]; then
    echo "error: '$ASM_DIR' is not a directory" >&2
    exit 1
fi

shopt -s nullglob
files=("$ASM_DIR"/*.S)
if (( ${#files[@]} == 0 )); then
    echo "error: no .S files found in '$ASM_DIR'" >&2
    exit 1
fi

mkdir -p "$BIN_DIR" "$HEX_DIR"

for f in "${files[@]}"; do
    name=$(basename "$f" .S)
    uv run scripts/assemble.py -p "$f" \
        --out-bin "$BIN_DIR/$name.bin" \
        --out-hex "$HEX_DIR/$name.hex"
done
