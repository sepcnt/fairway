#!/usr/bin/env bash
set -euo pipefail

patches=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
upstream=${1:-"$patches/../upstream/fearless_simd"}
if ! prefix=$(git -C "$upstream" rev-parse --show-prefix) || [[ -n $prefix ]]; then
    echo "Initialize the fearless_simd submodule before applying patches." >&2
    exit 1
fi
if [[ -n $(git -C "$upstream" status --porcelain --untracked-files=normal) ]]; then
    echo "Apply this series to a clean fearless_simd checkout." >&2
    exit 1
fi

while read -r name; do
    printf 'Applying %s\n' "$name"
    git -C "$upstream" apply "$patches/fearless-simd-$name.patch"
done <<'PATCHES'
wide-partition
prefetch
partial-i32
register-compress-store
masked-residual
avx2-masked-residual
signed-pairs
qword-masked-residual
qword-compact-selectors
avx2-qword-residual
wide-record-partition
exact-compress-store
avx512-bf16
aes-rounds
aes-block
avx512-scalef
avx512-log-reduce
avx512-masked-scalef
clmul-fold
avx512-byte-windows
signed-word-mul-high
word-table-gather
aarch64-aes-ctr
aarch64-bf16-dot
aarch64-aes-block
aarch64-pmull-fold
aarch64-udot
byte-compress-store
wasm-byte-dot
wasm-pack-bytes
wasm-compress-store
splitter-tables
vaes-pair
neon-register-byte-compress
neon-partition4
PATCHES
