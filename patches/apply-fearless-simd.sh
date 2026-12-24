#!/usr/bin/env bash
set -euo pipefail

patches=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
upstream=${1:-"$patches/../upstream/fearless_simd"}
if ! prefix=$(git -C "$upstream" rev-parse --show-prefix) || [[ -n $prefix ]]; then
    echo "Initialize the fearless_simd submodule before applying patches." >&2
    exit 1
fi
if [[ -n $(git -C "$upstream" status --porcelain --untracked-files=normal) ]]; then
    echo "Apply the Fairway patch to a clean fearless_simd checkout." >&2
    exit 1
fi

git -C "$upstream" apply "$patches/fearless-simd-fairway.patch"
