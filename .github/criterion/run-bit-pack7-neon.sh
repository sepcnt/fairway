#!/usr/bin/env bash
set -euo pipefail

head=$(git rev-parse HEAD)
stock=$1
source=crates/fairway/src/bit_pack/narrow.rs
report="$RUNNER_TEMP/bit-pack/extent"
mkdir -p "$report"
tmp=$(mktemp -d "$RUNNER_TEMP/bitpack7.XXXXXX")
restore() {
    git show "$head:$source" > "$source"
    rm -f -- "$tmp/stock" "$tmp/candidate"
    rmdir -- "$tmp"
}
trap restore EXIT

build() {
    local name=$1 revision=$2 bin
    git show "$revision:$source" > "$source"
    cargo +stable bench --locked -p fairway-bench-algo --bench bit-pack --no-run \
        --message-format=json > "$report/$name-build.jsonl"
    bin=$(jq -er 'select(.executable and .target.name == "bit-pack") | .executable' "$report/$name-build.jsonl")
    mv -- "$bin" "$tmp/$name"
    printf '%s_binary_bytes=%s\n' "$name" "$(stat -f '%z' "$tmp/$name")" >> "$report/provenance.txt"
}
printf 'candidate=%s\nstock=%s\nrunner=%s\ncase=bit-pack/NEON/u8/7\n' "$head" "$stock" \
    "$(sysctl -n machdep.cpu.brand_string)" > "$report/provenance.txt"
build candidate "$head"
build stock "$stock"
git show "$head:$source" > "$source"
cat "$report/provenance.txt"

measure() {
    local label=$1 engine=$2 side=$3 dir="$report/$1/NEON"
    mkdir -p "$dir"
    printf '::group::NEON BitPack u8/7 %s\n' "$label"
    CRITERION_HOME="$dir" "$tmp/$side" --bench "^bit-pack/NEON/u8/7/$engine$" --noplot \
        2>&1 | tee "$dir/run.log"
    printf '::endgroup::\n'
}

for block in 1 2 3; do
    measure "$block-h-before" Highway stock
    if (( block % 2 == 1 )); then
        measure "$block-1-stock" Fairway stock
        measure "$block-2-candidate" Fairway candidate
        measure "$block-3-candidate" Fairway candidate
        measure "$block-4-stock" Fairway stock
    else
        measure "$block-1-candidate" Fairway candidate
        measure "$block-2-stock" Fairway stock
        measure "$block-3-stock" Fairway stock
        measure "$block-4-candidate" Fairway candidate
    fi
    measure "$block-h-after" Highway stock
done

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.github/criterion python3 - "$report" <<'PY' | tee -a "$GITHUB_STEP_SUMMARY"
import csv
import sys
from pathlib import Path
from statistics import median

from summarize import BIT_PACK_CASE, measurements

root = Path(sys.argv[1])
key = ("bit-pack", "bit-pack/NEON/u8/7")
changes = []
def mean(label, engine):
    return measurements(root / label / "NEON", BIT_PACK_CASE)[key][engine][0]

print("## Original NEON BitPack u8/7 · fixed-stride extent A/B")
print("One pinned fixture. The original inputs, phase callbacks, and packing kernels are unchanged.")
print("Both Highway anchors per block use the same stock executable; no drift correction is applied.")
print("\n| Block | Stock → candidate, pair 1 (ns) | Stock → candidate, pair 2 (ns) | Highway before → after (ns) |")
print("| --- | ---: | ---: | ---: |")
with (root / "paired.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(("block", "pair", "stock_ns", "candidate_ns", "candidate_over_stock",
                     "highway_before_ns", "highway_after_ns"))
    for block in range(1, 4):
        labels = ("1-stock", "2-candidate", "4-stock", "3-candidate") if block % 2 else (
            "2-stock", "1-candidate", "3-stock", "4-candidate")
        stock1, candidate1, stock2, candidate2 = [mean(f"{block}-{label}", "Fairway") for label in labels]
        before, after = (mean(f"{block}-h-{side}", "Highway") for side in ("before", "after"))
        for pair, stock, candidate in ((1, stock1, candidate1), (2, stock2, candidate2)):
            ratio = candidate / stock
            changes.append(ratio)
            writer.writerow((block, pair, stock, candidate, ratio, before, after))
        print(f"| {block} | {stock1:.3f} → {candidate1:.3f} | {stock2:.3f} → {candidate2:.3f} | "
              f"{before:.3f} → {after:.3f} |")
print(f"\nMedian raw change {median(changes)-1:+.1%}; range {min(changes)-1:+.1%} to {max(changes)-1:+.1%}.")
PY
