#!/usr/bin/env bash
set -euo pipefail

head=$(git rev-parse HEAD)
stock=$1
sources=(crates/fairway/src/bit_pack/narrow.rs crates/fairytile-macros/src/pack_routes.rs)
report="$RUNNER_TEMP/bit-pack/spill"
mkdir -p "$report"
tmp=$(mktemp -d "$RUNNER_TEMP/bitpack7.XXXXXX")
install_sources() {
    local revision=$1 path
    for path in "${sources[@]}"; do
        git show "$revision:$path" > "$path"
    done
}
restore() {
    install_sources "$head"
    rm -f -- "$tmp/stock" "$tmp/candidate"
    rmdir -- "$tmp"
}
trap restore EXIT

build() {
    local name=$1 revision=$2 bin
    install_sources "$revision"
    cargo +stable build --release --locked -p fairway-highway-algo-shim --lib --bench bit-pack-ci \
        --features bit-pack-ci --message-format=json > "$report/$name-build.jsonl"
    bin=$(jq -er 'select(.executable and .target.name == "bit-pack-ci") | .executable' "$report/$name-build.jsonl")
    mv -- "$bin" "$tmp/$name"
    printf '%s_binary_bytes=%s\n' "$name" "$(stat -f '%z' "$tmp/$name")" >> "$report/provenance.txt"
}
printf 'candidate=%s\nstock=%s\nrunner=%s\ncase=bit-pack/NEON/u8/7\n' "$head" "$stock" \
    "$(sysctl -n machdep.cpu.brand_string)" > "$report/provenance.txt"
build candidate "$head"
shim="$CARGO_TARGET_DIR/release/libfairway_highway_algo_shim.a"
cmake -S benches/highway -B "$RUNNER_TEMP/highway" -DFAIRWAY_ORIGINAL_ALGO_LIB="$shim"
cmake --build "$RUNNER_TEMP/highway" --target upstream_bit_pack_narrow_on_fairway --parallel
"$RUNNER_TEMP/highway/upstream_bit_pack_narrow_on_fairway" NEON fairway-unpack
build stock "$stock"
install_sources "$head"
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

print("## Original NEON BitPack u8/7 · final unpacked row A/B")
print("One pinned fixture. Only the reconstruction of the last unpacked row is changed.")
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
