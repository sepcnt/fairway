#!/usr/bin/env bash
set -euo pipefail

report="$RUNNER_TEMP/bit-pack/dispatch"
mkdir -p "$report"
cargo +stable bench --locked -p fairway-bench-algo --bench bit-pack --no-run \
    --message-format=json > "$report/build.jsonl"
bin=$(jq -er 'select(.executable and .target.name == "bit-pack") | .executable' "$report/build.jsonl")
printf 'commit=%s\nrunner=%s\ncase=bit-pack/NEON/u8/7\n' "$(git rev-parse HEAD)" \
    "$(sysctl -n machdep.cpu.brand_string)" > "$report/provenance.txt"
measure() {
    local label=$1 engine=$2 typed=$3 dir="$report/$1/NEON"
    mkdir -p "$dir"
    printf '::group::NEON BitPack u8/7 %s\n' "$label"
    FAIRWAY_BIT_PACK_TYPED_7="$typed" CRITERION_HOME="$dir" \
        "$bin" --bench "^bit-pack/NEON/u8/7/$engine$" --noplot 2>&1 | tee "$dir/run.log"
    printf '::endgroup::\n'
}

for block in 1 2 3; do
    measure "$block-h-before" Highway 0
    if (( block % 2 == 1 )); then
        measure "$block-1-stock" Fairway 0
        measure "$block-2-typed" Fairway 1
        measure "$block-3-typed" Fairway 1
        measure "$block-4-stock" Fairway 0
    else
        measure "$block-1-typed" Fairway 1
        measure "$block-2-stock" Fairway 0
        measure "$block-3-stock" Fairway 0
        measure "$block-4-typed" Fairway 1
    fi
    measure "$block-h-after" Highway 0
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

print("## Original NEON BitPack u8/7 · dispatch isolation")
print("One compiled benchmark, unchanged input and two phase callbacks for each round trip.")
print("Only the Rust width/bit switch is pre-bound in the typed arm. Highway is sampled separately.")
print("\n| Block | Generic → typed, pair 1 (ns) | Generic → typed, pair 2 (ns) | Highway before → after (ns) |")
print("| --- | ---: | ---: | ---: |")
with (root / "paired.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(("block", "pair", "generic_ns", "typed_ns", "typed_over_generic",
                     "highway_before_ns", "highway_after_ns"))
    for block in range(1, 4):
        labels = ("1-stock", "2-typed", "4-stock", "3-typed") if block % 2 else (
            "2-stock", "1-typed", "3-stock", "4-typed")
        stock1, typed1, stock2, typed2 = [mean(f"{block}-{label}", "Fairway") for label in labels]
        before, after = (mean(f"{block}-h-{side}", "Highway") for side in ("before", "after"))
        for pair, stock, typed in ((1, stock1, typed1), (2, stock2, typed2)):
            ratio = typed / stock
            changes.append(ratio)
            writer.writerow((block, pair, stock, typed, ratio, before, after))
        print(f"| {block} | {stock1:.3f} → {typed1:.3f} | {stock2:.3f} → {typed2:.3f} | "
              f"{before:.3f} → {after:.3f} |")
print(f"\nMedian raw change {median(changes)-1:+.1%}; range {min(changes)-1:+.1%} to {max(changes)-1:+.1%}.")
PY
