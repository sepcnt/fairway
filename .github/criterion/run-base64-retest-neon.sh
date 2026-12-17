#!/usr/bin/env bash
set -euo pipefail

head=$(git rev-parse HEAD)
source=crates/fairway/src/base64.rs
trailer=$(git show -s --format='%(trailers:key=Base64-Retest,valueonly)' "$head")
enabled=false
if [[ $trailer =~ ^([0-9a-f]{40})[[:space:]]([0-9a-f]{40})$ ]]; then
    stock=${BASH_REMATCH[1]}
    trial=${BASH_REMATCH[2]}
    if git merge-base --is-ancestor "$stock" "$trial" &&
        git merge-base --is-ancestor "$trial" "$head" &&
        [[ $(git diff --name-only "$stock" "$trial" -- Cargo.toml Cargo.lock crates benches upstream patches) == "$source" ]] &&
        git diff --quiet "$stock" "$head" -- Cargo.toml Cargo.lock crates benches upstream patches ":(exclude)$source" &&
        { git diff --quiet "$head^" "$head" -- Cargo.toml Cargo.lock crates benches upstream patches ||
          git diff --quiet "$stock" "$head" -- Cargo.toml Cargo.lock crates benches upstream patches; }; then
        enabled=true
    fi
fi
if [[ ${1-} == --detect ]]; then
    echo "$enabled"
    exit 0
fi
"$enabled"
[[ $(uname -s)-$(uname -m) == Darwin-arm64 ]]
git diff --quiet HEAD -- "$source"

report="$RUNNER_TEMP/neon-base64-retest"
tmp=$(mktemp -d "$RUNNER_TEMP/base64-retest.XXXXXX")
mkdir -p "$report"
restore() {
    git show "$head:$source" > "$source"
    rm -f -- "$tmp/stock" "$tmp/trial"
    rmdir -- "$tmp"
}
trap restore EXIT
filter='^base64/test-derived/NEON/lengths-0-to-257/encode/(Fairway|Highway)$'
printf 'head=%s\nstock=%s\ntrial=%s\ncpu=%s\nfilter=%s\n' \
    "$head" "$stock" "$trial" "$(sysctl -n machdep.cpu.brand_string)" "$filter" > "$report/provenance.txt"
export FAIRWAY_BENCH_ISA=NEON
printf 'warm_up_s=0.5\nmeasurement_s=0.8\nsamples_per_arm=100\n' >> "$report/provenance.txt"

build_variant() {
    local name=$1 revision=$2 bin
    git show "$revision:$source" > "$source"
    cargo +stable bench --locked -p fairway-bench-algo --bench base64 --no-run --message-format=json \
        > "$report/$name-build.jsonl"
    bin=$(jq -er 'select(.executable and .target.name=="base64") | .executable' "$report/$name-build.jsonl")
    mv -- "$bin" "$tmp/$name"
    printf '%s_binary_bytes=%s\n' "$name" "$(stat -f '%z' "$tmp/$name")" >> "$report/provenance.txt"
    "$tmp/$name" --list "$filter" > "$report/$name-list.txt"
    test "$(grep -c ': benchmark$' "$report/$name-list.txt")" = 2
}
build_variant stock "$stock"
build_variant trial "$trial"
cmp "$report/stock-list.txt" "$report/trial-list.txt"
git show "$head:$source" > "$source"

run_period() {
    local period=$1 name=$2 data="$report/$1-$2/NEON"
    mkdir -p "$data"
    printf '::group::NEON Base64 period %s %s\n' "$period" "$name"
    CRITERION_HOME="$data" "$tmp/$name" --bench "$filter" --noplot \
        --warm-up-time 0.5 --measurement-time 0.8 2>&1 | tee "$data/run.log"
    printf '::endgroup::\n'
}
# Alternate the starting side across three short blocks. Keep the original
# Criterion sample count and workload, but bring adjacent controls closer.
period=0
for order in 'stock trial trial stock' 'trial stock stock trial' 'stock trial trial stock'; do
    for name in $order; do
        period=$((period + 1))
        printf -v label '%02d' "$period"
        run_period "$label" "$name"
    done
done

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.github/criterion python3 - "$report" <<'PY' | tee -a "$GITHUB_STEP_SUMMARY"
import csv
import sys
from pathlib import Path
from statistics import median

from summarize import BASE64_CASE, measurements

root = Path(sys.argv[1])
key = ("test-derived", "base64/test-derived/NEON/lengths-0-to-257/encode")
order = ("stock", "trial", "trial", "stock")
periods = tuple(f"{i:02d}-{side}" for i, side in enumerate(
    order + ("trial", "stock", "stock", "trial") + order, 1
))
s = []
for period in periods:
    results = measurements(root / period / "NEON", BASE64_CASE)
    if results.keys() != {key} or results[key].keys() != {"Fairway", "Highway"}:
        raise SystemExit("Expected exactly one original Fairway/Highway encoding case per period.")
    s.append((period, results[key]["Fairway"], results[key]["Highway"]))

print("## Original NEON Base64 drift retest")
print("Same runner and pinned Highway fixture; three blocks alternate A–B–B–A and B–A–A–B.")
print("Original 0–257 encode workload, 100 samples per arm, shorter warm-up and measurement windows.")
print("\n| Period | Fairway (µs) | Highway (µs) |")
print("| --- | ---: | ---: |")
with (root / "periods.csv").open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(("period", "fairway_mean_ns", "fairway_lower95_ns", "fairway_upper95_ns",
                     "highway_mean_ns", "highway_lower95_ns", "highway_upper95_ns"))
    for period, f, h in s:
        writer.writerow((period, *f, *h))
        print(f"| {period} | {f[0]/1000:.3f} | {h[0]/1000:.3f} |")

adjusted_changes = []
raw_changes = []
with (root / "contrasts.csv").open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(("stock_period", "trial_period", "raw_ratio", "highway_control_ratio",
                     "adjusted_ratio", "highway_intervals_disjoint"))
    for i in range(0, len(s), 2):
        first, second = s[i:i + 2]
        stock, trial = (first, second) if first[0].endswith("stock") else (second, first)
        pf, ph = stock[1:]
        cf, ch = trial[1:]
        raw, drift = cf[0] / pf[0], ch[0] / ph[0]
        adjusted = raw / drift
        raw_changes.append(raw)
        adjusted_changes.append(adjusted)
        disjoint = ph[2] < ch[1] or ch[2] < ph[1]
        writer.writerow((stock[0], trial[0], raw, drift, adjusted, disjoint))
        print(f"\n{stock[0]} → {trial[0]}: Fairway {raw-1:+.1%}; Highway {drift-1:+.1%}; "
              f"adjusted {adjusted-1:+.1%}.")
print(f"\nMedian raw {median(raw_changes)-1:+.1%}; median adjusted {median(adjusted_changes)-1:+.1%}; "
      f"adjusted range {min(adjusted_changes)-1:+.1%} to {max(adjusted_changes)-1:+.1%}.")
PY
