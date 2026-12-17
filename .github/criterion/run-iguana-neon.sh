#!/usr/bin/env bash
set -euo pipefail

before=${1-}
candidate=$(git rev-parse HEAD)
compile_only=false
probe=$(git show -s --format='%(trailers:key=Iguana-Compile-Only,valueonly)' "$candidate")
# A marked build-only change must leave the implementation and workloads
# byte-for-byte identical. Exercise the actual compiler and fixture, not timing.
if [[ $probe =~ ^[0-9a-f]{40}$ ]] && git merge-base --is-ancestor "$probe" "$candidate" &&
    git diff --quiet "$probe" "$candidate" -- Cargo.toml crates benches upstream patches \
        ':(exclude)benches/highway/algo-shim/Cargo.toml'; then
    compile_only=true
fi
if [[ $before == --compile-only ]]; then
    echo "$compile_only"
    exit 0
fi
verified=$(git show -s --format='%(trailers:key=Iguana-Verified,valueonly)' "$candidate")
# A performance-only revert can reuse the recorded original result if the
# complete implementation, workload and dependencies match that ancestor.
if [[ $verified =~ ^[0-9a-f]{40}$ ]] && git merge-base --is-ancestor "$verified" "$candidate" &&
    git diff --quiet "$verified" "$candidate" -- Cargo.toml Cargo.lock crates benches upstream; then
    echo "Restored Iguana input tree; reusing original Criterion from $verified."
    exit 0
fi
ab=false
if [[ $before =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "$before^{commit}" 2>/dev/null; then
    if git diff --quiet "$before" HEAD -- .github/criterion/run-iguana-neon.sh \
        crates/fairway/src/iguana \
        benches/algo/benches/iguana.rs benches/algo/benches/support/mod.rs \
        benches/highway/CMakeLists.txt benches/highway/iguana-fixture.cc \
        benches/highway/original-iguana-ans-model.cc benches/highway/original-iguana-decode.cc \
        benches/highway/algo-shim/Cargo.toml benches/highway/algo-shim/src/lib.rs \
        upstream/fearless_simd upstream/highway; then
        echo 'NEON Iguana inputs unchanged.'
        exit 0
    fi
    source=$(git diff --name-only "$before" HEAD -- Cargo.toml Cargo.lock crates upstream benches)
    case "$source" in
        crates/fairway/src/iguana/encode.rs|crates/fairway/src/iguana/ans.rs) ab=true ;;
    esac
fi
[[ $(uname -s)-$(uname -m) == Darwin-arm64 ]]

report="$RUNNER_TEMP/iguana"
data="$report/NEON"
upstream="$PWD/upstream/highway"
export CCACHE_BASEDIR="$GITHUB_WORKSPACE"
export FAIRWAY_BENCH_ISA=NEON
fixture="$RUNNER_TEMP/highway/libfairway_iguana_fixture.dylib"
shim="$CARGO_TARGET_DIR/release/libfairway_highway_algo_shim.a"
mkdir -p "$data"
# Request both release targets in one Cargo graph. The standalone benchmark
# uses the same source/IDs as the public fairway-bench-algo entry.
printf 'start_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$report/compile.txt"
cargo +stable build --locked --release -p fairway-highway-algo-shim --lib --bench iguana-ci \
    --features iguana-ci --message-format=json > "$report/build.jsonl"
printf 'end_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$report/compile.txt"
jq -s '[.[] | select(.reason=="compiler-artifact" and .target.name=="fairway") |
    {features,fresh}]' "$report/build.jsonl" > "$report/fairway-builds.json"
bin=$(jq -er 'select(.executable and .target.name == "iguana-ci") | .executable' "$report/build.jsonl")
test -s "$shim"
cmake -S benches/highway -B "$RUNNER_TEMP/highway" -DFAIRWAY_ORIGINAL_ALGO_LIB="$shim"
cmake --build "$RUNNER_TEMP/highway" \
    --target upstream_iguana_ans_model_on_fairway upstream_iguana_decode_on_fairway fairway_iguana_fixture --parallel
(
    "$RUNNER_TEMP/highway/upstream_iguana_ans_model_on_fairway" NEON fairway-encode
    "$RUNNER_TEMP/highway/upstream_iguana_ans_model_on_fairway" NEON fairway-decode
    "$RUNNER_TEMP/highway/upstream_iguana_decode_on_fairway" NEON fairway-encode
    echo 'Original NEON ANS and block encoder checks passed.'
) 2>&1 | tee "$report/accuracy.log"

printf 'cpu=%s\nbench_bytes=%s\nfixture_bytes=%s\ncandidate=%s\n' "$(sysctl -n machdep.cpu.brand_string)" \
    "$(stat -f '%z' "$bin")" "$(stat -f '%z' "$fixture")" "$candidate" > "$report/provenance.txt"
prefix='iguana/dickens/NEON'
(
    cd "$upstream"
    FAIRWAY_BENCH_FIXTURE="$fixture" CRITERION_HOME="$data" "$bin" --list "^$prefix/" > "$data/list"
)
test "$(grep -c ': benchmark$' "$data/list")" = 14
if "$compile_only"; then
    {
        echo '## Original NEON Iguana build reuse'
        echo 'The original correctness checks passed and all 14 Criterion arms registered. No performance sampling was run.'
        printf 'Fairway target artifacts: %s\n' "$(jq 'length' "$report/fairway-builds.json")"
        printf 'Fairway target rebuilt: %s\n' "$(jq '[.[] | select(.fresh == false)] | length' "$report/fairway-builds.json")"
    } | tee -a "$GITHUB_STEP_SUMMARY"
    exit 0
fi

measure() {
    local label=$1 dylib=$2 dest=$3 filter=$4
    printf '::group::NEON Iguana %s %s\n' "$label" "$filter"
    (
        cd "$upstream"
        FAIRWAY_BENCH_FIXTURE="$dylib" CRITERION_HOME="$dest" "$bin" --bench "$filter" --noplot
    ) 2>&1 | tee -a "$dest/run.log"
    printf '::endgroup::\n'
}

if "$ab"; then
    scratch=$(mktemp -d "$RUNNER_TEMP/iguana-ab.XXXXXX")
    stock="$scratch/NEON"
    stock_fixture="$scratch/stock.dylib"
    candidate_fixture="$scratch/candidate.dylib"
    candidate_shim="$scratch/candidate.a"
    mkdir "$stock"
    restore_candidate() {
        git show "$candidate:$source" > "$source"
        if [[ -f $candidate_fixture ]]; then mv -f "$candidate_fixture" "$fixture"; fi
        if [[ -f $candidate_shim ]]; then mv -f "$candidate_shim" "$shim"; fi
    }
    trap restore_candidate EXIT
    mv "$fixture" "$candidate_fixture"
    mv "$shim" "$candidate_shim"
    git show "$before:$source" > "$source"
    cargo +stable build --locked --release -p fairway-highway-algo-shim
    cmake --build "$RUNNER_TEMP/highway" --target fairway_iguana_fixture --parallel
    mv "$fixture" "$stock_fixture"
    restore_candidate
    trap - EXIT
    printf 'stock_encoder=%s\ncompared_source=%s\nstock_fixture_bytes=%s\n' \
        "$before" "$source" "$(stat -f '%z' "$stock_fixture")" \
        >> "$report/provenance.txt"

    for placement in {1..5}; do
        filter="^$prefix/encode/$placement/(Fairway|Highway)$"
        if (( placement % 2 )); then
            measure candidate "$fixture" "$data" "$filter"
            measure stock "$stock_fixture" "$stock" "$filter"
        else
            measure stock "$stock_fixture" "$stock" "$filter"
            measure candidate "$fixture" "$data" "$filter"
        fi
    done
    measure candidate "$fixture" "$data" "^$prefix/decode-"
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.github/criterion python3 - "$report" "$stock" <<'PY' | tee -a "$GITHUB_STEP_SUMMARY"
import csv
import sys
from pathlib import Path
from statistics import median

from summarize import IGUANA_CASE, measurements

report, stock_root = map(Path, sys.argv[1:])
stock = measurements(stock_root, IGUANA_CASE)
candidate = measurements(report / "NEON", IGUANA_CASE)
keys = sorted(key for key in candidate if "/encode/" in key[1])
if len(keys) != 5 or set(keys) != stock.keys():
    raise SystemExit("Expected the same five original Dickens encoder placements on both sides.")
print("## NEON Iguana encoder A/B")
print("One runner, same Dickens workload, alternating stock/candidate order.")
print("\n| Placement | Fairway stock → candidate (ms) | Candidate / Highway | Highway-adjusted |")
print("| --- | ---: | ---: | ---: |")
ratios = []
with (report / "encode-ab.csv").open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(("criterion_id",) + tuple(
        f"{side}_{engine}_{stat}_ns"
        for side in ("stock", "candidate")
        for engine in ("fairway", "highway")
        for stat in ("mean", "lower95", "upper95")
    ) + ("raw_ratio", "candidate_over_highway", "normalized_ratio"))
    for key in keys:
        f0, h0 = (stock[key][engine] for engine in ("Fairway", "Highway"))
        f1, h1 = (candidate[key][engine] for engine in ("Fairway", "Highway"))
        raw = f1[0] / f0[0]
        relative = f1[0] / h1[0]
        normalized = relative / (f0[0] / h0[0])
        ratios.append((raw, normalized))
        writer.writerow((key[1], *f0, *h0, *f1, *h1, raw, relative, normalized))
        print(f"| {key[1].split('/')[-1]} | {f0[0]/1e6:.3f} → {f1[0]/1e6:.3f} | "
              f"{relative:.3f}× | {normalized-1:+.1%} |")
raw, normalized = map(median, zip(*ratios))
print(f"\nMedian raw change {raw-1:+.1%}; Highway-adjusted {normalized-1:+.1%}.")
PY
    python3 .github/criterion/summarize.py "$report" 'macOS ARM64' Iguana >> "$GITHUB_STEP_SUMMARY"
    mkdir "$report/stock"
    mv "$stock" "$report/stock/NEON"
    rm -f "$stock_fixture"
    rmdir "$scratch"
else
    measure native "$fixture" "$data" "^$prefix/"
    python3 .github/criterion/summarize.py "$report" 'macOS ARM64' Iguana >> "$GITHUB_STEP_SUMMARY"
fi
