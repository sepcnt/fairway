#!/usr/bin/env bash
set -euo pipefail

before=${1-}
if [[ $before =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "$before^{commit}" 2>/dev/null &&
    git diff --quiet "$before" HEAD -- .github/criterion/run-sort-neon.sh \
        crates/fairway/src/sort crates/fairytile benches/sort benches/highway/sort-shim \
        benches/highway/CMakeLists.txt benches/highway/sort.cc benches/highway/input.cc \
        benches/highway/warm.cc upstream/fearless_simd upstream/highway patches; then
    echo 'NEON sort inputs unchanged.'
    exit
fi
[[ $(uname -s)-$(uname -m) == Darwin-arm64 ]]

export CCACHE_BASEDIR="$GITHUB_WORKSPACE"
export FAIRWAY_BENCH_ISA=NEON FAIRWAY_SORT_LANE=stock
export FAIRWAY_SORT_FIXTURE="$RUNNER_TEMP/highway/libfairway_highway.dylib"
report="$RUNNER_TEMP/sort"
export CRITERION_HOME="$report/NEON"
mkdir -p "$CRITERION_HOME"
cmake --build "$RUNNER_TEMP/highway" --target fairway_highway --parallel
cargo +stable bench --locked -p fairway-bench-sort --bench sort --no-run --message-format=json \
    > "$report/build.jsonl"
bin=$(jq -er 'select(.executable and .target.name == "sort") | .executable' "$report/build.jsonl")
filter='^Original-NEON/(Fairway|Highway)/sort/direct/(i32/desc/uniform32|i64/asc/uniform8|f32/asc/uniform32)/1000000$'
"$bin" --list "$filter" > "$CRITERION_HOME/list"
test "$(grep -c ': benchmark$' "$CRITERION_HOME/list")" = 6
"$bin" --bench "$filter" --noplot 2>&1 | tee "$CRITERION_HOME/run.log"
python3 .github/criterion/summarize.py "$report" 'macOS ARM64' Sort >> "$GITHUB_STEP_SUMMARY"

# The original 100M-key single-worker stock benchmark is much longer.
# Reuse this executable, but do not sample it for changes confined to 32-bit Sort.
if [[ $before =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "$before^{commit}" 2>/dev/null &&
    git diff --quiet "$before" HEAD -- .github/criterion/run-sort-neon.sh \
        crates/fairway/src/sort/mod.rs crates/fairway/src/sort/vqsort \
        crates/fairway/src/sort/traits/lane64.rs crates/fairway/src/sort/traits/mod.rs crates/fairytile \
        benches/sort benches/highway/sort-shim benches/highway/stock-single.cc \
        benches/highway/CMakeLists.txt benches/highway/input.cc upstream/highway upstream/fearless_simd; then
    echo 'NEON 100M single-worker stock inputs unchanged.'
    exit 0
fi
large="$report/large"
export CRITERION_HOME="$large/NEON"
mkdir -p "$CRITERION_HOME"
filter='^Original-NEON/(Fairway|Highway)/sort/parallel/i64/asc/uniform32/100000000/1$'
"$bin" --list "$filter" > "$CRITERION_HOME/list"
test "$(grep -c ': benchmark$' "$CRITERION_HOME/list")" = 2
"$bin" --bench "$filter" --noplot --sample-size 10 2>&1 | tee "$CRITERION_HOME/run.log"
python3 .github/criterion/summarize.py "$large" 'macOS ARM64, one worker' LargeSort >> "$GITHUB_STEP_SUMMARY"
