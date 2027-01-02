#!/usr/bin/env bash
set -euo pipefail

before=${1-}
changed() {
    [[ ! $before =~ ^[0-9a-f]{40}$ ]] || ! git cat-file -e "$before^{commit}" 2>/dev/null ||
        ! git diff --quiet "$before" HEAD -- "$@"
}

sort_inputs=(
    crates/fairway/src/sort crates/fairytile benches/sort benches/highway/sort-shim
    benches/highway/CMakeLists.txt benches/highway/sort.cc benches/highway/input.cc
    benches/highway/warm.cc upstream/highway Cargo.toml Cargo.lock crates/fairway-simd
)
small=false large=false micro=false
if changed "${sort_inputs[@]}"; then small=true; fi
if changed crates/fairway/src/sort/mod.rs crates/fairway/src/sort/order.rs \
        crates/fairway/src/sort/vqsort crates/fairway/src/sort/sorting_networks.rs \
        crates/fairway/src/sort/traits/lane64.rs crates/fairway/src/sort/traits/mod.rs crates/fairytile \
        benches/sort benches/highway/sort-shim benches/highway/stock-single.cc \
        benches/highway/CMakeLists.txt benches/highway/input.cc upstream/highway Cargo.toml Cargo.lock crates/fairway-simd; then
    large=true
fi
if changed .github/criterion/run-sort-neon.sh benches/highway/micro.cc "${sort_inputs[@]}"; then
    micro=true
fi
if ! "$small" && ! "$large" && ! "$micro"; then
    echo 'NEON sort inputs unchanged.'
    exit 0
fi
[[ $(uname -s)-$(uname -m) == Darwin-arm64 ]]

export CCACHE_BASEDIR="$GITHUB_WORKSPACE"
export FAIRWAY_BENCH_ISA=NEON FAIRWAY_SORT_LANE=stock
export FAIRWAY_SORT_FIXTURE="$RUNNER_TEMP/highway/libfairway_highway.dylib"
report="$RUNNER_TEMP/sort"
mkdir -p "$report"
cmake --build "$RUNNER_TEMP/highway" --target fairway_highway --parallel
cargo +stable bench --locked -p fairway-bench-sort --bench sort --no-run --message-format=json \
    > "$report/build.jsonl"
bin=$(jq -er 'select(.executable and .target.name == "sort") | .executable' "$report/build.jsonl")

run_cases() {
    local output=$1 suite=$2 expected=$3 filter=$4
    shift 4
    export CRITERION_HOME="$output/NEON"
    mkdir -p "$CRITERION_HOME"
    "$bin" --list "$filter" > "$CRITERION_HOME/list"
    test "$(grep -c ': benchmark$' "$CRITERION_HOME/list")" = "$expected"
    "$bin" --bench "$filter" --noplot "$@" 2>&1 | tee "$CRITERION_HOME/run.log"
    python3 .github/criterion/summarize.py "$output" 'macOS ARM64' "$suite" >> "$GITHUB_STEP_SUMMARY"
}

if "$small"; then
    run_cases "$report" Sort 6 \
        '^Original-NEON/(Fairway|Highway)/sort/direct/(i32/desc/uniform32|i64/asc/uniform8|f32/asc/uniform32)/1000000$'
fi
if "$large"; then
    # One 100M-key single-worker group is much longer than the other workloads.
    run_cases "$report/large" LargeSort 2 \
        '^Original-NEON/(Fairway|Highway)/sort/parallel/i64/asc/uniform32/100000000/1$' --sample-size 10
fi
if "$micro"; then
    run_cases "$report/micro" SortMicro 6 \
        '^Original-NEON/(Fairway|Highway)/sort/(base/f32/asc/uniform32|partition/(f32|i32)/desc/uniform8)$'
fi
