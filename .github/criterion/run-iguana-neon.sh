#!/usr/bin/env bash
set -euo pipefail

before=${1-}
if [[ $before =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "$before^{commit}" 2>/dev/null &&
    git diff --quiet "$before" HEAD -- .github/criterion/run-iguana-neon.sh \
        crates/fairway/src/iguana \
        benches/algo/benches/iguana.rs benches/algo/benches/support/mod.rs \
        benches/highway/CMakeLists.txt benches/highway/iguana-fixture.cc \
        benches/highway/original-iguana-ans-model.cc benches/highway/algo-shim/src/lib.rs \
        upstream/fearless_simd upstream/highway; then
    echo 'NEON Iguana inputs unchanged.'
    exit 0
fi
[[ $(uname -s)-$(uname -m) == Darwin-arm64 ]]

report="$RUNNER_TEMP/iguana"
export CCACHE_BASEDIR="$GITHUB_WORKSPACE"
export FAIRWAY_BENCH_ISA=NEON
export FAIRWAY_BENCH_FIXTURE="$RUNNER_TEMP/highway/libfairway_iguana_fixture.dylib"
export CRITERION_HOME="$report/NEON"
mkdir -p "$CRITERION_HOME"
cargo +stable build --locked --release -p fairway-highway-algo-shim
cmake -S benches/highway -B "$RUNNER_TEMP/highway" \
    -DFAIRWAY_ORIGINAL_ALGO_LIB="$CARGO_TARGET_DIR/release/libfairway_highway_algo_shim.a"
cmake --build "$RUNNER_TEMP/highway" --target upstream_iguana_ans_model_on_fairway fairway_iguana_fixture --parallel
(
    "$RUNNER_TEMP/highway/upstream_iguana_ans_model_on_fairway" NEON fairway-encode
    "$RUNNER_TEMP/highway/upstream_iguana_ans_model_on_fairway" NEON fairway-decode
) 2>&1 | tee "$report/accuracy.log"

cargo +stable bench --locked -p fairway-bench-algo --bench iguana --no-run --message-format=json \
    > "$report/build.jsonl"
bin=$(jq -er 'select(.executable and .target.name == "iguana") | .executable' "$report/build.jsonl")
printf 'cpu=%s\nbench_bytes=%s\nfixture_bytes=%s\n' "$(sysctl -n machdep.cpu.brand_string)" \
    "$(stat -f '%z' "$bin")" "$(stat -f '%z' "$FAIRWAY_BENCH_FIXTURE")" > "$report/provenance.txt"
filter='^iguana/dickens/NEON/'
(
    cd upstream/highway
    "$bin" --list "$filter" > "$CRITERION_HOME/list"
    test "$(grep -c ': benchmark$' "$CRITERION_HOME/list")" = 14
    "$bin" --bench "$filter" --noplot
) 2>&1 | tee "$CRITERION_HOME/run.log"
python3 .github/criterion/summarize.py "$report" 'macOS ARM64' Iguana >> "$GITHUB_STEP_SUMMARY"
