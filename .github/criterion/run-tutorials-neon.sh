#!/usr/bin/env bash
set -euo pipefail

before=${1-}
if [[ $before =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "$before^{commit}" 2>/dev/null &&
    git diff --quiet "$before" HEAD -- .github/criterion/run-tutorials-neon.sh \
        crates/fairway/src/dot.rs crates/fairway/src/sum.rs \
        crates/fairytile crates/fairytile-macros crates/fairytile-schedule \
        benches/algo/benches/mixed-tutorial.rs benches/algo/benches/sum-tutorial.rs \
        benches/algo/benches/unrolled-dot.rs benches/algo/benches/support/mod.rs \
        benches/highway/algo-shim/Cargo.toml benches/highway/algo-shim/src/tutorial_bench.rs \
        benches/highway/CMakeLists.txt benches/highway/mixed-tutorial-fixture.cc \
        benches/highway/sum-tutorial-fixture.cc benches/highway/unrolled-dot-fixture.cc \
        upstream/fearless_simd upstream/highway patches Cargo.toml Cargo.lock; then
    echo 'NEON dot and sum tutorial inputs unchanged.'
    exit 0
fi
[[ $(uname -s)-$(uname -m) == Darwin-arm64 ]]

report="$RUNNER_TEMP/tutorials-neon"
export CRITERION_HOME="$report/NEON"
export FAIRWAY_BENCH_ISA=NEON CCACHE_BASEDIR="$GITHUB_WORKSPACE"
mkdir -p "$CRITERION_HOME"
cargo +stable build --locked --release -p fairway-highway-algo-shim --lib --features tutorial-ci \
    --bench mixed-tutorial-ci --bench sum-tutorial-ci --bench unrolled-dot-ci \
    --message-format=json > "$report/build.jsonl"
cmake -S benches/highway -B "$RUNNER_TEMP/highway" \
    -DFAIRWAY_ORIGINAL_ALGO_LIB="$CARGO_TARGET_DIR/release/libfairway_highway_algo_shim.a"
cmake --build "$RUNNER_TEMP/highway" --target fairway_mixed_tutorial_fixture \
    fairway_sum_tutorial_fixture fairway_unrolled_dot_fixture --parallel
printf 'cpu=%s\n' "$(sysctl -n machdep.cpu.brand_string)" > "$report/provenance.txt"

run_original_simd() {
    local name=$1 fixture_name=$2 filter=$3 arms=$4
    local bin fixture
    bin=$(jq -er --arg name "$name-ci" \
        'select(.executable and .target.name == $name) | .executable' "$report/build.jsonl")
    fixture="$RUNNER_TEMP/highway/libfairway_${fixture_name}_fixture.dylib"
    printf '%s_bench_bytes=%s\n%s_fixture_bytes=%s\n' "$name" "$(stat -f '%z' "$bin")" \
        "$name" "$(stat -f '%z' "$fixture")" >> "$report/provenance.txt"
    FAIRWAY_BENCH_FIXTURE="$fixture" "$bin" --list "$filter" > "$report/$name-list.txt"
    test "$(grep -c ': benchmark$' "$report/$name-list.txt")" = "$arms"
    printf '::group::Original NEON %s SIMD Criterion\n' "$name"
    FAIRWAY_BENCH_FIXTURE="$fixture" "$bin" --bench "$filter" --noplot 2>&1 | tee "$report/$name.log"
    printf '::endgroup::\n'
}

# The original observed scalar results still validate every SIMD case.
# Measure the native cases only; keep the original work and Criterion settings.
run_original_simd mixed-tutorial mixed_tutorial '^mixed-dot-tutorial/NEON/SIMD/10000025/' 2
run_original_simd sum-tutorial sum_tutorial '^advanced-sum/NEON/(Float|Int32)/SIMD/10000x100000/' 4
run_original_simd unrolled-dot unrolled_dot '^unrolled-dot/NEON/(Float|Double|Int32)/SIMD/10000x100000/' 6
python3 .github/criterion/summarize.py "$report" 'macOS ARM64' TutorialsSimd >> "$GITHUB_STEP_SUMMARY"
