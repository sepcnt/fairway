#!/usr/bin/env bash
set -euo pipefail

before=${1-}
control=${2-}
if [[ $before =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "$before^{commit}" 2>/dev/null &&
    git diff --quiet "$before" HEAD -- .github/criterion/run-lemac-neon.sh \
        crates/fairway/src/hash/lemac.rs crates/fairway/src/hash/lemac \
        benches/algo/benches/lemac.rs benches/algo/benches/support/mod.rs \
        benches/highway/CMakeLists.txt benches/highway/lemac-fixture.cc \
        benches/highway/original-lemac.cc benches/highway/algo-shim/src/lemac.rs \
        upstream/fearless_simd upstream/highway; then
    echo 'NEON LeMac inputs unchanged.'
    exit 0
fi
[[ $(uname -s)-$(uname -m) == Darwin-arm64 ]]

report="$RUNNER_TEMP/lemac"
export CCACHE_BASEDIR="$GITHUB_WORKSPACE"
export FAIRWAY_BENCH_ISA=NEON FAIRWAY_LEMAC_MODE=native
export FAIRWAY_BENCH_FIXTURE="$RUNNER_TEMP/highway/libfairway_lemac_fixture.dylib"
export CRITERION_HOME="$report/NEON"
mkdir -p "$CRITERION_HOME"
cargo +stable build --locked --release -p fairway-highway-algo-shim
cmake -S benches/highway -B "$RUNNER_TEMP/highway" \
    -DFAIRWAY_ORIGINAL_ALGO_LIB="$CARGO_TARGET_DIR/release/libfairway_highway_algo_shim.a"
cmake --build "$RUNNER_TEMP/highway" --target upstream_lemac_on_fairway fairway_lemac_fixture --parallel
"$RUNNER_TEMP/highway/upstream_lemac_on_fairway" NEON 2>&1 | tee "$report/accuracy.log"

if [[ $control =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "$control^{commit}" 2>/dev/null &&
    ! git diff --quiet "$control" HEAD -- crates/fairway/src/hash/lemac.rs; then
    FAIRWAY_NEON_INTERLEAVE=1 bash .github/criterion/compare-neon.sh lemac-x2 "$control"
else
    cargo +stable bench --locked -p fairway-bench-algo --bench lemac --no-run --message-format=json \
        > "$report/build.jsonl"
    bin=$(jq -er 'select(.executable and .target.name == "lemac") | .executable' "$report/build.jsonl")
    printf 'cpu=%s\nbench_bytes=%s\nfixture_bytes=%s\n' "$(sysctl -n machdep.cpu.brand_string)" \
        "$(stat -f '%z' "$bin")" "$(stat -f '%z' "$FAIRWAY_BENCH_FIXTURE")" > "$report/provenance.txt"
    filter='^lemac/native-vs-NEON/(LeMac-x1|LeMac-x2|Fingerprint-x1|Fingerprint-x2)/'
    "$bin" --list "$filter" > "$CRITERION_HOME/list"
    test "$(grep -c ': benchmark$' "$CRITERION_HOME/list")" = 32
    "$bin" --bench "$filter" --noplot 2>&1 | tee "$CRITERION_HOME/run.log"
fi
python3 .github/criterion/summarize.py "$report" 'macOS ARM64' LeMac >> "$GITHUB_STEP_SUMMARY"
