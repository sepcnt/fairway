#!/usr/bin/env bash
set -euo pipefail

family=$1
before=${2-}
production=("crates/fairway/src/math/$family" "crates/fairway/src/math/$family.rs")
case "$family" in
    exp)
        title=MathExp
        filter='^math-exp-simd/NEON/(Exp|FastExp)/(f32x4|f64x2)/(Fairway|Highway)$'
        expected=8
        shim=(benches/highway/algo-shim/src/math_exp.rs)
        ;;
    log)
        title=MathLog
        filter='^math-log-simd/NEON/(Log|Log1p|FastLog|FastLog1p)/(f32x4|f64x2)/(Fairway|Highway)$'
        expected=16
        shim=(benches/highway/algo-shim/src/math_log.rs benches/highway/algo-shim/src/math_log_packet.rs)
        ;;
    hyper)
        title=MathHyper
        filter='^math-hyper-simd/NEON/(Tanh|FastTanh)/(f32x4|f64x2)/(Fairway|Highway)$'
        expected=8
        shim=(benches/highway/algo-shim/src/math_hyper.rs benches/highway/algo-shim/src/math_hyper_packet.rs)
        ;;
    tan)
        title=MathTan
        filter='^math-tan-simd/NEON/(Tan|FastTan)/(f32x4|f64x2)/(Fairway|Highway)$'
        expected=8
        shim=(benches/highway/algo-shim/src/math_tan.rs benches/highway/algo-shim/src/math_tan_packet.rs)
        production=(crates/fairway/src/math/trig)
        ;;
    atan)
        title=MathAtan
        filter='^math-atan-simd/NEON/(Atan|FastAtan|FastAtanPositive|Atan2|FastAtan2)/(f32x4|f64x2)/(Fairway|Highway)$'
        expected=20
        shim=(benches/highway/algo-shim/src/math_atan.rs benches/highway/algo-shim/src/math_atan_native.rs benches/highway/algo-shim/src/math_atan_packet.rs)
        production=(crates/fairway/src/math/trig/atan.rs crates/fairway/src/math/trig/atan_packet.rs)
        ;;
    *) echo "Unknown NEON math family: $family" >&2; exit 2 ;;
esac

if [[ $before =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "$before^{commit}" 2>/dev/null &&
    git diff --quiet "$before" HEAD -- .github/criterion/run-math-neon.sh \
        benches/algo/benches/math.rs "benches/highway/math-$family-fixture.cc" \
        "benches/highway/original-math-$family.cc" "${shim[@]}" benches/highway/CMakeLists.txt \
        "${production[@]}" upstream/fearless_simd upstream/highway; then
    echo "NEON $title inputs unchanged."
    exit 0
fi
[[ $(uname -s)-$(uname -m) == Darwin-arm64 ]]

report="$RUNNER_TEMP/math-$family"
export CCACHE_BASEDIR="$GITHUB_WORKSPACE"
export FAIRWAY_BENCH_ISA=NEON FAIRWAY_MATH_VARIANT="$family-native"
export FAIRWAY_BENCH_FIXTURE="$RUNNER_TEMP/highway/libfairway_math_${family}_fixture.dylib"
export CRITERION_HOME="$report/NEON"
mkdir -p "$CRITERION_HOME"

cargo +stable build --locked --release -p fairway-highway-algo-shim
cmake -S benches/highway -B "$RUNNER_TEMP/highway" \
    -DFAIRWAY_ORIGINAL_ALGO_LIB="$CARGO_TARGET_DIR/release/libfairway_highway_algo_shim.a"
cmake --build "$RUNNER_TEMP/highway" --target "upstream_math_${family}_on_fairway" "fairway_math_${family}_fixture" --parallel
"$RUNNER_TEMP/highway/upstream_math_${family}_on_fairway" NEON 2>&1 | tee "$report/accuracy.log"

cargo +stable bench --locked -p fairway-bench-algo --bench math --no-run --message-format=json \
    > "$report/build.jsonl"
bin=$(jq -er 'select(.executable and .target.name == "math") | .executable' "$report/build.jsonl")
"$bin" --list "$filter" > "$CRITERION_HOME/list"
test "$(grep -c ': benchmark$' "$CRITERION_HOME/list")" = "$expected"
"$bin" --bench "$filter" --noplot 2>&1 | tee "$CRITERION_HOME/run.log"
python3 .github/criterion/summarize.py "$report" 'macOS ARM64' "$title" >> "$GITHUB_STEP_SUMMARY"
