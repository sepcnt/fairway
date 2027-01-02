#!/usr/bin/env bash
# Each shard owns a runner. Parallelize compilation, never the timed cases.
set -eo pipefail
isa=${1:?expected NEON, AVX2 or AVX3_SPR}
suite=${2:?expected a benchmark shard}
export FAIRWAY_BENCH_ISA=$isa
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$PWD/target"}
out=${RUNNER_TEMP:-"$PWD/target"}/bench-$isa-$suite
build=$out/build
report=$out/report
mkdir -p "$report"
if [[ $(uname) == Darwin ]]; then
    sysctl -n machdep.cpu.brand_string
else
    awk -F': ' '/^model name/ { print $2; exit }' /proc/cpuinfo
fi | tee "$report/cpu.txt"
: >"$report/times.csv"
features=()
cmake_args=()
case $isa in
    NEON) arch="-mcpu=apple-m1" ;;
    AVX2) arch="-march=haswell -maes -mpclmul"; features=(--features internal-force-avx2) ;;
    AVX3_SPR) arch="-march=sapphirerapids -DHWY_DISABLED_TARGETS=0" ;;
    *) echo "unknown ISA: $isa" >&2; exit 2 ;;
esac

fixtures=()
package=algo
case $suite in
    core)
        # Highway's stock Iguana reader uses the Bazel runfiles layout.
        export TEST_SRCDIR=$out
        ln -sfn "$PWD/upstream/highway" "$TEST_SRCDIR/_main"
        cases=(algo base64 bit-pack integer-hash lemac iguana) ;;
    math)
        families=(exp log)
        if [[ $isa != NEON ]]; then families+=(atan hyper tan); fi
        cases=()
        for family in "${families[@]}"; do cases+=("math-$family"); done ;;
    examples) cases=(mixed-tutorial stream-triad sum-tutorial tutorial unrolled-dot) ;;
    cuckoo) cases=(cuckoo) ;;
    image)
        package=image
        cases=(image)
        fixtures=(fairway_distribution_fixture fairway_life_fixture fairway_mandelbrot_fixture fairway_sum_hex_fixture) ;;
    btree)
        package=btree
        cases=(btree)
        cmake_args+=(-DFAIRWAY_BUILD_ORIGINAL_BTREE_BASELINE=ON) ;;
    sort)
        package=sort
        cases=(sort)
        fixtures=(fairway_highway) ;;
    *) echo "unknown shard: $suite" >&2; exit 2 ;;
esac
if [[ ${#fixtures[@]} == 0 ]]; then
    for name in "${cases[@]}"; do fixtures+=("fairway_${name//-/_}_fixture"); done
fi
if [[ $package == algo || $package == image ]]; then
    shim=$CARGO_TARGET_DIR/release/libfairway_highway_algo_shim.a
    cargo +stable build --locked --release -p fairway-highway-algo-shim "${features[@]}"
    cmake_args+=("-DFAIRWAY_ORIGINAL_ALGO_LIB=$shim" "-DFAIRWAY_ORIGINAL_CUCKOO_LIB=$shim")
fi
# The image driver calls the already selected shim through its DSO.
if [[ $package == image ]]; then features=(); fi
cmake -S benches/highway -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    "-DHIGHWAY_SOURCE=$PWD/upstream/highway" "-DCMAKE_CXX_FLAGS=$arch -DHWY_COMPILE_ONLY_STATIC" "${cmake_args[@]}"
cmake --build "$build" --parallel "${JOBS:-3}" --target "${fixtures[@]}"

export FAIRWAY_BENCH_FIXTURE=$build FAIRWAY_BENCH_FIXTURES=$build
export FAIRWAY_LEMAC_MODE=native FAIRWAY_INTEGER_HASH_MODE=simd FAIRWAY_CUCKOO_NATIVE=1
ext=so
if [[ $(uname) == Darwin ]]; then ext=dylib; fi
case $suite in
    btree) export FAIRWAY_BENCH_FIXTURE=$build/libfairway_btree_fixture.$ext ;;
    sort) export FAIRWAY_SORT_FIXTURE=$build/libfairway_highway.$ext ;;
esac

results=$(mktemp -d "$out/criterion.XXXXXXXX")
for name in "${cases[@]}"; do
    bench=$name
    if [[ $suite == math ]]; then
        export FAIRWAY_MATH_VARIANT=${name#math-}-native
        bench=math
    fi
    export CRITERION_HOME=$results/$name
    run=(cargo +stable bench --locked -p "fairway-bench-$package" --bench "$bench"
         "${features[@]}" -- --noplot --nresamples 2000)
    timing=(--sample-size 10 --warm-up-time 0.03 --measurement-time 0.1)
    case $name in
        sort)
            # Run each cold engine in a fresh process, before the warm matrix.
            for engine in Fairway Highway; do
                "${run[@]}" "/$engine/sort/cold/" "${timing[@]}" 2>&1 | tee "$report/cold-$engine.log"
            done
            # Normal calibration keeps first-time setup out of the short batches.
            "${run[@]}" '/sort/(direct|argsort|stable-argsort|base|partition)/' \
                --sample-size 10 --warm-up-time 0.005 --measurement-time 0.02 2>&1 | tee "$report/sort.log"
            # One 100M-key stock iteration takes seconds.
            "${run[@]}" '/sort/parallel/' --quick --measurement-time 0.03 2>&1 | tee "$report/parallel.log"
            ;;
        iguana|cuckoo|image)
            "${run[@]}" --quick --measurement-time 0.1 2>&1 | tee "$report/$name.log"
            ;;
        *)
            "${run[@]}" "${timing[@]}" 2>&1 | tee "$report/$name.log"
            ;;
    esac
    python3 - "$name" "$report/times.csv" <<'PY'
import csv
import json
import os
import sys
from pathlib import Path

name, output = sys.argv[1:]
pairs = {}
for path in Path(os.environ['CRITERION_HOME']).glob('**/new/estimates.json'):
    parts = json.loads(path.with_name('benchmark.json').read_text())['full_id'].split('/')
    # Sort and BTree put the engine before the workload, others at the end.
    engine = next(p for p in parts if p in ('Fairway', 'Highway'))
    parts.remove(engine)
    key = '/'.join(parts)
    pairs.setdefault(key, {})[engine] = json.loads(path.read_text())['mean']['point_estimate']
if not pairs:
    sys.exit(f'{name}: Criterion produced no timings')
with open(output, 'a', newline='') as f:
    writer = csv.writer(f)
    if f.tell() == 0:
        writer.writerow(['suite', 'case', 'fairway_ns', 'highway_ns', 'elapsed_delta_pct'])
    for key, pair in sorted(pairs.items()):
        fw, hw = pair['Fairway'], pair['Highway']
        writer.writerow([name, key, fw, hw, round(100 * (fw / hw - 1), 3)])
print(f'{name}: {len(pairs)} paired cases')
PY
done
