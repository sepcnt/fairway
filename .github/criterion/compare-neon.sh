#!/usr/bin/env bash
set -euo pipefail

scope=${1:?expected unique, unique-halfwords, unique-words, unique-bytes, unique-qwords, base64, base64-decode, byte-compress partition4, sort-leaf32 or exp-f64}
case $scope in
    unique|unique-halfwords|unique-words|unique-bytes|unique-qwords)
        bench=algo
        fixture=algo
        source=crates/fairway/src/algo/unique.rs
        data_dir=criterion
        case $scope in
            unique-words) lane=i32; report_dir=neon-i32-unique-ab ;;
            unique-bytes) lane=u8; report_dir=neon-u8-unique-ab ;;
            unique-qwords) lane=i64; report_dir=neon-i64-unique-ab ;;
            *) lane=i16; report_dir=neon-unique-ab ;;
        esac
        title="$lane Unique"
        prefix="algo/unique/10000/NEON/$lane/"
        filter="^${prefix}(random-runs|fixed-runs)/"
        pairs=13
        ;;
    base64|base64-decode)
        bench=base64
        fixture=base64
        source=crates/fairway/src/base64.rs
        data_dir=base64
        prefix='base64/test-derived/NEON/'
        if [[ $scope == base64-decode ]]; then
            report_dir=neon-base64-decode-ab
            title='Base64 decode'
            filter="^${prefix}(known-vectors|lengths-0-to-257|malformed)/decode/"
            pairs=3
        else
            report_dir=neon-base64-ab
            title='Base64 encode'
            filter="^${prefix}(known-vectors|lengths-0-to-257)/encode/"
            pairs=2
        fi
        ;;
    byte-compress)
        bench=algo
        fixture=algo
        source=patches/fearless-simd-neon-register-byte-compress.patch
        data_dir=criterion
        report_dir=neon-u8-compact-ab
        title='u8 Unique byte compaction'
        prefix='algo/unique/10000/NEON/u8/'
        filter="^${prefix}(random-runs|fixed-runs)/"
        pairs=13
        ;;
    partition4)
        bench=sort
        source=patches/fearless-simd-neon-partition4.patch
        data_dir=sort
        report_dir=neon-sort-partition-ab
        title='million-key single-thread Sort'
        prefix='sort/direct/'
        filter='^Original-NEON/(Fairway|Highway)/sort/direct/(i32/desc/uniform32|i64/asc/uniform8|f32/asc/uniform32)/1000000$'
        pairs=3
        ;;
    sort-leaf32)
        bench=sort
        source=crates/fairway/src/sort/traits/lane32.rs
        data_dir=sort
        report_dir=neon-sort-leaf32-ab
        title='four-lane Sort leaf'
        prefix='sort/'
        filter='^Original-NEON/(Fairway|Highway)/sort/(base/f32/asc/uniform32|direct/(f32/asc/uniform32|i32/desc/uniform32)/1000000)$'
        pairs=3
        ;;
    sort-f32-partition)
        bench=sort
        source=crates/fairway/src/sort/traits/lane32.rs
        data_dir=sort/micro
        report_dir=neon-sort-f32-partition-ab
        title='raw f32 Sort partition'
        prefix='sort/partition/'
        filter='^Original-NEON/(Fairway|Highway)/sort/partition/f32/desc/uniform8$'
        pairs=1
        ;;
    log-fast)
        bench=math
        fixture=math_log
        source=crates/fairway/src/math/log/packet.rs
        data_dir=math-log
        report_dir=neon-fast-log-ab
        title='FastLog'
        prefix='math-log-simd/NEON/'
        filter='^math-log-simd/NEON/FastLog/(f32x4|f64x2)/(Fairway|Highway)$'
        pairs=2
        ;;
    log1p-f32)
        bench=math
        fixture=math_log
        source=crates/fairway/src/math/log/packet.rs
        data_dir=math-log
        report_dir=neon-log1p-f32-ab
        title='ordinary f32 Log1p'
        prefix='math-log-simd/NEON/'
        filter='^math-log-simd/NEON/Log1p/f32x4/(Fairway|Highway)$'
        pairs=1
        ;;
    exp-f64)
        bench=math
        fixture=math_exp
        source=crates/fairway/src/math/exp/packet.rs
        data_dir=math-exp
        report_dir=neon-exp-f64-ab
        title='ordinary f64 Exp'
        prefix='math-exp-simd/NEON/'
        filter='^math-exp-simd/NEON/Exp/f64x2/(Fairway|Highway)$'
        pairs=1
        ;;
    *) echo "Unknown NEON comparison: $1" >&2; exit 1 ;;
esac
baseline=${2-}
candidate=$(git rev-parse HEAD)
if [[ ! $baseline =~ ^[0-9a-f]{40}$ ]] || ! git cat-file -e "$baseline^{commit}" 2>/dev/null; then
    baseline=$(git rev-parse HEAD^)
fi
git merge-base --is-ancestor "$baseline" "$candidate"
sources=("$source")
if [[ $scope == sort-leaf32 ]]; then
    sources+=(crates/fairway/src/sort/sorting_networks.rs)
elif [[ $scope == sort-f32-partition ]]; then
    sources+=(crates/fairway/src/sort/vqsort/partition.rs)
fi
git diff --quiet HEAD -- "${sources[@]}"
if git diff --quiet "$baseline" "$candidate" -- "${sources[@]}"; then
    echo "No $title backend change to compare."
    exit 0
fi
[[ $(uname -s)-$(uname -m) == Darwin-arm64 ]]

interleave=false
focus=
case $scope in
    unique-halfwords) focus=10 ;;
    unique-qwords) focus=50 ;;
esac
if [[ ${FAIRWAY_NEON_INTERLEAVE-} == 1 && ( -n $focus || $scope == unique-words || $scope == base64 ) ]]; then
    interleave=true
fi
report="$RUNNER_TEMP/$report_dir"
candidate_data="$RUNNER_TEMP/$data_dir/NEON"
if [[ -n $focus && $interleave == true ]]; then
    candidate_data="$report/candidate/NEON"
fi
export FAIRWAY_BENCH_ISA=NEON
if [[ $bench == sort ]]; then
    package=fairway-bench-sort
    export FAIRWAY_SORT_LANE=stock
    export FAIRWAY_SORT_FIXTURE="$RUNNER_TEMP/highway/libfairway_highway.dylib"
else
    package=fairway-bench-algo
    export FAIRWAY_BENCH_FIXTURE="$RUNNER_TEMP/highway/libfairway_${fixture}_fixture.dylib"
fi
if [[ $bench == math ]]; then
    export FAIRWAY_MATH_VARIANT="${fixture#math_}-native"
fi
export CRITERION_HOME="$report/baseline/NEON"
if "$interleave"; then
    mkdir -p "$candidate_data"
else
    test -d "$candidate_data"
fi
mkdir -p "$CRITERION_HOME"
printf 'baseline=%s\ncandidate=%s\nmodel=%s\n' "$baseline" "$candidate" \
    "$(sysctl -n machdep.cpu.brand_string)" > "$report/provenance.txt"
if "$interleave"; then
    cargo +stable bench --locked -p "$package" --bench "$bench" --no-run --message-format=json \
        > "$report/candidate-build.jsonl"
    candidate_bin=$(jq -er --arg bench "$bench" 'select(.executable and .target.name == $bench) | .executable' \
        "$report/candidate-build.jsonl")
else
    candidate_bin=$(sed -nE "s/^ +Running benches\\/${bench}\\.rs \\((.*)\\)$/\\1/p" "$candidate_data/run.log")
    if [[ $bench == sort || $bench == math ]]; then
        candidate_bin=$(jq -er --arg bench "$bench" 'select(.executable and .target.name == $bench) | .executable' \
            "$RUNNER_TEMP/${data_dir%%/*}/build.jsonl")
    fi
fi
if [[ -f $candidate_bin ]]; then
    printf 'candidate_binary_bytes=%s\n' "$(stat -f '%z' "$candidate_bin")" >> "$report/provenance.txt"
fi
if [[ $bench == math ]]; then
    printf 'candidate_fixture_bytes=%s\n' "$(stat -f '%z' "$FAIRWAY_BENCH_FIXTURE")" >> "$report/provenance.txt"
fi

if [[ $scope == byte-compress || $scope == partition4 ]]; then
    upstream=upstream/fearless_simd
    patch="$PWD/$source"
    git -C "$upstream" apply -R -- "$patch"
    stock_patch=false
    restore_patch() {
        if "$stock_patch"; then
            git show "$baseline:$source" | git -C "$upstream" apply -R -
        fi
        git -C "$upstream" apply -- "$patch"
    }
    trap restore_patch EXIT
    if git cat-file -e "$baseline:$source" 2>/dev/null; then
        git show "$baseline:$source" | git -C "$upstream" apply -
        stock_patch=true
    fi
else
    install_sources() {
        local revision=$1 path
        for path in "${sources[@]}"; do
            git show "$revision:$path" > "$path"
        done
    }
    if "$interleave"; then
        tmp_bin=$(mktemp -d "$RUNNER_TEMP/fairway-neon.XXXXXX")
        restore_interleave() {
            install_sources "$candidate"
            if [[ -f $tmp_bin/candidate ]]; then
                mv -f -- "$tmp_bin/candidate" "$candidate_bin"
            fi
            rm -f -- "$tmp_bin/stock"
            rmdir -- "$tmp_bin"
        }
        trap restore_interleave EXIT
        # Keep the built candidate without copying it or compiling it twice.
        mv -- "$candidate_bin" "$tmp_bin/candidate"
    else
        trap 'install_sources "$candidate"' EXIT
    fi
    install_sources "$baseline"
fi
if [[ $bench == math ]]; then
    export CCACHE_BASEDIR="$GITHUB_WORKSPACE"
    # Only the native dylib implementation changes; reuse the same Criterion executable.
    cargo +stable build --locked --release -p fairway-highway-algo-shim
    cmake --build "$RUNNER_TEMP/highway" --target "fairway_${fixture}_fixture" --parallel
    bin=$candidate_bin
    printf 'baseline_fixture_bytes=%s\n' "$(stat -f '%z' "$FAIRWAY_BENCH_FIXTURE")" >> "$report/provenance.txt"
else
    cargo +stable bench --locked -p "$package" --bench "$bench" --no-run --message-format=json \
        > "$report/baseline-build.jsonl"
    bin=$(jq -er --arg bench "$bench" 'select(.executable and .target.name == $bench) | .executable' "$report/baseline-build.jsonl")
fi
test -x "$bin"
printf 'baseline_binary_bytes=%s\n' "$(stat -f '%z' "$bin")" >> "$report/provenance.txt"
"$bin" --list "$filter" > "$CRITERION_HOME/list"
test "$(grep -c ': benchmark$' "$CRITERION_HOME/list")" = "$((2 * pairs))"
if "$interleave"; then
    mv -- "$bin" "$tmp_bin/stock"
    install_sources "$candidate"
    "$tmp_bin/candidate" --list "$filter" > "$candidate_data/compared-list"
    cmp "$candidate_data/compared-list" "$CRITERION_HOME/list"
    baseline_data="$CRITERION_HOME"
    : > "$baseline_data/run.log"
    : > "$candidate_data/run.log"
    measure_case() {
        local side=$1 destination=$2 workload=$3 engine=$4 label=${5-$1}
        mkdir -p "$destination"
        printf '::group::NEON %s %s %s\n' "$title" "$label" "$workload"
        CRITERION_HOME="$destination" "$tmp_bin/$side" --bench \
            "^${workload}/${engine}$" --noplot 2>&1 | tee -a "$destination/run.log"
        printf '::endgroup::\n'
    }
    case_index=0
    while IFS= read -r workload; do
        if [[ -n $focus ]]; then
            # Always measure the reference from stock, without running a
            # Fairway workload first in either Highway process.
            measure_case stock "$report/highway-before/NEON" "$workload" Highway highway-before
            if (( case_index % 2 == 0 )); then
                measure_case candidate "$candidate_data" "$workload" Fairway
                measure_case stock "$baseline_data" "$workload" Fairway
            else
                measure_case stock "$baseline_data" "$workload" Fairway
                measure_case candidate "$candidate_data" "$workload" Fairway
            fi
            if [[ $workload == */random-runs/"$focus" ]]; then
                # Keep fresh data for each reversed pair rather than
                # overwriting the original criterion registration.
                measure_case candidate "$report/repeat-1/candidate/NEON" "$workload" Fairway repeat-1-candidate
                measure_case stock "$report/repeat-1/stock/NEON" "$workload" Fairway repeat-1-stock
                measure_case stock "$report/repeat-2/stock/NEON" "$workload" Fairway repeat-2-stock
                measure_case candidate "$report/repeat-2/candidate/NEON" "$workload" Fairway repeat-2-candidate
            fi
            measure_case stock "$report/highway-after/NEON" "$workload" Highway highway-after
        elif (( case_index % 2 == 0 )); then
            measure_case candidate "$candidate_data" "$workload" '(Fairway|Highway)'
            measure_case stock "$baseline_data" "$workload" '(Fairway|Highway)'
        else
            measure_case stock "$baseline_data" "$workload" '(Fairway|Highway)'
            measure_case candidate "$candidate_data" "$workload" '(Fairway|Highway)'
        fi
        case_index=$((case_index + 1))
    done < <(sed -nE 's@/(Fairway|Highway): benchmark$@@p' "$baseline_data/list" | awk '!seen[$0]++')
    test "$case_index" = "$pairs"
    if [[ -z $focus ]]; then
        printf '::group::Remaining original NEON Criterion cases\n'
        if [[ $scope == base64 ]]; then
            remaining='^base64/test-derived/NEON/(known-vectors|lengths-0-to-257|malformed)/decode/'
        else
            remaining='^algo/(copy-if/10000/NEON/|unique/10000/NEON/(u8|i16|i64)/)'
        fi
        CRITERION_HOME="$candidate_data" "$tmp_bin/candidate" --bench "$remaining" --noplot 2>&1 |
            tee -a "$candidate_data/run.log"
        printf '::endgroup::\n'
    fi
else
    "$bin" --bench "$filter" --noplot 2>&1 | tee "$CRITERION_HOME/run.log"
fi

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.github/criterion python3 - "$report" "$candidate_data" "$bench" "$title" "$prefix" "$pairs" "$scope" "$interleave" "$focus" <<'PY' | tee -a "$GITHUB_STEP_SUMMARY"
import csv
import sys
from pathlib import Path
from statistics import median

from summarize import BASE64_CASE, CASE, MATH_EXP_CASE, MATH_LOG_CASE, SORT_CASE, measurements

report, candidate = map(Path, sys.argv[1:3])
bench, title, prefix, pairs, scope, interleave, focus = sys.argv[3:]
math_pattern = MATH_LOG_CASE if scope in ("log-fast", "log1p-f32") else MATH_EXP_CASE
pattern = {"algo": CASE, "base64": BASE64_CASE, "math": math_pattern, "sort": SORT_CASE}[bench]
unit, scale = {"math": ("ns", 1), "base64": ("µs", 1e3)}.get(bench, ("ms", 1e6))
base = measurements(report / "baseline" / "NEON", pattern)
roots = [candidate]
if scope == "sort-leaf32":
    roots.append(candidate.parent / "micro" / "NEON")
new = {}
for root in roots:
    for key, values in measurements(root, pattern).items():
        if key in base:
            if key in new:
                raise SystemExit(f"Duplicate candidate workload: {key}")
            new[key] = values
if base.keys() != new.keys() or len(base) != int(pairs):
    raise SystemExit(f"The same {pairs} original {title} workloads must be present on both sides.")

if focus and interleave == "true":
    h0 = measurements(report / "highway-before" / "NEON", pattern)
    h1 = measurements(report / "highway-after" / "NEON", pattern)
    if not (base.keys() == h0.keys() == h1.keys() == new.keys()):
        raise SystemExit(f"Missing an original {title} observation.")
    print(f"## macOS ARM64 · Original {title} A/B")
    print("Fairway A/B is interleaved. Both Highway measurements come from one unchanged executable.")
    print("\n| Workload | Fairway stock → candidate | Raw change | Highway before → after |")
    print("| --- | ---: | ---: | ---: |")
    raw_changes = []
    focus_raw = None
    with (report / "paired.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("workload",)
                        + tuple(f"{run}_{point}_ns"
                                for run in ("stock", "candidate", "highway_before", "highway_after")
                                for point in ("mean", "lower95", "upper95"))
                        + ("raw_ratio", "candidate_over_highway", "highway_drift"))
        for op, key in sorted(base):
            stock = base[op, key]["Fairway"]
            candidate_values = new[op, key]["Fairway"]
            before = h0[op, key]["Highway"]
            after = h1[op, key]["Highway"]
            raw = candidate_values[0] / stock[0]
            raw_changes.append(raw)
            if key.endswith(f"/random-runs/{focus}"):
                focus_raw = raw
            relative = candidate_values[0] / ((before[0] * after[0]) ** 0.5)
            writer.writerow((key, *stock, *candidate_values, *before, *after, raw, relative,
                             after[0] / before[0]))
            print(f"| {key.removeprefix(prefix)} | {stock[0]/scale:.3f} → {candidate_values[0]/scale:.3f} ms | "
                  f"{raw-1:+.1%} | {before[0]/scale:.3f} → {after[0]/scale:.3f} ms |")
    print(f"\nMedian raw Fairway change {median(raw_changes)-1:+.1%}.")
    repeats = []
    for attempt in ("repeat-1", "repeat-2"):
        stock = measurements(report / attempt / "stock" / "NEON", pattern)
        candidate_repeat = measurements(report / attempt / "candidate" / "NEON", pattern)
        case_key = next(iter(stock))
        baseline = stock[case_key]["Fairway"]
        candidate_values = candidate_repeat[case_key]["Fairway"]
        raw = candidate_values[0] / baseline[0]
        repeats.append(raw)
        print(f"\n{attempt}: random-runs/{focus} {baseline[0]/scale:.3f} → "
              f"{candidate_values[0]/scale:.3f} ms ({raw-1:+.1%}).")
    print(f"\nMedian random-runs/{focus} across three paired observations "
          f"{median([*repeats, focus_raw])-1:+.1%}.")
    raise SystemExit(0)

print(f"## macOS ARM64 · Original {title} A/B")
if interleave == "true":
    print("On one runner, each original workload alternates stock/candidate order against the same pinned Highway fixture.")
else:
    print("One runner and the same pinned Highway fixture. Candidate data are reused from the NEON run above.")
print("\n| Workload | Fairway stock → candidate | Candidate Fairway/Highway | Highway-adjusted change |")
print("| --- | ---: | ---: | ---: |")
ratios = []
with (report / "paired.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(
        ("workload",)
        + tuple(f"{side}_{engine}_{value}_ns"
                for side in ("stock", "candidate")
                for engine in ("fairway", "highway")
                for value in ("mean", "lower95", "upper95"))
        + ("raw_ratio", "candidate_over_highway", "normalized_ratio")
    )
    for op, key in sorted(base):
        f0, h0 = (base[op, key][engine] for engine in ("Fairway", "Highway"))
        f1, h1 = (new[op, key][engine] for engine in ("Fairway", "Highway"))
        raw = f1[0] / f0[0]
        relative = f1[0] / h1[0]
        normalized = relative / (f0[0] / h0[0])
        ratios.append((raw, relative, normalized))
        writer.writerow((key, *f0, *h0, *f1, *h1, raw, relative, normalized))
        label = key.removeprefix(prefix)
        print(f"| {label} | {f0[0] / scale:.3f} → {f1[0] / scale:.3f} {unit} | {relative:.3f}× | {normalized - 1:+.1%} |")
raw, relative, normalized = map(median, zip(*ratios))
print(f"\nMedian Fairway change {raw - 1:+.1%}; candidate {relative:.3f}× Highway; normalized change {normalized - 1:+.1%}.")
PY
