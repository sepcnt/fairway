#!/usr/bin/env bash
set -euo pipefail

baseline=${1:?expected the stock Unique commit}
candidate=$(git rev-parse HEAD)
git merge-base --is-ancestor "$baseline" "$candidate"
source=crates/fairway/src/algo/unique.rs
git diff --quiet HEAD -- "$source"
if git diff --quiet "$baseline" "$candidate" -- "$source"; then
    echo "No Unique backend change to compare." >&2
    exit 1
fi
[[ $(uname -s)-$(uname -m) == Darwin-arm64 ]]

report="$RUNNER_TEMP/neon-unique-ab"
candidate_data="$RUNNER_TEMP/criterion/NEON"
export FAIRWAY_BENCH_ISA=NEON
export FAIRWAY_BENCH_FIXTURE="$RUNNER_TEMP/highway/libfairway_algo_fixture.dylib"
export CRITERION_HOME="$report/baseline/NEON"
test -d "$candidate_data"
mkdir -p "$CRITERION_HOME"
printf 'baseline=%s\ncandidate=%s\nmodel=%s\n' "$baseline" "$candidate" \
    "$(sysctl -n machdep.cpu.brand_string)" > "$report/provenance.txt"
candidate_bin=$(sed -nE 's/^ +Running benches\/algo\.rs \((.*)\)$/\1/p' "$candidate_data/run.log")
if [[ -f $candidate_bin ]]; then
    printf 'candidate_binary_bytes=%s\n' "$(stat -f '%z' "$candidate_bin")" >> "$report/provenance.txt"
fi

trap 'git show "$candidate:$source" > "$source"' EXIT
git show "$baseline:$source" > "$source"
cargo +stable bench --locked -p fairway-bench-algo --bench algo --no-run --message-format=json \
    > "$report/baseline-build.jsonl"
bin=$(jq -er 'select(.executable and .target.name == "algo") | .executable' "$report/baseline-build.jsonl")
test -x "$bin"
printf 'baseline_binary_bytes=%s\n' "$(stat -f '%z' "$bin")" >> "$report/provenance.txt"
filter='^algo/unique/10000/NEON/i16/(random-runs|fixed-runs)/'
"$bin" --list "$filter" > "$CRITERION_HOME/list"
test "$(grep -c ': benchmark$' "$CRITERION_HOME/list")" = 26
"$bin" --bench "$filter" --noplot 2>&1 | tee "$CRITERION_HOME/run.log"

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.github/criterion python3 - "$report" "$candidate_data" <<'PY' | tee -a "$GITHUB_STEP_SUMMARY"
import csv
import sys
from pathlib import Path
from statistics import median

from summarize import measurements

report, candidate = map(Path, sys.argv[1:])
base = measurements(report / "baseline" / "NEON")
new = {
    (op, key): values
    for (op, key), values in measurements(candidate).items()
    if key.startswith("algo/unique/10000/NEON/i16/")
}
if base.keys() != new.keys() or len(base) != 13:
    raise SystemExit("The same 13 original i16 Unique workloads must be present on both sides.")

print("## macOS ARM64 · Original i16 Unique A/B")
print("One runner and the same pinned Highway fixture. The candidate data are from the full NEON run above.")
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
        label = key.removeprefix("algo/unique/10000/NEON/i16/")
        print(f"| {label} | {f0[0] / 1e6:.3f} → {f1[0] / 1e6:.3f} ms | {relative:.3f}× | {normalized - 1:+.1%} |")
raw, relative, normalized = map(median, zip(*ratios))
print(f"\nMedian Fairway change {raw - 1:+.1%}; candidate {relative:.3f}× Highway; normalized change {normalized - 1:+.1%}.")
PY
