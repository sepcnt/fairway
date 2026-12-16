#!/usr/bin/env bash
set -euo pipefail
[[ $(uname -s)-$(uname -m) == Darwin-arm64 ]]

baseline=601570e4b46567c774abc61abe780cf5b60de600
candidate=$(git rev-parse HEAD)
git merge-base --is-ancestor "$baseline" "$candidate"
source=crates/fairway/src/algo/copy.rs
git diff --quiet HEAD -- "$source"
if git diff --quiet "$baseline" "$candidate" -- "$source"; then
    echo "No CopyIf candidate to compare." >&2
    exit 1
fi
trap 'git show "$candidate:$source" > "$source"' EXIT

report=$RUNNER_TEMP/neon-copyif-ab
binaries=$RUNNER_TEMP/neon-copyif-bin
mkdir -p "$report" "$binaries"
export FAIRWAY_BENCH_ISA=NEON
export FAIRWAY_BENCH_FIXTURE="$RUNNER_TEMP/highway/libfairway_algo_fixture.dylib"
sha=$(shasum -a 256 "$FAIRWAY_BENCH_FIXTURE")
printf 'baseline=%s\ncandidate=%s\nfixture=%s\n' "$baseline" "$candidate" "$sha" > "$report/provenance.txt"
printf 'machine=%s\n' "$(sysctl -n machdep.cpu.brand_string)" >> "$report/provenance.txt"

build() {
    local side=$1 bin
    cargo +stable bench --locked -p fairway-bench-algo --bench algo --no-run --message-format=json \
        > "$report/$side-build.jsonl"
    bin=$(jq -er 'select(.executable and .target.name == "algo") | .executable' "$report/$side-build.jsonl")
    test -x "$bin"
    install -m 0755 "$bin" "$binaries/$side"
    printf '%s_binary_bytes=%s\n' "$side" "$(wc -c < "$bin" | tr -d '[:space:]')" >> "$report/provenance.txt"
}

git show "$baseline:$source" > "$source"
build baseline
git show "$candidate:$source" > "$source"
build candidate

filter='^algo/copy-if/10000/NEON/(i16|i32)/random-density/(0|20|50|100)/(Fairway|Highway)$'
for side in baseline candidate; do
    export CRITERION_HOME="$report/$side/NEON"
    mkdir -p "$CRITERION_HOME"
    "$binaries/$side" "$filter" --list > "$CRITERION_HOME/list"
    test "$(grep -c ': benchmark$' "$CRITERION_HOME/list")" = 16
    "$binaries/$side" --bench "$filter" --noplot 2>&1 | tee "$CRITERION_HOME/run.log"
done

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.github/criterion python3 - "$report" <<'PY' | tee -a "$GITHUB_STEP_SUMMARY"
import csv
import sys
from pathlib import Path
from summarize import measurements

report = Path(sys.argv[1])
a, b = (measurements(report / side / "NEON") for side in ("baseline", "candidate"))
if a.keys() != b.keys() or len(a) != 8:
    raise SystemExit("The same eight original workloads must be present on both sides.")

print("## macOS ARM64 · Original NEON CopyIf A/B")
print("Only CopyIf source changed between the two binaries. Both use the same pinned fixture on this runner.")
print("\n| Workload | Fairway baseline → candidate | Fairway change | Relative to Highway |")
print("| --- | ---: | ---: | ---: |")
with (report / "ab.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(("workload", "fairway_baseline_ns", "fairway_candidate_ns",
                     "highway_baseline_ns", "highway_candidate_ns",
                     "fairway_ratio", "normalized_ratio"))
    for kind, key in sorted(a):
        fa, ha = (a[kind, key][impl][0] for impl in ("Fairway", "Highway"))
        fb, hb = (b[kind, key][impl][0] for impl in ("Fairway", "Highway"))
        raw = fb / fa
        norm = (fb / hb) / (fa / ha)
        writer.writerow((key, fa, fb, ha, hb, raw, norm))
        label = key.removeprefix("algo/copy-if/10000/NEON/")
        print(f"| {label} | {fa / 1e6:.3f} → {fb / 1e6:.3f} ms | {raw - 1:+.1%} | {norm - 1:+.1%} |")
PY
