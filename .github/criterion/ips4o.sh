#!/usr/bin/env bash
# Native scaling measurements, kept out of the paired Highway CSV.
set -eo pipefail
isa=${1:?expected NEON, AVX2 or AVX3_SPR}
features=()
if [[ $isa == AVX2 ]]; then features=(--features internal-force-avx2); fi
out=${RUNNER_TEMP:-"$PWD/target"}/ips4o-$isa
mkdir -p "$out"
export CRITERION_HOME
CRITERION_HOME=$(mktemp -d "$out/criterion.XXXXXXXX")
cargo +stable bench --locked -p fairway-bench-sort --bench ips4o "${features[@]}" -- \
    --noplot --nresamples 2000 --sample-size 10 --warm-up-time 0.2 --measurement-time 1 \
    2>&1 | tee "$out/ips4o.log"
python3 - "$isa" <<'PY' | tee "$out/scaling.md"
import json
import os
import sys
from pathlib import Path

times = {}
for path in Path(os.environ['CRITERION_HOME']).glob('**/new/estimates.json'):
    _, key, variant, n = json.loads(path.with_name('benchmark.json').read_text())['full_id'].split('/')
    times.setdefault((key, int(n)), {})[variant] = json.loads(path.read_text())['median']['point_estimate'] / 1e6

print(f'### {sys.argv[1]} · IPS4o, full-width random keys (median ms)\n')
print('| Key | Elements | VQSort | IPS4o ×1 | IPS4o ×4 | ×1 / ×4 |')
print('|---|---:|---:|---:|---:|---:|')
for (key, n), row in sorted(times.items()):
    one, four = row['ips4o-1'], row['ips4o-4']
    print(f"| {key} | {n:,} | {row['vqsort']:.3f} | {one:.3f} | {four:.3f} | {one/four:.2f}× |")
PY
if [[ -n $GITHUB_STEP_SUMMARY ]]; then cat "$out/scaling.md" >> "$GITHUB_STEP_SUMMARY"; fi
