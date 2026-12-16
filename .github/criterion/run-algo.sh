#!/usr/bin/env bash
set -euo pipefail

suite=${1:?expected NEON, AVX2 or native-avx3}
host=$(uname -s)-$(uname -m)
report=$RUNNER_TEMP/criterion
mkdir -p "$report"
# End with only the named fixture; Cargo builds one benchmark binary for each
# feature set. These are the original workloads and Criterion settings.
cargo_args=(+stable bench --locked -p fairway-bench-algo --bench algo)
case "$suite:$host" in
    NEON:Darwin-arm64)
        export FAIRWAY_BENCH_FIXTURE="$RUNNER_TEMP/highway/libfairway_algo_fixture.dylib"
        ;;
    AVX2:Linux-x86_64)
        export FAIRWAY_BENCH_FIXTURE="$RUNNER_TEMP/highway/libfairway_algo_fixture.so"
        cargo_args+=(--features internal-force-avx2)
        ;;
    native-avx3:Linux-x86_64)
        export FAIRWAY_BENCH_FIXTURE="$RUNNER_TEMP/highway/libfairway_algo_fixture.so"
        ;;
    *)
        echo "Unsupported runner for $suite: $host" >&2
        exit 1
        ;;
esac

filter() {
    printf '^algo/(copy-if|unique)/10000/%s/' "$1"
}

run_criterion() {
    export FAIRWAY_BENCH_ISA="$1" CRITERION_HOME="$report/$1"
    mkdir -p "$CRITERION_HOME"
    cargo "${cargo_args[@]}" -- "$(filter "$1")" --noplot 2>&1 | tee "$CRITERION_HOME/run.log"
}

if [[ $suite != native-avx3 ]]; then
    run_criterion "$suite"
    exit
fi

# Every pinned AVX3 tier requires these Linux-visible CPU features. A
# reported absence is decisive; otherwise keep the exact two-engine probe.
if [[ -r /proc/cpuinfo ]]; then
    cpu_flags=$(awk '/^flags[[:space:]]*:/ { sub(/^[^:]*:/, ""); printf "%s ", $0 }' /proc/cpuinfo)
    if [[ -n $cpu_flags ]]; then
        for flag in avx512f avx512bw avx512cd avx512dq avx512vl; do
            if [[ " $cpu_flags " != *" $flag "* ]]; then
                echo "No exact native AVX3 target: runner does not expose $flag." | tee "$report/avx3-skipped.txt"
                exit 0
            fi
        done
    fi
fi

# Both implementations must admit the requested ISA. Do not report the
# AVX2 fallback as AVX3 if the GitHub-hosted CPU lacks native support.
targets=(AVX3_SPR AVX3_ZEN4 AVX3_DL AVX3)
if grep -q AuthenticAMD /proc/cpuinfo; then
    targets=(AVX3_ZEN4 AVX3_DL AVX3 AVX3_SPR)
fi
probes="$report/avx3-probe.log"
for isa in "${targets[@]}"; do
    if FAIRWAY_BENCH_ISA="$isa" cargo "${cargo_args[@]}" -- "$(filter "$isa")" --list > "$report/avx3-probe.tmp" 2>&1; then
        cat "$report/avx3-probe.tmp" >> "$probes"
        grep -q ': benchmark$' "$report/avx3-probe.tmp"
        rm -- "$report/avx3-probe.tmp"
        run_criterion "$isa"
        exit
    fi
    cat "$report/avx3-probe.tmp" >> "$probes"
    if ! grep -Eq '^Error: "(requested Highway ISA does not match Fairway build/host|pinned fixture cannot select the exact Highway ISA)"$' "$report/avx3-probe.tmp"; then
        cat "$report/avx3-probe.tmp" >&2
        exit 1
    fi
done
rm -- "$report/avx3-probe.tmp"
echo "No exact native AVX3 target is available on this runner." | tee "$report/avx3-skipped.txt"
