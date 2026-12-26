![Fairway](assets/fairway-logo.svg)

Stable Rust Port of Google’s [Highway](https://github.com/google/highway) with [fearless-simd](https://github.com/linebender/fearless_simd).

## Build from a fresh checkout

```sh
git submodule update --init upstream/fearless_simd
bash patches/apply-fearless-simd.sh
cargo test --locked
```

Fairway and Fairytile forbid unsafe code. The internal [fairway-simd](crates/fairway-simd/src/lib.rs)
crate wraps platform instructions behind safe interfaces. The remaining
[upstream proposals](patches/README.md) apply to fearless_simd 1.4.0.
For Highway comparison benchmarks, also run
`git submodule update --init upstream/highway`.

## Highway benchmarks

The **Full Criterion sweep** runs every stock bench target without case
filters. Each shard gets its own runner; fixtures build in parallel, then the
timed workloads run serially. The artifacts contain per-bench logs and
`times.csv` with paired means in ns (negative elapsed deltas favor Fairway).
These short runs screen for regressions. Use the longer CI measurements and
interleaved comparisons before accepting a change.

To reproduce a shard after the setup above, install CMake and Ninja, then run
`bash .github/criterion/sweep.sh AVX2 core`. Use `AVX2` on Linux x64,
`NEON` on Apple Silicon, or `AVX3_SPR` on Sapphire Rapids. The same seven
shards run on all three: `core`, `math`, `examples`, `cuckoo`, `image`, `btree`
(requires Abseil) and `sort`. The NEON math adapter provides exp and log.

## SIMD changes

- Keep algorithm code generic over SIMD tokens. Gate only target-specific
  APIs or instructions, not portable operations. Keep the scalar path.
- Compare Fairway and Highway on the same runner, input and ISA. Inspect
  individual workloads as well as the median. Retest outliers with an
  interleaved baseline; report unresolved slowdowns rather than hiding them
  in an aggregate.
- Land a measured improvement with its regression test, or drop the trial.
  Squash temporary A/B harnesses before merging. When updating fearless_simd,
  remove extensions that the release can express directly.
