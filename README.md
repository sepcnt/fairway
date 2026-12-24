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
