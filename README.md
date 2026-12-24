![Fairway](assets/fairway-logo.svg)

Stable Safe Rust Port of Google’s [Highway](https://github.com/google/highway) with [fearless-simd](https://github.com/linebender/fearless_simd).

## Build from a fresh checkout

```sh
git submodule update --init upstream/fearless_simd
bash patches/apply-fearless-simd.sh
cargo test --locked
```

Fairway uses [local extensions](patches/README.md) to fearless_simd 1.4.0.
For Highway comparison benchmarks, also run
`git submodule update --init upstream/highway`.
