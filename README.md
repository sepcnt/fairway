![Fairway](assets/fairway-logo.svg)

Fairway brings algorithms from [Google Highway](https://github.com/google/highway)
to stable Rust. Sort a slice, select a rank, or query a packed map without
choosing a vector width. The Rust implementation uses
[fearless_simd](https://crates.io/crates/fearless_simd) for SIMD dispatch.
Highway itself is only used for benchmarks and compatibility tests.

[API guide](crates/fairway/GUIDE.md) · [Allocators](crates/fairway/GUIDE.md#choosing-an-allocator) · [Benchmarks](#benchmarks) · [Building](#building)

## Quick start

Use Rust **1.100 or later**. Until publication, add the crate from this repository:

```toml
[dependencies]
fairway = { git = "https://github.com/sepcnt/fairway", branch = "ci" }
```

```rust
use fairway::prelude::*;

let mut scores = vec![8u32, 3, 5, 3, 9];
let (below, median, above) = scores.simd_select_nth_unstable(2);
assert_eq!((below.len(), *median, above.len()), (2, 5, 2));

scores.simd_sort_unstable();
scores.simd_dedup();
assert_eq!(scores, [3, 5, 8, 9]);
```

The `simd_` prefix keeps ordinary slice methods available. The selected rank
borrows the input, just like `slice::select_nth_unstable`; neither side is
necessarily sorted. To sort records, `simd_sort_by_cached_key` evaluates each
key at most once and preserves ties.

## Rust interfaces

| Task | Start here | Contract |
| --- | --- | --- |
| [Sorting and selection](crates/fairway/GUIDE.md#rust-api) | `simd_sort`, `simd_select_nth_unstable`, `simd_argsort` | Ascending by default. NaNs last in either direction; signed zeros tie. |
| [Filtering](crates/fairway/GUIDE.md#filtering-without-changing-the-input) | `simd_retain_mut`, `simd_extend_filtered` | Closures run once per item, in order. |
| [Reductions](crates/fairway/GUIDE.md#numeric-reductions) | `simd_sum`, `simd_dot` | Integers wrap. Dot products stop at the shorter slice. |
| [Ordered collections](crates/fairway/GUIDE.md#packed-trees) | `fairway::collections::{BTreeMap, BTreeSet}` | Packed keys are decoded by value: `&map` yields `(K, &V)`. |
| [Membership](crates/fairway/GUIDE.md#cuckoo-tables) | `Table::contains`, `contains_all`, `missing_mask` | Borrow keys or query a slice. Fingerprint tables can report false positives. |
| [Images](crates/fairway/GUIDE.md#image-rows) | `Image::rows_mut`, `Image3::to_rgb24` | Logical rows exclude alignment padding. |
| [Codecs](crates/fairway/GUIDE.md#iguana-blocks) | `iguana::decompress_into`, `base64::decode_into` | Return a borrow of the written prefix. |
| [Parallel sorting](crates/fairway/GUIDE.md#parallel-sorting) | `sort::Ips4o::new(4)` | Reuse the sorter across slices. |

### Allocators

`SimdVec` works on `Vec<T, A>` for any [`std::alloc::Allocator`](https://doc.rust-lang.org/std/alloc/trait.Allocator.html).
Pass an allocator explicitly for owned results, or reuse a caller-owned slice.

```rust
use fairway::{collections::BTreeMap, prelude::*, sort::Ips4o};
use std::alloc::System;

let mut samples = [2u16, 3, 5, 8].simd_filter_to_vec_in(|x| x % 2 == 0, System);
samples.simd_retain(|&x| x > 2);
assert_eq!(samples, [8]);

let mut counts = BTreeMap::new_in(System);
*counts.entry(42u32).or_insert(0u64) += 1;

let sorter = Ips4o::new_in(4, System).unwrap();
let mut ids = [8u64, 3, 5];
sorter.sort_unstable(&mut ids);
assert_eq!(ids, [3, 5, 8]);
```

Packed trees use the chosen allocator for nodes and iterator paths. Cuckoo
tables use it for matching scratch and resident slots. IPS4o and Iguana
use it for parallel buffers. Thread pools manage their own allocations.
See the [allocation table](crates/fairway/GUIDE.md#choosing-an-allocator)
for the full scope.

## Benchmarks

![Median time saved against Highway on NEON, CI AVX2 and Intel AVX2 and AVX3 SPR](assets/highway-comparison.svg)

Each dot is the median of `100 × (1 − Fairway time / Highway time)` across
paired cases in one suite. Bars span the middle 50%. **Positive means less
time in Fairway**. A suite median is not the speedup of a whole application.

[GitHub Actions sweep](https://github.com/sepcnt/fairway/actions/runs/53308109970)
uses Apple Silicon for NEON. The CI AVX2 column combines x86 shards;
see each report’s `cpu.txt` for its host. The two Intel columns use a Xeon Gold
6530 with AVX2 and AVX-512 (Highway's `AVX3_SPR`) respectively.
Each pair uses the same input, host and ISA. IPS4o one- and four-worker
timings are reported separately in the `ips4o-<ISA>` artifacts.

**IPS4o on random `u64` keys.** Each cell shows the median time in ms with
one worker → four workers, on the same machine. These runs do not use a Highway baseline.

| Elements | NEON | AVX2 · CI | AVX2 · Intel | AVX3 SPR |
| ---: | ---: | ---: | ---: | ---: |
| 262,144 | 4.333 → 2.055 | 1.968 → 0.767 | 4.218 → 1.311 | 2.648 → 0.915 |
| 4,194,304 | 89.460 → 31.927 | 44.813 → 16.631 | 88.324 → 23.537 | 63.900 → 18.004 |

## Building

The default workspace members are Rust libraries. A plain checkout is enough:

```sh
cargo test --locked
cargo doc --locked --no-deps --open
cargo fmt --all -- --check
cargo clippy --workspace --locked --all-targets -- -D warnings
```

The default `half` feature enables half-precision operations. Disable it with
`default-features = false`. Dispatch supports x86 AVX2 and AVX-512, AArch64
NEON, WebAssembly SIMD128 and scalar implementations. The public `fairway`
crate forbids unsafe code; target-specific intrinsics live in `fairway-simd`.

To reproduce a paired benchmark, also install CMake, Ninja, a C++ compiler
and Python 3. From a Bash shell on an AVX2 Linux host:

```sh
git submodule update --init upstream/highway
bash .github/criterion/sweep.sh AVX2 examples
```

The [full workflow](.github/workflows/bench.yml) lists all seven suites.
The [chart generator](.github/criterion/chart.py) reads their `times.csv`
reports. See [Fairytile](crates/fairytile/README.md) for kernel scheduling.

## License

[Apache-2.0 or BSD-3-Clause](LICENSE). The `fairway-simd` crate is licensed
under Apache-2.0 or [MIT](crates/fairway-simd/LICENSE-MIT).
