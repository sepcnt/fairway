## Rust API

Import the extension traits for slices, arrays and `Vec`. The `simd_` prefix
keeps standard slice methods available alongside Fairway's methods.

```rust
use fairway::prelude::*;

let mut xs = [9u8, 3, 5, 2];
let (left, nth, right) = xs.simd_select_nth_unstable(2);
assert_eq!((left.len(), *nth, right.len()), (2, 5, 1));

xs.simd_sort_unstable(); // ascending, in place
assert_eq!(xs, [2, 3, 5, 9]);
xs.simd_sort_unstable_in(Order::Descending);
assert_eq!(xs, [9, 5, 3, 2]);
```

- Sorting and selection default to ascending order. Their `_in` variants
  accept an explicit `Order`. Selection returns three
  mutable borrows and panics on an out-of-bounds rank. Use `*nth` to copy
  the selected value. The two sides need not be sorted.
- Use byte slices directly: `u8` and `i8` support sorting, selection,
  stable and unstable argsort, and the IPS4o sorter. Short inputs use
  sorting networks; full sorts of longer slices count byte frequencies
  without widening the input. Signed bytes follow their numeric order.
- Sort offsets and indices directly as `usize` or `isize`. Sorting,
  selection, argsort and parallel IPS4o use the matching 32- or 64-bit
  kernels without copying the keys into a different integer type.
- Float sorting and selection put NaNs last in either direction, preserve
  their payloads and treat signed zeros as ties. Like `[T]::is_sorted`,
  `simd_is_sorted()` uses `PartialOrd`: a pair containing a NaN fails.
- `simd_position(&x)` and `simd_rposition(&x)` return the first or last
  matching index as an `Option<usize>`. Like `simd_contains` and
  `simd_count`, they borrow the needle. For ordered types, `simd_min()`,
  `simd_max()` and the one-pass `simd_min_max()` return `None` on empty slices.

### Stable sorting

Use `simd_sort()` like `slice::sort`, or `simd_sort_in(order)` to choose
the direction. Equal keys keep their input order, even in descending order.
For integers, the stable and unstable methods use the same in-place kernel.
Floating-point and key/value sorts may allocate scratch space.

```rust
use fairway::{prelude::*, sort::K32V32};

let mut rows = [
    K32V32 { key: 2, value: 10 },
    K32V32 { key: 4, value: 20 },
    K32V32 { key: 2, value: 30 },
];
rows.simd_sort_in(Order::Descending);
assert_eq!(rows.map(|r| r.value), [20, 10, 30]);

let mut values = [1.0f64, 0.0, -0.0, -1.0];
values.simd_sort();
assert_eq!(values.map(f64::to_bits), [-1.0f64, 0.0, -0.0, 1.0].map(f64::to_bits));
```

Stable float sorts keep the order of signed zeros and the order of NaN
payloads. This differs from sorting by `total_cmp`, which distinguishes
the two zeros and orders individual NaNs.

### Stable sorting by a cached key

Use `simd_sort_by_cached_key` like `[T]::sort_by_cached_key` on ordinary
records. It computes each key at most once. The records need not implement
`Copy`, `Clone` or `Ord`.

```rust
use fairway::prelude::*;
use std::cmp::Reverse;

let mut jobs = [("lint", 2u32), ("test", 5), ("docs", 2)];
jobs.simd_sort_by_cached_key(|job| Reverse(job.1));
assert_eq!(jobs, [("test", 5), ("lint", 2), ("docs", 2)]);

let mut names = ["kiwi", "pear", "fig"].map(String::from);
names.simd_sort_by_cached_key(String::len);
assert_eq!(names, ["fig", "kiwi", "pear"]);
```

Keys can be integers up to 64 bits (including `usize` and `isize`),
`bool`, `char`, `f32`, `f64`, or `Reverse` of those types. For a runtime
direction use `simd_sort_by_cached_key_in(key, order)`. Ties keep their
input order, including signed zeros and NaNs. NaNs sort last in either
direction. The sort uses linear scratch space for keys and positions;
it moves records only after key extraction succeeds.

### Removing elements in place

```rust
use fairway::prelude::*;

let mut readings = vec![3i32, 3, -1, 4, 4, 3];
readings.simd_dedup();            // [3, -1, 4, 3]
readings.simd_retain(|&x| x > 0);
assert_eq!(readings, [3, 4, 3]);

let mut buf = [1u16, 1, 2, 1];
assert!(buf.simd_has_adjacent_duplicates());
let kept = buf.simd_dedup_prefix();
assert_eq!(kept, [1, 2, 1]);
```

Like `Vec::dedup`, `simd_dedup()` removes consecutive duplicates and updates
the vector's length. It also supports `usize`, `isize`, `f32` and `f64`.
Floating-point comparisons follow `PartialEq`: adjacent NaNs remain distinct,
and a run of positive and negative zeros keeps the first zero's sign.
Use `simd_dedup_prefix()` to borrow the compacted prefix without resizing. The rest
of that slice is unspecified.

`simd_retain` and `simd_retain_mut` accept ordinary Rust closures, visit
each element once in order and preserve the vector's allocation. The latter
passes a mutable reference, so the closure can update values before deciding
which ones to keep.

### Filtering without changing the input

Use `simd_filter_to_vec` for the equivalent of
`iter().copied().filter(keep).collect::<Vec<_>>()`. To reuse an allocation,
use `simd_extend_filtered` on the destination. It appends without clearing
existing entries. Both methods accept `FnMut(&T) -> bool` and visit the
input once in order.

```rust
use fairway::prelude::*;

let samples = [-2i64, 3, 6, 1, 8];
let positives = samples.simd_filter_to_vec(|&v| v > 0);
assert_eq!(positives, [3, 6, 1, 8]);

let mut even = vec![0];
even.simd_extend_filtered(&samples, |&v| v % 2 == 0);
assert_eq!(even, [0, -2, 6, 8]);
```

The owned result reserves room for the entire input. To filter in place
instead, use `simd_retain`. A panic in `simd_extend_filtered` leaves
completed blocks appended.

### Choosing an allocator

The owned APIs below use [`std::alloc::Allocator`](https://doc.rust-lang.org/std/alloc/trait.Allocator.html).
Pass the allocator last, as in `Vec::with_capacity_in`. A reference lets
multiple buffers share an allocator without moving it.

```rust
use fairway::{prelude::*, sort::{self, Ties}, image::Image};
use std::alloc::System;

let input = [7i32, 2, 7, 6];
let mut odd = input.simd_filter_to_vec_in(|x| x % 2 != 0, System);
odd.simd_dedup();
assert_eq!(odd, [7]);

let ix = sort::sorted_indices_in(&input, Order::Ascending, Ties::OriginalOrder, &System);
assert_eq!(ix, [1, 3, 0, 2]);
let mut plane = Image::<u8>::new_in(3, 2, &System).unwrap();
plane[0].fill(127);
assert_eq!(&plane[0], &[127; 3]);
```

| Operation | Where the allocator is used |
| --- | --- |
| `SimdVec` on `Vec<T, A>` | Existing vector, including growth during `simd_extend_filtered` |
| `simd_filter_to_vec_in`, `sort::sorted_indices_in`, `delta::differences_in` | Returned vector |
| `base64::encode_bytes_in`, `base64::decode_in` | Returned bytes; `encode` still returns a standard `String` |
| `Image::new_in`, `Image::with_vector_bytes_in`, `Image3::new_in` | Aligned planes and their padding |
| `image::rgb24_in`, `Image3::to_rgb24_in` | Packed pixel output |
| `iguana::compress_in`, `iguana::decompress_in`, `EncodeWorkspace::new_in` | Serial block output and codec scratch |
| `Table::build_in` | Aligned slots, fingerprint conversion, candidate pairs and scratch for all three placement algorithms |
| `Cuckoo2x2::build_in` | Packed entries, duplicate detection and per-worker placement buffers |
| `BTreeMap::new_in`, `BTreeSet::new_in`, `build_in`, `from_sorted_in` | Branches, leaves, bulk construction, merge buffers and iterator paths |
| `sort::Ips4o::new_in`, `with_leaf_size_in` | Splitters, stripe tails and counters, block permutation and bucket jobs |
| `iguana::Workspace::new_in`, `ParallelEncoder::new_in`, `ParallelDecoder::new_in` | Worker scratch, chunk payloads, descriptors and commands |

```rust
use fairway::{collections::BTreeMap, iguana, sort::Ips4o};
use std::alloc::System;

let alloc = System;
let mut map = BTreeMap::new_in(&alloc);
map.extend([(3u32, 30u64), (1, 10)]);
let mut tail = map.split_off(&3);
assert_eq!(tail[&3], 30);
map.append(&mut tail);

let sorter = Ips4o::new_in(4, &alloc).unwrap();
let mut keys = [4u64, 2, 1];
sorter.sort_unstable(&mut keys);
assert_eq!(keys, [1, 2, 4]);

let mut codec = iguana::Workspace::new_in(4, &alloc).unwrap();
codec.reserve(1 << 20).unwrap();
```

The default is `Global`. Trees clone the allocator for each node. Prefer a
reference for a stateful allocator: the handle is stored alongside the node
pointer. `split_off` clones the tree allocator. After `append`, each map keeps
its own allocator for future inserts; transferred nodes are freed through
their original allocator. Converting to a standard collection allocates the
destination in `Global`.

Mutable ranges and consuming iterators keep a path of pending branches in
the tree allocator. Dropping an iterator early releases its path and any
remaining owned nodes.

`Table::build_in` requires `A: Allocator + Clone`. For `Cuckoo2x2::build_in`
and parallel workspaces the allocator must also be `Send`; IPS4o additionally
requires `Sync`. Pass `&alloc` to share a thread-safe allocator without copying
it. Thread creation and pool bookkeeping still use the global allocator.
Reserving an Iguana workspace lets subsequent calls reuse the codec buffers.

Slice methods work on borrowed storage regardless of its allocator.
Sorting methods such as `simd_sort_in` take an **order**, not an allocator;
use the `_into` methods to reuse output buffers for permutations and codecs.

### Numeric reductions

```rust
use fairway::prelude::*;

let weights = [1.5f64, 2.0, 3.0];
assert_eq!(weights.simd_sum(), 6.5);
assert_eq!(weights.simd_dot(&[2.0, 4.0]), 11.0);
let wide: i32 = [300i16, 500].simd_dot(&[200, 100]);
assert_eq!(wide, 110_000);
```

`simd_sum()` returns the element type. It accepts signed and unsigned
8-, 16-, 32- and 64-bit integers, `usize`, `isize`, `f32` and `f64`.
Like `iter().zip(other)`, `simd_dot(other)` stops at the shorter slice.
It supports `i32`, `f32`, `f64`, `u8` → `u32` and `i16` → `i32`.
With the default `half` feature,
`F16` pairs return `F16`, and both `Bf16` pairs and `f32` × `Bf16` return
`f32`. Empty reductions return zero. Integer results wrap even in debug
builds. Floating-point rounding can differ from a left-to-right sum.

### In-place floating-point math

Use the methods from `SimdFloatSlice` on `[f32]` or `[f64]`. They reuse the
input buffer, dispatch once per call, and handle partial vectors.

```rust
use fairway::prelude::*;

let mut gains = vec![-2.0_f32, 0.0, 1.0];
gains.simd_exp2_in_place();
assert_eq!(gains, [0.25, 1.0, 2.0]);
```

The other methods are `simd_exp_in_place`, `simd_exp_m1_in_place`,
`simd_ln_in_place`, `simd_ln_1p_in_place` and `simd_tanh_in_place`.
They use the regular Fairway approximations, so rounding can differ
from the corresponding standard-library methods.

### Adjacent differences

Use `delta::differences` for an owned result or replace the input in place.
The first element is unchanged. For a caller-owned buffer use
`differences_into`, which returns just the written part of the buffer.

```rust
use fairway::delta::{differences_in_place, differences_into};
let mut xs = [1.0, 4.0, 2.5];
let mut buf = [0.0; 5];
let written = differences_into(&xs, &mut buf);
differences_in_place(&mut xs);
assert_eq!(written, [1.0, 3.0, -1.5]);
assert_eq!(xs, *written);
```

### Fused multiply-add on slices

`stream_triad::simd(out, b, c, q)` writes `q * c + b` using fused
multiply-add. Like a three-way `zip`, it stops at the shortest slice.
It returns a mutable borrow of the written prefix.

```rust
use fairway::stream_triad;

let mut dst = [0.0, 0.0, -1.0];
let values = stream_triad::simd(&mut dst, &[1., 2.], &[3., 4.], 2.);
assert_eq!(values, [7., 10.]);
assert_eq!(dst[2], -1.);
```

Use `par_simd` for parallel work in the current Rayon pool, including
inside `ThreadPool::install`. Use `threaded_simd` with a `NonZeroUsize`
worker limit for scoped threads that join before the call returns.
Both return the same prefix.

### Image rows

Iterate over `&image` or `&mut image` to borrow just the pixels, never
the alignment padding. `rows()` and `rows_mut()` are double-ended,
exact-size iterators. A zero-width image yields one empty slice per row.

```rust
use fairway::image::Image;

let mut gray = Image::<u8>::new(3, 2).unwrap();
for row in &mut gray {
    row.fill(7);
}
gray[0][2] = 5;
assert_eq!(&gray[0], &[7, 7, 5]);
assert_eq!(gray.rows().last(), Some([7, 7, 7].as_slice()));
```

All padding is initialized by construction.

### Packing RGB planes

Use `image::rgb24` for an owned byte vector, or `image::rgb24_into` to
borrow the filled prefix of an existing buffer. An `Image3<u8>` also
has `to_rgb24()`, which skips row padding and cropped pixels.

```rust
use fairway::image::{rgb24, rgb24_into};

let planes: [&[u8]; 3] = [&[255, 0], &[0, 255], &[0, 0]];
let bytes = rgb24(planes);
assert_eq!(bytes, [255, 0, 0, 0, 255, 0]);
let mut out = [42; 8];
assert_eq!(rgb24_into(planes, &mut out), bytes);
assert_eq!(&out[6..], &[42, 42]);
```

The three planes must have equal lengths, and the output must fit three bytes per pixel.
Use `image::rgb24_scalar_into` for the tutorial's scalar loop.

### Iguana blocks

Use `iguana::compress` and `iguana::decompress` for owned buffers.
For an existing destination, `EncodeWorkspace::compress_into` and
`iguana::decompress_into` borrow just the written bytes. The latter
bounds output by your buffer instead of allocating the declared size.

```rust
use fairway::iguana;
let block = iguana::compress(b"blue blue blue").unwrap();
let mut out = [0; 64];
let decoded = iguana::decompress_into(&block, &mut out).unwrap();
assert_eq!(decoded, b"blue blue blue");
```

### Base64

```rust
use fairway::base64;

let text = base64::encode("Rust");
assert_eq!(text, "UnVzdA==");
assert_eq!(base64::decode(&text).unwrap(), b"Rust");

// Reuse storage. The two '=' characters require no extra output space.
let mut buf = [0; 4];
let bytes = base64::decode_into(&text, &mut buf).unwrap();
assert_eq!(bytes, b"Rust");
```

`encode` returns a `String` and `decode` returns a `Result<Vec<u8>, base64::Error>`.
For caller-owned buffers, use `encode_into(input, out)?` or
`decode_into(input, out)?`. Both borrow the written prefix; call `.len()`
on it for the byte count. An undersized buffer returns
`OutputTooSmall { required }`. Invalid lengths and malformed data (including
noncanonical padding) return `InvalidLength` and `InvalidEncoding` respectively.

### Sorting indices or just a prefix

```rust
use fairway::prelude::*;

let mut scores = [7u64, 2, 7, 5];
// Return indices, leaving scores unchanged. The two 7s keep their input order.
assert_eq!(scores.simd_argsort(), [1, 3, 0, 2]);

let (top, rest) = scores.simd_partial_sort_unstable_in(2, Order::Descending);
assert_eq!(top, [7, 7]);
assert_eq!(rest.len(), 2); // no ordering guarantee
```

`simd_argsort()` returns a stable `Vec<usize>`. Use `simd_argsort_unstable()`
when ties may be reordered. Both have `_in` variants. Use
`simd_argsort_into(&mut indices)` or `simd_argsort_unstable_into(&mut indices)`
to reuse a buffer and borrow the filled prefix. For explicit `Order` and `Ties`,
`sort::arg_sort` and `arg_sort_with_scratch` return the same prefix.
`sort::arg_partial_sort` returns the sorted and remaining index slices.

### Cuckoo tables

Full-key tables, fingerprint tables and `Cuckoo2x2` accept borrowed
queries: `contains(&key)` for one key and `contains_all(&keys)` for a slice.
Fingerprint tables may report false positives. `missing_mask(&keys)`
uses SIMD for full packets and sets a bit for each missing key among
the first 64. For a rotated traversal, split the slice at the starting
offset and query the two slices in order. `Cuckoo2x2::query_into` returns
the written prefix of the output buffer.

On a full-key table, `iter()` and `&table` visit only occupied slots, in
either direction.

```rust
use fairway::hash::cuckoo::{Config, Table};

let keys = [3, 0, 4];
let config = Config::new(keys.len(), 1.0, 4, 2, true).unwrap();
let table = Table::build(config, &keys, Default::default()).unwrap();
assert!(table.contains(&0));
assert!(table.contains_all(&[4, 3]));
assert_eq!(table.missing_mask(&[0, 1, 4]), 0b010);
assert_eq!(table.len(), 3);
assert_eq!(table.iter().copied().sum::<u32>(), 7);
```

### Packed trees

Use the same import layout as `std::collections`. The
`fairway::btree` path refers to the same map and set types.

```rust
use fairway::collections::BTreeMap;

let mut counts = BTreeMap::<u32, u64>::new();
for key in [3, 7, 3] {
    *counts.entry(key).or_default() += 1;
}
assert_eq!(counts.get(&3), Some(&2));
assert!(counts.range(3..=7).eq([(3, &2), (7, &1)]));

for (key, value) in &mut counts {
    *value += u64::from(key);
}
for (_, value) in counts.range_mut(3..7) {
    *value *= 2;
}
assert_eq!(counts.pop_first(), Some((3, 10)));
assert_eq!(counts.remove_entry(&7), Some((7, 8)));
```

Maps and sets accept `usize` and `isize` as well as 32- and 64-bit integer
keys. Both native word types also work as values, so an index from
`enumerate()` needs no cast.

```rust
use fairway::collections::BTreeMap;

let offsets: BTreeMap<usize, isize> = [-4, 0, 7].into_iter().enumerate().collect();
assert_eq!(offsets.get(&2), Some(&7));
let mut values = offsets.values();
assert_eq!(values.next(), Some(&-4));
assert_eq!(format!("{values:?}"), "[0, 7]");
assert_eq!(values.rev().copied().sum::<isize>(), 7);
```

Use `std::cmp::Reverse` around a key for descending iteration. Bounds follow
the wrapped key's ordering; the larger original key comes first.

```rust
use fairway::collections::BTreeSet;
use std::cmp::Reverse;

let scores = BTreeSet::from([Reverse(2u32), Reverse(8), Reverse(5)]);
assert_eq!(scores.first(), Some(Reverse(8)));
assert!(scores.range(Reverse(8)..Reverse(2)).map(|r| r.0).eq([8, 5]));
```

Use `From` or `Into` to convert between Fairway and standard-library
maps or sets. Pass a reference to keep the input, or pass the collection
by value to consume it. Both directions rebuild the destination tree.

```rust
use fairway::collections::BTreeMap;
use std::collections::BTreeMap as StdMap;

let source = StdMap::from([(2u32, 10), (5, 20)]);
let mut packed = BTreeMap::from(&source);
packed.extend([(2, 30), (7, 40)]);
let result: StdMap<_, _> = packed.into();
assert_eq!(source[&2], 10);
assert_eq!(result[&2], 30);
```

Extending an empty map or set uses the same bulk builder as `collect()`.
It buffers the incoming entries. Extending a populated collection still
inserts incrementally. Later entries overwrite earlier map values.

Point lookups and removals take `&K`. Packed keys are decoded by value:
`get_key_value` and iteration over `&map` yield `(K, &V)`, while `iter_mut()`
and `&mut map` yield `(K, &mut V)`. Use `values_mut()` to edit just the values,
or consume the map with `into_keys()`, `into_values()` or `into_iter()`.
Set iteration yields `K`; `set.get(&k)` and `set.take(&k)` return `Option<K>`.

Use `btree_map` and `btree_set` when naming an entry, iterator or range in
a signature. The ordinary map and set iterators and ranges implement
`Default` as an empty iterator, so they work with `std::mem::take`.

```rust
use fairway::collections::{BTreeMap, btree_map};

fn scores(map: &BTreeMap<u32, u64>) -> btree_map::Values<'_, u32, u64> {
    map.values()
}

let map = BTreeMap::from([(3, 7), (1, 5), (2, 4)]);
assert_eq!(scores(&map).copied().sum::<u64>(), 16);
assert_eq!(map.into_values().sum::<u64>(), 16);
```

For reductions, `fold`, `sum` and `for_each` can process a packed leaf at
a time, including on a borrowed range or after consuming the collection.
They resume at the remaining entries after `next()` or `next_back()`.
Formatting a map or set iterator, range, or set operation with `Debug`
shows its remaining items in order without advancing it.

Use `first_entry()` or `last_entry()` to edit an end value without looking
up the key again. Both `Entry::insert_entry` and `VacantEntry::insert_entry`
return an `OccupiedEntry` that borrows the value directly. To remove an
entry, use `map.remove_entry(&key)`, `pop_first()` or `pop_last()` on the map.

```rust
use fairway::collections::BTreeMap;

let mut scores = BTreeMap::from([(4u32, 10), (7, 20)]);
*scores.first_entry().unwrap().get_mut() += 1;
let best = scores.entry(9).insert_entry(30);
assert_eq!(best.key(), &9);
*best.into_mut() += 2;
assert_eq!(scores.pop_last(), Some((9, 32)));
```

Maps and sets support `pop_first()`, `pop_last()` and double-ended ranges.
Use `map.range_mut(bounds)` to update just the entries in a range. It seeks
the boundary leaves directly and supports interleaved `next()` and
`next_back()` calls. Debug formatting and comparisons use the sorted
contents, independent of how the tree was built.

Use `map.retain(|key, value| …)` or `set.retain(|key| …)` to filter in key
order. Like the standard collections, these callbacks take `&K`; the map
also passes `&mut V`. Packed keys are decoded for the duration of the call.
Filtering records one byte per entry while the callback runs, then
compacts surviving rows in their leaves and rebuilds the branch index.
Shared iterators and ranges can be cloned to traverse the remaining
entries independently.

Use `extract_if(range, predicate)` to remove and yield matching entries
in key order. It visits keys lazily. Dropping the iterator commits the
visited part of the current leaf and leaves the rest alone. As in
`retain`, map predicates may update values even for keys that stay.
As in the standard library, the range type precedes the predicate type:
`btree_map::ExtractIf<'_, K, V, R, F>` and `btree_set::ExtractIf<'_, K, R, F>`.
Debug formatting previews the next untested item without calling the predicate.

```rust
use fairway::collections::{BTreeMap, BTreeSet};

let mut jobs = BTreeMap::from([(1u32, 8), (2, 1), (3, 4), (4, 2)]);
let ready: Vec<_> = jobs.extract_if(2.., |_, ticks| {
    *ticks -= 1;
    *ticks == 0
}).collect();
assert_eq!(ready, [(2, 0)]);
assert_eq!(jobs[&3], 3);

let mut ids = BTreeSet::from([1u32, 2, 3, 4]);
assert!(ids.extract_if(..4, |id| id % 2 == 1).eq([1, 3]));
```

Packed maps and sets implement `Hash` when their contents do. Hashing
uses the ordered entries, independent of node layout and insertion order.

Both collections support `split_off(&key)` and `append(&mut other)`. The split
moves keys greater than or equal to the boundary into a new tree, splitting
only the boundary path and counting the returned entries by leaf. Appending
empties the source. Disjoint ranges reuse packed leaves; overlapping ranges
merge into a sorted buffer, with the source map's values winning ties.

`BTreeSet` operations `union`, `intersection`, `difference` and
`symmetric_difference` lazily yield decoded keys in order. Use `&a | &b`,
`&a & &b`, `&a - &b` or `&a ^ &b` to build a new set instead.
Use `is_disjoint`, `is_subset` and `is_superset` to compare membership
without building an intermediate set.

```rust
use fairway::collections::BTreeSet;

let a = BTreeSet::from([1u32, 2, 3]);
let b = BTreeSet::from([2, 4]);
assert!(a.difference(&b).eq([1, 3]));
assert_eq!(&a | &b, BTreeSet::from([1, 2, 3, 4]));
```

Map construction with `collect`, `build` or `From` keeps the last value for
duplicate keys. The Highway column loader `build_columns` keeps the first.

### Parallel sorting

Reuse an `Ips4o` sorter to set the number of parallel workers:

```rust
use fairway::sort::Ips4o;

let sorter = Ips4o::new(4).unwrap();
let mut keys: Vec<u64> = (0..262_144).rev().collect();
sorter.sort_unstable(&mut keys);
```

Use `sorter.sort_unstable_in(&mut keys, Order::Descending)` for descending
order.

`cargo bench -p fairway-bench-sort --bench ips4o` compares native VQSort
with one- and four-worker IPS4o on full-width random `i64` and `u64`.
Input restoration and sorter construction are outside the timed region.
On macOS each phase uses scoped threads, so their creation and joining
are included in the measurements. Elsewhere the caller works alongside
a reusable Rayon pool. The count of four includes the caller when active.
The full Criterion workflow runs these cases in each sort shard and
publishes `ips4o-<ISA>/scaling.md` separately from the Highway pairs.
