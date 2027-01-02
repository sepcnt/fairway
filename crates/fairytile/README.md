# Fairytile

Fairytile binds static schedules to the SIMD target chosen by the caller.
The [schedule crate](../fairytile-schedule/src/lib.rs) is independent of
both the target and the Rust parser. The [proc macros](../fairytile-macros/src/lib.rs)
parse the small DSL with `syn` and emit literal indices and operations with
`quote`. Neither the parser nor an interpreter is in the hot path.

## A sorting network has two parts

`NetworkShape` defines **which** rows or key pairs to compare, in Highway
order. The caller supplies **how** through `NetworkLanes`: compare two
registers, reverse logical keys, or compare pairs within a register.
For direct keys, one key is one SIMD lane. For a 128-bit key, one key is
two u64 lanes and the payload moves with the key; the schedule stays the same.

For example, inside a generic SIMD kernel with four rows of eight keys:

```rust,ignore
use fairytile::network::{KeyLanes, NetworkLanes};

fairytile::sorting_network!(
    rows = 4, lanes = 8,
    ops = KeyLanes<S, DESC>, registers = rows,
);
```

With a partial slice, pass `keys = keys, memory = memory!, full_head = N`
instead of `registers`. The first `N` rows are full; the local macro
supplies the full, partial and padding loads/stores. A power-of-two family
uses `base_case_networks!(match (lanes, rows), max_lanes = …, max_rows = …, …)`;
its memory binding assumes a live first half and handles a partial tail.
See [the capped tile](src/network.rs) and
[the two-lane binding](../fairway/src/sort/traits128.rs).

## Other schedules

- `sort_columns!` and `merge_rows!` expand row indices for a local macro or
  closure. `unroll!` expands a fixed number of calls.
- `LaneXor::then` composes permutations before a register shuffle.
  `lift_records(2)` preserves the order of both words within a key.
- `pack_routes(word_bits, field_bits)` is a const lookup of the field runs
  in Highway Pack8/Pack16. Scalar packing reads those runs;
  `pack_routes!` emits shifts and masks for the same runs in SIMD.
- `const_bool!` selects a const-generic kernel from a runtime flag.
  Sort direction is a Fairway policy, not a Fairytile convention.

## Call boundaries

Select the ISA at a scalar entry point. Keep vector values inside that
target's `vectorize` scope. Helpers and callbacks taking live registers
use `#[inline(always)]`; a deliberately out-of-line SIMD kernel enters its
own target-feature scope. See the fearless_simd
[manual inlining guide](https://github.com/linebender/fearless_simd/blob/a0fac979d4c859921e0b337496445494cc1167a6/fearless_simd/MANUAL_INLINING.md).
