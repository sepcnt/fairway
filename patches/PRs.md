# fearless_simd mini PRs

Base: [1.4.0](https://github.com/linebender/fearless_simd/tree/a0fac979d4c859921e0b337496445494cc1167a6).
Apply each patch to a separate clean branch. Each title links to the local patch; the PR number links to the review.

### [#456](https://github.com/linebender/fearless_simd/pull/456) [Simplify the generator’s vector-width check](fearless-simd/00-width-predicate.patch)

The final branch only negates a width comparison. Return the comparison directly.

### [#457](https://github.com/linebender/fearless_simd/pull/457) [Keep u8x16 compression in registers on NEON and Wasm](fearless-simd/01-compact-bytes.patch)

Building shuffle indices on the stack requires a variable-length copy. Compact both halves and join them with a second shuffle.

### [#460](https://github.com/linebender/fearless_simd/pull/460) [Add unsigned byte dot products on AArch64](fearless-simd/04-neon-dot.patch)

Byte dot products otherwise need widening and reduction. Expose four-byte accumulation through a checked dot-product token.

### [#461](https://github.com/linebender/fearless_simd/pull/461) [Add a read prefetch hint for borrowed values](fearless-simd/05-read-prefetch.patch)

A caller can know the next address before it needs the data. Accept a shared reference and emit a temporal read hint where supported.
