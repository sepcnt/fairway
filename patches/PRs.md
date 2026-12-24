# fearless_simd mini PRs

Base: [1.4.0](https://github.com/linebender/fearless_simd/tree/a0fac979d4c859921e0b337496445494cc1167a6).
Apply each patch to a separate clean branch. The link text is the PR title;
the two sentences below it are the body.

### [Simplify the generator’s vector-width check](fearless-simd/00-width-predicate.patch)

The final branch only negates a width comparison. Return the comparison directly.

### [Keep u8x16 compression in registers on NEON and Wasm](fearless-simd/01-compact-bytes.patch)

Building shuffle indices on the stack requires a variable-length copy. Compact both halves and join them with a second shuffle.

### [Expose AVX-512 byte windows](fearless-simd/02-byte-windows.patch)

Bit-packed decoders need bytes at arbitrary bit offsets. Wrap VBMI multishift and test offsets that cross a word boundary.

### [Load and store partial i32x8 vectors on AVX-512](fearless-simd/03-i32-prefix.patch)

Short tails should not require padded buffers. Add masked prefix loads and stores with slice-boundary tests.

### [Add unsigned byte dot products on AArch64](fearless-simd/04-neon-dot.patch)

Byte dot products otherwise need widening and reduction. Expose four-byte accumulation through a checked dot-product token.

### [Add a read prefetch hint for borrowed values](fearless-simd/05-read-prefetch.patch)

A caller can know the next address before it needs the data. Accept a shared reference and emit a temporal read hint where supported.
