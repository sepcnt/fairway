# Local SIMD backend extensions

Apply `fearless-simd-wide-partition.patch` to the pinned fearless_simd
checkout (`281135fe87dc4f6fa6dfdcbbe3d72c13086db858`). In the private
workspace the sibling checkout already contains the patch. Nothing was
sent upstream.

The safe AVX-512 qword permutation interface returns both stable groups
in a single register and the left-group length. The sorted-group packing
is used by two fixed-size stores into Fairway's reserved output spans.
The permutation itself does not require VBMI; the current fearless_simd
token still uses its broader, existing Ice Lake feature gate.

This change was motivated by the original Highway i64 Partition workload.
Its prior Fairway loop emitted eight variable-sized libc memcpy calls per
four-vector refill. The patched run on the same host measured 0.361 ms
for Fairway and 0.303 ms for pinned Highway AVX3; before the patch,
Fairway took 1.786 ms and Highway 0.333 ms. Those are historical Uniform8 descending phase measurements, not total sort times.
On this Zen 4 machine current native comparisons require the optimized
Highway AVX3_ZEN4 target; generic AVX3 numbers are not acceptance results.

The same local patch adds an AVX-512 16-lane 32-bit packing operation:
compress both masks, then use a masked permute to place the right group
after the left group. The full vector is written into fixed-width spans
by the VQSort partition schedule; AVX2 continues to use its already
available partition primitive. Both helpers preserve lane bits and
within-group order. The portable Rust frontend uses the cached optional
bytemuck 1.24.0 for the reversible 32-bit float representation without
changing float payloads.

Apply `fearless-simd-prefetch.patch` to the same pinned checkout for the
B-tree read path. The safe borrowed-address interface emits an SSE
temporal read hint only on x86/x86-64 compilations that require SSE;
other backends take the same traversal without a hint. Fairway
remains entirely safe Rust. The original eight-query pipeline resolves
each real child once and hints its separator line or its leaf header.
The one-line leaf hint is retained; additionally hinting the first key
line made the original AVX2 set batches slower and was discarded.

`fearless-simd-partial-i32.patch` adds safe borrowed AVX-512VL prefix
load/store for up to eight lanes. Inactive lanes cannot access memory;
the mask derives from the borrow length. Fairway uses the helpers in
the concrete Zen 4 short-word target kernel and keeps all production
sort code safe. The first function-item callback was rejected because
the compiler outlined its network outside the target context.

Apply `fearless-simd-register-compress-store.patch` after
`fearless-simd-wide-partition.patch`. It gives the 32-bit main
partition loop two checked, disjoint writable vectors. On Zen 4,
compress in registers, write the left staging vector, and mask the
exact right suffix. Direct memory `vpcompressd` was tested and rejected
on this CPU. The final drain still uses the overlap-safe packed path.

Apply `fearless-simd-masked-residual.patch` after the register-compress
store patch. The AVX-512 32-bit suffix first loads all live unread keys
into registers, then emits exact outputs with register compress and
masked stores. Both group masks exclude inactive lanes regardless of
pivot value. The final saved vectors retain their separate overlap-safe
drain; portable targets retain their existing suffix path.

Apply `fearless-simd-avx2-masked-residual.patch` after the AVX-512
masked residual patch. AVX2 loads the borrowed prefix, uses one
stable partition, and masks the prefix and suffix into their exact
output runs without per-key branching. The four-vector refill
is unchanged; ARM and WASM paths keep their existing behavior.

Apply `fearless-simd-signed-pairs.patch` after the AVX2 residual patch.
It adds typed two-element compare-exchange for the x86 short base
cases: 32-bit min/max and unpack, AVX2 qword compare/blend, and
AVX-512VL qword min/max. Each operation touches only its exclusive
array borrow and avoids wider row padding. Fairway dispatches
separately to the native and forced-AVX2 qword operations.

Apply `fearless-simd-qword-masked-residual.patch` after signed pairs.
The AVX-512 eight-qword tail masks its input prefix and exact output
ends around the existing stable register permutation. Inactive lanes
are never written. Fairway's corresponding drain statically expands
the saved-vector sequence with Fairytile.

Apply `fearless-simd-qword-compact-selectors.patch` after qword masked
residuals. It retains the exact stable qword permutation, encodes
one nibble per destination lane, and decodes selectors in registers.
The selector table shrinks from 16 KiB to 2 KiB.

Apply `fearless-simd-avx2-qword-residual.patch` after compact qword
selectors. The four-qword AVX2 residual uses borrowed masked reads,
one stable register partition and exact masked writes to disjoint
runs. The portable suffix and the AVX-512 suffix policies are
unchanged.

Apply `fearless-simd-wide-record-partition.patch` after the AVX2
qword residual patch. The token-backed AVX2 two-record and AVX-512
four-record permutations take their decisions from the high qword
of each record and keep both qwords together. Fairway uses the native
variant for key/value comparisons; native full-record comparisons
retain the original mirrored lane-mask permutation.

Apply `fearless-simd-exact-compress-store.patch` after the wide-record
patch. It adds 16-, 32- and 64-bit AVX-512 exact writes for conditional copy, with
register compression and a masked destination store. The destination can
contain initialized or uninitialized slots; the unused suffix is untouched.


## Additional cloud contrib patches

Apply to the local pinned Fearless SIMD checkout after the existing patches,
in this order: `fearless-simd-avx512-bf16.patch`,
`fearless-simd-aes-rounds.patch`, `fearless-simd-aes-block.patch`,
`fearless-simd-avx512-scalef.patch`, and
`fearless-simd-avx512-log-reduce.patch`. If an extension is already present,
leave it in place. These are needed for the added AVX-512 dot, AES hash and
math paths; the private extension keeps the Fairway API safe. No checkout
source or binaries are distributed with the integration.

Apply `fearless-simd-avx512-masked-scalef.patch` after the existing
`fearless-simd-avx512-scalef.patch`. Its safe native mask interface
maps the active lanes directly to VSCALEF zeroing, without laundering
the predicate through a scalar bitmask.

Apply `fearless-simd-clmul-fold.patch` after the patches above. It adds a
private x86 capability for 128-bit block folding. The token checks PCLMULQDQ
and SSE2; selecting a general SIMD tier is not used as feature proof.

Apply `fearless-simd-avx512-byte-windows.patch` after the CLMUL patch.
It exposes eight-bit windows within each 64-bit lane using the
existing Avx512 token's VBMI proof. The Base64 encoder uses the
same field selection as Highway, without exposing intrinsics to
the Fairway crate. AVX2 and non-x86 dispatch are unchanged.

Apply `fearless-simd-signed-word-mul-high.patch` to the pinned, patched
Fearless checkout. It adds a safe native-width signed 16-bit high product
to the token interface. AVX2 and AVX-512 use their word intrinsic; other
backends preserve the exact widening fallback. This patch targets the
checked-in generated backend sources for this pin.

After the signed word patch, apply
`fearless-simd-word-table-gather.patch` to add the private safe
power-of-two word table gather. It validates the extent once and
masks each native gather index to that extent; the non-x86
fallback uses the same wrapped lookup. PHast uses this operation
for its committed four-byte seed words. No unchecked access is
exposed to Fairway.

Apply `fearless-simd-aarch64-aes-ctr.patch` after the word table patch.
It adds an AArch64 AES capability for the existing full-round AES-CTR
engine. The token proves AES and NEON once, and the ARM backend
folds each whitening XOR into the following AESE where possible.
The x86 AES and LeMac helpers are unchanged.

Apply `fearless-simd-aarch64-bf16-dot.patch` after the AArch64 AES-CTR
patch. It provides a safe, independently detected NEON BF16 token
and an adjacent-pair BFDOT operation over raw bfloat16 lanes.
Fairway keeps ordinary NEON, Wasm and mixed f32/BF16 paths unchanged.

Apply `fearless-simd-aarch64-aes-block.patch` after the AArch64
BF16 patch. It extends the little-endian AArch64 AES token
with the block operations already available on x86. LeMac
uses them for one-shot and incremental message processing.

Apply `fearless-simd-aarch64-pmull-fold.patch` after the
AArch64 AES-block patch. It adds the little-endian AArch64
backend of the same `ClMul` capability. The runtime feature
proof checks PMULL before entering the fold; no new API is
needed in Fairway.

Apply `fearless-simd-aarch64-udot.patch` after the AArch64
PMULL patch. It adds a safe NEON dotprod capability for four
unsigned byte products accumulated into each u32 lane.

Apply `fearless-simd-wasm-byte-dot.patch` after the AArch64 UDOT
patch so the additions to the crate module list apply in order.
It adds unsigned byte multiply-and-sum within the existing Wasm
SIMD128 token; targets without SIMD128 are unchanged.

Apply `fearless-simd-wasm-pack-bytes.patch` after the Wasm byte-dot
patch. It provides stable low-byte packing from four u32x4 packets
using constant shuffles with the SIMD128 token.

Apply `fearless-simd-wasm-compress-store.patch` after the Wasm
pack-bytes patch. It adds a checked exact byte-prefix store using
register-based compact control assembly on SIMD128.

Apply `fearless-simd-splitter-tables.patch` after the patches above
to build the IPS4o sorter. It adds bounded qword splitter table
gathers and register-indexed splitter permutations. It does not
change the default VQSort dispatch.

Apply `fearless-simd-vaes-pair.patch` to the same patched checkout, after
`fearless-simd-aes-block.patch`. It adds a safe x86-64 capability for
256-bit AES. For two-stripe one-shot LeMac and Fingerprint, each AES lane
keeps its independent state and round keys; the lane hashes are XORed
before the existing nonce and output stage. Other CPUs and incremental
hashing keep the existing implementation.

Apply `fearless-simd-neon-register-byte-compress.patch` after the patches
above. It uses the existing splice controls to pack NEON byte lanes without
assembling a variable-length shuffle table on the stack.

Apply `fearless-simd-neon-partition4.patch` after the patches above.
It makes NEON four-lane i32 partition reuse the existing eight-lane
control table instead of partitioning lanes one at a time.
