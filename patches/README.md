# fearless_simd 1.4.0 patch queue

The gitlink pins `a0fac979d4c859921e0b337496445494cc1167a6`.
From a fresh Fairway checkout:

```sh
git submodule update --init upstream/fearless_simd
bash patches/apply-fearless-simd.sh
cargo test --locked
```

The script takes an optional path to a clean upstream checkout. It applies
[the queue](fearless-simd/) in filename order. The submodule then shows
local edits by design. Save any other edits before changing revisions.

## Review boundaries

- **00–05: independent proposals.** Each applies directly to the pinned
  release. See [mini PR titles and bodies](PRs.md). Only 01 changes a
  generated backend; its generator change is in the same patch.
- **10–17: local extensions.** Exact stores, BF16, floating-point math,
  carry-less multiply and AES. The paired AES operation needs 16. These
  patches share export context in `lib.rs`; apply them in order.
- **20–22: local native-width methods.** Signed multiply-high, bounded
  gathers and lane permutations. Port to the generator and add backend
  parity tests before proposing these upstream.
- **30–31: local sorting support.** Keep the stable partition operation
  separate from the specialized sort kernels. Neither is a mini PR.

## Updating

Use a clean checkout of the pinned release for a proposal, not a checkout
with the downstream queue applied. Regeneration overwrites the downstream
edits in 20–22 and 30. For an independent proposal, e.g. 01:

```sh
cd upstream/fearless_simd
git apply ../../patches/fearless-simd/01-compact-bytes.patch
git add fearless_simd/src/generated
cargo run --locked -p fearless_simd_gen
git diff --exit-code -- fearless_simd/src/generated
cargo test --locked -p fearless_simd_tests --test tests compact_u8x16
```

When exporting a change, stage its files in the isolated upstream checkout.
Use `git -c diff.suppressBlankEmpty=true diff --cached` to save just that
change. Keep numeric order for dependent patches. Replay the entire queue
on a second clean checkout before updating the pin and lockfile. Drop
changes once the pinned release provides them.
