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

## Upstream proposals only

The four [proposals](PRs.md) apply independently. Keep the original numbers
until each change is released or retired. 01 includes both the generator
and its output. No downstream code depends on private generated fields.

## Where new operations belong

- Use public fearless_simd operations first. For register-only intrinsics,
  prefer `kernel!` with a matching CPU token, as in [byte windows](../crates/fairway-simd/src/x86/windows.rs).
- Keep downstream extensions in [fairway-simd](../crates/fairway-simd/src/).
  Keep memory bounds and the corresponding unsafe operation together, as
  in [partial loads and stores](../crates/fairway-simd/src/x86/prefix.rs).
- Keep scheduling, algorithm selection and scalar fallbacks in Fairway or Fairytile.

## Updating

Use a clean checkout of the pinned release for a proposal. To verify 01:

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
