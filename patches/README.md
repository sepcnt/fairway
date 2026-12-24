# Fairway SIMD backend

The submodule pins the official fearless_simd 1.4.0 release
(`a0fac979d4c859921e0b337496445494cc1167a6`). Apply
`fearless-simd-fairway.patch` once to that clean checkout using
`bash patches/apply-fearless-simd.sh` from the repository root.

The patch includes stable lane partitioning from the previous local fork,
including the AVX2 and NEON control tables. It also contains the safe
backend operations used by sorting, exact stores, B-tree prefetch, math,
hashing and dot products. The unmodified crates.io package alone does
not provide these interfaces.

Use upstream widening, pairwise dot products and truncating narrows for
Wasm as well as native targets. NEON and Wasm share the register shuffle
for byte compression; the caller copies only the selected prefix. The
partition fallback is shared, with overrides only for the integer shapes
used by the sort kernels.

## Updating the backend

Keep the gitlink, workspace version and Cargo.lock in sync. Port changes
to the new upstream release rather than replacing its generated files.
To regenerate the patch from a checkout containing only Fairway changes,
mark new source files with `git add -N` inside the submodule, then run
from the Fairway root:

```sh
git -C upstream/fearless_simd -c diff.suppressBlankEmpty=true diff HEAD \
    --output=../../patches/fearless-simd-fairway.patch -- fearless_simd/src
```

The script accepts a clean checkout path as its first argument for testing
the patch separately. The applied patch leaves the submodule modified;
save any local edits before switching releases.
