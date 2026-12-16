//! Conway's Game of Life on a row-major toroidal byte grid.

use fearless_simd::prelude::*;

/// Evolves the grid in `first`, using `second` as the alternating buffer.
///
/// Both buffers have exactly `width * height` cells, and the starting grid
/// uses 0 and 1 for dead and live cells. After an even number of generations
/// the result is in `first`, otherwise it is in `second`.
pub fn evolve(first: &mut [u8], second: &mut [u8], width: usize, height: usize, steps: usize) {
    if !grid_shape(first, second, width, height) {
        return;
    }
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || {
            generations(first, second, steps, #[inline(always)] |input, output| {
                rows(input, output, width, #[inline(always)] |above, center, below, out| {
                    vector_row(s, above, center, below, out)
                });
            });
        }),
        scalar => scalar_generations(first, second, width, steps),
    );
}

/// Scalar-source counterpart to [`evolve`].
pub fn evolve_scalar(
    first: &mut [u8],
    second: &mut [u8],
    width: usize,
    height: usize,
    steps: usize,
) {
    if grid_shape(first, second, width, height) {
        scalar_generations(first, second, width, steps);
    }
}

fn grid_shape(first: &[u8], second: &[u8], width: usize, height: usize) -> bool {
    assert_eq!(width.checked_mul(height), Some(first.len()));
    assert_eq!(second.len(), first.len());
    !first.is_empty()
}

#[inline(always)]
fn generations(input: &mut [u8], output: &mut [u8], steps: usize, step: impl Fn(&[u8], &mut [u8])) {
    for _ in 0..steps / 2 {
        step(input, output);
        step(output, input);
    }
    if steps & 1 != 0 {
        step(input, output);
    }
}

#[inline(always)]
fn rows(
    input: &[u8],
    output: &mut [u8],
    width: usize,
    row: impl Fn(&[u8], &[u8], &[u8], &mut [u8]),
) {
    let mut above = &input[input.len() - width..];
    let mut center = &input[..width];
    let below = input[width..]
        .chunks_exact(width)
        .chain(core::iter::once(center));
    for (below, target) in below.zip(output.chunks_exact_mut(width)) {
        row(above, center, below, target);
        above = center;
        center = below;
    }
}

fn scalar_generations(first: &mut [u8], second: &mut [u8], width: usize, steps: usize) {
    generations(first, second, steps, |input, output| {
        rows(input, output, width, scalar_row);
    });
}

#[inline(always)]
fn cell(above: &[u8], center: &[u8], below: &[u8], left: usize, i: usize, right: usize) -> u8 {
    let neighbors = above[left]
        + above[i]
        + above[right]
        + center[left]
        + center[right]
        + below[left]
        + below[i]
        + below[right];
    u8::from(neighbors == 3 || (neighbors == 2 && center[i] == 1))
}

#[inline(always)]
fn scalar_row(above: &[u8], center: &[u8], below: &[u8], out: &mut [u8]) {
    let last = out.len() - 1;
    out[0] = cell(above, center, below, last, 0, usize::from(last != 0));
    for (offset, value) in out[1..last.max(1)].iter_mut().enumerate() {
        let i = offset + 1;
        *value = cell(above, center, below, i - 1, i, i + 1);
    }
    if last != 0 {
        out[last] = cell(above, center, below, last - 1, last, 0);
    }
}

#[inline(always)]
fn vector_row<S: Simd>(s: S, above: &[u8], center: &[u8], below: &[u8], out: &mut [u8]) {
    let lanes = S::u8s::LEN;
    if out.len() < lanes + 2 {
        scalar_row(above, center, below, out);
        return;
    }
    let last = out.len() - 1;
    out[0] = cell(above, center, below, last, 0, 1);
    out[last] = cell(above, center, below, last - 1, last, 0);
    let mut interior = out[1..last].chunks_exact_mut(lanes);
    for (block, dest) in interior.by_ref().enumerate() {
        vector_tile(s, above, center, below, 1 + block * lanes, dest);
    }
    // Recompute at most one partial tile, so only the wraparound cells
    // need the scalar path on long rows.
    if !interior.into_remainder().is_empty() {
        let i = last - lanes;
        vector_tile(s, above, center, below, i, &mut out[i..last]);
    }
}

#[inline(always)]
fn vector_tile<S: Simd>(
    s: S,
    above: &[u8],
    center: &[u8],
    below: &[u8],
    i: usize,
    dest: &mut [u8],
) {
    let n = sum_three(s, above, i)
        + sum_three(s, below, i)
        + load(s, center, i - 1)
        + load(s, center, i + 1);
    let live = n.simd_eq(S::u8s::splat(s, 3))
        | (n.simd_eq(S::u8s::splat(s, 2)) & load(s, center, i).simd_eq(S::u8s::splat(s, 1)));
    live.select(S::u8s::splat(s, 1), S::u8s::splat(s, 0))
        .store_slice(dest);
}

#[inline(always)]
fn load<S: Simd>(s: S, row: &[u8], i: usize) -> S::u8s {
    S::u8s::from_slice(s, &row[i..i + S::u8s::LEN])
}

#[inline(always)]
fn sum_three<S: Simd>(s: S, row: &[u8], i: usize) -> S::u8s {
    load(s, row, i - 1) + load(s, row, i) + load(s, row, i + 1)
}
