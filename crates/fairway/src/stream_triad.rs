//! Stream Triad over ordinary cached buffers, following the Highway example.

use core::num::NonZeroUsize;
use fearless_simd::prelude::*;
use rayon::prelude::*;

// Give a worker consecutive whole cache lines, but leave other workers
// free to pick up later tiles if it stalls.
const TILE: usize = 16 * 1024;

#[inline]
fn common<'a, 'b>(
    out: &'a mut [f32],
    b: &'b [f32],
    c: &'b [f32],
) -> (&'a mut [f32], &'b [f32], &'b [f32]) {
    let n = out.len().min(b.len()).min(c.len());
    (&mut out[..n], &b[..n], &c[..n])
}

/// Compute `b + q * c` over the common prefix using scalar expressions.
/// Returns the written prefix of `out`.
pub fn scalar<'a>(out: &'a mut [f32], b: &[f32], c: &[f32], q: f32) -> &'a mut [f32] {
    let (out, b, c) = common(out, b, c);
    for ((out, &b), &c) in out.iter_mut().zip(b).zip(c) {
        *out = b + q * c;
    }
    out
}

/// Compute the triad with four independent SIMD rows per block.
/// Returns the written prefix of `out`.
pub fn simd<'a>(out: &'a mut [f32], b: &[f32], c: &[f32], q: f32) -> &'a mut [f32] {
    let (out, b, c) = common(out, b, c);
    fairytile::select_simd!(
        s,
        simd => on_target(s, out, b, c, q),
        scalar => fused_tail(out, b, c, q),
    );
    out
}

/// Compute the fused triad in the current Rayon pool. Returns the written
/// prefix, like [`simd`]. Use `ThreadPool::install` to share a caller-owned
/// pool across invocations.
pub fn par_simd<'a>(out: &'a mut [f32], b: &[f32], c: &[f32], q: f32) -> &'a mut [f32] {
    let (out, b, c) = common(out, b, c);
    out.par_chunks_mut(TILE)
        .zip(b.par_chunks(TILE))
        .zip(c.par_chunks(TILE))
        .for_each(|((dst, b), c)| {
            simd(dst, b, c, q);
        });
    out
}

/// Compute the fused triad with up to `workers` scoped threads including
/// the caller. Joins all helpers before returning the written prefix.
pub fn threaded_simd<'a>(
    out: &'a mut [f32],
    b: &[f32],
    c: &[f32],
    q: f32,
    workers: NonZeroUsize,
) -> &'a mut [f32] {
    let (out, b, c) = common(out, b, c);
    fairytile::select_simd!(
        s,
        simd => partitions(out, b, c, workers, |out, b, c| on_target(s, out, b, c, q)),
        scalar => partitions(out, b, c, workers, |out, b, c| fused_tail(out, b, c, q)),
    );
    out
}

#[inline(always)]
fn on_target<S: Simd>(s: S, out: &mut [f32], b: &[f32], c: &[f32], q: f32) {
    s.vectorize(
        #[inline(always)]
        || kernel(s, out, b, c, q),
    );
}

fn partitions(
    out: &mut [f32],
    b: &[f32],
    c: &[f32],
    workers: NonZeroUsize,
    eval: impl Fn(&mut [f32], &[f32], &[f32]) + Sync,
) {
    let tiles = out.chunks_mut(TILE).zip(b.chunks(TILE)).zip(c.chunks(TILE));
    let count = workers.get().min(tiles.len());
    let queue = std::sync::Mutex::new(tiles);
    let run = || loop {
        // The iterator yields disjoint slices. Release the lock before
        // computing so each worker can stream independently.
        let next = queue.lock().unwrap().next();
        let Some(((out, b), c)) = next else { break };
        eval(out, b, c);
    };
    std::thread::scope(|scope| {
        for _ in 1..count {
            scope.spawn(run);
        }
        run();
    });
}

#[inline(always)]
fn kernel<S: Simd>(s: S, out: &mut [f32], b: &[f32], c: &[f32], q: f32) {
    let lanes = S::f32s::LEN;
    let qv = S::f32s::splat(s, q);
    let mut out = out.chunks_exact_mut(4 * lanes);
    let mut b = b.chunks_exact(4 * lanes);
    let mut c = c.chunks_exact(4 * lanes);
    for ((out, b), c) in out.by_ref().zip(b.by_ref()).zip(c.by_ref()) {
        macro_rules! row {
            ($i:literal) => {
                let range = $i * lanes..($i + 1) * lanes;
                let result = S::f32s::from_slice(s, &c[range.clone()])
                    .mul_add_precise(qv, S::f32s::from_slice(s, &b[range.clone()]));
                result.store_slice(&mut out[range]);
            };
        }
        fairytile::unroll!(4, row!);
    }
    let mut out = out.into_remainder().chunks_exact_mut(lanes);
    let mut b = b.remainder().chunks_exact(lanes);
    let mut c = c.remainder().chunks_exact(lanes);
    for ((out, b), c) in out.by_ref().zip(b.by_ref()).zip(c.by_ref()) {
        S::f32s::from_slice(s, c)
            .mul_add_precise(qv, S::f32s::from_slice(s, b))
            .store_slice(out);
    }
    fused_tail(out.into_remainder(), b.remainder(), c.remainder(), q);
}

#[inline]
fn fused_tail(out: &mut [f32], b: &[f32], c: &[f32], q: f32) {
    for ((out, &b), &c) in out.iter_mut().zip(b).zip(c) {
        *out = q.mul_add(c, b);
    }
}
