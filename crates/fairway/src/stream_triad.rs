//! Stream Triad over ordinary cached buffers, following the Highway example.

use core::num::NonZeroUsize;
use fearless_simd::prelude::*;

#[inline]
fn common<'a>(
    out: &'a mut [f32],
    b: &'a [f32],
    c: &'a [f32],
) -> (&'a mut [f32], &'a [f32], &'a [f32]) {
    let n = out.len().min(b.len()).min(c.len());
    (&mut out[..n], &b[..n], &c[..n])
}

/// Compute `b + q * c` over the common prefix using scalar expressions.
pub fn scalar(out: &mut [f32], b: &[f32], c: &[f32], q: f32) {
    for ((out, &b), &c) in out.iter_mut().zip(b).zip(c) {
        *out = b + q * c;
    }
}

/// Compute the triad with four independent SIMD rows per block.
pub fn simd(out: &mut [f32], b: &[f32], c: &[f32], q: f32) {
    let (out, b, c) = common(out, b, c);
    fairytile::select_simd!(
        s,
        simd => on_target(s, out, b, c, q),
        scalar => fused_tail(out, b, c, q),
    );
}

/// Compute the triad in lane-rounded static partitions. The caller
/// handles one partition, and all helper threads are joined before return.
pub fn threaded_simd(out: &mut [f32], b: &[f32], c: &[f32], q: f32, workers: NonZeroUsize) {
    let (out, b, c) = common(out, b, c);
    if out.is_empty() {
        return;
    }
    fairytile::select_simd!(
        s,
        simd => partitions(out, b, c, workers, lanes(s), |out, b, c| on_target(s, out, b, c, q)),
        scalar => partitions(out, b, c, workers, 1, |out, b, c| fused_tail(out, b, c, q)),
    );
}

#[inline(always)]
fn on_target<S: Simd>(s: S, out: &mut [f32], b: &[f32], c: &[f32], q: f32) {
    s.vectorize(
        #[inline(always)]
        || kernel(s, out, b, c, q),
    );
}

#[inline(always)]
fn lanes<S: Simd>(_: S) -> usize {
    S::f32s::LEN
}

fn partitions(
    out: &mut [f32],
    b: &[f32],
    c: &[f32],
    workers: NonZeroUsize,
    lanes: usize,
    eval: impl Fn(&mut [f32], &[f32], &[f32]) + Sync,
) {
    let chunk = out
        .len()
        .div_ceil(workers.get())
        .next_multiple_of(lanes)
        .min(out.len());
    let work = out
        .chunks_mut(chunk)
        .zip(b.chunks(chunk))
        .zip(c.chunks(chunk));
    std::thread::scope(|scope| {
        let mut work = work.peekable();
        while let Some(((out, b), c)) = work.next() {
            if work.peek().is_none() {
                eval(out, b, c);
            } else {
                let eval = &eval;
                scope.spawn(move || eval(out, b, c));
            }
        }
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
