//! Boundary glue for the pinned Stream Triad example.

use core::{num::NonZeroUsize, slice};

/// # Safety
///
/// All three buffers must provide `count` initialized f32 elements. The
/// output is exclusive and disjoint from both inputs, which are read-only.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_stream_triad(
    variant: u32,
    a: *mut f32,
    b: *const f32,
    c: *const f32,
    count: usize,
    q: f32,
    workers: usize,
) {
    // SAFETY: the pinned aligned buffers satisfy the slice contract.
    let a = unsafe { slice::from_raw_parts_mut(a, count) };
    let b = unsafe { slice::from_raw_parts(b, count) };
    let c = unsafe { slice::from_raw_parts(c, count) };
    match variant {
        0 | 2 => fairway::stream_triad::scalar(a, b, c, q),
        1 => fairway::stream_triad::simd(a, b, c, q),
        3 => fairway::stream_triad::threaded_simd(a, b, c, q, NonZeroUsize::new(workers).unwrap()),
        _ => unreachable!("pinned Stream Triad variant"),
    };
}
