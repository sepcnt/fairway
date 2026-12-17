//! Boundary glue for the pinned dot and delta tutorial benchmark.

use core::slice;

/// # Safety
///
/// Both input buffers must contain `len` initialized f32 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_tutorial_dot(a: *const f32, b: *const f32, len: usize) -> f32 {
    // SAFETY: the stock aligned allocation supplies both complete arrays.
    fairway::dot::f32(unsafe { slice::from_raw_parts(a, len) }, unsafe {
        slice::from_raw_parts(b, len)
    })
}

/// # Safety
///
/// Both buffers must contain `len` initialized f32 values and be disjoint.
/// `b` must be exclusively borrowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_tutorial_delta(a: *const f32, b: *mut f32, len: usize) {
    // SAFETY: the original adaptor exposes two nonoverlapping aligned rows.
    fairway::delta::f32(unsafe { slice::from_raw_parts(a, len) }, unsafe {
        slice::from_raw_parts_mut(b, len)
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn fairway_tutorial_native_target() -> i64 {
    match fairytile::dispatch::Tier::best() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        fairytile::dispatch::Tier::Avx2(_) => 1 << 9,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        fairytile::dispatch::Tier::Avx512(_) => 1 << 6,
        #[cfg(target_arch = "aarch64")]
        fairytile::dispatch::Tier::Neon(_) => 1 << 28,
        _ => 0,
    }
}

/// # Safety
///
/// Both input buffers must contain `len` initialized bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_mixed_tutorial_dot(
    a: *const u8,
    b: *const u8,
    len: usize,
    simd: bool,
) -> u32 {
    // SAFETY: the original vectors keep the complete input regions live.
    let a = unsafe { slice::from_raw_parts(a, len) };
    let b = unsafe { slice::from_raw_parts(b, len) };
    if simd {
        fairway::dot::u8(a, b)
    } else {
        fairway::dot::u8_scalar(a, b)
    }
}

/// # Safety
///
/// The pointer must cover `len` initialized floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_sum_tutorial_f32(
    input: *const f32,
    len: usize,
    simd: bool,
) -> f32 {
    // SAFETY: the stock allocation supplies the full source array.
    let input = unsafe { slice::from_raw_parts(input, len) };
    if simd {
        fairway::sum::f32(input)
    } else {
        fairway::sum::f32_scalar(input)
    }
}

/// # Safety
///
/// The pointer must cover `len` initialized i32 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_sum_tutorial_i32(
    input: *const i32,
    len: usize,
    simd: bool,
) -> i32 {
    // SAFETY: the stock allocation supplies the full source array.
    let input = unsafe { slice::from_raw_parts(input, len) };
    if simd {
        fairway::sum::i32(input)
    } else {
        fairway::sum::i32_scalar(input)
    }
}

macro_rules! unrolled_dot {
    ($entry:ident, $scalar:ty, $simd:ident, $plain:expr) => {
        /// # Safety
        ///
        /// Each pointer must cover `len` initialized elements.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $entry(
            a: *const $scalar,
            b: *const $scalar,
            len: usize,
            simd: bool,
        ) -> $scalar {
            // SAFETY: the fixture owns both live allocations.
            let (a, b) = unsafe { (slice::from_raw_parts(a, len), slice::from_raw_parts(b, len)) };
            if simd {
                fairway::dot::$simd(a, b)
            } else {
                ($plain)(a, b)
            }
        }
    };
}
unrolled_dot!(
    fairway_unrolled_dot_f32,
    f32,
    f32,
    |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&x, &y)| x * y).sum()
);
unrolled_dot!(
    fairway_unrolled_dot_f64,
    f64,
    f64,
    |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(&x, &y)| x * y).sum()
);
unrolled_dot!(fairway_unrolled_dot_i32, i32, i32, fairway::dot::i32_scalar);

/// # Safety
///
/// For nonzero length, the pointers designate disjoint buffers of at least
/// `len` initialized elements; the output is exclusively borrowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_float_distribution(
    input: *const f32,
    len: usize,
    threshold: f32,
    output: *mut u8,
    simd: bool,
) -> usize {
    if len == 0 {
        return 0;
    }
    // SAFETY: the nonempty stock input and output have the requested length.
    let (input, output) = unsafe {
        (
            slice::from_raw_parts(input, len),
            slice::from_raw_parts_mut(output, len),
        )
    };
    if simd {
        fairway::float_distribution::filter(input, threshold, output)
    } else {
        fairway::float_distribution::filter_scalar(input, threshold, output)
    }
}

/// # Safety
///
/// Both buffers hold `width * height` initialized bytes and are disjoint
/// and exclusively borrowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_game_of_life(
    first: *mut u8,
    second: *mut u8,
    width: usize,
    height: usize,
    steps: usize,
    simd: bool,
) {
    let len = width.checked_mul(height).expect("grid dimensions fit");
    if len == 0 {
        return;
    }
    // SAFETY: the fixture allocates these buffers independently.
    let (first, second) = unsafe {
        (
            slice::from_raw_parts_mut(first, len),
            slice::from_raw_parts_mut(second, len),
        )
    };
    if simd {
        fairway::game_of_life::evolve(first, second, width, height, steps);
    } else {
        fairway::game_of_life::evolve_scalar(first, second, width, height, steps);
    }
}

/// # Safety
///
/// The five pointers hold disjoint initialized planes of `width * height` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_mandelbrot(
    r: *mut u8,
    g: *mut u8,
    b: *mut u8,
    x: *mut f32,
    y: *mut f32,
    width: usize,
    height: usize,
    red: usize,
    green: usize,
    blue: usize,
    escape: f32,
    compute: bool,
    simd: bool,
) {
    let n = width.checked_mul(height).expect("grid dimensions fit");
    // SAFETY: each pointer covers its own initialized plane.
    let p = unsafe {
        fairway::mandelbrot::Planes {
            r: slice::from_raw_parts_mut(r, n),
            g: slice::from_raw_parts_mut(g, n),
            b: slice::from_raw_parts_mut(b, n),
            x: slice::from_raw_parts_mut(x, n),
            y: slice::from_raw_parts_mut(y, n),
        }
    };
    if compute {
        fairway::mandelbrot::compute(p, [red, green, blue], escape, simd);
    } else {
        fairway::mandelbrot::setup(p, width, height, simd);
    }
}

/// # Safety
///
/// The three input planes have `n` elements. The disjoint exclusive
/// output holds `3*n` initialized bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_mandelbrot_rgb(
    r: *const u8,
    g: *const u8,
    b: *const u8,
    out: *mut u8,
    n: usize,
    simd: bool,
) {
    // SAFETY: the original PPM fixture allocates complete nonoverlapping regions.
    let (rgb, out) = unsafe {
        (
            [
                slice::from_raw_parts(r, n),
                slice::from_raw_parts(g, n),
                slice::from_raw_parts(b, n),
            ],
            slice::from_raw_parts_mut(out, n.checked_mul(3).expect("RGB dimensions fit")),
        )
    };
    fairway::mandelbrot::rgb24(rgb, out, simd);
}

/// # Safety
///
/// For nonzero length, the input covers `len` initialized bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_sum_hex(input: *const u8, len: usize, simd: bool) -> i32 {
    if len == 0 {
        return 0;
    }
    // SAFETY: the benchmark string covers the full nonempty input.
    let input = unsafe { slice::from_raw_parts(input, len) };
    if simd {
        fairway::sum_hex::sum_ascii(input)
    } else {
        fairway::sum_hex::sum_ascii_scalar(input)
    }
}
