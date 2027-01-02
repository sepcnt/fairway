//! Pinned logarithm test and benchmark boundary.

use core::slice;
use fairway::math::log::{double, single};

macro_rules! forward {
    ($m:ident, $f:ty, $ffi:ident) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $ffi(op: u32, input: *const $f, out: *mut $f, lanes: usize) {
            let input = unsafe { slice::from_raw_parts(input, lanes) };
            let out = unsafe { slice::from_raw_parts_mut(out, lanes) };
            let kernel = match op {
                0 => $m::ln,
                1 => $m::log2,
                2 => $m::log10,
                3 => $m::ln_1p,
                4 => $m::fast_ln::<true>,
                5 => $m::fast_log2::<true>,
                6 => $m::fast_log10::<true>,
                7 => $m::fast_ln_1p::<true>,
                8 => $m::fast_ln::<false>,
                9 => $m::fast_log2::<false>,
                10 => $m::fast_log10::<false>,
                11 => $m::fast_ln_1p::<false>,
                _ => unreachable!("pinned math operation"),
            };
            for (&x, out) in input.iter().zip(out) {
                *out = kernel(x);
            }
        }
    };
}
forward!(single, f32, fairway_math_log_f32);
forward!(double, f64, fairway_math_log_f64);
