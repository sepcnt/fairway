//! Frozen gamma test boundary.

use core::slice;
use fairway::math::gamma::{double, single};

macro_rules! forward {
    ($m:ident, $f:ty, $ffi:ident) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $ffi(op: u32, input: *const $f, out: *mut $f, lanes: usize) {
            let input = unsafe { slice::from_raw_parts(input, lanes) };
            let out = unsafe { slice::from_raw_parts_mut(out, lanes) };
            let kernel = match op {
                0 => $m::tgamma,
                1 => $m::log_gamma,
                _ => unreachable!("pinned math operation"),
            };
            for (&x, out) in input.iter().zip(out) {
                *out = kernel(x);
            }
        }
    };
}
forward!(single, f32, fairway_math_gamma_f32);
forward!(double, f64, fairway_math_gamma_f64);
