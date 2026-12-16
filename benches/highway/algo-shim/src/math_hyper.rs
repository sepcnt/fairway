//! Frozen hyperbolic test boundary.

use core::slice;
use fairway::math::hyper::{double, single};

macro_rules! forward {
    ($m:ident, $f:ty, $ffi:ident) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $ffi(op: u32, input: *const $f, out: *mut $f, lanes: usize) {
            let input = unsafe { slice::from_raw_parts(input, lanes) };
            let out = unsafe { slice::from_raw_parts_mut(out, lanes) };
            let kernel = match op {
                0 => $m::acosh,
                1 => $m::asinh,
                2 => $m::atanh,
                3 => $m::sinh,
                4 => $m::cosh,
                5 => $m::tanh,
                6 => $m::fast_tanh,
                _ => unreachable!("pinned math operation"),
            };
            for (&x, out) in input.iter().zip(out) {
                *out = kernel(x);
            }
        }
    };
}
forward!(single, f32, fairway_math_hyper_f32);
forward!(double, f64, fairway_math_hyper_f64);
