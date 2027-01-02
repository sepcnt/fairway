//! Pinned arctangent test boundary.

use core::slice;
use fairway::math::trig::atan::{double, single};

macro_rules! forward {
    ($m:ident, $f:ty, $unary:ident, $binary:ident) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $unary(op: u32, input: *const $f, out: *mut $f, lanes: usize) {
            let kernel = match op {
                0 => $m::atan,
                1 => $m::fast_atan,
                2 => $m::fast_atan_positive,
                _ => unreachable!("pinned unary arctangent operation"),
            };
            // SAFETY: the adapter passes separate, initialized input and output arrays.
            let input = unsafe { slice::from_raw_parts(input, lanes) };
            let out = unsafe { slice::from_raw_parts_mut(out, lanes) };
            for (&x, out) in input.iter().zip(out) {
                *out = kernel(x);
            }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn $binary(
            op: u32,
            y: *const $f,
            x: *const $f,
            out: *mut $f,
            lanes: usize,
        ) {
            let kernel = match op {
                0 => $m::atan2,
                1 => $m::fast_atan2,
                _ => unreachable!("pinned binary arctangent operation"),
            };
            // SAFETY: the adapter passes three separate arrays of this width.
            let y = unsafe { slice::from_raw_parts(y, lanes) };
            let x = unsafe { slice::from_raw_parts(x, lanes) };
            let out = unsafe { slice::from_raw_parts_mut(out, lanes) };
            for ((&y, &x), out) in y.iter().zip(x).zip(out) {
                *out = kernel(y, x);
            }
        }
    };
}
forward!(single, f32, fairway_math_atan_f32, fairway_math_atan2_f32);
forward!(double, f64, fairway_math_atan_f64, fairway_math_atan2_f64);
