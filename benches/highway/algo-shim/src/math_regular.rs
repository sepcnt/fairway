//! Frozen cube-root, error-function, and cross-family signed-zero groups.
use super::math_atan_packet::load;
use core::slice;
use fairway::math::{
    cbrt, erf, hyper, log,
    trig::{asin, atan, sin, tan},
};
use fearless_simd::{f32x4, f32x8, f32x16, f64x2, f64x4, f64x8, prelude::*};

macro_rules! adapter {
    ($m:ident, $f:ty, $ffi:ident, $run:ident;
     $short:ident, $lo:literal, $medium:ident, $hi:literal, $wide:ident) => {
        #[inline(always)]
        fn $run<S, V>(s: S, op: u32, input: &[$f], out: &mut [$f])
        where
            S: Simd,
            V: SimdFloat<S, Element = $f>,
        {
            for (input, out) in input.chunks(V::LEN).zip(out.chunks_mut(V::LEN)) {
                let x = load::<S, V>(s, input);
                let v = match op {
                    0 => cbrt::$m::vector_cbrt::<S, V>(x),
                    1 => erf::$m::vector_erf::<S, V>(x),
                    2 => sin::$m::vector::<S, V, false>(x),
                    3 => tan::$m::vector_tan::<S, V>(x),
                    4 => asin::$m::vector_asin::<S, V>(x),
                    5 => atan::$m::vector_atan::<S, V, false, false>(x),
                    8 => log::$m::vector_log1p::<S, V, false, true>(x),
                    10 => hyper::$m::vector_tanh::<S, V>(x),
                    6 => hyper::$m::vector_asinh::<S, V>(x),
                    7 => hyper::$m::vector_atanh::<S, V>(x),
                    9 => hyper::$m::vector_sinh::<S, V>(x),
                    _ => unreachable!("pinned special math operation"),
                };
                if out.len() == V::LEN {
                    v.store_slice(out);
                } else {
                    for (index, x) in out.iter_mut().enumerate() {
                        *x = v[index];
                    }
                }
            }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn $ffi(
            native: bool, op: u32, input: *const $f, out: *mut $f, n: usize,
        ) {
            // SAFETY: the C++ fixture supplies initialized, disjoint n-lane arrays.
            let input = unsafe { slice::from_raw_parts(input, n) };
            let out = unsafe { slice::from_raw_parts_mut(out, n) };
            let scalar = |out: &mut [$f]| {
                let apply: fn($f) -> $f = match op {
                    0 => cbrt::$m::cbrt,
                    1 => erf::$m::erf,
                    2 => sin::$m::sin,
                    3 => tan::$m::tan,
                    4 => asin::$m::asin,
                    5 => atan::$m::atan,
                    6 => hyper::$m::asinh,
                    7 => hyper::$m::atanh,
                    8 => log::$m::ln_1p,
                    9 => hyper::$m::sinh,
                    10 => hyper::$m::tanh,
                    _ => unreachable!("pinned special math operation"),
                };
                for (&x, y) in input.iter().zip(out) {
                    *y = apply(x);
                }
            };
            if native {
                fairytile::select_simd!(
                    s,
                    simd => s.vectorize(#[inline(always)] || {
                        if n <= $lo { $run::<_, $short<_>>(s, op, input, out); }
                        else if n <= $hi { $run::<_, $medium<_>>(s, op, input, out); }
                        else { $run::<_, $wide<_>>(s, op, input, out); }
                    }),
                    scalar => scalar(out),
                );
            } else {
                scalar(out);
            }
        }
    };
}
adapter!(single, f32, fairway_math_regular_f32, run_f32; f32x4, 4, f32x8, 8, f32x16);
adapter!(double, f64, fairway_math_regular_f64, run_f64; f64x2, 2, f64x4, 4, f64x8);
