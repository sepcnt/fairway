//! Relays precisely the six frozen trigonometric correctness groups.
use super::math_atan_packet::load;
use core::slice;
use fairway::math::trig::{asin, sin, tan};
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
                    0 => asin::$m::vector_acos::<S, V>(x),
                    1 => asin::$m::vector_asin::<S, V>(x),
                    2 => sin::$m::vector::<S, V, true>(x),
                    3 => sin::$m::vector::<S, V, false>(x),
                    4 => tan::$m::vector_sin_cos::<S, V>(x).0,
                    5 => tan::$m::vector_sin_cos::<S, V>(x).1,
                    _ => unreachable!("pinned trig operation"),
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
                    0 => asin::$m::acos,
                    1 => asin::$m::asin,
                    2 => sin::$m::cos,
                    3 => sin::$m::sin,
                    4 => |x| tan::$m::sin_cos(x).0,
                    5 => |x| tan::$m::sin_cos(x).1,
                    _ => unreachable!("pinned trig operation"),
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
adapter!(single, f32, fairway_math_trig_f32, run_f32; f32x4, 4, f32x8, 8, f32x16);
adapter!(double, f64, fairway_math_trig_f64, run_f64; f64x2, 2, f64x4, 4, f64x8);
