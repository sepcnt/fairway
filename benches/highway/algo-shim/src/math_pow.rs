//! Exact original Pow and FastPow acceptance boundary (no benchmark in the pin).
use super::math_atan_packet::load;
use core::slice;
use fairway::math::pow::{double, single};
use fearless_simd::{f32x4, f32x8, f32x16, f64x2, f64x4, f64x8, prelude::*};

macro_rules! adapter {
    ($m:ident, $f:ty, $ffi:ident, $run:ident;
     $short:ident, $lo:literal, $medium:ident, $hi:literal, $wide:ident) => {
        #[inline(always)]
        fn $run<S, V>(s: S, fast: bool, a: &[$f], b: &[$f], out: &mut [$f])
        where
            S: Simd,
            V: SimdFloat<S, Element = $f>,
        {
            for ((a, b), out) in a.chunks(V::LEN).zip(b.chunks(V::LEN)).zip(out.chunks_mut(V::LEN)) {
                let a = load::<S, V>(s, a);
                let b = load::<S, V>(s, b);
                let v = if fast { $m::vector_fast_pow::<S, V, true>(a, b) }
                    else { $m::vector_pow::<S, V>(a, b) };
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
            native: bool, fast: bool, a: *const $f, b: *const $f, out: *mut $f, n: usize,
        ) {
            // SAFETY: the accuracy fixture supplies three disjoint arrays of n elements.
            let a = unsafe { slice::from_raw_parts(a, n) };
            let b = unsafe { slice::from_raw_parts(b, n) };
            let out = unsafe { slice::from_raw_parts_mut(out, n) };
            let scalar = |out: &mut [$f]| {
                for ((&a, &b), x) in a.iter().zip(b).zip(out) {
                    *x = if fast { $m::fast_pow::<true>(a, b) } else { $m::pow(a, b) };
                }
            };
            if native {
                fairytile::select_simd!(
                    s,
                    simd => s.vectorize(#[inline(always)] || {
                        if n <= $lo { $run::<_, $short<_>>(s, fast, a, b, out); }
                        else if n <= $hi { $run::<_, $medium<_>>(s, fast, a, b, out); }
                        else { $run::<_, $wide<_>>(s, fast, a, b, out); }
                    }),
                    scalar => scalar(out),
                );
            } else {
                scalar(out);
            }
        }
    };
}
adapter!(single, f32, fairway_math_pow_f32, run_f32; f32x4, 4, f32x8, 8, f32x16);
adapter!(double, f64, fairway_math_pow_f64, run_f64; f64x2, 2, f64x4, 4, f64x8);
