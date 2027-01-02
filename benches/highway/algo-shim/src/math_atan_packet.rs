//! Original accuracy fixture using the same kernels as native Criterion callbacks.
use core::slice;
use fairway::math::trig::atan::{double, single};
use fearless_simd::{f32x4, f32x8, f32x16, f64x2, f64x4, f64x8, prelude::*};

#[inline(always)]
pub(super) fn load<S, V>(token: S, input: &[V::Element]) -> V
where
    S: Simd,
    V: SimdFloat<S>,
    V::Element: Default,
{
    if input.len() == V::LEN {
        V::from_slice(token, input)
    } else {
        V::from_fn(token, |i| input.get(i).copied().unwrap_or_default())
    }
}

macro_rules! adapter {
    ($m:ident, $f:ty, $ffi:ident, $run:ident;
     $small:ident, $lo:literal, $medium:ident, $hi:literal, $wide:ident) => {
        #[inline(always)]
        fn $run<S, V>(token: S, op: u32, arg: &[$f], x: Option<&[$f]>, out: &mut [$f])
        where
            S: Simd,
            V: SimdFloat<S, Element = $f>,
        {
            let mut rhs = x.map(|x| x.chunks(V::LEN));
            for (arg, out) in arg.chunks(V::LEN).zip(out.chunks_mut(V::LEN)) {
                let x = rhs.as_mut().and_then(Iterator::next);
                let v = load::<S, V>(token, arg);
                let got = match (op, x) {
                    (0, None) => $m::vector_atan::<S, V, false, false>(v),
                    (1, None) => $m::vector_atan::<S, V, true, false>(v),
                    (2, None) => $m::vector_atan::<S, V, true, true>(v),
                    (0, Some(x)) => $m::vector_atan2::<S, V, false>(v, load::<S, V>(token, x)),
                    (1, Some(x)) => $m::vector_atan2::<S, V, true>(v, load::<S, V>(token, x)),
                    _ => unreachable!("pinned arctangent operation"),
                };
                if out.len() == V::LEN {
                    got.store_slice(out);
                } else {
                    for (i, lane) in out.iter_mut().enumerate() {
                        *lane = got[i];
                    }
                }
            }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn $ffi(op: u32, arg: *const $f, x: *const $f, out: *mut $f, n: usize) {
            // SAFETY: supplied by the fixture as disjoint arrays, or null for absent x.
            let arg = unsafe { slice::from_raw_parts(arg, n) };
            let x = (!x.is_null()).then(|| unsafe { slice::from_raw_parts(x, n) });
            let out = unsafe { slice::from_raw_parts_mut(out, n) };
            fairytile::select_simd!(
                token,
                simd => token.vectorize(#[inline(always)] || {
                    if n <= $lo { $run::<_, $small<_>>(token, op, arg, x, out); }
                    else if n <= $hi { $run::<_, $medium<_>>(token, op, arg, x, out); }
                    else { $run::<_, $wide<_>>(token, op, arg, x, out); }
                }),
                scalar => {
                    for (i, (&arg, out)) in arg.iter().zip(out).enumerate() {
                        *out = match (op, x) {
                            (0, None) => $m::atan(arg),
                            (1, None) => $m::fast_atan(arg),
                            (2, None) => $m::fast_atan_positive(arg),
                            (0, Some(x)) => $m::atan2(arg, x[i]),
                            (1, Some(x)) => $m::fast_atan2(arg, x[i]),
                            _ => unreachable!("pinned arctangent operation"),
                        };
                    }
                },
            );
        }
    };
}
adapter!(single, f32, fairway_math_atan_packet_f32, run_f32; f32x4, 4, f32x8, 8, f32x16);
adapter!(double, f64, fairway_math_atan_packet_f64, run_f64; f64x2, 2, f64x4, 4, f64x8);
