//! Exact hyperbolic acceptance using the vector kernels.

use core::slice;
use fairway::math::hyper::{double, single};
use fearless_simd::{f32x4, f32x8, f32x16, f64x2, f64x4, f64x8, prelude::*};

macro_rules! implement {
    ($m:ident, $t:ty, $ffi:ident, $run:ident, $eval:ident;
     $small:ident, $s:literal, $medium:ident, $mid:literal, $wide:ident) => {
        #[inline(always)]
        fn $eval<S, V, const OP: u32>(v: V) -> V
        where
            S: Simd,
            V: SimdFloat<S, Element = $t>,
        {
            if OP == 5 {
                $m::vector_tanh::<S, V>(v)
            } else {
                $m::vector_fast_tanh::<S, V>(v)
            }
        }

        #[inline(always)]
        fn $run<S, V>(s: S, op: u32, input: &[$t], output: &mut [$t])
        where
            S: Simd,
            V: SimdFloat<S, Element = $t>,
        {
            for (input, output) in input.chunks(V::LEN).zip(output.chunks_mut(V::LEN)) {
                let v = if input.len() == V::LEN {
                    V::from_slice(s, input)
                } else {
                    V::from_fn(s, |i| input.get(i).copied().unwrap_or(0.0))
                };
                let v = match op {
                    0 => $m::vector_acosh::<S, V>(v),
                    1 => $m::vector_asinh::<S, V>(v),
                    2 => $m::vector_atanh::<S, V>(v),
                    3 => $m::vector_sinh::<S, V>(v),
                    4 => $m::vector_cosh::<S, V>(v),
                    5 => $eval::<S, V, 5>(v),
                    6 => $eval::<S, V, 6>(v),
                    _ => unreachable!("pinned hyperbolic operation"),
                };
                if output.len() == V::LEN {
                    v.store_slice(output);
                } else {
                    for (i, lane) in output.iter_mut().enumerate() { *lane = v[i]; }
                }
            }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn $ffi(op: u32, raw_in: *const $t, raw_out: *mut $t, lanes: usize) {
            let input = unsafe { slice::from_raw_parts(raw_in, lanes) };
            let output = unsafe { slice::from_raw_parts_mut(raw_out, lanes) };
            let scalar = match op {
                0 => $m::acosh,
                1 => $m::asinh,
                2 => $m::atanh,
                3 => $m::sinh,
                4 => $m::cosh,
                5 => $m::tanh,
                6 => $m::fast_tanh,
                _ => unreachable!("pinned operation"),
            };
            fairytile::select_simd!(
                token,
                simd => token.vectorize(#[inline(always)] || {
                    if lanes <= $s { $run::<_, $small<_>>(token, op, input, output); }
                    else if lanes <= $mid { $run::<_, $medium<_>>(token, op, input, output); }
                    else { $run::<_, $wide<_>>(token, op, input, output); }
                }),
                scalar => for (&x, out) in input.iter().zip(output) { *out = scalar(x); },
            );
        }
    };
}
implement!(single, f32, fairway_math_hyper_packet_f32, run_f32, evaluate_f32; f32x4, 4, f32x8, 8, f32x16);
implement!(double, f64, fairway_math_hyper_packet_f64, run_f64, evaluate_f64; f64x2, 2, f64x4, 4, f64x8);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[path = "math_hyper_native.rs"]
mod native;

#[cfg(target_arch = "aarch64")]
mod neon_native {
    use fearless_simd::{Neon, f32x4, f64x2, prelude::*};

    macro_rules! entries {
        ($t:ty, $v:ident, $evaluate:ident, $widen:expr; $(($name:ident, $op:literal)),+ $(,)?) => {
            $(
                // The fixture selects NEON before returning the measured callback.
                #[unsafe(no_mangle)]
                #[target_feature(enable = "neon")]
                unsafe extern "C" fn $name(x: f64) -> u64 {
                    let input = $v::splat(Neon::assume_supported(), x as $t);
                    ($widen)(super::$evaluate::<_, _, $op>(input)[0].to_bits())
                }
            )+
        };
    }

    entries!(f32, f32x4, evaluate_f32, u64::from;
        (fairway_hyper_tanh_neon_f32x4, 5), (fairway_hyper_fasttanh_neon_f32x4, 6));
    entries!(f64, f64x2, evaluate_f64, core::convert::identity;
        (fairway_hyper_tanh_neon_f64x2, 5), (fairway_hyper_fasttanh_neon_f64x2, 6));
}
