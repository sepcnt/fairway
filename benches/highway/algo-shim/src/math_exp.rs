//! Pinned exp-family test boundary.

use core::slice;
use fairway::math::exp::{double, single};

macro_rules! forward {
    ($m:ident, $f:ty, $ffi:ident) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $ffi(op: u32, input: *const $f, out: *mut $f, lanes: usize) {
            let input = unsafe { slice::from_raw_parts(input, lanes) };
            let out = unsafe { slice::from_raw_parts_mut(out, lanes) };
            let kernel = match op {
                0 => $m::exp,
                1 => $m::exp2,
                2 => $m::expm1,
                3 => $m::fast_exp::<true>,
                4 => $m::fast_exp2::<true>,
                5 => $m::fast_exp::<false>,
                6 => $m::fast_exp2::<false>,
                _ => unreachable!("pinned math operation"),
            };
            for (&x, out) in input.iter().zip(out) {
                *out = kernel(x);
            }
        }
    };
}
forward!(single, f32, fairway_math_exp_f32);
forward!(double, f64, fairway_math_exp_f64);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fairway_simd::x86::Avx512Scale;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::{Avx512, f32x8, f32x16, f64x4, f64x8};

use fearless_simd::{f32x4, f64x2, prelude::*};

macro_rules! evaluate_for_op {
    ($op:expr, $evaluate:ident, $v:expr) => {
        match $op {
            0 => $evaluate::<_, _, 0>($v),
            1 => $evaluate::<_, _, 1>($v),
            2 => $evaluate::<_, _, 2>($v),
            3 => $evaluate::<_, _, 3>($v),
            4 => $evaluate::<_, _, 4>($v),
            5 => $evaluate::<_, _, 5>($v),
            6 => $evaluate::<_, _, 6>($v),
            _ => unreachable!("pinned operation"),
        }
    };
}

macro_rules! packet {
    ($module:ident, $t:ty, $ffi:ident, $apply:ident, $evaluate:ident, $apply_z4:ident, $evaluate_z4:ident;
        $min:ident, $low_len:literal, $middle:ident, $mid_len:literal, $wide:ident) => {
        #[inline(always)]
        fn $evaluate<S, V, const OP: u32>(v: V) -> V
        where
            S: Simd,
            V: SimdFloat<S, Element = $t>,
        {
            match OP {
                0 => $module::vector_exp::<S, V, false, false, true>(v),
                1 => $module::vector_exp::<S, V, true, false, true>(v),
                2 => $module::vector_expm1::<S, V>(v),
                3 => $module::vector_exp::<S, V, false, true, true>(v),
                4 => $module::vector_exp::<S, V, true, true, true>(v),
                5 => $module::vector_fast_exp_normal::<S, V, false>(v),
                6 => $module::vector_fast_exp_normal::<S, V, true>(v),
                _ => unreachable!("pinned operation"),
            }
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[inline(always)]
        fn $evaluate_z4<V, const OP: u32>(v: V) -> V
        where
            V: SimdFloat<Avx512, Element = $t> + Avx512Scale,
        {
            match OP {
                0 => $module::vector_exp_avx512::<V, false, false, true>(v),
                3 => $module::vector_exp_avx512::<V, false, true, true>(v),
                4 => $module::vector_exp_avx512::<V, true, true, true>(v),
                _ => $evaluate::<Avx512, V, OP>(v),
            }
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[inline(always)]
        fn $apply_z4<V>(s: Avx512, op: u32, input: &[$t], out: &mut [$t])
        where
            V: SimdFloat<Avx512, Element = $t> + Avx512Scale,
        {
            $apply(s, input, out, |v| match op {
                0 => $evaluate_z4::<V, 0>(v),
                3 => $evaluate_z4::<V, 3>(v),
                4 => $evaluate_z4::<V, 4>(v),
                _ => evaluate_for_op!(op, $evaluate, v),
            });
        }

        #[inline(always)]
        fn $apply<S, V>(s: S, input: &[$t], out: &mut [$t], evaluate: impl FnOnce(V) -> V)
        where
            S: Simd,
            V: SimdFloat<S, Element = $t>,
        {
            let v = if input.len() == V::LEN {
                V::from_slice(s, input)
            } else {
                V::from_fn(s, |i| input.get(i).copied().unwrap_or(0.0))
            };
            let value = evaluate(v);
            if out.len() == V::LEN {
                value.store_slice(out);
            } else {
                for (i, lane) in out.iter_mut().enumerate() {
                    *lane = value[i];
                }
            }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn $ffi(op: u32, input: *const $t, output: *mut $t, lanes: usize) {
            let input = unsafe { slice::from_raw_parts(input, lanes) };
            let output = unsafe { slice::from_raw_parts_mut(output, lanes) };
            fairytile::select_simd!(
                s,
                avx512 => s.vectorize(#[inline(always)] || {
                    if lanes <= $low_len { $apply_z4::<$min<_>>(s, op, input, output); }
                    else if lanes <= $mid_len { $apply_z4::<$middle<_>>(s, op, input, output); }
                    else { $apply_z4::<$wide<_>>(s, op, input, output); }
                }),
                avx2 => s.vectorize(#[inline(always)] || {
                    if lanes <= $low_len {
                        $apply::<_, $min<_>>(s, input, output, |v| evaluate_for_op!(op, $evaluate, v));
                    } else {
                        $apply::<_, $middle<_>>(s, input, output, |v| evaluate_for_op!(op, $evaluate, v));
                    }
                }),
                portable => s.vectorize(#[inline(always)] || {
                    // A scalable Highway descriptor may span several fixed-width packets.
                    for (input, output) in input.chunks($low_len).zip(output.chunks_mut($low_len)) {
                        $apply::<_, $min<_>>(s, input, output, |v| evaluate_for_op!(op, $evaluate, v));
                    }
                }),
                scalar => {
                    let f = match op {
                        0 => $module::exp,
                        1 => $module::exp2,
                        2 => $module::expm1,
                        3 => $module::fast_exp::<true>,
                        4 => $module::fast_exp2::<true>,
                        5 => $module::fast_exp::<false>,
                        6 => $module::fast_exp2::<false>,
                        _ => unreachable!("pinned operation"),
                    };
                    for (&x, out) in input.iter().zip(output) { *out = f(x); }
                },
            );
        }
    };
}

packet!(single, f32, fairway_math_packet_f32, apply_f32, evaluate_f32, apply_z4_f32, evaluate_z4_f32; f32x4, 4, f32x8, 8, f32x16);
packet!(double, f64, fairway_math_packet_f64, apply_f64, evaluate_f64, apply_z4_f64, evaluate_z4_f64; f64x2, 2, f64x4, 4, f64x8);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[path = "math_exp_native.rs"]
mod native;

#[cfg(target_arch = "aarch64")]
mod neon_native {
    use fearless_simd::{Level, Neon, f32x4, f64x2, prelude::*};

    #[unsafe(no_mangle)]
    extern "C" fn fairway_math_native_neon_supported() -> bool {
        Level::new().as_neon().is_some()
    }

    macro_rules! entries {
        ($t:ty, $v:ident, $evaluate:ident; $(($name:ident, $op:literal)),+ $(,)?) => {
            $(
                // The fixture selects NEON before handing out this timed callback.
                #[unsafe(no_mangle)]
                #[target_feature(enable = "neon")]
                unsafe extern "C" fn $name(x: f64) -> u64 {
                    let input = $v::splat(Neon::assume_supported(), x as $t);
                    super::$evaluate::<_, _, $op>(input)[0].to_bits() as u64
                }
            )+
        };
    }

    entries!(f32, f32x4, evaluate_f32;
        (fairway_exp_neon_f32x4, 0), (fairway_exp2_neon_f32x4, 1),
        (fairway_fastexp_neon_f32x4, 3), (fairway_fastexp2_neon_f32x4, 4),
        (fairway_fastexpnormal_neon_f32x4, 5), (fairway_fastexp2normal_neon_f32x4, 6));
    entries!(f64, f64x2, evaluate_f64;
        (fairway_exp_neon_f64x2, 0), (fairway_exp2_neon_f64x2, 1),
        (fairway_fastexp_neon_f64x2, 3), (fairway_fastexp2_neon_f64x2, 4),
        (fairway_fastexpnormal_neon_f64x2, 5), (fairway_fastexp2normal_neon_f64x2, 6));
}
