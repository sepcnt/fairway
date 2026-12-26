//! Packet forwarding for exact original logarithm accuracy.

use core::slice;
use fairway::math::log::{double, single};
use fearless_simd::{f32x4, f64x2, prelude::*};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fairway_simd::x86::Avx512LogReduce;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::{Avx512, f32x8, f32x16, f64x4, f64x8};

#[inline(always)]
fn load<S: Simd, V: SimdBase<S>>(s: S, input: &[V::Element], pad: V::Element) -> V {
    if input.len() == V::LEN {
        V::from_slice(s, input)
    } else {
        V::from_fn(s, |i| input.get(i).copied().unwrap_or(pad))
    }
}

#[inline(always)]
fn store<S: Simd, V: SimdBase<S>>(v: V, out: &mut [V::Element]) {
    if out.len() == V::LEN {
        v.store_slice(out);
    } else {
        for (i, lane) in out.iter_mut().enumerate() {
            *lane = v[i];
        }
    }
}

macro_rules! dispatch_ops {
    ($fun:ident, ($($generic:tt)*), $op:expr, $v:expr) => {
        match $op {
            0 => $fun::<$($generic)*, 0>($v),
            1 => $fun::<$($generic)*, 1>($v),
            2 => $fun::<$($generic)*, 2>($v),
            3 => $fun::<$($generic)*, 3>($v),
            4 => $fun::<$($generic)*, 4>($v),
            5 => $fun::<$($generic)*, 5>($v),
            6 => $fun::<$($generic)*, 6>($v),
            7 => $fun::<$($generic)*, 7>($v),
            8 => $fun::<$($generic)*, 8>($v),
            9 => $fun::<$($generic)*, 9>($v),
            10 => $fun::<$($generic)*, 10>($v),
            11 => $fun::<$($generic)*, 11>($v),
            _ => unreachable!("pinned log opcode"),
        }
    };
}

macro_rules! implement {
    ($module:ident, $t:ty, $ffi:ident, $evaluate:ident, $chunk:ident, $native:ident, $native_chunk:ident;
     $small:ident, $small_len:literal, $medium:ident, $medium_len:literal, $large:ident) => {
        #[inline(always)]
        fn $evaluate<S, V, const OP: u32>(v: V) -> V
        where
            S: Simd,
            V: SimdFloat<S, Element = $t>,
        {
            match OP {
                0 => $module::vector_log::<S, V, false, 0, true>(v),
                1 => $module::vector_log::<S, V, false, 1, true>(v),
                2 => $module::vector_log::<S, V, false, 2, true>(v),
                3 => $module::vector_log1p::<S, V, false, true>(v),
                4 => $module::vector_log::<S, V, true, 0, true>(v),
                5 => $module::vector_log::<S, V, true, 1, true>(v),
                6 => $module::vector_log::<S, V, true, 2, true>(v),
                7 => $module::vector_log1p::<S, V, true, true>(v),
                8 => $module::vector_fast_log_positive_normal::<S, V, 0>(v),
                9 => $module::vector_fast_log_positive_normal::<S, V, 1>(v),
                10 => $module::vector_fast_log_positive_normal::<S, V, 2>(v),
                11 => $module::vector_log1p::<S, V, true, false>(v),
                _ => unreachable!("pinned log opcode"),
            }
        }

        #[inline(always)]
        fn $chunk<S, V>(s: S, op: u32, input: &[$t], out: &mut [$t])
        where
            S: Simd,
            V: SimdFloat<S, Element = $t>,
        {
            let v = load::<S, V>(s, input, 1.0);
            store::<S, V>(dispatch_ops!($evaluate, (S, V), op, v), out);
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[inline(always)]
        fn $native<V, const OP: u32>(x: V) -> V
        where
            V: SimdFloat<Avx512, Element = $t> + Avx512LogReduce,
        {
            match OP {
                4 => $module::vector_fast_log_avx512::<V, 0>(x),
                5 => $module::vector_fast_log_avx512::<V, 1>(x),
                6 => $module::vector_fast_log_avx512::<V, 2>(x),
                7 | 11 => $module::vector_fast_log1p_avx512(x),
                8 => $module::vector_fast_log_positive_normal_avx512::<V, 0>(x),
                9 => $module::vector_fast_log_positive_normal_avx512::<V, 1>(x),
                10 => $module::vector_fast_log_positive_normal_avx512::<V, 2>(x),
                _ => $evaluate::<Avx512, V, OP>(x),
            }
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[inline(always)]
        fn $native_chunk<V>(s: Avx512, op: u32, input: &[$t], out: &mut [$t])
        where
            V: SimdFloat<Avx512, Element = $t> + Avx512LogReduce,
        {
            let v = load::<Avx512, V>(s, input, 1.0);
            store::<Avx512, V>(dispatch_ops!($native, (V), op, v), out);
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn $ffi(op: u32, input: *const $t, output: *mut $t, lanes: usize) {
            let input = unsafe { slice::from_raw_parts(input, lanes) };
            let output = unsafe { slice::from_raw_parts_mut(output, lanes) };
            fairytile::select_simd!(
                s,
                avx512 => s.vectorize(#[inline(always)] || {
                    if lanes <= $small_len { $native_chunk::<$small<_>>(s, op, input, output); }
                    else if lanes <= $medium_len { $native_chunk::<$medium<_>>(s, op, input, output); }
                    else { $native_chunk::<$large<_>>(s, op, input, output); }
                }),
                avx2 => s.vectorize(#[inline(always)] || {
                    if lanes <= $small_len { $chunk::<_, $small<_>>(s, op, input, output); }
                    else if lanes <= $medium_len { $chunk::<_, $medium<_>>(s, op, input, output); }
                    else { $chunk::<_, $large<_>>(s, op, input, output); }
                }),
                portable => s.vectorize(#[inline(always)] || {
                    // A scalable Highway descriptor may span several fixed-width packets.
                    for (input, output) in input.chunks($small_len).zip(output.chunks_mut($small_len)) {
                        $chunk::<_, $small<_>>(s, op, input, output);
                    }
                }),
                scalar => {
                    let eval = match op {
                        0 => $module::ln,
                        1 => $module::log2,
                        2 => $module::log10,
                        3 => $module::ln_1p,
                        4 => $module::fast_ln::<true>,
                        5 => $module::fast_log2::<true>,
                        6 => $module::fast_log10::<true>,
                        7 => $module::fast_ln_1p::<true>,
                        8 => $module::fast_ln::<false>,
                        9 => $module::fast_log2::<false>,
                        10 => $module::fast_log10::<false>,
                        11 => $module::fast_ln_1p::<false>,
                        _ => unreachable!("pinned log opcode"),
                    };
                    for (&x, lane) in input.iter().zip(output) { *lane = eval(x); }
                },
            );
        }
    };
}

implement!(single, f32, fairway_math_log_packet_f32, evaluate_f32, apply_f32, native_f32, apply_native_f32; f32x4, 4, f32x8, 8, f32x16);
implement!(double, f64, fairway_math_log_packet_f64, evaluate_f64, apply_f64, native_f64, apply_native_f64; f64x2, 2, f64x4, 4, f64x8);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[path = "math_log_native.rs"]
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
        (fairway_log_ln_neon_f32x4, 0),
        (fairway_log_log2_neon_f32x4, 1),
        (fairway_log_log10_neon_f32x4, 2),
        (fairway_log_log1p_neon_f32x4, 3),
        (fairway_log_fastln_neon_f32x4, 4),
        (fairway_log_fastlog2_neon_f32x4, 5),
        (fairway_log_fastlog10_neon_f32x4, 6),
        (fairway_log_fastlog1p_neon_f32x4, 7),
        (fairway_log_fastlnnormal_neon_f32x4, 8),
        (fairway_log_fastlog2normal_neon_f32x4, 9),
        (fairway_log_fastlog10normal_neon_f32x4, 10),
        (fairway_log_fastlog1pnormal_neon_f32x4, 11));

    entries!(f64, f64x2, evaluate_f64, core::convert::identity;
        (fairway_log_ln_neon_f64x2, 0),
        (fairway_log_log2_neon_f64x2, 1),
        (fairway_log_log10_neon_f64x2, 2),
        (fairway_log_log1p_neon_f64x2, 3),
        (fairway_log_fastln_neon_f64x2, 4),
        (fairway_log_fastlog2_neon_f64x2, 5),
        (fairway_log_fastlog10_neon_f64x2, 6),
        (fairway_log_fastlog1p_neon_f64x2, 7),
        (fairway_log_fastlnnormal_neon_f64x2, 8),
        (fairway_log_fastlog2normal_neon_f64x2, 9),
        (fairway_log_fastlog10normal_neon_f64x2, 10),
        (fairway_log_fastlog1pnormal_neon_f64x2, 11));
}
