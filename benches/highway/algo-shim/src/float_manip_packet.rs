//! Original FloatManip forwarding to the portable kernels.
use super::math_atan_packet::load;
use core::slice;
use fairway::math::float_manip::{double, single};
use fearless_simd::{f32x4, f32x8, f32x16, f64x2, f64x4, f64x8, prelude::*};

#[inline(always)]
fn write<S, V>(value: V, output: &mut [V::Element])
where
    S: Simd,
    V: SimdBase<S>,
{
    if output.len() == V::LEN {
        value.store_slice(output);
    } else {
        for (i, item) in output.iter_mut().enumerate() {
            *item = value[i];
        }
    }
}

macro_rules! choose {
    ($n:ident, $lo:literal, $hi:literal; $narrow:ident, $mid:ident, $wide:ident;
     $call:ident, $fallback:block; $($arg:expr),+) => {
        fairytile::select_simd!(
            s,
            simd => s.vectorize(#[inline(always)] || {
                if $n <= $lo { $call::<_, $narrow<_>>(s, $($arg),+); }
                else if $n <= $hi { $call::<_, $mid<_>>(s, $($arg),+); }
                else { $call::<_, $wide<_>>(s, $($arg),+); }
            }),
            scalar => $fallback,
        );
    };
}

macro_rules! adapter {
    ($m:ident, $f:ty, $i:ty; $narrow:ident, $lo:literal, $mid:ident, $hi:literal, $wide:ident;
     $namespace:ident; $ilogb:ident, $logb:ident, $modf:ident, $next:ident) => {
        mod $namespace {
            use super::*;

            #[inline(always)]
            fn ilogb<S, V>(s: S, x: &[$f], out: &mut [$i])
            where
                S: Simd,
                V: SimdFloat<S, Element = $f>,
                <V::Bits as SimdInt<S>>::Signed: SimdBase<S, Element = $i>,
            {
                for (x, out) in x.chunks(V::LEN).zip(out.chunks_mut(V::LEN)) {
                    write::<S, _>($m::vector_ilogb::<S, V>(load::<S, V>(s, x)), out);
                }
            }

            #[inline(always)]
            fn logb<S: Simd, V: SimdFloat<S, Element = $f>>(s: S, x: &[$f], out: &mut [$f]) {
                for (x, out) in x.chunks(V::LEN).zip(out.chunks_mut(V::LEN)) {
                    write::<S, _>($m::vector_logb::<S, V>(load::<S, V>(s, x)), out);
                }
            }

            #[inline(always)]
            fn modf<S: Simd, V: SimdFloat<S, Element = $f>>(
                s: S, x: &[$f], fraction: &mut [$f], integral: &mut [$f],
            ) {
                for (x, (fraction, integral)) in x
                    .chunks(V::LEN)
                    .zip(fraction.chunks_mut(V::LEN).zip(integral.chunks_mut(V::LEN)))
                {
                    let (f, i) = $m::vector_modf::<S, V>(load::<S, V>(s, x));
                    write::<S, _>(f, fraction);
                    write::<S, _>(i, integral);
                }
            }

            #[inline(always)]
            fn next<S: Simd, V: SimdFloat<S, Element = $f>>(s: S, x: &[$f], y: &[$f], out: &mut [$f]) {
                for ((x, y), out) in x
                    .chunks(V::LEN)
                    .zip(y.chunks(V::LEN))
                    .zip(out.chunks_mut(V::LEN))
                {
                    let result = $m::vector_next_after::<S, V>(load::<S, V>(s, x), load::<S, V>(s, y));
                    write::<S, _>(result, out);
                }
            }

            // SAFETY for the bridges below: matching, disjoint n-lane arrays
            // are supplied by the original Highway accuracy fixtures.
            #[unsafe(no_mangle)]
            unsafe extern "C" fn $ilogb(x: *const $f, out: *mut $i, n: usize) {
                let x = unsafe { slice::from_raw_parts(x, n) };
                let out = unsafe { slice::from_raw_parts_mut(out, n) };
                choose!(n, $lo, $hi; $narrow, $mid, $wide; ilogb, {
                    for (&x, out) in x.iter().zip(out) { *out = $m::ilogb(x); }
                }; x, out);
            }

            #[unsafe(no_mangle)]
            unsafe extern "C" fn $logb(x: *const $f, out: *mut $f, n: usize) {
                let x = unsafe { slice::from_raw_parts(x, n) };
                let out = unsafe { slice::from_raw_parts_mut(out, n) };
                choose!(n, $lo, $hi; $narrow, $mid, $wide; logb, {
                    for (&x, out) in x.iter().zip(out) { *out = $m::logb(x); }
                }; x, out);
            }

            #[unsafe(no_mangle)]
            unsafe extern "C" fn $modf(x: *const $f, fraction: *mut $f, integral: *mut $f, n: usize) {
                let x = unsafe { slice::from_raw_parts(x, n) };
                let fraction = unsafe { slice::from_raw_parts_mut(fraction, n) };
                let integral = unsafe { slice::from_raw_parts_mut(integral, n) };
                choose!(n, $lo, $hi; $narrow, $mid, $wide; modf, {
                    for (&x, (f, i)) in x.iter().zip(fraction.iter_mut().zip(integral)) {
                        (*f, *i) = $m::modf(x);
                    }
                }; x, fraction, integral);
            }

            #[unsafe(no_mangle)]
            unsafe extern "C" fn $next(x: *const $f, y: *const $f, out: *mut $f, n: usize) {
                let x = unsafe { slice::from_raw_parts(x, n) };
                let y = unsafe { slice::from_raw_parts(y, n) };
                let out = unsafe { slice::from_raw_parts_mut(out, n) };
                choose!(n, $lo, $hi; $narrow, $mid, $wide; next, {
                    for ((&x, &y), out) in x.iter().zip(y).zip(out) { *out = $m::next_after(x, y); }
                }; x, y, out);
            }
        }
    };
}

adapter!(single, f32, i32; f32x4, 4, f32x8, 8, f32x16; packet_f32;
    fairway_ilogb_packet_f32, fairway_logb_packet_f32, fairway_modf_packet_f32, fairway_nextafter_packet_f32);
adapter!(double, f64, i64; f64x2, 2, f64x4, 4, f64x8; packet_f64;
    fairway_ilogb_packet_f64, fairway_logb_packet_f64, fairway_modf_packet_f64, fairway_nextafter_packet_f64);
