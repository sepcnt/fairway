//! Native arctangent callbacks, selected once outside the timed loop.

use fairway::math::trig::atan::{double, single};
use fearless_simd::{f32x4, f64x2, prelude::*};

macro_rules! eval {
    (f32, $fn:ident < $($option:literal),+ > ($($v:expr),+)) =>
        { single::$fn::<_, _, $($option),+>($($v),+) };
    (f64, $fn:ident < $($option:literal),+ > ($($v:expr),+)) =>
        { double::$fn::<_, _, $($option),+>($($v),+) };
}
macro_rules! emit_shape {
    ($chip:ident, $features:literal, $isa:literal, $f:ident, $v:ident) => {
        emit_shape!(@unary $chip, $features, $isa, $f, $v; ("atan", false, false),
            ("fastatan", true, false), ("fastatanpositive", true, true));
        emit_shape!(@binary $chip, $features, $isa, $f, $v; ("atan2", false),
            ("fastatan2", true));
    };
    (@unary $chip:ident, $features:literal, $isa:literal, $f:ident, $v:ident;
     $(($name:literal, $fast:literal, $positive:literal)),+ $(,)?) => {$(
        const _: () = {
            #[unsafe(export_name = concat!("fairway_arctan_", $name, "_", $isa, "_", stringify!($v)))]
            #[target_feature(enable = $features)]
            unsafe extern "C" fn entry(x: f64) -> u64 {
                // SAFETY: the fixture checks hardware support before exposing the callback.
                let token = $chip::assume_supported();
                let x = $v::splat(token, x as $f);
                eval!($f, vector_atan<$fast, $positive>(x))[0].to_bits() as u64
            }
        };
    )+};
    (@binary $chip:ident, $features:literal, $isa:literal, $f:ident, $v:ident;
     $(($name:literal, $fast:literal)),+ $(,)?) => {$(
        const _: () = {
            #[unsafe(export_name = concat!("fairway_arctan_", $name, "_", $isa, "_", stringify!($v)))]
            #[target_feature(enable = $features)]
            unsafe extern "C" fn entry(y: f64, x: f64) -> u64 {
                // SAFETY: the fixture checks hardware support before exposing the callback.
                let token = $chip::assume_supported();
                let y = $v::splat(token, y as $f);
                let x = $v::splat(token, x as $f);
                eval!($f, vector_atan2<$fast>(y, x))[0].to_bits() as u64
            }
        };
    )+};
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    use super::*;
    use fearless_simd::{Avx2, Avx512, f32x8, f32x16, f64x4, f64x8};

    macro_rules! avx2 {
        ($f:ident, $v:ident) => {
            emit_shape!(
                Avx2,
                "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave",
                "a2",
                $f,
                $v
            );
        };
    }

    macro_rules! zen4 {
        ($f:ident, $v:ident) => {
            emit_shape!(Avx512, "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves", "z4", $f, $v);
        };
    }

    avx2!(f32, f32x4);
    avx2!(f32, f32x8);
    avx2!(f64, f64x2);
    avx2!(f64, f64x4);
    zen4!(f32, f32x4);
    zen4!(f32, f32x8);
    zen4!(f32, f32x16);
    zen4!(f64, f64x2);
    zen4!(f64, f64x4);
    zen4!(f64, f64x8);
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use fearless_simd::Neon;

    emit_shape!(Neon, "neon", "neon", f32, f32x4);
    emit_shape!(Neon, "neon", "neon", f64, f64x2);
}
