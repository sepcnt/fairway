//! Preselected callbacks for the pinned log benchmark names and shapes.

use fearless_simd::{Avx2, Avx512, f32x4, f32x8, f32x16, f64x2, f64x4, f64x8, prelude::*};

macro_rules! emit_shape {
    (@invoke Avx2, $eval:ident, $op:literal, $v:ident) => { super::$eval::<_, _, $op>($v) };
    (@invoke Avx512, $eval:ident, $op:literal, $v:ident) => { super::$eval::<_, $op>($v) };
    ($chip:ident, $features:literal, $isa:literal, $f:ty, $vector:ident, $eval:ident) => {
        emit_shape!(@one $chip, $features, $isa, $f, $vector, $eval;
            ("ln", 0), ("log2", 1), ("log10", 2), ("log1p", 3),
            ("fastln", 4), ("fastlog2", 5), ("fastlog10", 6), ("fastlog1p", 7),
            ("fastlnnormal", 8), ("fastlog2normal", 9),
            ("fastlog10normal", 10), ("fastlog1pnormal", 11),
        );
    };
    (@one $chip:ident, $features:literal, $isa:literal, $f:ty, $vector:ident, $eval:ident;
        $(($name:literal, $op:literal)),+ $(,)?) => {
        $(
            const _: () = {
                #[unsafe(export_name = concat!("fairway_log_", $name, "_", $isa, "_", stringify!($vector)))]
                #[target_feature(enable = $features)]
                unsafe extern "C" fn entry(x: f64) -> u64 {
                    let token = $chip::assume_supported();
                    let input = $vector::splat(token, x as $f);
                    (emit_shape!(@invoke $chip, $eval, $op, input))[0].to_bits() as u64
                }
            };
        )+
    };
}

macro_rules! avx2 {
    ($f:ty, $v:ident, $eval:ident) => {
        emit_shape!(
            Avx2,
            "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave",
            "a2",
            $f,
            $v,
            $eval
        );
    };
}

macro_rules! avx512 {
    ($f:ty, $v:ident, $eval:ident) => {
        emit_shape!(Avx512, "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves", "z4", $f, $v, $eval);
    };
}

avx2!(f32, f32x4, evaluate_f32);
avx2!(f32, f32x8, evaluate_f32);
avx2!(f64, f64x2, evaluate_f64);
avx2!(f64, f64x4, evaluate_f64);
avx512!(f32, f32x4, native_f32);
avx512!(f32, f32x8, native_f32);
avx512!(f32, f32x16, native_f32);
avx512!(f64, f64x2, native_f64);
avx512!(f64, f64x4, native_f64);
avx512!(f64, f64x8, native_f64);
