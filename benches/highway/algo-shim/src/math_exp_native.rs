//! Preselected stock benchmark entries. Feature proofs are checked at setup.

use fearless_simd::{Avx2, Avx512, Level, f32x4, f32x8, f32x16, f64x2, f64x4, f64x8, prelude::*};

#[unsafe(no_mangle)]
extern "C" fn fairway_math_native_supported(avx512: bool) -> bool {
    let level = Level::new();
    if avx512 {
        level.as_avx512().is_some()
    } else {
        level.as_avx2().is_some()
    }
}

macro_rules! entries {
    (@invoke Avx2, $eval:ident, $op:literal, $v:ident) => { super::$eval::<_, _, $op>($v) };
    (@invoke Avx512, $eval:ident, $op:literal, $v:ident) => { super::$eval::<_, $op>($v) };
    ($chip:ident, $features:literal; $(($name:ident, $ty:ty, $vec:ident, $eval:ident, $op:literal)),+ $(,)?) => {
        $(
            #[unsafe(no_mangle)]
            #[target_feature(enable = $features)]
            unsafe extern "C" fn $name(x: f64) -> u64 {
                let token = $chip::assume_supported();
                let input = $vec::splat(token, x as $ty);
                (entries!(@invoke $chip, $eval, $op, input))[0].to_bits() as u64
            }
        )+
    };
}

macro_rules! width_entries {
    ($chip:ident, $features:literal, $t:ty, $v:ident, $eval:ident;
      $(($name:ident, $op:literal)),+ $(,)?) => {
        entries!($chip, $features; $(($name, $t, $v, $eval, $op)),+);
    };
}

macro_rules! avx2_entries {
    ($($entry:tt)*) => { width_entries!(Avx2, "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave", $($entry)*); };
}

avx2_entries!(f32, f32x4, evaluate_f32; (fairway_exp_a2_f32x4, 0), (fairway_exp2_a2_f32x4, 1), (fairway_fastexp_a2_f32x4, 3), (fairway_fastexp2_a2_f32x4, 4), (fairway_fastexpnormal_a2_f32x4, 5), (fairway_fastexp2normal_a2_f32x4, 6));
avx2_entries!(f32, f32x8, evaluate_f32; (fairway_exp_a2_f32x8, 0), (fairway_exp2_a2_f32x8, 1), (fairway_fastexp_a2_f32x8, 3), (fairway_fastexp2_a2_f32x8, 4), (fairway_fastexpnormal_a2_f32x8, 5), (fairway_fastexp2normal_a2_f32x8, 6));
avx2_entries!(f64, f64x2, evaluate_f64; (fairway_exp_a2_f64x2, 0), (fairway_exp2_a2_f64x2, 1), (fairway_fastexp_a2_f64x2, 3), (fairway_fastexp2_a2_f64x2, 4), (fairway_fastexpnormal_a2_f64x2, 5), (fairway_fastexp2normal_a2_f64x2, 6));
avx2_entries!(f64, f64x4, evaluate_f64; (fairway_exp_a2_f64x4, 0), (fairway_exp2_a2_f64x4, 1), (fairway_fastexp_a2_f64x4, 3), (fairway_fastexp2_a2_f64x4, 4), (fairway_fastexpnormal_a2_f64x4, 5), (fairway_fastexp2normal_a2_f64x4, 6));
macro_rules! avx512_entries {
    ($($entry:tt)*) => { width_entries!(Avx512, "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves", $($entry)*); };
}

avx512_entries!(f32, f32x4, evaluate_z4_f32; (fairway_exp_z4_f32x4, 0), (fairway_exp2_z4_f32x4, 1), (fairway_fastexp_z4_f32x4, 3), (fairway_fastexp2_z4_f32x4, 4), (fairway_fastexpnormal_z4_f32x4, 5), (fairway_fastexp2normal_z4_f32x4, 6));
avx512_entries!(f32, f32x8, evaluate_z4_f32; (fairway_exp_z4_f32x8, 0), (fairway_exp2_z4_f32x8, 1), (fairway_fastexp_z4_f32x8, 3), (fairway_fastexp2_z4_f32x8, 4), (fairway_fastexpnormal_z4_f32x8, 5), (fairway_fastexp2normal_z4_f32x8, 6));
avx512_entries!(f32, f32x16, evaluate_z4_f32; (fairway_exp_z4_f32x16, 0), (fairway_exp2_z4_f32x16, 1), (fairway_fastexp_z4_f32x16, 3), (fairway_fastexp2_z4_f32x16, 4), (fairway_fastexpnormal_z4_f32x16, 5), (fairway_fastexp2normal_z4_f32x16, 6));
avx512_entries!(f64, f64x2, evaluate_z4_f64; (fairway_exp_z4_f64x2, 0), (fairway_exp2_z4_f64x2, 1), (fairway_fastexp_z4_f64x2, 3), (fairway_fastexp2_z4_f64x2, 4), (fairway_fastexpnormal_z4_f64x2, 5), (fairway_fastexp2normal_z4_f64x2, 6));
avx512_entries!(f64, f64x4, evaluate_z4_f64; (fairway_exp_z4_f64x4, 0), (fairway_exp2_z4_f64x4, 1), (fairway_fastexp_z4_f64x4, 3), (fairway_fastexp2_z4_f64x4, 4), (fairway_fastexpnormal_z4_f64x4, 5), (fairway_fastexp2normal_z4_f64x4, 6));
avx512_entries!(f64, f64x8, evaluate_z4_f64; (fairway_exp_z4_f64x8, 0), (fairway_exp2_z4_f64x8, 1), (fairway_fastexp_z4_f64x8, 3), (fairway_fastexp2_z4_f64x8, 4), (fairway_fastexpnormal_z4_f64x8, 5), (fairway_fastexp2normal_z4_f64x8, 6));
