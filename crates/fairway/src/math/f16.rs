//! Half-precision math: widen once, evaluate the f32 kernel, then round once.
//!
//! Every finite f16 value is representable exactly in f32, including its
//! subnormals. The default-enabled `half` feature gates this API.
use super::{cbrt, erf, exp, gamma, hyper, log, pow, trig};
pub use half::f16 as Float16;
pub mod packet;

macro_rules! unary {
    ($($name:ident => $kernel:path),+ $(,)?) => {$(
        #[doc = concat!("Half-precision ", stringify!($name), ".")]
        #[inline]
        pub fn $name(x: Float16) -> Float16 {
            Float16::from_f32($kernel(x.to_f32()))
        }
    )+};
}
unary! {
    acos => trig::asin::single::acos,
    acosh => hyper::single::acosh,
    asin => trig::asin::single::asin,
    asinh => hyper::single::asinh,
    atan => trig::atan::single::atan,
    atanh => hyper::single::atanh,
    cbrt => cbrt::single::cbrt,
    cos => trig::sin::single::cos,
    cosh => hyper::single::cosh,
    erf => erf::single::erf,
    exp => exp::single::exp,
    exp2 => exp::single::exp2,
    expm1 => exp::single::expm1,
    ln => log::single::ln,
    log10 => log::single::log10,
    ln_1p => log::single::ln_1p,
    log2 => log::single::log2,
    log_gamma => gamma::single::log_gamma,
    sin => trig::sin::single::sin,
    sinh => hyper::single::sinh,
    tan => trig::tan::single::tan,
    tanh => hyper::single::tanh,
    tgamma => gamma::single::tgamma,
}

macro_rules! binary {
    ($($name:ident($lhs:ident, $rhs:ident) => $kernel:path),+ $(,)?) => {$(
        #[doc = concat!("Half-precision ", stringify!($name), ".")]
        #[inline]
        pub fn $name($lhs: Float16, $rhs: Float16) -> Float16 {
            Float16::from_f32($kernel($lhs.to_f32(), $rhs.to_f32()))
        }
    )+};
}
binary! {
    atan2(y, x) => trig::atan::single::atan2,
    hypot(a, b) => trig::hypot::single::hypot,
    pow(base, exponent) => pow::single::pow,
}

/// Sine and cosine from a single range reduction, rounded separately.
#[inline]
pub fn sin_cos(x: Float16) -> (Float16, Float16) {
    let (s, c) = trig::tan::single::sin_cos(x.to_f32());
    (Float16::from_f32(s), Float16::from_f32(c))
}

/// Cube root using the normal f32 path after exact widening.
#[inline]
pub fn cbrt_no_subnormals(x: Float16) -> Float16 {
    Float16::from_f32(super::cbrt::single::cbrt_with_subnormals::<false>(
        x.to_f32(),
    ))
}
