//! Float16 encoding and rounding within portable f32 vectors.
//!
//! A half value occupies the low sixteen bits of each u32 lane. A caller
//! can widen packed u16 inputs before applying a kernel, and narrow the
//! returned encodings without saturation or additional rounding.
use crate::math::{cbrt, erf, exp, gamma, hyper, log, pow, trig};
use fearless_simd::prelude::*;

#[inline(always)]
fn bits_select<S, V>(mask: V::Mask, yes: V::Bits, no: V::Bits) -> V::Bits
where
    S: Simd,
    V: SimdFloat<S, Element = f32>,
{
    mask.select(V::from_bits(yes), V::from_bits(no)).to_bits()
}

/// Convert an IEEE binary16 encoding in each u32 lane to f32 exactly.
#[inline(always)]
pub fn widen<S, V>(bits: V::Bits) -> V
where
    S: Simd,
    V: SimdFloat<S, Element = f32>,
{
    let mag = bits & 0x7fff;
    let payload = mag << 13;
    let normal = V::from_bits(payload + 0x3800_0000);
    // The f32 spacing at 0.5 is exactly the f16 subnormal spacing.
    let subnormal = V::from_bits(mag + 0x3f00_0000) - 0.5;
    let special = V::from_bits(payload + 0x7000_0000);
    let finite = mag.simd_lt(0x0400).select(subnormal, normal);
    let value = mag.simd_lt(0x7c00).select(finite, special);
    let sign = (bits & 0x8000) << 16;
    V::from_bits(value.to_bits() | sign)
}

/// Round f32 lanes to binary16, ties to even, including underflow and overflow.
#[inline(always)]
pub fn round<S, V>(value: V) -> V::Bits
where
    S: Simd,
    V: SimdFloat<S, Element = f32>,
{
    let token = value.token();
    let sign = (value.to_bits() >> 16) & 0x8000;
    let x = value.abs();
    let bits = x.to_bits();
    let nearest = (bits + (((bits >> 13) & 1) + 0x0fff) - 0x3800_0000) >> 13;
    let small = x.min(V::splat(token, f32::from_bits(0x3880_0000))) * 16777216.0;
    let sub = (small.round_ties_even() + 8388608.0).to_bits() & 0x007f_ffff;
    let finite = bits_select::<S, V>(bits.simd_lt(0x3880_0000), sub, nearest);
    let inf = V::Bits::splat(token, 0x7c00);
    let nan = ((bits >> 13) & 0x03ff) | 0x7e00;
    let special = bits_select::<S, V>(x.is_nan(), nan, inf);
    let unsigned = bits_select::<S, V>(bits.simd_lt(0x477f_f000), finite, special);
    sign | unsigned
}

macro_rules! operations {
    ($name:ident, $($op:ident => $description:expr),+ $(,)?) => {
        #[doc = concat!("Supported half-precision ", stringify!($name), " operations.")]
        #[derive(Clone, Copy, Debug)]
        pub enum $name { $(#[doc = $description] $op,)+ }
        impl $name {
            /// Enumerate the operations in adapter registration order.
            pub const ALL: &'static [Self] = &[$(Self::$op),+];
        }
    };
}
operations!(Unary,
    Acos => "Arc cosine.", Acosh => "Inverse hyperbolic cosine.",
    Asin => "Arc sine.", Asinh => "Inverse hyperbolic sine.",
    Atan => "Arc tangent.", Atanh => "Inverse hyperbolic tangent.",
    Cbrt => "Cube root.", Cos => "Cosine.", Cosh => "Hyperbolic cosine.",
    Erf => "Error function.", Exp => "Natural exponential.", Exp2 => "Binary exponential.",
    Expm1 => "Natural exponential minus one.", Log => "Natural logarithm.",
    Log10 => "Decimal logarithm.", Log1p => "Natural logarithm of one plus x.",
    Log2 => "Binary logarithm.", LogGamma => "Log absolute gamma.",
    Sin => "Sine.", Sinh => "Hyperbolic sine.", Tan => "Tangent.",
    Tanh => "Hyperbolic tangent.", Tgamma => "Gamma.",
    CbrtNoSubnormals => "Cube root with widened f32 subnormal handling disabled.",
);
operations!(Binary, Atan2 => "Four-quadrant arctangent.",
    Hypot => "Hypotenuse.", Pow => "Power.",
);

/// Evaluate a unary operation on a packet of binary16 encodings.
#[inline(always)]
pub fn unary<S, V>(op: Unary, bits: V::Bits) -> V::Bits
where
    S: Simd,
    V: SimdFloat<S, Element = f32>,
{
    let x = widen::<S, V>(bits);
    let y = match op {
        Unary::Acos => trig::asin::single::vector_acos::<S, V>(x),
        Unary::Acosh => hyper::single::vector_acosh::<S, V>(x),
        Unary::Asin => trig::asin::single::vector_asin::<S, V>(x),
        Unary::Asinh => hyper::single::vector_asinh::<S, V>(x),
        Unary::Atan => trig::atan::single::vector_atan::<S, V, false, false>(x),
        Unary::Atanh => hyper::single::vector_atanh::<S, V>(x),
        Unary::Cbrt => cbrt::single::vector_cbrt::<S, V>(x),
        Unary::Cos => trig::sin::single::vector::<S, V, true>(x),
        Unary::Cosh => hyper::single::vector_cosh::<S, V>(x),
        Unary::Erf => erf::single::vector_erf::<S, V>(x),
        Unary::Exp => exp::single::vector_exp::<S, V, false, false, true>(x),
        Unary::Exp2 => exp::single::vector_exp::<S, V, true, false, true>(x),
        Unary::Expm1 => exp::single::vector_expm1::<S, V>(x),
        Unary::Log => log::single::vector_log::<S, V, false, 0, true>(x),
        Unary::Log10 => log::single::vector_log::<S, V, false, 2, true>(x),
        Unary::Log1p => log::single::vector_log1p::<S, V, false, true>(x),
        Unary::Log2 => log::single::vector_log::<S, V, false, 1, true>(x),
        Unary::LogGamma => gamma::single::vector_log_gamma::<S, V>(x),
        Unary::Sin => trig::sin::single::vector::<S, V, false>(x),
        Unary::Sinh => hyper::single::vector_sinh::<S, V>(x),
        Unary::Tan => trig::tan::single::vector_tan::<S, V>(x),
        Unary::Tanh => hyper::single::vector_tanh::<S, V>(x),
        Unary::Tgamma => gamma::single::vector_tgamma::<S, V>(x),
        Unary::CbrtNoSubnormals => cbrt::single::vector_cbrt_with_subnormals::<S, V, false>(x),
    };
    round::<S, V>(y)
}

/// Evaluate a binary operation on two packets of binary16 encodings.
#[inline(always)]
pub fn binary<S, V>(op: Binary, x: V::Bits, y: V::Bits) -> V::Bits
where
    S: Simd,
    V: SimdFloat<S, Element = f32>,
{
    let x = widen::<S, V>(x);
    let y = widen::<S, V>(y);
    let z = match op {
        Binary::Atan2 => trig::atan::single::vector_atan2::<S, V, false>(x, y),
        Binary::Hypot => trig::hypot::single::vector_hypot::<S, V>(x, y),
        Binary::Pow => pow::single::vector_pow::<S, V>(x, y),
    };
    round::<S, V>(z)
}

/// Evaluate paired sine and cosine and round their outputs independently.
#[inline(always)]
pub fn sin_cos<S, V>(bits: V::Bits) -> (V::Bits, V::Bits)
where
    S: Simd,
    V: SimdFloat<S, Element = f32>,
{
    let (s, c) = trig::tan::single::vector_sin_cos::<S, V>(widen::<S, V>(bits));
    (round::<S, V>(s), round::<S, V>(c))
}
