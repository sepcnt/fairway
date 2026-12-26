//! Scalar logarithms: bitwise range reduction and polynomial evaluation.

#![allow(clippy::excessive_precision)]

// Keep the scalar and packet rounding order identical. Horner evaluation
// uses two fewer multiplies and avoids keeping z^2 and z^4 live.
macro_rules! fast_polynomial {
    ($t:ident, $base:expr, $z:ident, $e:ident, $fma:ident) => {{
        let (factor, power) = match $base {
            0 => (1.0_f64, core::$t::consts::LN_2),
            1 => (core::f64::consts::LOG2_E, 1.0),
            _ => (core::f64::consts::LOG10_E, core::$t::consts::LOG10_2),
        };
        let c = |value: f64| (value * factor) as $t;
        let p = $z.$fma(c(-0.10415052602438714), c(0.20391195859159791));
        let p = $z.$fma(p, c(-0.2562350754778312));
        let p = $z.$fma(p, c(0.33362333005435102));
        let p = $z.$fma(p, c(-0.49987522853513588));
        let p = $z.$fma(p, c(0.99999706695836765));
        $e.$fma(power, $z * p)
    }};
}

include!("log/packet.rs");

macro_rules! family {
    ($m:ident, $t:ident, $u:ty, $i:ty, $shift:literal, $bias:literal,
     $ref_start:literal, $ref_mask:literal, $keep:literal, $fast_start:literal,
     $scale_by:literal, $scale:literal, $hi:literal, $lo:literal; $($p:expr),+ $(,)?) => {
        /// Logarithms at this IEEE 754 width.
        pub mod $m {
            const P: &[$t] = &[$($p),+];
            log_packets!($t, $u, $shift, $bias, $ref_start, $fast_start, $hi, $lo);

            #[inline]
            fn core_log<const SUBNORMALS: bool>(x: $t) -> $t {
                let (x, adjust) = normal::<SUBNORMALS>(x);
                let bits = x.to_bits();
                let delta: $u = (($bias as $u) << $shift) - $ref_start;
                let shifted = bits.wrapping_add(delta);
                let e = ((shifted >> $shift) as i32 - $bias + adjust) as $t;
                let y = <$t>::from_bits((bits & $keep) | ((shifted & $ref_mask) + $ref_start));
                let minus_one = y - 1.0;
                let z = minus_one / (y + 1.0);
                let z2 = z * z;
                let z4 = z2 * z2;
                let odd = if P.len() == 4 { P[3].mul_add(z4, P[1]) }
                    else { P[5].mul_add(z4, P[3]).mul_add(z4, P[1]) };
                let even = if P.len() == 4 { P[2].mul_add(z4, P[0]) }
                    else { P[6].mul_add(z4, P[4]).mul_add(z4, P[2]).mul_add(z4, P[0]) };
                let poly = even.mul_add(z2, odd * z4);
                let correction = z.mul_add(minus_one - poly, -(e * $lo)) - minus_one;
                e.mul_add($hi, -correction)
            }

            #[inline]
            fn normal<const SUBNORMALS: bool>(x: $t) -> ($t, i32) {
                if SUBNORMALS && x < <$t>::MIN_POSITIVE {
                    (x * $scale, -$scale_by)
                } else {
                    (x, 0)
                }
            }

            #[inline]
            fn special(x: $t) -> Option<$t> {
                if x == 0.0 {
                    Some(<$t>::NEG_INFINITY)
                } else if x < 0.0 {
                    Some(<$t>::NAN)
                } else if !x.is_finite() {
                    Some(x)
                } else {
                    None
                }
            }

            /// Natural logarithm.
            pub fn ln(x: $t) -> $t {
                special(x).unwrap_or_else(|| core_log::<true>(x))
            }

            /// Binary logarithm.
            pub fn log2(x: $t) -> $t {
                ln(x) * core::$t::consts::LOG2_E
            }

            /// Decimal logarithm.
            pub fn log10(x: $t) -> $t {
                ln(x) * core::$t::consts::LOG10_E
            }

            /// Natural logarithm of one plus x, preserving signed zero.
            pub fn ln_1p(x: $t) -> $t {
                let sum = 1.0 + x;
                if sum == 1.0 {
                    x
                } else if let Some(y) = special(sum) {
                    y
                } else {
                    core_log::<false>(sum) * (x / (sum - 1.0))
                }
            }

            /// Fast natural logarithm. Disable subnormal support only when
            /// the input contract guarantees positive normal values.
            pub fn fast_ln<const SUBNORMALS: bool>(x: $t) -> $t {
                fast::<SUBNORMALS, 0>(x)
            }

            /// Fast binary logarithm.
            pub fn fast_log2<const SUBNORMALS: bool>(x: $t) -> $t {
                fast::<SUBNORMALS, 1>(x)
            }

            /// Fast decimal logarithm.
            pub fn fast_log10<const SUBNORMALS: bool>(x: $t) -> $t {
                fast::<SUBNORMALS, 2>(x)
            }

            /// Fast natural logarithm of one plus x.
            pub fn fast_ln_1p<const SUBNORMALS: bool>(x: $t) -> $t {
                let sum = 1.0 + x;
                if sum == 1.0 {
                    x
                } else if let Some(y) = special(sum) {
                    y
                } else {
                    fast_ln::<SUBNORMALS>(sum) * (x / (sum - 1.0))
                }
            }

            fn fast<const SUBNORMALS: bool, const BASE: u8>(x: $t) -> $t {
                if let Some(y) = special(x) { return y; }
                let (x, adjust) = normal::<SUBNORMALS>(x);
                // This normalization puts 1.0 inside a bin rather than on
                // its edge, avoiding cancellation on both sides of the root.
                let delta = x.to_bits().wrapping_sub($fast_start);
                let e = (((delta as $i) >> $shift) as i32 + adjust) as $t;
                let mantissa = <$t>::from_bits($fast_start + (delta & (((1 as $u) << $shift) - 1)));
                let z = mantissa - 1.0;
                fast_polynomial!($t, BASE, z, e, mul_add)
            }
        }
    };
}

family!(
    single, f32, u32, i32, 23, 127,
    0x3f35_04f3, 0x007f_ffff, 0, 0x3f40_0000,
    25, 33_554_432.0, 0.69313812256, 9.0580006145e-6;
    0.66666662693, 0.40000972152, 0.28498786688, 0.24279078841,
);
family!(
    double, f64, u64, i64, 52, 1023,
    0x3fe6_a09e_0000_0000, 0x000f_ffff_0000_0000, 0xffff_ffff, 0x3fe8_0000_0000_0000,
    54, 18_014_398_509_481_984.0, 0.693147180369123816490, 1.90821492927058770002e-10;
    0.6666666666666735130, 0.3999999999940941908, 0.2857142874366239149,
    0.2222219843214978396, 0.1818357216161805012, 0.1531383769920937332, 0.1479819860511658591,
);
