//! Accurate power uses a compensated logarithm and postpones rounding the
//! product until the fraction passed to the exponential has been reduced.
#![allow(clippy::excessive_precision)]

// TwoSum avoids assuming that the first addend has the larger magnitude.
macro_rules! two_sum {
    ($a:expr, $b:expr) => {{
        let a = $a;
        let b = $b;
        let hi = a + b;
        let v = hi - a;
        (hi, (a - (hi - v)) + (b - v))
    }};
}

macro_rules! mantissa_log2 {
    ($x:ident, $one:ident, $fma:ident, $splat:ident) => {{
        let n = $x - $one;
        let (d, d_lo) = two_sum!($x, $one);
        let z0 = n / d;
        let z1 = $fma!(-z0, d_lo, $fma!(-z0, d, n)) / d;
        let (z, z_lo) = two_sum!(z0, z1);
        let u = z * z;
        let u_lo = $fma!(z, z, -u);
        let mut poly = $splat!(P[P.len() - 1]);
        for &coef in P[..P.len() - 1].iter().rev() {
            poly = $fma!(poly, u, coef);
        }
        let c1 = $splat!(C1[0]);
        let c1_tail = $splat!(C1[1]);
        let (mid, mid_tail) = two_sum!(u * poly, c1_tail);
        let (s1, e1) = two_sum!(c1, mid);
        let p = s1 * u;
        let p_lo = $fma!(e1 + mid_tail, u, $fma!(s1, u_lo, $fma!(s1, u, -p)));
        let c0 = $splat!(C0[0]);
        let c0_tail = $splat!(C0[1]);
        let (upper, upper_tail) = two_sum!(p, c0_tail);
        let (s, s_lo) = two_sum!(c0, upper);
        let hi = s * z;
        (
            hi,
            $fma!(
                s_lo + upper_tail + p_lo,
                z,
                $fma!(s, z_lo, $fma!(s, z, -hi))
            ),
        )
    }};
}

macro_rules! power {
    ($m:ident, $t:ident, $u:ty, $bias:literal, $mant:literal, $adj:literal;
     c0 [$c0h:literal, $c0l:literal]; c1 [$c1h:literal, $c1l:literal];
     $($coef:literal),+ $(,)?) => {
        /// Powers for this IEEE floating-point format.
        pub mod $m {
            use crate::math::{exp::$m as exp, log::$m as log};
            const P: &[$t] = &[$($coef),+];
            const C0: [$t; 2] = [$c0h, $c0l];
            const C1: [$t; 2] = [$c1h, $c1l];
            const ONE: $u = ($bias as $u) << $mant;
            const EXP_LSB: $u = (1 as $u) << $mant;
            const LESS_THAN_TWO: $u = ONE | (EXP_LSB - 1);
            const SCALE: $t = (1_u64 << $mant) as $t;
            const MIN_EXP: $t = (-$bias - $mant - 1) as $t;
            const MAX_EXP: $t = ($bias + 2) as $t;

            #[inline(always)]
            pub(crate) fn log2_parts(x: $t) -> ($t, $t) {
                if x == 0.0 { return (<$t>::NEG_INFINITY, 0.0); }
                if !x.is_finite() { return (x, 0.0); }
                let subnormal = x < <$t>::MIN_POSITIVE;
                let bits = (if subnormal { x * SCALE } else { x }).to_bits();
                let adjust = (bits ^ bits.wrapping_add($adj)) & EXP_LSB;
                let unbiased = ((bits >> $mant) + (adjust >> $mant)) as i32 - $bias
                    - if subnormal { $mant } else { 0 };
                let y = <$t>::from_bits(((bits | ONE) ^ adjust) & LESS_THAN_TWO);
                let one = 1.0;
                macro_rules! fma {
                    ($a:expr, $b:expr, $c:expr) => { ($a).mul_add($b, $c) };
                }
                macro_rules! splat { ($v:expr) => { $v }; }
                let (hi, lo) = mantissa_log2!(y, one, fma, splat);
                let (p, q) = two_sum!(unbiased as $t, hi);
                two_sum!(p, q + lo)
            }

            /// Raise base to exponent, retaining the logarithm's residual.
            #[inline]
            pub fn pow(base: $t, exponent: $t) -> $t {
                if exponent == 0.0 || base == 1.0 { return 1.0; }
                let integer = exponent == exponent.trunc();
                if base < 0.0 && base.is_finite() && !integer { return <$t>::NAN; }
                let negative = base.is_sign_negative() && integer && exponent.is_finite()
                    && (exponent * 0.5).fract() != 0.0;
                let abs = base.abs();
                if abs == 1.0 { return if negative { -1.0 } else { 1.0 }; }
                let (hi, lo) = log2_parts(abs);
                let p = hi * exponent;
                if p.is_nan() { return p; }
                let result = if p <= MIN_EXP { 0.0 } else if p >= MAX_EXP { <$t>::INFINITY }
                    else {
                        let q = lo.mul_add(exponent, hi.mul_add(exponent, -p));
                        exp::exp2_parts(p, q)
                    };
                if negative { -result } else { result }
            }

            /// Fast approximation over the pinned positive-base range.
            #[inline]
            pub fn fast_pow<const SUBNORMALS: bool>(base: $t, exponent: $t) -> $t {
                exp::fast_exp::<SUBNORMALS>(exponent * log::fast_ln::<SUBNORMALS>(base))
            }

            #[inline(always)]
            pub(crate) fn packet_log2<S, V>(x: V) -> (V, V)
            where
                S: fearless_simd::Simd,
                V: fearless_simd::SimdFloat<S, Element = $t>,
            {
                use fearless_simd::prelude::*;
                let token = x.token();
                let one = V::splat(token, 1.0);
                let zero = V::splat(token, 0.0);
                let subnormal = x.simd_lt(<$t>::MIN_POSITIVE);
                let bits = subnormal.select(x * SCALE, x).to_bits();
                let adjust = (bits ^ (bits + $adj)) & EXP_LSB;
                let e = (bits >> $mant) + (adjust >> $mant);
                let e = V::from_bits(e | SCALE.to_bits()) - (SCALE + $bias as $t);
                let e = e - subnormal.select(V::splat(token, $mant as $t), zero);
                let y = V::from_bits(((bits | ONE) ^ adjust) & LESS_THAN_TWO);
                macro_rules! fma {
                    ($a:expr, $b:expr, $c:expr) => { ($a).mul_add_precise($b, $c) };
                }
                macro_rules! splat { ($v:expr) => { V::splat(token, $v) }; }
                let (hi, lo) = mantissa_log2!(y, one, fma, splat);
                let (p, q) = two_sum!(e, hi);
                let (hi, lo) = two_sum!(p, q + lo);
                let nonzero = x.simd_ne(zero);
                let finite = x.is_finite();
                let hi = nonzero.select(finite.select(hi, x), V::splat(token, <$t>::NEG_INFINITY));
                (hi, (nonzero & finite).select(lo, zero))
            }

            /// Lane-wise accurate power.
            #[inline(always)]
            pub fn vector_pow<S, V>(base: V, exponent: V) -> V
            where
                S: fearless_simd::Simd,
                V: fearless_simd::SimdFloat<S, Element = $t>,
            {
                use fearless_simd::prelude::*;
                let token = base.token();
                let zero = V::splat(token, 0.0);
                let one = V::splat(token, 1.0);
                let integer = exponent.simd_eq(exponent.trunc());
                let half = exponent * 0.5;
                let odd = integer & exponent.is_finite() & half.simd_ne(half.trunc());
                let negative = base.is_sign_negative() & odd;
                let invalid = base.simd_lt(zero) & base.is_finite() & !integer;
                let abs = base.abs();
                let x = exponent.simd_eq(zero).select(one, abs);
                let b = abs.simd_eq(one).select(zero, exponent);
                let (hi, lo) = packet_log2::<S, V>(x);
                let p = hi * b;
                let clamped = p.max(V::splat(token, MIN_EXP)).min(V::splat(token, MAX_EXP));
                let tail = p.simd_eq(clamped).select(lo.mul_add_precise(b, hi.mul_add_precise(b, -p)), zero);
                let y = exp::vector_exp2_parts::<S, V>(clamped, tail);
                let y = negative.select(-y, y);
                (p.is_nan() | invalid).select(V::splat(token, <$t>::NAN), y)
            }

            /// Lane-wise fast power for the pinned positive-base range.
            #[inline(always)]
            pub fn vector_fast_pow<S, V, const SUBNORMALS: bool>(base: V, exponent: V) -> V
            where
                S: fearless_simd::Simd,
                V: fearless_simd::SimdFloat<S, Element = $t>,
            {
                let l = log::vector_log::<S, V, true, 0, SUBNORMALS>(base);
                exp::vector_exp::<S, V, false, true, SUBNORMALS>(exponent * l)
            }
        }
    };
}

power!(single, f32, u32, 127, 23, 0x004AFB0C;
    c0 [2.88539, 3.851926e-8]; c1 [0.9617967, -6.8015265e-9];
    0.5770779, 0.41221106, 0.31983307, 0.28389898,
);
power!(double, f64, u64, 1023, 52, 0x00095F619980C434;
    c0 [2.8853900817779268, 4.0710547481862066e-17];
    c1 [0.9617966939259756, -3.1125578659356493e-17];
    0.5770780163556751, 0.41219858307744156, 0.3205989040855153,
    0.26230757701579316, 0.2219887477464986, 0.19115982151710184,
    0.19116733197473582,
);
