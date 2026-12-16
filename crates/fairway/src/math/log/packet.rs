// Vector log kernels, expanded in each floating-point precision module.

macro_rules! log_packets {
    ($t:ident, $u:ty, $shift:literal, $bias:literal,
     $reference:literal, $reference_mask:literal, $keep:literal,
     $fast_start:literal, $adjust:literal, $scale:literal, $hi:literal, $lo:literal) => {
        /// Apply a logarithm packet using a selected approximation and base
        /// (0: natural, 1: binary, 2: decimal).
        #[inline(always)]
        pub fn vector_log<S, V, const FAST: bool, const BASE: u8, const SUBNORMALS: bool>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let scale = match BASE {
                0 => 1.0,
                1 => core::$t::consts::LOG2_E,
                _ => core::$t::consts::LOG10_E,
            };
            let native_width = if P.len() == 4 {
                matches!(V::LEN, 4 | 8)
            } else {
                !FAST && V::LEN == 8
            };
            if cfg!(any(target_arch = "x86", target_arch = "x86_64"))
                && SUBNORMALS && native_width
            {
                use fearless_simd::prelude::*;
                // A full positive-normal packet needs neither subnormal
                // rescaling nor the exceptional result blends.
                let min = <$t>::MIN_POSITIVE.to_bits();
                let span = <$t>::INFINITY.to_bits() - min;
                if (x.to_bits() - min).simd_lt(span).all_true() {
                    return if FAST {
                        fast_log_packet::<S, V, BASE, false>(x)
                    } else {
                        accurate_log_packet::<S, V, false>(x) * scale
                    };
                }
            }
            let y = if FAST {
                fast_log_packet::<S, V, BASE, SUBNORMALS>(x)
            } else {
                accurate_log_packet::<S, V, SUBNORMALS>(x) * scale
            };
            if !FAST && P.len() == 4 {
                use fearless_simd::prelude::*;
                // Positive finite lanes, including subnormals, already
                // have the final result. Keep the existing mixed-packet fallback.
                let positive_finite = (x.to_bits() - (1 as $u))
                    .simd_lt(<$t>::INFINITY.to_bits() - 1);
                if positive_finite.all_true() {
                    return y;
                }
            }
            finish_log::<S, V>(x, y)
        }

        /// Fast logarithm of positive normal lanes (0: natural, 1: binary,
        /// 2: decimal). This skips special-value handling; results outside
        /// the positive normal range are unspecified.
        #[inline(always)]
        pub fn vector_fast_log_positive_normal<S, V, const BASE: u8>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            fast_log_packet::<S, V, BASE, false>(x)
        }

        /// Fast logarithm with native range reduction (0: natural, 1: binary,
        /// 2: decimal). The packet token proves the required CPU support.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[inline(always)]
        pub fn vector_fast_log_avx512<V, const BASE: u8>(x: V) -> V
        where
            V: fearless_simd::SimdFloat<fearless_simd::Avx512, Element = $t>
                + fearless_simd::Avx512LogReduce,
        {
            use fearless_simd::Avx512;
            let (mantissa, exponent) = x.log_reduce();
            let value = fast_log_poly::<Avx512, V, BASE>(mantissa, exponent);
            if P.len() == 4 && V::LEN == 16 {
                use fearless_simd::prelude::*;
                // The native reducer covers positive subnormals too.
                // Bypass per-lane special results only for a proven packet.
                let positive_finite = (x.to_bits() - (1 as $u))
                    .simd_lt(<$t>::INFINITY.to_bits() - 1);
                if positive_finite.all_true() {
                    return value;
                }
            }
            finish_log::<Avx512, V>(x, value)
        }

        /// Fast log1p with native logarithmic range reduction. The vector's
        /// token proves the required CPU support; no runtime tier selection.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[inline(always)]
        pub fn vector_fast_log1p_avx512<V>(x: V) -> V
        where
            V: fearless_simd::SimdFloat<fearless_simd::Avx512, Element = $t>
                + fearless_simd::Avx512LogReduce,
        {
            let y = x + 1.0;
            let (mantissa, exponent) = y.log_reduce();
            let log = fast_log_poly::<fearless_simd::Avx512, V, 0>(mantissa, exponent);
            if V::LEN * core::mem::size_of::<$t>() == 64
                && regular_log1p_packet::<fearless_simd::Avx512, V>(y)
            {
                return log * (x / (y - 1.0));
            }
            finish_log1p::<fearless_simd::Avx512, V>(x, y, log)
        }

        #[inline(always)]
        fn finish_log<S, V>(x: V, y: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let inf = V::splat(x.token(), <$t>::INFINITY);
            let nan = V::splat(x.token(), <$t>::NAN);
            let y = x.simd_lt(0.0).select(nan, y);
            let y = x.simd_eq(0.0).select(-inf, y);
            (x.is_nan() | x.simd_eq(inf)).select(x, y)
        }

        /// Natural logarithm of one plus x, with cancellation correction.
        /// Either subnormal policy is equivalent for the rounded sum.
        #[inline(always)]
        pub fn vector_log1p<S, V, const FAST: bool, const SUBNORMALS: bool>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let one = V::splat(x.token(), 1.0);
            let y = x + one;
            // Every finite x > -1 gives a positive, normal y. The
            // closest representable x above -1 differs by 2^-p, far
            // above the smallest normal. The result path handles all
            // other inputs, so neither reducer needs subnormal scaling.
            let log = if FAST {
                fast_log_packet::<S, V, 0, false>(y)
            } else {
                accurate_log_packet::<S, V, false>(y)
            };
            if cfg!(any(target_arch = "x86", target_arch = "x86_64"))
                && FAST && P.len() == 4 && matches!(V::LEN, 4 | 8)
                && regular_log1p_packet::<S, V>(y)
            {
                return log * (x / (y - 1.0));
            }
            #[cfg(target_arch = "aarch64")]
            if !FAST
                && P.len() == 4
                && V::LEN == 4
                && matches!(x.token().level(), fearless_simd::Level::Neon(_))
                && regular_log1p_packet::<S, V>(y)
            {
                use fearless_simd::prelude::*;
                let denominator = y - one;
                // The accepted packet is finite, positive in 1+x, and
                // free of zero denominators. Equal numerator and denominator imply a unit correction.
                if x.simd_eq(denominator).all_true() {
                    return log;
                }
                return log * (x / denominator);
            }
            finish_log1p::<S, V>(x, y, log)
        }

        #[inline(always)]
        fn regular_log1p_packet<S, V>(y: V) -> bool
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            // For y = 1 + x, positive finite y excludes x <= -1 and
            // all nonfinite x; y != 1 proves a nonzero denominator.
            let positive_finite = (y.to_bits() - (1 as $u))
                .simd_lt(<$t>::INFINITY.to_bits() - 1);
            (positive_finite & y.simd_ne(1.0)).all_true()
        }

        /// Reconstruct log1p from log(1 + x) using the compensated ratio.
        #[inline(always)]
        pub fn finish_log1p<S, V>(x: V, y: V, log: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let denominator = y - 1.0;
            let correction = x / denominator;
            let return_input = denominator.simd_eq(0.0) | !x.is_finite();
            let value = return_input.select(x, log * correction);
            // Subtraction near -1 is exact: 1 + x vanishes iff x is -1.
            let value = x.simd_eq(-1.0).select(V::splat(x.token(), <$t>::NEG_INFINITY), value);
            x.simd_lt(-1.0).select(V::splat(x.token(), <$t>::NAN), value)
        }

        // Decompose x = 2^e * y using the selected mantissa interval.
        #[inline(always)]
        fn normalize_packet<S, V, const FAST: bool, const SUBNORMALS: bool>(x: V) -> (V, V)
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let subnormal = x.simd_lt(<$t>::MIN_POSITIVE);
            let x = if SUBNORMALS { subnormal.select(x * $scale, x) } else { x };
            let one: $u = ($bias as $u) << $shift;
            let start: $u = if FAST { $fast_start } else { $reference };
            let bits = x.to_bits();
            let shifted = bits + (one - start);
            // The small unsigned biased exponent fits exactly in a float's
            // explicit fraction. Reinterpret with exponent p and remove 2^p.
            let anchor = ((1_u64 << $shift) as $t).to_bits();
            let e = V::from_bits((shifted >> $shift) | anchor)
                - (((1_u64 << $shift) + ($bias as u64)) as $t);
            let e = if SUBNORMALS {
                subnormal.select(e - ($adjust as $t), e)
            } else { e };
            // Both start and its offset from one have zeroes in the kept
            // low bits, so one mask preserves the entire significand.
            let mantissa_mask: $u = if FAST { ((1 as $u) << $shift) - 1 } else { $reference_mask | $keep };
            let y = V::from_bits((shifted & mantissa_mask) + start);
            (y, e)
        }

        #[inline(always)]
        fn accurate_log_packet<S, V, const SUBNORMALS: bool>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let (y, e) = normalize_packet::<S, V, false, SUBNORMALS>(x);
            let m = y - 1.0;
            let z = m / (y + 1.0);
            let z2 = z * z;
            let z4 = z2 * z2;
            let (odd, even) = if P.len() == 4 {
                (z4.mul_add_precise(P[3], P[1]), z4.mul_add_precise(P[2], P[0]))
            } else {
                let odd = z4.mul_add_precise(P[5], P[3]).mul_add_precise(z4, P[1]);
                let even = z4.mul_add_precise(P[6], P[4]).mul_add_precise(z4, P[2]).mul_add_precise(z4, P[0]);
                (odd, even)
            };
            let poly = even.mul_add_precise(z2, odd * z4);
            if P.len() == 4 && V::LEN == 4 {
                let correction = z.mul_sub_precise(m - poly, e * $lo) - m;
                e.mul_sub_precise($hi, correction)
            } else {
                let correction = z.mul_add_precise(m - poly, -(e * $lo)) - m;
                e.mul_add_precise($hi, -correction)
            }
        }

        #[inline(always)]
        fn fast_log_packet<S, V, const BASE: u8, const SUBNORMALS: bool>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let (y, e) = normalize_packet::<S, V, true, SUBNORMALS>(x);
            fast_log_poly::<S, V, BASE>(y, e)
        }

        #[inline(always)]
        fn fast_log_poly<S, V, const BASE: u8>(y: V, e: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let z = y - 1.0;
            let z2 = z * z;
            let z4 = z2 * z2;
            let (factor, power) = match BASE {
                0 => (1.0_f64, core::$t::consts::LN_2),
                1 => (core::f64::consts::LOG2_E, 1.0),
                _ => (core::f64::consts::LOG10_E, core::$t::consts::LOG10_2),
            };
            let c = |value: f64| (value * factor) as $t;
            let a = z * c(0.99999706695836765);
            let b = z.mul_add_precise(c(0.33362333005435102), c(-0.49987522853513588));
            let d = z.mul_add_precise(c(0.20391195859159791), c(-0.2562350754778312));
            let low = z2.mul_add_precise(b, a);
            let high = z2.mul_add_precise(c(-0.10415052602438714), d);
            e.mul_add_precise(power, z4.mul_add_precise(high, low))
        }
    };
}
