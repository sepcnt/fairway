// Float-width-polymorphic packet evaluation in the selected target context.

macro_rules! try_normal_exp {
    ($v:ident, $t:ident, $shift:literal, $bias:literal, $y:ident, $rounded:ident) => {{
        use fearless_simd::prelude::*;
        let bits = $rounded.to_bits();
        // The magic rounder's low fraction bits encode q. For
        // 2 - bias <= q <= bias, either exponent of y (bias - 1
        // or bias) keeps the output normal. This addition is exact.
        let magic = ((3_u64 << ($shift - 1)) as $t).to_bits();
        let normal = (bits - (magic - ($bias - 2))).simd_le(2 * $bias - 2);
        if normal.all_true() {
            return $v::from_bits($y.to_bits() + (bits << $shift));
        }
    }};
}

macro_rules! packet {
    ($t:ident, $bias:literal, $shift:literal,
     $ln2_hi:expr, $ln2_lo:expr, $exp2_lo:expr,
     $ln_min:expr, $bin_min:expr, $normal_ln_min:expr) => {
        /// Vector exponential on an already-selected Fearless target.
        ///
        /// The caller enters the token's target-feature context once around
        /// its loop. Fixed and native widths share the same arithmetic.
        #[inline(always)]
        pub fn vector_exp<S, V, const BASE2: bool, const FAST: bool, const SUBNORMALS: bool>(
            x: V,
        ) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            #[cfg(target_arch = "aarch64")]
            if !FAST && SUBNORMALS {
                // NEON: keep all lanes on one path without a mask reduction.
                // The endpoints round to zero and infinity, respectively.
                // Even for exp, the half exponents fit the normal range.
                let floor = if BASE2 { $bin_min } else { $ln_min };
                let bounded = x.clamp(floor, ($bias + 1) as $t);
                let (y, q, rounded) = exp_reduced::<S, V, BASE2, false, false>(bounded);
                // Encode q + 2*bias so each half is already biased.
                // Both factors are normal. Only the last multiply can
                // round to a subnormal, and NaNs propagate through y.
                let magic = ((3_u64 << ($shift - 1)) + 2 * $bias) as $t;
                let total = if BASE2 {
                    (q + magic).to_bits()
                } else {
                    rounded.to_bits() + (2 * $bias)
                };
                let lo = total >> 1;
                let hi = total - lo;
                return (y * V::from_bits(lo << $shift)) * V::from_bits(hi << $shift);
            }
            vector_exp_bulk::<S, V, BASE2, FAST, SUBNORMALS>(x)
        }

        // In long runs of normal inputs the predictable branch avoids
        // two multiplies per packet. Keep the slice kernel on this path.
        #[inline(always)]
        pub(crate) fn vector_exp_bulk<S, V, const BASE2: bool, const FAST: bool, const SUBNORMALS: bool>(
            x: V,
        ) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let (y, q, rounded) = exp_reduced::<S, V, BASE2, FAST, false>(x);
            let direct_normal_scale = if FAST {
                cfg!(any(target_arch = "x86", target_arch = "x86_64"))
                    && V::LEN * size_of::<$t>() == 32
            } else {
                // The normal-range exponent reconstruction only uses SIMD
                // integer bits; the two-lane NEON f64 packet can use it too.
                let neon_f64 = cfg!(target_arch = "aarch64") && V::LEN == 2;
                COEFFICIENTS.len() == 6 || (COEFFICIENTS.len() == 11 && (V::LEN == 4 || neon_f64))
            };
            if SUBNORMALS && direct_normal_scale {
                // The binary reducer's q was already rounded. Adding the
                // magic constant encodes that integer over the normal range.
                let rounded = if BASE2 {
                    q + ((3_u64 << ($shift - 1)) as $t)
                } else {
                    rounded
                };
                try_normal_exp!(V, $t, $shift, $bias, y, rounded);
            }
            let result = packet_scale::<S, V, SUBNORMALS>(y, q);
            finish_exp::<S, V, BASE2, SUBNORMALS>(x, q, result)
        }

        /// Fast exponential when the rounded binary exponent is known to fit.
        ///
        /// For base two, this exponent is x rounded to the nearest integer;
        /// for the natural exponential it is x scaled by log2(e) and rounded.
        /// Each must lie in -125..=127 for f32 or -1021..=1023 for f64.
        /// Outside those ranges the result is unspecified; use vector_exp.
        #[inline(always)]
        pub fn vector_fast_exp_normal<S, V, const BASE2: bool>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let (y, q, rounded) = exp_reduced::<S, V, BASE2, true, false>(x);
            let bits = if BASE2 {
                (q + ((3_u64 << ($shift - 1)) as $t)).to_bits()
            } else {
                rounded.to_bits()
            };
            V::from_bits(y.to_bits() + (bits << $shift))
        }

        /// Exponential on an AVX-512 packet. The packet's token proves CPU
        /// support; callers keep their surrounding loop in its SIMD context.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[inline(always)]
        pub fn vector_exp_avx512<V, const BASE2: bool, const FAST: bool, const SUBNORMALS: bool>(
            x: V,
        ) -> V
        where
            V: fearless_simd::SimdFloat<fearless_simd::Avx512, Element = $t>
                + fairway_simd::x86::Avx512Scale,
        {
            use fearless_simd::Avx512;
            if !BASE2 && !FAST && SUBNORMALS {
                vector_exp_masked_scale::<Avx512, V>(x, V::mul_by_floor_pow2_or_zero)
            } else if FAST && SUBNORMALS {
                let (y, q, _) = exp_reduced::<Avx512, V, BASE2, FAST, false>(x);
                finish_exp::<Avx512, V, BASE2, SUBNORMALS>(x, q, y.mul_by_floor_pow2(q))
            } else {
                vector_exp::<Avx512, V, BASE2, FAST, SUBNORMALS>(x)
            }
        }

        // Natural exponential with native scaling that zeroes inactive lanes.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[inline(always)]
        fn vector_exp_masked_scale<S, V>(x: V, scale: impl FnOnce(V, V, V::Mask) -> V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let (y, q, rounded) = exp_reduced::<S, V, false, false, true>(x);
            if (COEFFICIENTS.len() == 6 && V::LEN == 16)
                || (COEFFICIENTS.len() == 11 && V::LEN == 8)
            {
                try_normal_exp!(V, $t, $shift, $bias, y, rounded);
            }
            // NaNs are restored from x below and need not enter SCALEF.
            let result = scale(y, q, x.simd_ge($ln_min));
            let result = q.simd_gt(($bias + 1) as $t).select(
                V::splat(x.token(), <$t>::INFINITY), result);
            x.is_nan().select(x, result)
        }

        // Split binary exponent, used by power to preserve the low fraction.
        #[inline(always)]
        pub(crate) fn vector_exp2_parts<S, V>(high: V, low: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let q = high.round_ties_even();
            let f = (high - q) + low;
            let r = f.mul_add_precise($exp2_lo, f * 0.5);
            packet_scale::<S, V, true>(reduced_packet_expm1::<S, V, false>(r) + 1.0, q)
        }

        #[inline(always)]
        fn exp_reduced<S, V, const BASE2: bool, const FAST: bool, const HORNER_HIGH: bool>(x: V) -> (V, V, V)
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let (q, rounded) = if BASE2 {
                let q = x.round_ties_even();
                (q, q)
            } else {
                // At this exponent the floating-point spacing is one.
                // The two split-ln(2) FMAs below reuse this floating q.
                let magic = (3_u64 << ($shift - 1)) as $t;
                let rounded = x.mul_add_precise(LOG2_E, magic);
                (rounded - magic, rounded)
            };
            let reduced = if BASE2 {
                let fraction = x - q;
                if FAST { fraction }
                // For f32, 0.5 + the low part is exactly the rounded ln(2).
                // The f64 split carries extra precision beyond one constant.
                else if size_of::<$t>() == 4 { fraction * core::$t::consts::LN_2 }
                else { fraction.mul_add_precise($exp2_lo, fraction * 0.5) }
            } else if FAST {
                q.mul_add_precise(-core::$t::consts::LN_2, x)
            } else {
                q.mul_add_precise($ln2_lo, q.mul_add_precise($ln2_hi, x))
            };
            let y = if FAST { fast_packet_poly::<S, V, BASE2>(reduced) }
                else { reduced_packet_expm1::<S, V, HORNER_HIGH>(reduced) + 1.0 };
            (y, q, rounded)
        }

        #[inline(always)]
        fn finish_exp<S, V, const BASE2: bool, const SUBNORMALS: bool>(x: V, q: V, result: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let zero = V::splat(x.token(), 0.0);
            let cutoff = if BASE2 {
                if SUBNORMALS { $bin_min } else { -($bias as $t) }
            } else if SUBNORMALS { $ln_min } else { $normal_ln_min };
            let under = if BASE2 { x.simd_le(cutoff) } else { x.simd_lt(cutoff) };
            let result = q.simd_gt(($bias + 1) as $t).select(
                V::splat(x.token(), <$t>::INFINITY), result);
            x.is_nan().select(x, under.select(zero, result))
        }

        /// Vector natural exponential minus one, including signed zero.
        #[inline(always)]
        pub fn vector_expm1<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let (q, y) = expm1_reduced::<S, V>(x);
            let z = q.simd_eq(0.0).select(
                y.copysign(x),
                packet_scale::<S, V, true>(y + 1.0, q) - 1.0,
            );
            let bound = q.simd_gt(($bias + 1) as $t).select(
                V::splat(x.token(), <$t>::INFINITY), z);
            x.is_nan().select(x, x.simd_lt($ln_min).select(V::splat(x.token(), -1.0), bound))
        }

        // The Tanh caller selects away lanes above twice its saturation
        // threshold. For the remaining finite lanes, 0 <= x < 38 and
        // 0 <= q <= 55, so a single normal scaling is exact. Keep NaNs.
        #[inline(always)]
        pub(in crate::math) fn vector_expm1_for_tanh<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let (q, y) = expm1_reduced::<S, V>(x);
            // The argument is a magnitude, so y already has the right
            // sign for q = 0. Arithmetic propagates NaN in both cases.
            let scale = packet_pow2::<S, V>(q);
            q.simd_eq(0.0).select(y, (y + 1.0).mul_add_precise(scale, -1.0))
        }

        #[inline(always)]
        fn expm1_reduced<S, V>(x: V) -> (V, V)
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let q = (x * LOG2_E).round_ties_even();
            let r = q.mul_add_precise($ln2_lo, q.mul_add_precise($ln2_hi, x));
            let y = reduced_packet_expm1::<S, V, false>(r);
            (q, y)
        }

        #[inline(always)]
        fn packet_pow2<S,V>(q: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            // Low mantissa bits of the biased integer exponent encode 2^q.
            let magic = ((1u64 << $shift) + ($bias as u64)) as $t;
            V::from_bits((q + magic).to_bits() << $shift)
        }

        #[inline(always)]
        fn packet_scale<S, V, const SPLIT: bool>(x: V, exponent: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let pow2 = packet_pow2::<S, V>;
            if SPLIT {
                let a = (exponent * 0.5).floor();
                (x * pow2(a)) * pow2(exponent - a)
            } else {
                x * pow2(exponent)
            }
        }

        #[inline(always)]
        fn reduced_packet_expm1<S, V, const HORNER_HIGH: bool>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let x2 = x * x;
            let x4 = x2 * x2;
            let pair = |i| x.mul_add_precise(COEFFICIENTS[i + 1], COEFFICIENTS[i]);
            let low = x2.mul_add_precise(pair(2), pair(0));
            let p = if COEFFICIENTS.len() == 6 { x4.mul_add_precise(pair(4), low) }
            else {
                let p4 = x2.mul_add_precise(pair(6), pair(4));
                let p8 = x2.mul_add_precise(COEFFICIENTS[10], pair(8));
                if HORNER_HIGH {
                    x4.mul_add_precise(x4.mul_add_precise(p8, p4), low)
                } else {
                    (x4 * x4).mul_add_precise(p8, x4.mul_add_precise(p4, low))
                }
            };
            x2.mul_add_precise(p, x)
        }

        #[inline(always)]
        fn fast_packet_poly<S, V, const BASE2: bool>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let [c1, c2, c3, c4] = if BASE2 {
                [0.6931210452336307, 0.24021865239713608, 0.055922031175653655, 0.009685741634563456]
            } else {
                [0.9999622811704683, 0.4999836570457567, 0.16792157982876813, 0.04195943986298707]
            };
            let x2 = x * x;
            let a = x.mul_add_precise(c1, 1.0000001510806225);
            let b = x.mul_add_precise(c3, c2);
            x2.mul_add_precise(x2.mul_add_precise(c4, b), a)
        }
    };
}
