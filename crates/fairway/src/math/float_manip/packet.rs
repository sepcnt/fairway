// Interpreter-free packet operations on the same IEEE bit encodings.
macro_rules! float_manip_packets {
    ($t:ty, $u:ty, $i:ty, $mant:literal, $bias:literal) => {
        #[inline(always)]
        fn select_bits<S, V>(mask: V::Mask, yes: V::Bits, no: V::Bits) -> V::Bits
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            mask.select(V::from_bits(yes), V::from_bits(no)).to_bits()
        }

        // Every subnormal is exact and normal after multiplication by 2^mant.
        #[inline(always)]
        fn exponent_bits<S, V>(x: V) -> (V::Bits, V::Mask)
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let a = x.abs();
            let subnormal = a.simd_lt(<$t>::MIN_POSITIVE);
            let scale = (1_u64 << $mant) as $t;
            (subnormal.select(a * scale, a).to_bits() >> $mant, subnormal)
        }

        /// Unbiased integer exponent; the signed extrema encode irregular inputs.
        #[inline(always)]
        pub fn vector_ilogb<S, V>(x: V) -> <V::Bits as fearless_simd::SimdInt<S>>::Signed
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let token = x.token();
            let (biased, subnormal) = exponent_bits::<S, V>(x);
            let ordinary = biased - ($bias as $u);
            let exponent = select_bits::<S, V>(subnormal, ordinary - ($mant as $u), ordinary);
            let minimum = V::Bits::splat(token, <$i>::MIN as $u);
            let maximum = V::Bits::splat(token, <$i>::MAX as $u);
            let exponent = select_bits::<S, V>(x.simd_eq(0.0) | x.is_nan(), minimum, exponent);
            select_bits::<S, V>(x.is_infinite(), maximum, exponent).cast_signed()
        }

        /// Unbiased exponent as a floating-point value, with logarithmic specials.
        #[inline(always)]
        pub fn vector_logb<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let token = x.token();
            let (biased, subnormal) = exponent_bits::<S, V>(x);
            let scale = (1_u64 << $mant) as $t;
            let ordinary = V::from_bits(biased | scale.to_bits()) - (scale + $bias as $t);
            let exponent = subnormal.select(ordinary - ($mant as $t), ordinary);
            let exponent = x.simd_eq(0.0).select(V::splat(token, <$t>::NEG_INFINITY), exponent);
            x.is_finite().select(exponent, x.abs())
        }

        /// Split each lane into fractional and integral values.
        #[inline(always)]
        pub fn vector_modf<S, V>(x: V) -> (V, V)
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let integral = x.trunc();
            let fractional = x.is_infinite().select(V::splat(x.token(), 0.0), x - integral);
            (fractional.copysign(x), integral)
        }

        /// Step each lane one representable value toward its matching destination.
        #[inline(always)]
        pub fn vector_next_after<S, V>(from: V, to: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let token = from.token();
            let bits = from.to_bits();
            // Increasing the encoding increases a positive numeric value
            // but decreases a negative one.
            let increment = from.simd_lt(to) ^ from.is_sign_negative();
            let adjacent = V::from_bits(select_bits::<S, V>(increment, bits + 1, bits - 1));
            let tiny = V::splat(token, <$t>::from_bits(1)).copysign(to);
            let result = from.simd_eq(0.0).select(tiny, adjacent);
            let result = from.simd_eq(to).select(to, result);
            (from.is_nan() | to.is_nan()).select(V::splat(token, <$t>::NAN), result)
        }
    };
}
