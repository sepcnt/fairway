// Compile-time polynomial selection and branch-free quadrant handling.

macro_rules! tan_packets {
    ($t:ty, $u:ty, $mant:literal, $fopi:literal) => {
        #[inline(always)]
        fn packet_horner<S, V>(z: V, coeffs: &[$t]) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let mut p = V::splat(z.token(), coeffs[0]);
            for &c in &coeffs[1..] {
                p = p.mul_add_precise(z, c);
            }
            p
        }

        #[inline(always)]
        fn packet_poly<S, V>(z: V, coeffs: &[$t]) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            if V::LEN * core::mem::size_of::<$t>() != 64 {
                return packet_horner::<S, V>(z, coeffs);
            }
            let z2 = z * z;
            if coeffs.len() == 3 {
                z2.mul_add_precise(coeffs[0], z.mul_add_precise(coeffs[1], coeffs[2]))
            } else {
                let a = z.mul_add_precise(coeffs[0], coeffs[1]);
                let b = z.mul_add_precise(coeffs[2], coeffs[3]);
                let c = z.mul_add_precise(coeffs[4], coeffs[5]);
                (z2 * z2).mul_add_precise(a, z2.mul_add_precise(b, c))
            }
        }

        #[inline(always)]
        fn unsigned_pair<S, V>(x: V) -> (V, V, V::Bits)
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let abs = x.abs();
            let bias = (1_u64 << $mant) as $t;
            let mut r = abs;
            let index = if V::LEN * core::mem::size_of::<$t>() == 64 {
                // Round directly to a multiple of pi/2. The quadrant bits
                // are derived in parallel, not needed for the float reducer.
                let quarter = abs.mul_add_precise(($fopi as $t) * 0.5, 0.5).floor();
                for &word in TURN {
                    r = quarter.mul_add_precise(word * 2.0, r);
                }
                ((quarter + bias).to_bits() & ((1 as $u) << $mant).wrapping_sub(1)) << 1
            } else {
                let octant = (((abs * $fopi).floor() + bias).to_bits() + 1) & !(1 as $u);
                let index = octant & ((1 as $u) << $mant).wrapping_sub(1);
                let q = V::from_bits(index | bias.to_bits()) - bias;
                for &word in TURN {
                    r = q.mul_add_precise(word, r);
                }
                index
            };
            let z = r * r;
            let c = z.mul_add_precise(-0.5, packet_poly::<S, V>(z, COS) * z * z) + 1.0;
            let s = (packet_poly::<S, V>(z, SIN) * z).mul_add_precise(r, r);
            let even_quadrant = (index & 2).simd_eq(0);
            let num = even_quadrant.select(s, c);
            let den = even_quadrant.select(c, s);
            (num, den, index)
        }

        /// Lane-wise sine and cosine computed together.
        #[inline(always)]
        pub fn vector_sin_cos<S, V>(x: V) -> (V, V)
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let (s, c, index) = unsigned_pair::<S, V>(x);
            let sine_sign = ((index & 4) << (<$u>::BITS - 3)) ^ (x.to_bits() & SIGN);
            let cosine_sign = (!(index - 2) & 4) << (<$u>::BITS - 3);
            (V::from_bits(s.to_bits() ^ sine_sign), V::from_bits(c.to_bits() ^ cosine_sign))
        }

        /// Lane-wise tangent over the original ±39,000 radian range.
        #[inline(always)]
        pub fn vector_tan<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let (num, den, index) = unsigned_pair::<S, V>(x);
            // Tangent flips sign in the odd quadrants, where we exchanged sine and cosine.
            let flip = (index & 2) << (<$u>::BITS - 2);
            V::from_bits((num / den).to_bits() ^ (x.to_bits() & SIGN) ^ flip)
        }

        /// Lane-wise fast tangent with the original pole-aware reduction.
        #[inline(always)]
        pub fn vector_fast_tan<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let q = (x * ONE_OVER_PI).round_ties_even();
            let first = q.mul_add_precise(-PI_HI, x);
            let r = q.mul_add_precise(-PI_TAIL, q.mul_add_precise(-PI_MID, first));
            let sign = r.simd_eq(0.0).select(x, r);
            let sign_bit = sign.to_bits() & SIGN;
            let signed_first = V::from_bits(first.to_bits() ^ sign_bit);
            let signed_q = V::from_bits(q.to_bits() ^ sign_bit);
            let q_half = signed_q + 0.5;
            let base = V::splat(x.token(), PI_HI * 0.5) - signed_first;
            let dx = q_half.mul_add_precise(PI_TAIL, q_half.mul_add_precise(PI_MID, base));
            let a = r.abs();
            let u = a * a;
            let p = u.mul_add_precise(u.mul_add_precise(0.0011413062935132635, -0.1122671620241909), 1.0);
            let q = u.mul_add_precise(-0.016338901306484525, 0.40528469663390199);
            let sum = a + POLE_HI;
            let den = if <$u>::BITS == 32 {
                // Finish the non-pole factors while the split reduction computes dx.
                dx * (sum * q)
            } else {
                (dx * sum) * q
            };
            a.copysign(sign) * p / den
        }
    };
}
