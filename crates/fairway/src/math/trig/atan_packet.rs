// Shared polynomial and quadrant reduction for native or portable packets.
macro_rules! atan_packets {
    ($t:ident) => {
        #[inline(always)]
        fn packet_pair<S, V, const I: usize>(y: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            y.mul_add_precise(COEFFICIENTS[I + 1], COEFFICIENTS[I])
        }

        #[inline(always)]
        fn packet_octet<S, V, const A: usize, const B: usize, const C: usize, const D: usize>(
            y: V, y2: V, y4: V,
        ) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            y4.mul_add_precise(
                y2.mul_add_precise(packet_pair::<S, V, D>(y), packet_pair::<S, V, C>(y)),
                y2.mul_add_precise(packet_pair::<S, V, B>(y), packet_pair::<S, V, A>(y)),
            )
        }

        #[inline(always)]
        fn packet_polynomial<S, V, const FAST: bool>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let y = x * x;
            let y2 = y * y;
            let y4 = y2 * y2;
            if FAST {
                let a = y.mul_add_precise(-0.333017796278, 0.99999612569809);
                let b = y.mul_add_precise(-0.121763534843922, 0.195822671055794);
                let c = y.mul_add_precise(-0.0137210292741656, 0.0580778792500496);
                return y4.mul_add_precise(c, y2.mul_add_precise(b, a)) * x;
            }
            // Explicit inline helpers keep wide vectors in registers across
            // the target-feature boundary instead of outlining closures.
            let low = packet_octet::<S, V, 0, 2, 4, 6>(y, y2, y4);
            let p = if COEFFICIENTS.len() == 8 {
                low
            } else {
                let y8 = y4 * y4;
                let upper = y2.mul_add_precise(COEFFICIENTS[18], packet_pair::<S, V, 16>(y));
                let middle = packet_octet::<S, V, 8, 10, 12, 14>(y, y2, y4);
                y8.mul_add_precise(y8.mul_add_precise(upper, middle), low)
            };
            (y * x).mul_add_precise(p, x)
        }

        /// Arctangent of a vector, in radians.
        /// `POSITIVE` is for the fast nonnegative-input variant.
        #[inline(always)]
        pub fn vector_atan<S, V, const FAST: bool, const POSITIVE: bool>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let one = V::splat(x.token(), 1.0);
            let half_pi = V::splat(x.token(), FRAC_PI_2);
            let a = if POSITIVE { x } else { x.abs() };
            let reflect = a.simd_gt(one);
            let divisor = reflect.select(a, one);
            let p = packet_polynomial::<S, V, FAST>(reflect.select(one / divisor, a));
            let theta = reflect.select(half_pi - p, p);
            if POSITIVE { theta } else { theta.copysign(x) }
        }

        /// Four-quadrant arctangent with signed-zero, infinity and NaN handling.
        #[inline(always)]
        pub fn vector_atan2<S, V, const FAST: bool>(y: V, x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let token = x.token();
            let zero = V::splat(token, 0.0);
            let one = V::splat(token, 1.0);
            let a = x.abs();
            let b = y.abs();
            let num = a.min(b);
            let den = a.max(b);
            let divisor = den.simd_eq(zero).select(one, den);
            let mapped = num.is_infinite().select(one, num / divisor);
            let p = packet_polynomial::<S, V, FAST>(mapped);
            let angle = b.simd_gt(a).select(V::splat(token, FRAC_PI_2) - p, p);
            let angle = x.is_sign_negative().select(V::splat(token, PI) - angle, angle);
            (x.is_nan() | y.is_nan()).select(V::splat(token, <$t>::NAN), angle.copysign(y))
        }
    };
}
