// Hyperbolic tangent kernels share the existing vector exponential or the
// same rational approximation as the scalar implementation.

macro_rules! tanh_packets {
    ($m:ident, $t:ident) => {
        /// Evaluate a native or fixed-width vector of hyperbolic tangents.
        #[inline(always)]
        pub fn vector_tanh<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let a = x.abs();
            // Unsaturated lanes have a bounded, nonnegative argument.
            // Other finite lanes and infinities are selected to one below.
            let r = crate::math::exp::$m::vector_expm1_for_tanh::<S, V>(a + a);
            let z = a.simd_gt(18.714973875).select(V::splat(x.token(), 1.0), r / (r + 2.0));
            z.copysign(x)
        }

        /// Evaluate the rational fast hyperbolic tangent approximation.
        #[inline(always)]
        pub fn vector_fast_tanh<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let magnitude = x.abs();
            let y = magnitude.min(V::splat(x.token(), 6.65));
            let u = y * y;
            let u2 = u * u;
            let p1 = u.mul_add_precise(0.1241054959918859, 1.0);
            let p2 = u.mul_add_precise(4.384877434150902e-6, 0.002373373217532085);
            let q1 = u.mul_add_precise(0.4574366996671967, 1.0);
            let q2 = u.mul_add_precise(0.0001528102763059944, 0.02152238002247929);
            let p = u2.mul_add_precise(p2, p1);
            let q = u2.mul_add_precise(q2, q1);
            // The clamped input and both polynomials are nonnegative.
            // The quotient therefore has no sign bit to clear.
            let result = (y * p / q).min(V::splat(x.token(), 1.0));
            let sign = x.to_bits() ^ magnitude.to_bits();
            x.is_nan().select(x, V::from_bits(result.to_bits() | sign))
        }
    };
}
