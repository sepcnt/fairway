// Lane-wise counterparts to the same bounded recurrence and Stirling kernels.
macro_rules! gamma_packets {
    ($m:ident, $t:ty, $gamma_cut:literal, $log_cut:literal,
     $gamma_overflow:literal, $log_overflow:literal,
     $ln_hi:expr, $ln_lo:literal, $constant_hi:literal, $constant_lo:literal) => {
        #[inline(always)]
        fn packet_add<S, V>(a: (V, V), b: (V, V)) -> (V, V)
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let s = a.0 + b.0;
            let v = s - a.0;
            let e = ((a.0 - (s - v)) + (b.0 - v)) + (a.1 + b.1);
            let hi = s + e;
            (hi, (s - hi) + e)
        }

        #[inline(always)]
        fn packet_mul<S, V>(a: (V, V), b: V) -> (V, V)
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let p = a.0 * b;
            let e = a.1.mul_add_precise(b, a.0.mul_add_precise(b, -p));
            let hi = p + e;
            (hi, (p - hi) + e)
        }

        #[inline(always)]
        fn packet_poly<S, V>(x: V, p: &[$t]) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let (first, rest) = p.split_first().expect("nonempty coefficient table");
            let mut y = V::splat(x.token(), *first);
            for &k in rest {
                y = y.mul_add_precise(x, k);
            }
            y
        }

        #[inline(always)]
        fn packet_stirling<S, V>(w: V) -> (V, V)
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let token = w.token();
            let splat = |x| V::splat(token, x);
            let l = crate::math::pow::$m::packet_log2::<S, V>(w);
            let ln_hi = packet_mul::<S, V>(l, splat($ln_hi));
            let ln_lo = packet_mul::<S, V>(l, splat($ln_lo));
            let ln = packet_add::<S, V>(
                packet_add::<S, V>(ln_hi, ln_lo), (splat(-1.0), splat(0.0)),
            );
            let (half, tail) = packet_mul::<S, V>(ln, (w - 0.5) * 0.5);
            let hi = half + half;
            let inv = w.recip();
            let correction = inv * packet_poly::<S, V>(inv * inv, SERIES);
            let (p, q) = packet_add::<S, V>(
                (hi, tail + tail), (splat($constant_hi), splat($constant_lo) + correction),
            );
            (hi.is_infinite().select(hi, p), hi.is_infinite().select(splat(0.0), q))
        }

        /// Lane-wise gamma from the same recurrence and reflection as the scalar kernel.
        #[inline(always)]
        pub fn vector_tgamma<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let token = x.token();
            let zero = V::splat(token, 0.0);
            let one = V::splat(token, 1.0);
            let inf = V::splat(token, <$t>::INFINITY);
            let reflect = x.simd_lt(0.5);
            let w = reflect.select(one - x, x);
            let big = w.simd_ge($gamma_cut);
            let mut a = big.select(V::splat(token, 2.5), w);
            let mut n = (one, zero);
            let mut d = (one, zero);
            for _ in 0..2 {
                let up = a.simd_lt(2.0);
                let next = packet_mul::<S, V>(d, a);
                d = (up.select(next.0, d.0), up.select(next.1, d.1));
                a = up.select(a + 1.0, a);
            }
            for _ in 0..(($gamma_cut as u32) - 3) {
                let down = a.simd_ge(3.0);
                a = down.select(a - 1.0, a);
                let next = packet_mul::<S, V>(n, a);
                n = (down.select(next.0, n.0), down.select(next.1, n.1));
            }
            let p = packet_mul::<S, V>(n, packet_poly::<S, V>(a - 2.5, GAMMA));
            let q = p.0 / d.0;
            let residual = (-q).mul_add_precise(d.1, (-q).mul_add_precise(d.0, p.0) + p.1);
            let small = q + residual / d.0;
            let (hi, lo) = packet_stirling::<S, V>(w);
            let y = exp::vector_exp::<S, V, false, false, true>(hi);
            let big_gamma = y.mul_add_precise(lo, y);
            let gamma = big.select(big_gamma, small);
            let nearest = x.round_ties_even();
            let half = nearest * 0.5;
            let oscillates = half.simd_ne(half.trunc());
            let sine = trig::vector::<S, V, false>((x - nearest) * PI);
            let sine = oscillates.select(-sine, sine);
            let refl = V::splat(token, PI) / (sine * gamma);
            let gamma = reflect.select(refl, gamma);
            let gamma = x.simd_gt($gamma_overflow).select(inf, gamma);
            let pole = x.simd_lt(zero) & x.simd_eq(nearest);
            let gamma = pole.select(V::splat(token, <$t>::NAN), gamma);
            let gamma = x.simd_eq(zero).select(inf.copysign(x), gamma);
            x.is_nan().select(x, gamma)
        }

        /// Lane-wise log absolute gamma.
        #[inline(always)]
        pub fn vector_log_gamma<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let token = x.token();
            let zero = V::splat(token, 0.0);
            let one = V::splat(token, 1.0);
            let two = V::splat(token, 2.0);
            let reflect = x.simd_lt(0.5);
            let w = reflect.select(one - x, x);
            let p = packet_poly::<S, V>(w - 0.75, LOW);
            let low = w.mul_add_precise(p, -p);
            let big = w.simd_ge($log_cut);
            let mut y = big.select(one, w);
            let mut sum = zero;
            for _ in 0..(($log_cut as u32) - 2) {
                let down = y.simd_ge(two);
                y = down.select(y - 1.0, y);
                let ln = log::vector_log::<S,V,false,0,true>(y);
                sum = down.select(sum + ln, sum);
            }
            let q = two - y;
            let factor = (-y).mul_add_precise(q, q);
            let middle = factor.mul_add_precise(packet_poly::<S, V>(y - 1.5, MID), sum);
            let (p, q) = packet_stirling::<S, V>(w);
            let gamma = big.select(p + q, w.simd_lt(one).select(low, middle));
            let nearest = x.round_ties_even();
            let sine = trig::vector::<S, V, false>((x - nearest) * PI).abs();
            let tiny = x.abs().simd_lt(<$t>::MIN_POSITIVE);
            let s = tiny.select(x.abs(), sine);
            let log_pi = tiny.select(zero, V::splat(token, 1.1447298858494001741434));
            let refl = log_pi - log::vector_log::<S,V,false,0,true>(s) - gamma;
            let gamma = reflect.select(refl, gamma);
            let pole = x.simd_le(zero) & x.simd_eq(nearest);
            let gamma = (pole | x.simd_gt($log_overflow)).select(V::splat(token, <$t>::INFINITY), gamma);
            x.is_nan().select(x, gamma)
        }
    };
}
