//! Inverse sine and inverse cosine share the central-interval polynomial.
#![allow(clippy::excessive_precision)]

// The same Estrin schedule serves scalar and SIMD without captured closures.
macro_rules! polynomial {
    ($x:ident, $fma:ident) => {{
        let x2 = $x * $x;
        let x4 = x2 * x2;
        let a = $fma!($x, P[1], P[0]);
        let b = $fma!($x, P[3], P[2]);
        let low = $fma!(x2, b, a);
        if P.len() == 5 {
            $fma!(x4, P[4], low)
        } else {
            let c = $fma!($x, P[5], P[4]);
            let d = $fma!($x, P[7], P[6]);
            let e = $fma!($x, P[9], P[8]);
            let f = $fma!($x, P[11], P[10]);
            let middle = $fma!(x2, d, c);
            let high = $fma!(x2, f, e);
            let x8 = x4 * x4;
            $fma!(x8, high, $fma!(x4, middle, low))
        }
    }};
}

macro_rules! asin {
    ($module:ident, $t:ident; $($coef:literal),+ $(,)?) => {
        /// Inverse trigonometric kernels for this binary format.
        pub mod $module {
            use core::$t::consts::{FRAC_PI_2, PI};
            const P: &[$t] = &[$($coef),+];

            #[inline(always)]
            fn reduce(x: $t) -> (bool, $t, $t, $t) {
                macro_rules! fma {
                    ($a:expr, $b:expr, $c:expr) => { $a.mul_add($b, $c) };
                }
                let a = x.abs();
                let central = a < 0.5;
                let u = if central { a * a } else { a.mul_add(-0.5, 0.5) };
                let y = if central { a } else { u.sqrt() };
                (central, u, y, polynomial!(u, fma))
            }

            /// Arc sine in radians; the supported domain is [-1, 1].
            #[inline]
            pub fn asin(x: $t) -> $t {
                let (central, u, y, p) = reduce(x);
                let z = (u * y).mul_add(p, y);
                let z = if central { z } else { z.mul_add(-2.0, FRAC_PI_2) };
                z.copysign(x)
            }

            /// Arc cosine in radians; the supported domain is [-1, 1].
            #[inline]
            pub fn acos(x: $t) -> $t {
                let (central, u, y, p) = reduce(x);
                let t = p * (u * y);
                if central {
                    FRAC_PI_2 - (y.copysign(x) + t.copysign(x))
                } else {
                    let z = 2.0 * (y + t);
                    if x >= 0.0 { z } else { PI - z }
                }
            }

            #[inline(always)]
            fn reduce_packet<S, V>(x: V) -> (V::Mask, V, V, V)
            where
                S: fearless_simd::Simd,
                V: fearless_simd::SimdFloat<S, Element = $t>,
            {
                use fearless_simd::prelude::*;
                macro_rules! fma {
                    ($a:expr, $b:expr, $c:expr) => { $a.mul_add_precise($b, $c) };
                }
                let a = x.abs();
                let central = a.simd_lt(0.5);
                let u = central.select(a * a, a.mul_add_precise(-0.5, 0.5));
                let y = central.select(a, u.sqrt());
                (central, u, y, polynomial!(u, fma))
            }

            /// Lane-wise arc sine.
            #[inline(always)]
            pub fn vector_asin<S, V>(x: V) -> V
            where
                S: fearless_simd::Simd,
                V: fearless_simd::SimdFloat<S, Element = $t>,
            {
                use fearless_simd::prelude::*;
                let (central, u, y, p) = reduce_packet::<S, V>(x);
                let z = (u * y).mul_add_precise(p, y);
                central.select(z, z.mul_add_precise(-2.0, FRAC_PI_2)).copysign(x)
            }

            /// Lane-wise arc cosine.
            #[inline(always)]
            pub fn vector_acos<S, V>(x: V) -> V
            where
                S: fearless_simd::Simd,
                V: fearless_simd::SimdFloat<S, Element = $t>,
            {
                use fearless_simd::prelude::*;
                let (central, u, y, p) = reduce_packet::<S, V>(x);
                let token = x.token();
                let t = (u * y) * p;
                let short = V::splat(token, FRAC_PI_2) - (y.copysign(x) + t.copysign(x));
                let long = (y + t) * 2.0;
                let long = x.simd_ge(0.0).select(long, V::splat(token, PI) - long);
                central.select(short, long)
            }
        }
    };
}

asin!(single, f32;
    0.1666677296, 0.07495029271, 0.04547423869, 0.02424046025, 0.04197454825,
);
asin!(double, f64;
    0.1666666666666497543, 0.07500000000378581611, 0.04464285681377102438,
    0.03038195928038132237, 0.02237176181932048341, 0.01735956991223614604,
    0.01388715184501609218, 0.01215360525577377331, 0.006606077476277170610,
    0.01929045477267910674, -0.01581918243329996643, 0.03161587650653934628,
);
