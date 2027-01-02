//! Standalone sine and cosine use one sine polynomial and separate reductions.
#![allow(clippy::excessive_precision)]

macro_rules! evaluate {
    ($x:ident, $fma:ident) => {{
        let z = $x * $x;
        let z2 = z * z;
        let a = $fma!(z, P[1], P[0]);
        let b = $fma!(z, P[3], P[2]);
        let p = $fma!(z2, b, a);
        let p = if P.len() == 4 {
            p
        } else {
            let c = $fma!(z, P[5], P[4]);
            let d = $fma!(z, P[7], P[6]);
            let z4 = z2 * z2;
            let z8 = z4 * z4;
            $fma!(z8, P[8], $fma!(z4, $fma!(z2, d, c), p))
        };
        $fma!(z * $x, p, $x)
    }};
}

macro_rules! sin_cos {
    ($name:ident, $t:ident, $u:ty, $mant:literal;
     reduce [$($word:literal),+]; poly [$($coeff:literal),+]) => {
        /// Sine and cosine kernels for this binary format.
        pub mod $name {
            use core::$t::consts::FRAC_1_PI;
            const P: &[$t] = &[$($coeff),+];
            const NEG_PI: &[$t] = &[$($word),+];
            const SIGN: $u = 1 << (<$u>::BITS - 1);

            #[inline(always)]
            fn scalar<const COS: bool>(x: $t) -> $t {
                macro_rules! fma {
                    ($value:expr, $a:expr, $b:expr) => { ($value).mul_add($a, $b) };
                }
                let abs = x.abs();
                let n = if COS {
                    ((abs * FRAC_1_PI) as u32).wrapping_mul(2).wrapping_add(1)
                } else {
                    abs.mul_add(FRAC_1_PI, 0.5) as u32
                };
                let q = n as $t;
                let mut r = abs;
                for &c in NEG_PI {
                    r = q.mul_add(if COS { c * 0.5 } else { c }, r);
                }
                let flip = if COS { ((!n >> 1) & 1) as $u } else { (n & 1) as $u };
                let sign = if COS { 0 } else { x.to_bits() & SIGN };
                let r = <$t>::from_bits(r.to_bits() ^ (flip << (<$u>::BITS - 1)) ^ sign);
                let value = evaluate!(r, fma);
                if !COS && value == 0.0 { value.copysign(x) } else { value }
            }

            /// Sine over the original range of ±39,000 radians.
            #[inline]
            pub fn sin(x: $t) -> $t {
                scalar::<false>(x)
            }

            /// Cosine over the original range of ±39,000 radians.
            #[inline]
            pub fn cos(x: $t) -> $t {
                scalar::<true>(x)
            }

            /// Lane-wise sine or cosine over the same range.
            #[inline(always)]
            pub fn vector<S, V, const COS: bool>(x: V) -> V
            where
                S: fearless_simd::Simd,
                V: fearless_simd::SimdFloat<S, Element = $t>,
            {
                use fearless_simd::prelude::*;
                macro_rules! fma {
                    ($value:expr, $a:expr, $b:expr) => { ($value).mul_add_precise($a, $b) };
                }
                let abs = x.abs();
                let bias = (1_u64 << $mant) as $t;
                let low = ((1 as $u) << $mant) - 1;
                let (n, q) = if COS {
                    let floor = (abs * FRAC_1_PI).floor();
                    let n = (((floor + bias).to_bits() & low) << 1) + 1;
                    (n, floor.mul_add_precise(2.0, 1.0))
                } else {
                    let q = abs.mul_add_precise(FRAC_1_PI, 0.5).floor();
                    ((q + bias).to_bits() & low, q)
                };
                let mut r = abs;
                for &c in NEG_PI {
                    r = q.mul_add_precise(if COS { c * 0.5 } else { c }, r);
                }
                let flip = if COS { (!n >> 1) & 1 } else { n & 1 };
                let sign = if COS { V::Bits::splat(x.token(), 0) } else { x.to_bits() & SIGN };
                let r = V::from_bits(r.to_bits() ^ (flip << (<$u>::BITS - 1)) ^ sign);
                let value = evaluate!(r, fma);
                if COS { value } else { value.simd_eq(0.0).select(value.copysign(x), value) }
            }
        }
    };
}

sin_cos!(single, f32, u32, 23;
    reduce [-3.140625, -0.0009670257568359375, -6.2771141529083251953e-7, -1.2154201256553420762e-10];
    poly [-1.66666597127914428710938e-1, 8.33307858556509017944336e-3,
          -1.981069071916863322258e-4, 2.6083159809786593541503e-6]
);
sin_cos!(double, f64, u64, 52;
    reduce [-3.1415926218032836914, -3.1786509424591713469e-8,
            -1.2246467864107188502e-16, -1.2736634327021899816e-24];
    poly [-0.166666666666666657414808, 0.00833333333333332974823815,
          -0.000198412698412696162806809, 2.75573192239198747630416e-6,
          -2.50521083763502045810755e-8, 1.60590430605664501629054e-10,
          -7.64712219118158833288484e-13, 2.81009972710863200091251e-15,
          -7.97255955009037868891952e-18]
);
