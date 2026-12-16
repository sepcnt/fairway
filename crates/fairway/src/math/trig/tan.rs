//! Tangent approximations with split-constant range reduction.
#![allow(clippy::excessive_precision)]

include!("tan_packet.rs");

macro_rules! tangent {
    ($name:ident, $t:ident, $u:ty, $mant:literal, $fopi:literal;
     reduce [$($dp:expr),+]; cos [$($cos:literal),+]; sin [$($sin:literal),+];
     fast_pi [$hi:expr, $mid:literal, $tail:literal], pole_hi $pole_hi:expr) => {
        /// Tangent functions for this floating-point width.
        pub mod $name {
            const TURN: &[$t] = &[$($dp),+];
            const COS: &[$t] = &[$($cos),+];
            const SIN: &[$t] = &[$($sin),+];
            const SIGN: $u = 1 << (<$u>::BITS - 1);
            const PI_HI: $t = $hi;
            const PI_MID: $t = $mid;
            const PI_TAIL: $t = $tail;
            const POLE_HI: $t = $pole_hi;
            const ONE_OVER_PI: $t = core::$t::consts::FRAC_1_PI;
            tan_packets!($t, $u, $mant, $fopi);

            #[inline(always)]
            fn horner(z: $t, p: &[$t]) -> $t {
                let mut value = p[0];
                for &c in &p[1..] {
                    value = value.mul_add(z, c);
                }
                value
            }

            /// Compute sine and cosine together over ±39,000 radians.
            #[inline(always)]
            pub fn sin_cos(x: $t) -> ($t, $t) {
                let abs = x.abs();
                let octant = ((abs * $fopi) as u32).wrapping_add(1) & !1;
                let q = octant as $t;
                let mut r = abs;
                for &p in TURN {
                    r = q.mul_add(p, r);
                }
                let z = r * r;
                let c = z.mul_add(-0.5, horner(z, COS) * z * z) + 1.0;
                let s = (horner(z, SIN) * z).mul_add(r, r);
                let (s, c) = if octant & 2 == 0 { (s, c) } else { (c, s) };
                let flip_s = if octant & 4 == 0 { 0 } else { SIGN };
                let flip_c = if octant.wrapping_sub(2) & 4 == 0 { SIGN } else { 0 };
                let s = <$t>::from_bits(s.to_bits() ^ (x.to_bits() & SIGN) ^ flip_s);
                let c = <$t>::from_bits(c.to_bits() ^ flip_c);
                (s, c)
            }

            /// Tangent for the original supported range, ±39,000 radians.
            #[inline]
            pub fn tan(x: $t) -> $t {
                let (s, c) = sin_cos(x);
                s / c
            }

            /// Fast rational tangent with a signed, high-precision pole distance.
            #[inline]
            pub fn fast_tan(x: $t) -> $t {
                let q = (x * ONE_OVER_PI).round_ties_even();
                let first = q.mul_add(-PI_HI, x);
                let r = q.mul_add(-PI_TAIL, q.mul_add(-PI_MID, first));
                let sign = if r == 0.0 { x } else { r };
                let sign_bit = sign.to_bits() & SIGN;
                let signed_first = <$t>::from_bits(first.to_bits() ^ sign_bit);
                let signed_q = <$t>::from_bits(q.to_bits() ^ sign_bit);
                let q_half = signed_q + 0.5;
                let dx = q_half.mul_add(PI_TAIL, q_half.mul_add(PI_MID, PI_HI * 0.5 - signed_first));
                let a = r.abs();
                let u = a * a;
                let p = u.mul_add(u.mul_add(0.0011413062935132635, -0.1122671620241909), 1.0);
                let q = u.mul_add(-0.016338901306484525, 0.40528469663390199);
                a.copysign(sign) * p / (dx * (POLE_HI + a) * q)
            }
        }
    };
}

tangent!(
    single, f32, u32, 23, 1.27323954473516;
    reduce [-0.25 * 3.140625, -0.25 * 0.0009670257568359375,
            -0.25 * 6.2771141529083251953e-7, -0.25 * 1.2154201256553420762e-10];
    cos [2.443315711809948e-5, -1.388731625493765e-3, 4.166664568298827e-2];
    sin [-1.9515295891e-4, 8.3321608736e-3, -1.6666654611e-1];
    fast_pi [core::f32::consts::PI, -8.742277657347585773097e-8, -3.430248993517596376012e-15],
    pole_hi f32::from_bits(0x3fc90fda)
);
tangent!(
    double, f64, u64, 52, 1.2732395447351626861510701069801148;
    reduce [-7.85398125648498535156e-1, -3.77489470793079817668e-8, -2.69515142907905952645e-15];
    cos [-1.13585365213876817300e-11, 2.08757008419747316778e-9,
         -2.75573141792967388112e-7, 2.48015872888517045348e-5,
         -1.38888888888730564116e-3, 4.16666666666665929218e-2];
    sin [1.58962301576546568060e-10, -2.50507477628578072866e-8,
         2.75573136213857245213e-6, -1.98412698295895385996e-4,
         8.33333333332211858878e-3, -1.66666666666666307295e-1];
    fast_pi [core::f64::consts::PI, 1.22464679914735320717376402945839660e-16,
             -2.99476980971833966613301542650298899e-33],
    pole_hi core::f64::consts::FRAC_PI_2
);
