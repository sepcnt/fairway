//! Arctangent reduction and the pinned polynomial approximations.

#![allow(clippy::excessive_precision)]

include!("atan_packet.rs");

macro_rules! atan {
    ($name:ident, $t:ident; $($c:expr),+ $(,)?) => {
        /// Arctangent functions for this binary width.
        pub mod $name {
            const COEFFICIENTS: &[$t] = &[$($c),+];
            atan_packets!($t);
            use core::$t::consts::{FRAC_PI_2, PI};

            // Pair adjacent coefficients and merge by squared powers.
            fn estrin(x: $t) -> $t {
                let pair = |i: usize| x.mul_add(COEFFICIENTS[i + 1], COEFFICIENTS[i]);
                let x2 = x * x;
                let x4 = x2 * x2;
                let octet = |i| x4.mul_add(x2.mul_add(pair(i + 6), pair(i + 4)),
                    x2.mul_add(pair(i + 2), pair(i)));
                let low = octet(0);
                if COEFFICIENTS.len() == 8 {
                    low
                } else {
                    let x8 = x4 * x4;
                    let upper = x2.mul_add(COEFFICIENTS[18], pair(16));
                    x8.mul_add(x8.mul_add(upper, octet(8)), low)
                }
            }

            #[inline]
            fn polynomial<const FAST: bool>(x: $t) -> $t {
                let y = x * x;
                if FAST {
                    let z2 = y * y;
                    let a = y.mul_add(-0.333017796278, 0.99999612569809);
                    let b = y.mul_add(-0.121763534843922, 0.195822671055794);
                    let c = y.mul_add(-0.0137210292741656, 0.0580778792500496);
                    (z2 * z2).mul_add(c, z2.mul_add(b, a)) * x
                } else {
                    (y * x).mul_add(estrin(y), x)
                }
            }

            #[inline]
            fn principal<const FAST: bool>(x: $t) -> $t {
                if x > 1.0 { FRAC_PI_2 - polynomial::<FAST>(1.0 / x) }
                else { polynomial::<FAST>(x) }
            }

            /// Accurate arctangent in radians.
            pub fn atan(x: $t) -> $t {
                principal::<false>(x.abs()).copysign(x)
            }

            /// Fast arctangent in radians.
            pub fn fast_atan(x: $t) -> $t {
                principal::<true>(x.abs()).copysign(x)
            }

            /// Fast arctangent for nonnegative arguments.
            pub fn fast_atan_positive(x: $t) -> $t {
                principal::<true>(x)
            }

            /// Accurate four-quadrant angle, with signed-zero and infinity handling.
            pub fn atan2(y: $t, x: $t) -> $t {
                quadrant::<false>(y, x)
            }

            /// Fast four-quadrant angle.
            pub fn fast_atan2(y: $t, x: $t) -> $t {
                quadrant::<true>(y, x)
            }

            #[inline]
            fn quadrant<const FAST: bool>(y: $t, x: $t) -> $t {
                if x.is_nan() || y.is_nan() { return <$t>::NAN; }
                let a = x.abs();
                let b = y.abs();
                let low = a.min(b);
                let high = a.max(b);
                let ratio = if low.is_infinite() { 1.0 }
                    else if high == 0.0 { 0.0 }
                    else { low / high };
                let theta = polynomial::<FAST>(ratio);
                let theta = if b > a { FRAC_PI_2 - theta } else { theta };
                let theta = if x.is_sign_negative() { PI - theta } else { theta };
                theta.copysign(y)
            }
        }
    };
}
atan!(
    single, f32;
    -0.333331018686294555664062, 0.199926957488059997558594,
    -0.142027363181114196777344, 0.106347933411598205566406,
    -0.0748900920152664184570312, 0.0425049886107444763183594,
    -0.0159569028764963150024414, 0.00282363896258175373077393,
);
atan!(
    double, f64;
    -0.333333333333311110369124, 0.199999999996591265594148,
    -0.14285714266771329383765, 0.111111105648261418443745,
    -0.090908995008245008229153, 0.0769219538311769618355029,
    -0.0666573579361080525984562, 0.0587666392926673580854313,
    -0.0523674852303482457616113, 0.0466667150077840625632675,
    -0.0407629191276836500001934, 0.0337852580001353069993897,
    -0.0254517624932312641616861, 0.016599329773529201970117,
    -0.00889896195887655491740809, 0.00370026744188713119232403,
    -0.00110611831486672482563471, 0.000209850076645816976906797,
    -1.88796008463073496563746e-5,
);
