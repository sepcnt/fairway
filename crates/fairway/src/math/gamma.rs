//! Gamma and log-gamma: bounded recurrence, compensated Stirling and reflection.
#![allow(clippy::excessive_precision)]

include!("gamma_packet.rs");

macro_rules! gamma {
    ($m:ident, $t:ident, $gamma_cut:literal, $log_cut:literal,
     $gamma_overflow:literal, $log_overflow:literal,
     $ln_hi:expr, $ln_lo:literal, $constant_hi:literal, $constant_lo:literal;
     series [$($series:literal),+]; gamma [$($gamma:literal),+];
     mid [$($mid:literal),+]; low [$($low:literal),+]) => {
        /// Gamma functions of this floating-point width.
        pub mod $m {
            use core::$t::consts::PI;
            use crate::math::{exp::$m as exp, log::$m as log, pow::$m::log2_parts, trig::sin::$m as trig};

            gamma_packets!($m, $t, $gamma_cut, $log_cut, $gamma_overflow,
                $log_overflow, $ln_hi, $ln_lo, $constant_hi, $constant_lo);
            const SERIES: &[$t] = &[$($series),+];
            const GAMMA: &[$t] = &[$($gamma),+];
            const MID: &[$t] = &[$($mid),+];
            const LOW: &[$t] = &[$($low),+];

            #[inline(always)]
            fn add(a: ($t, $t), b: ($t, $t)) -> ($t, $t) {
                let s = a.0 + b.0;
                let v = s - a.0;
                let e = ((a.0 - (s - v)) + (b.0 - v)) + (a.1 + b.1);
                let hi = s + e;
                (hi, (s - hi) + e)
            }

            #[inline(always)]
            fn mul(a: ($t, $t), b: $t) -> ($t, $t) {
                let p = a.0 * b;
                let e = a.1.mul_add(b, a.0.mul_add(b, -p));
                let hi = p + e;
                (hi, (p - hi) + e)
            }

            #[inline(always)]
            fn poly(x: $t, p: &[$t]) -> $t {
                let (first, rest) = p.split_first().expect("nonempty coefficient table");
                let mut y = *first;
                for &k in rest {
                    y = y.mul_add(x, k);
                }
                y
            }

            #[inline]
            fn stirling(w: $t) -> ($t, $t) {
                let (log_hi, log_lo) = log2_parts(w);
                let ln_hi = mul((log_hi, log_lo), $ln_hi);
                let ln_lo = mul((log_hi, log_lo), $ln_lo);
                let ln = add(add(ln_hi, ln_lo), (-1.0, 0.0));
                let half = mul(ln, (w - 0.5) * 0.5);
                // Double the normalized high part only after accounting for
                // the residual: a near-limit result may otherwise overflow.
                let inv = 1.0 / w;
                let correction = inv * poly(inv * inv, SERIES);
                let hi = half.0 + half.0;
                if hi.is_infinite() { return (hi, 0.0); }
                add((hi, half.1 + half.1),
                    ($constant_hi, $constant_lo + correction))
            }

            #[inline]
            fn gamma_positive(mut x: $t) -> $t {
                if x >= $gamma_cut {
                    let (hi, lo) = stirling(x);
                    let y = exp::exp(hi);
                    return y.mul_add(lo, y);
                }
                let mut n = (1.0, 0.0);
                let mut d = (1.0, 0.0);
                while x < 2.0 {
                    d = mul(d, x);
                    x += 1.0;
                }
                while x >= 3.0 {
                    x -= 1.0;
                    n = mul(n, x);
                }
                let p = mul(n, poly(x - 2.5, GAMMA));
                let q = p.0 / d.0;
                let error = (-q).mul_add(d.1, (-q).mul_add(d.0, p.0) + p.1);
                q + error / d.0
            }

            #[inline]
            fn log_gamma_positive(mut x: $t) -> $t {
                if x >= $log_cut {
                    let (hi, lo) = stirling(x);
                    return hi + lo;
                }
                if x < 1.0 {
                    let p = poly(x - 0.75, LOW);
                    return x.mul_add(p, -p);
                }
                let mut sum = 0.0;
                while x >= 2.0 {
                    x -= 1.0;
                    sum += log::ln(x);
                }
                let q = 2.0 - x;
                let factor = (-x).mul_add(q, q);
                factor.mul_add(poly(x - 1.5, MID), sum)
            }

            /// Gamma from the pinned recurrence and asymptotic approximations.
            #[inline]
            pub fn tgamma(x: $t) -> $t {
                if x.is_nan() { return x; }
                if x > $gamma_overflow { return <$t>::INFINITY; }
                if x == 0.0 { return <$t>::INFINITY.copysign(x); }
                let nearest = x.round_ties_even();
                if x < 0.0 && x == nearest { return <$t>::NAN; }
                if x >= 0.5 { return gamma_positive(x); }
                let s = trig::sin(PI * (x - nearest));
                let s = if (nearest * 0.5).fract() == 0.0 { s } else { -s };
                PI / (s * gamma_positive(1.0 - x))
            }

            /// Natural logarithm of the absolute gamma value.
            #[inline]
            pub fn log_gamma(x: $t) -> $t {
                if x.is_nan() { return x; }
                if x > $log_overflow || (x <= 0.0 && x == x.trunc()) {
                    return <$t>::INFINITY;
                }
                if x >= 0.5 { return log_gamma_positive(x); }
                let y = log_gamma_positive(1.0 - x);
                if x.abs() < <$t>::MIN_POSITIVE { return -log::ln(x.abs()) - y; }
                let s = trig::sin(PI * (x - x.round_ties_even())).abs();
                1.1447298858494001741434 - log::ln(s) - y
            }
        }
    };
}

gamma!(single, f32, 4.0, 4.0, 35.040095, 4.085003e36,
    core::f32::consts::LN_2, -1.9046542121259336e-9, 0.4189385175704956, 1.563417661998301e-8;
    series [0.0007427214288710828, -0.0027766148725720703, 0.08333332931388039];
    gamma [0.001607034915482715, 0.010780565616863308, 0.028360953629043274, 0.10961204737926883, 0.2538712358604304, 0.6545616480372625, 0.934734521715248, 1.3293403641787918];
    mid [0.00238831134, -0.00397213376, 0.00535511656, -0.00927653644, 0.016803567, -0.0313190425, 0.0629112789, -0.145959697, 0.483128951];
    low [-1.40863339, 1.18704979, -0.81872104, 0.723862927, -0.673221395, 0.655416733, -0.719965008, 1.09094739, -0.813123806]
);

gamma!(double, f64, 8.0, 12.0, 171.61447887182298, 2.5599833278516383e305,
    core::f64::consts::LN_2, 2.3190468138462996e-17, 0.4189385332046728, -3.8782941580672414e-17;
    series [-0.0016526004455595122, 0.0008372834512071336, -0.0005952025951802712, 0.0007936506649488252, -0.002777777777606244, 0.0833333333333333];
    gamma [2.038631996005556e-07, -5.060382483924732e-07, 1.0675361551610872e-06, -2.5237611386457594e-06, 7.257335209971111e-06, -1.2810259356350584e-05, 6.132951527532448e-05, 3.942933739732899e-06, 0.0007544741634534283, 0.001607400398278153, 0.010392403424525895, 0.028360780598296692, 0.10967323400218487, 0.253871246841081, 0.6545585779813367, 0.9347345216260858, 1.329340388179137];
    mid [2.7601736760716535e-05, -4.3458333543198137e-05, 3.581888030972756e-05, -5.6969476167985029e-05, 0.0001073270909194498, -0.0001715654244759322, 0.00027099300921864671, -0.00043754969398502409, 0.00071155062268775133, -0.0011644589445235255, 0.0019229144861301855, -0.0032120714838724603, 0.0054464578966048312, -0.0094256225300762171, 0.016797098630444426, -0.031308487499847056, 0.062911401074568038, -0.14595989591431094, 0.48312895054098087];
    low [-15.548294260608042, 12.284843340929337, -5.118578439889296, 4.0915134400148023, -3.8614319065200999, 3.1052563349956928, -2.4708509229390843, 2.0105874995065292, -1.6495725282916478, 1.3638192653661416, -1.1396020445425534, 0.96515178838859494, -0.83191158526198028, 0.73473508727089576, -0.6729879446836875, 0.65522436942156825, -0.71996611036258851, 1.0909482962451835, -0.8131238057251815]
);
