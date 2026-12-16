//! Hyperbolic functions using the matched exponential and log kernels.

include!("hyper/packet.rs");
include!("hyper/remaining_packet.rs");

macro_rules! hyperbolic {
    ($m:ident, $t:ident) => {
        /// Hyperbolic functions for this binary floating-point type.
        pub mod $m {
            tanh_packets!($m, $t);
            hyper_packets!($m, $t);
            use crate::math::{
                exp::$m::expm1,
                log::$m::{ln, ln_1p},
            };

            /// Hyperbolic sine, preserving signed zero.
            pub fn sinh(x: $t) -> $t {
                let y = expm1(x.abs());
                let magnitude = if y.is_infinite() {
                    y
                } else {
                    ((y + 2.0) / (y + 1.0)) * (y * 0.5)
                };
                magnitude.copysign(x)
            }

            /// Hyperbolic cosine.
            pub fn cosh(x: $t) -> $t {
                let y = expm1(x.abs());
                if y.is_infinite() {
                    y
                } else {
                    let z = ((y + 2.0) / (y + 1.0)) * (y * 0.5);
                    (y - z) + 1.0
                }
            }

            /// Hyperbolic tangent, preserving signed zero.
            pub fn tanh(x: $t) -> $t {
                let a = x.abs();
                let y = if a > 18.714973875 {
                    1.0
                } else {
                    let r = expm1(a + a);
                    r / (r + 2.0)
                };
                y.copysign(x)
            }

            /// Fast rational approximation to the hyperbolic tangent.
            pub fn fast_tanh(x: $t) -> $t {
                if x.is_nan() {
                    return x;
                }
                let y = x.abs().min(6.65);
                let u = y * y;
                let u2 = u * u;
                let p1 = u.mul_add(0.1241054959918859, 1.0);
                let p2 = u.mul_add(4.384877434150902e-6, 0.002373373217532085);
                let q1 = u.mul_add(0.4574366996671967, 1.0);
                let q2 = u.mul_add(0.0001528102763059944, 0.02152238002247929);
                let p = u2.mul_add(p2, p1);
                let q = u2.mul_add(q2, q1);
                (y * p / q).min(1.0).copysign(x)
            }

            /// Inverse hyperbolic sine; the large-input branch avoids squaring.
            pub fn asinh(x: $t) -> $t {
                let a = x.abs();
                if a < 1.0 / 268_435_456.0 {
                    return x;
                }
                let value = if a > 268_435_456.0 {
                    ln(a) + core::$t::consts::LN_2
                } else {
                    let aa = a * a;
                    let root = (aa + 1.0).sqrt();
                    if a < 2.0 {
                        ln_1p(a + aa / (root + 1.0))
                    } else {
                        ln(a.mul_add(2.0, 1.0 / (root + a)))
                    }
                };
                value.copysign(x)
            }

            /// Inverse hyperbolic cosine on x >= 1.
            pub fn acosh(x: $t) -> $t {
                if x > 268_435_456.0 {
                    ln(x) + core::$t::consts::LN_2
                } else if x > 2.0 {
                    let root = x.mul_add(x, -1.0).sqrt();
                    ln(x.mul_add(2.0, -1.0 / (root + x)))
                } else {
                    let d = x - 1.0;
                    ln_1p(d.mul_add(2.0, d * d).sqrt() + d)
                }
            }

            /// Inverse hyperbolic tangent, preserving signed zero.
            pub fn atanh(x: $t) -> $t {
                let a = x.abs();
                (0.5 * ln_1p((a + a) / (1.0 - a))).copysign(x)
            }
        }
    };
}

#[allow(clippy::excessive_precision)]
mod precisions {
    hyperbolic!(single, f32);
    hyperbolic!(double, f64);
}
pub use precisions::{double, single};
