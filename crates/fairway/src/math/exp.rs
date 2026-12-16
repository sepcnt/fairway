//! Split-ln(2) reduction, Estrin approximation, and exponent reconstruction.

// Keep the references' rounded coefficients visible at their source precision.
#![allow(clippy::excessive_precision)]

include!("exp/packet.rs");

macro_rules! coefficients {
    ($t:ty, $x:expr; $c0:expr, $c1:expr, $c2:expr, $c3:expr, $c4:expr) => {{
        let x: $t = $x;
        let x2 = x * x;
        let a = x.mul_add($c1, $c0);
        let b = x.mul_add($c3, $c2);
        x2.mul_add(x2.mul_add($c4, b), a)
    }};
}

macro_rules! family {
    ($name:ident, $t:ident, $bits:ty, $bias:literal, $shift:literal,
     $ln2_hi:expr, $ln2_lo:expr, $exp2_lo:expr, $ln_min:expr, $bin_min:expr,
     $normal_ln_min:expr; $($c:expr),+ $(,)?) => {
        /// Exponential functions for this binary floating-point type.
        pub mod $name {
            const COEFFICIENTS: &[$t] = &[$($c),+];
            const LOG2_E: $t = core::$t::consts::LOG2_E;
            packet!(
                $t, $bias, $shift, $ln2_hi, $ln2_lo, $exp2_lo,
                $ln_min, $bin_min, $normal_ln_min
            );

            #[inline]
            fn pow2(exponent: i32) -> $t {
                <$t>::from_bits(((exponent + $bias) as $bits) << $shift)
            }

            #[inline]
            fn scale(value: $t, exponent: i32) -> $t {
                // Both halves remain normal around the underflow/overflow
                // limits. The final multiply performs the one low-end round.
                let a = exponent >> 1;
                (value * pow2(a)) * pow2(exponent - a)
            }

            #[inline]
            fn reduce(x: $t, q: $t) -> $t {
                q.mul_add($ln2_lo, q.mul_add($ln2_hi, x))
            }

            #[inline]
            fn pair(x: $t, i: usize) -> $t {
                x.mul_add(COEFFICIENTS[i + 1], COEFFICIENTS[i])
            }

            #[inline]
            fn reduced_expm1(x: $t) -> $t {
                let x2 = x * x;
                let x4 = x2 * x2;
                let low = x2.mul_add(pair(x, 2), pair(x, 0));
                let polynomial = if COEFFICIENTS.len() == 6 {
                    x4.mul_add(pair(x, 4), low)
                } else {
                    let p4 = x2.mul_add(pair(x, 6), pair(x, 4));
                    let p8 = x2.mul_add(COEFFICIENTS[10], pair(x, 8));
                    (x4 * x4).mul_add(p8, x4.mul_add(p4, low))
                };
                x2.mul_add(polynomial, x)
            }

            /// Natural exponential, retaining subnormal results.
            pub fn exp(x: $t) -> $t {
                if x.is_nan() { return x; }
                if x < $ln_min { return 0.0; }
                let q = (x * LOG2_E).round_ties_even();
                if q > ($bias + 1) as $t { return <$t>::INFINITY; }
                scale(1.0 + reduced_expm1(reduce(x, q)), q as i32)
            }

            /// Base-two exponential, retaining subnormal results.
            pub fn exp2(x: $t) -> $t {
                if x.is_nan() { return x; }
                if x <= $bin_min { return 0.0; }
                let q = x.round_ties_even();
                if q > ($bias + 1) as $t { return <$t>::INFINITY; }
                let fraction = x - q;
                let r = fraction.mul_add($exp2_lo, fraction * 0.5);
                scale(1.0 + reduced_expm1(r), q as i32)
            }

            // The high part is already clamped to the finite power range.
            #[inline(always)]
            pub(crate) fn exp2_parts(high: $t, low: $t) -> $t {
                let q = high.round_ties_even();
                let fraction = (high - q) + low;
                let r = fraction.mul_add($exp2_lo, fraction * 0.5);
                scale(1.0 + reduced_expm1(r), q as i32)
            }

            /// Natural exponential minus one, preserving signed zero.
            pub fn expm1(x: $t) -> $t {
                if x.is_nan() { return x; }
                if x < $ln_min { return -1.0; }
                let q = (x * LOG2_E).round_ties_even();
                if q > ($bias + 1) as $t { return <$t>::INFINITY; }
                let y = reduced_expm1(reduce(x, q));
                if q == 0.0 { y.copysign(x) } else { scale(y + 1.0, q as i32) - 1.0 }
            }

            /// Degree-four natural exponential. Set `SUBNORMALS` to false
            /// for the normal-range or non-positive specialization.
            pub fn fast_exp<const SUBNORMALS: bool>(x: $t) -> $t {
                if !SUBNORMALS && x < $normal_ln_min || SUBNORMALS && x < $ln_min {
                    return 0.0;
                }
                if x.is_nan() { return x; }
                let q = (x * LOG2_E).round_ties_even();
                if q > ($bias + 1) as $t { return <$t>::INFINITY; }
                let r = q.mul_add(-core::$t::consts::LN_2, x);
                let p = coefficients!($t, r; 1.0000001510806225, 0.9999622811704683,
                    0.4999836570457567, 0.16792157982876813, 0.04195943986298707);
                fast_scale::<SUBNORMALS>(p, q as i32)
            }

            /// Degree-four base-two exponential.
            pub fn fast_exp2<const SUBNORMALS: bool>(x: $t) -> $t {
                if !SUBNORMALS && x <= -($bias as $t) || SUBNORMALS && x <= $bin_min {
                    return 0.0;
                }
                if x.is_nan() { return x; }
                let q = x.round_ties_even();
                if q > ($bias + 1) as $t { return <$t>::INFINITY; }
                let p = coefficients!($t, x - q; 1.0000001510806225, 0.6931210452336307,
                    0.24021865239713608, 0.055922031175653655, 0.009685741634563456);
                fast_scale::<SUBNORMALS>(p, q as i32)
            }

            #[inline]
            fn fast_scale<const SUBNORMALS: bool>(value: $t, exponent: i32) -> $t {
                if SUBNORMALS { scale(value, exponent) } else { value * pow2(exponent) }
            }
        }
    };
}

family!(
    single, f32, u32, 127, 23,
    -0.693145751953125, -1.428606765330187045e-6, 0.193147182464599609375,
    -104.0, -150.0, -88.0;
    0.5, 0.166666671633720397949219, 0.0416664853692054748535156,
    0.00833336077630519866943359, 0.00139304355252534151077271,
    0.000198527617612853646278381,
);
family!(
    double, f64, u64, 1023, 52,
    -0.6931471805596629565116018, -0.28235290563031577122588448175e-12,
    0.1931471805599453139823396, -1000.0, -1075.0, -709.0;
    0.5, 0.166666666666666851703837, 0.0416666666666665047591422,
    0.00833333333331652721664984, 0.00138888888889774492207962,
    0.000198412698960509205564975, 2.4801587159235472998791e-5,
    2.75572362911928827629423e-6, 2.75573911234900471893338e-7,
    2.51112930892876518610661e-8, 2.08860621107283687536341e-9,
);
