//! Floating-point decomposition and adjacent representable values.

include!("float_manip/packet.rs");

macro_rules! float_manip {
    ($name:ident, $float:ty, $uint:ty, $int:ty, $mantissa:literal, $bias:literal) => {
        /// Operations for this IEEE 754 binary type.
        pub mod $name {
            float_manip_packets!($float, $uint, $int, $mantissa, $bias);
            #[inline]
            fn exponent(x: $float) -> $int {
                let bits = x.abs().to_bits();
                let biased = bits >> $mantissa;
                if biased != 0 {
                    biased as $int - $bias
                } else {
                    let msb = <$uint>::BITS - 1 - bits.leading_zeros();
                    msb as $int - ($mantissa + $bias - 1)
                }
            }

            /// Unbiased exponent of the magnitude. Zero and NaN return
            /// the minimum integer; infinities return the maximum.
            #[inline]
            pub fn ilogb(x: $float) -> $int {
                if x == 0.0 || x.is_nan() {
                    <$int>::MIN
                } else if x.is_infinite() {
                    <$int>::MAX
                } else {
                    exponent(x)
                }
            }

            /// Unbiased exponent of the magnitude as a floating-point value.
            /// Zero maps to negative infinity; NaN and infinities retain category.
            #[inline]
            pub fn logb(x: $float) -> $float {
                if x == 0.0 {
                    <$float>::NEG_INFINITY
                } else if x.is_nan() || x.is_infinite() {
                    x.abs()
                } else {
                    exponent(x) as $float
                }
            }

            /// Return the fractional part and integer part, both with the
            /// sign of the input (including a signed zero).
            #[inline]
            pub fn modf(x: $float) -> ($float, $float) {
                let integer = x.trunc();
                let fraction = if x.is_infinite() { 0.0 } else { x - integer };
                (fraction.copysign(x), integer)
            }

            /// Step one representable value from `from` toward `to`.
            #[inline]
            pub fn next_after(from: $float, to: $float) -> $float {
                if from.is_nan() || to.is_nan() {
                    <$float>::NAN
                } else if from == to {
                    to
                } else if from < to {
                    from.next_up()
                } else {
                    from.next_down()
                }
            }
        }
    };
}

float_manip!(single, f32, u32, i32, 23, 127);
float_manip!(double, f64, u64, i64, 52, 1023);
