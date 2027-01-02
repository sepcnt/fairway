//! Division by a reusable scalar divisor, with Highway's integer rounding.

use fearless_simd::Simd;

mod vector;

#[derive(Clone, Copy)]
enum Reduction<T> {
    PowerOfTwo(u32),
    MultiplyHigh { multiplier: T, shift: u32 },
}

/// A nonzero divisor with the shift or reciprocal needed for repeated division.
#[derive(Clone, Copy)]
pub struct Divisor<T> {
    value: T,
    reduction: Reduction<T>,
}

impl<T: Copy> Divisor<T> {
    /// Return the power-of-two shift when the divisor magnitude is a power of two.
    pub const fn power_of_two_shift(self) -> Option<u32> {
        match self.reduction {
            Reduction::PowerOfTwo(shift) => Some(shift),
            Reduction::MultiplyHigh { .. } => None,
        }
    }
}

/// Divide a 128-bit dividend with zero low word by a u64.
/// Returns `None` for zero divisor or if the quotient would not fit in u64.
pub const fn div128_high_by(high: u64, divisor: u64) -> Option<u64> {
    if high >= divisor {
        return None;
    }
    Some((((high as u128) << 64) / divisor as u128) as u64)
}

macro_rules! array_ops {
    ($t:ty, $kernel:ident) => {
        /// Divide the array in place, rounding toward zero.
        pub fn divide_slice(self, values: &mut [$t]) {
            fairytile::select_simd!(
                s,
                simd => s.vectorize(#[inline(always)] || vector::$kernel::<_, false>(s, self, values)),
                scalar => values.iter_mut().for_each(|x| *x = self.divide(*x)),
            );
        }

        /// Divide the array in place, rounding toward negative infinity.
        pub fn floor_slice(self, values: &mut [$t]) {
            fairytile::select_simd!(
                s,
                simd => s.vectorize(#[inline(always)] || vector::$kernel::<_, true>(s, self, values)),
                scalar => values.iter_mut().for_each(|x| *x = self.floor(*x)),
            );
        }
    };
}

macro_rules! divisor_impl {
    ($u:ident, $s:ident, $wide_u:ty, $wide_s:ty) => {
        impl Divisor<$u> {
            /// Precompute a divisor. Returns `None` for zero.
            pub const fn new(value: $u) -> Option<Self> {
                if value == 0 {
                    return None;
                }
                let reduction = if value.is_power_of_two() {
                    Reduction::PowerOfTwo(value.trailing_zeros())
                } else {
                    let ceil_log = <$u>::BITS - (value - 1).leading_zeros();
                    let delta = ((1 as $wide_u) << ceil_log) - value as $wide_u;
                    let multiplier = ((delta << <$u>::BITS) / value as $wide_u + 1) as $u;
                    Reduction::MultiplyHigh {
                        multiplier,
                        shift: ceil_log - 1,
                    }
                };
                Some(Self { value, reduction })
            }

            /// Return the divisor passed to `new`.
            pub const fn get(self) -> $u {
                self.value
            }

            /// Divide one lane. Unsigned division always rounds down.
            pub const fn divide(self, x: $u) -> $u {
                match self.reduction {
                    Reduction::PowerOfTwo(shift) => x >> shift,
                    Reduction::MultiplyHigh { multiplier, shift } => {
                        let hi = ((x as $wide_u * multiplier as $wide_u) >> <$u>::BITS) as $u;
                        (hi + ((x - hi) >> 1)) >> shift
                    }
                }
            }

            /// Divide one lane, rounding down.
            pub const fn floor(self, x: $u) -> $u {
                self.divide(x)
            }

            array_ops!($u, $u);
        }

        impl Divisor<$s> {
            /// Precompute a divisor. Returns `None` for zero.
            pub const fn new(value: $s) -> Option<Self> {
                if value == 0 {
                    return None;
                }
                let magnitude = value.unsigned_abs();
                let reduction = if magnitude.is_power_of_two() {
                    Reduction::PowerOfTwo(magnitude.trailing_zeros())
                } else {
                    let shift = <$u>::BITS - 1 - (magnitude - 1).leading_zeros();
                    let multiplier = ((((1 as $wide_u) << <$s>::BITS) << shift)
                        / magnitude as $wide_u
                        + 1) as $s;
                    Reduction::MultiplyHigh { multiplier, shift }
                };
                Some(Self { value, reduction })
            }

            /// Return the divisor passed to `new`.
            pub const fn get(self) -> $s {
                self.value
            }

            /// Divide one lane, rounding toward zero. MIN divided by -1
            /// wraps to MIN, as in Highway's vector division.
            pub const fn divide(self, x: $s) -> $s {
                let sign_x = x >> (<$s>::BITS - 1);
                let sign_d = self.value >> (<$s>::BITS - 1);
                let q = match self.reduction {
                    Reduction::PowerOfTwo(shift) => {
                        let mask = (((1 as $u) << shift) - 1) as $s;
                        x.wrapping_add(sign_x & mask) >> shift
                    }
                    Reduction::MultiplyHigh { multiplier, shift } => {
                        let hi = ((x as $wide_s * multiplier as $wide_s) >> <$s>::BITS) as $s;
                        (x.wrapping_add(hi) >> shift).wrapping_sub(sign_x)
                    }
                };
                (q ^ sign_d).wrapping_sub(sign_d)
            }

            /// Divide one lane, rounding down. Highway's floor division
            /// returns zero for the signed overflow case MIN divided by -1.
            pub const fn floor(self, x: $s) -> $s {
                if self.value == -1 && x == <$s>::MIN {
                    return 0;
                }
                let q = self.divide(x);
                let inexact = q.wrapping_mul(self.value) != x;
                let opposite_signs = (x ^ self.value) < 0;
                q.wrapping_sub((inexact && opposite_signs) as $s)
            }

            array_ops!($s, $s);
        }
    };
}

divisor_impl!(u8, i8, u16, i16);
divisor_impl!(u16, i16, u32, i32);
divisor_impl!(u32, i32, u64, i64);
divisor_impl!(u64, i64, u128, i128);
