use fearless_simd::prelude::*;

use super::{Divisor, Reduction};

#[inline(always)]
fn mul_high_widen<S: Simd, V: SimdIntWiden<S>>(x: V, m: V, bits: u32) -> V {
    let (low, high) = x.widening_mul(m);
    (low >> bits).narrow(high >> bits)
}

#[inline(always)]
fn mul_high_u64<S: Simd>(x: S::u64s, m: S::u64s) -> S::u64s {
    // Multiply both u32 limbs by the same multiplier limb, then deinterleave
    // the widened products. No scalar 128-bit vector representation is needed.
    let lo = |v: S::u64s| v & u64::from(u32::MAX);
    let x = x.bitcast::<S::u32s>();
    let products = |limb: S::u64s| {
        let repeated = (limb | (limb << 32)).bitcast::<S::u32s>();
        let (first, second) = x.widening_mul(repeated);
        let (even, odd) = first.deinterleave(second);
        if cfg!(target_endian = "little") {
            (even, odd)
        } else {
            (odd, even)
        }
    };
    let (p00, p10) = products(lo(m));
    let (p01, p11) = products(m >> 32);
    // With B=2^32, p01 <= (B-1)^2, p00>>32 <= B-2,
    // and low(p10) <= B-1. Their sum is at most B^2-2,
    // so its high word includes the carry without overflow.
    let carry = (p01 + (p00 >> 32) + lo(p10)) >> 32;
    p11 + (p10 >> 32) + carry
}

#[inline(always)]
fn mul_high_i64<S: Simd>(x: S::i64s, m: S::i64s) -> S::i64s {
    let unsigned = mul_high_u64::<S>(x.cast_unsigned(), m.cast_unsigned());
    unsigned.cast_signed() - ((x >> 63) & m) - ((m >> 63) & x)
}

macro_rules! high_product {
    ($s:ident, $v:ty, mul_high_u64, $x:expr, $m:expr, $bits:expr) => {
        mul_high_u64::<$s>($x, $m)
    };
    ($s:ident, $v:ty, mul_high_i64, $x:expr, $m:expr, $bits:expr) => {
        mul_high_i64::<$s>($x, $m)
    };
    ($s:ident, $v:ty, mul_high_i16, $x:expr, $m:expr, $bits:expr) => {
        $x.token().mul_high_i16s($x, $m)
    };
    ($s:ident, $v:ty, mul_high_widen, $x:expr, $m:expr, $bits:expr) => {
        mul_high_widen::<$s, $v>($x, $m, $bits)
    };
}

#[inline(always)]
fn for_blocks<S, V, T>(s: S, values: &mut [T], vector: impl Fn(V) -> V, scalar: impl Fn(T) -> T)
where
    S: Simd,
    V: SimdBase<S, Element = T>,
    T: Copy,
{
    let mut blocks = values.chunks_exact_mut(V::LEN);
    for block in &mut blocks {
        vector(V::from_slice(s, block)).store_slice(block);
    }
    blocks
        .into_remainder()
        .iter_mut()
        .for_each(|x| *x = scalar(*x));
}

macro_rules! kernels {
    ($un:ident, $sn:ident, $u:ty, $i:ty, $uv:ident, $iv:ident, $uh:ident, $ih:ident) => {
        #[inline(always)]
        pub(super) fn $un<S: Simd, const FLOOR: bool>(s: S, d: Divisor<$u>, values: &mut [$u]) {
            match d.reduction {
                Reduction::PowerOfTwo(0) => {}
                Reduction::PowerOfTwo(shift) => {
                    for_blocks(s, values, |x: S::$uv| x >> shift, |x| x >> shift);
                }
                Reduction::MultiplyHigh { multiplier, shift } => {
                    let m = S::$uv::splat(s, multiplier);
                    for_blocks(
                        s,
                        values,
                        |x: S::$uv| {
                            let hi = high_product!(S, S::$uv, $uh, x, m, <$u>::BITS);
                            (hi + ((x - hi) >> 1)) >> shift
                        },
                        |x| d.divide(x),
                    );
                }
            }
        }

        #[inline(always)]
        pub(super) fn $sn<S: fairway_simd::Native, const FLOOR: bool>(
            s: S,
            d: Divisor<$i>,
            values: &mut [$i],
        ) {
            let sign_d = S::$iv::splat(s, d.value >> (<$i>::BITS - 1));
            let zero = S::$iv::splat(s, 0);
            if FLOOR && d.value == -1 {
                let min = S::$iv::splat(s, <$i>::MIN);
                for_blocks(
                    s,
                    values,
                    |x: S::$iv| x.simd_eq(min).select(zero, zero - x),
                    |x| d.floor(x),
                );
                return;
            }
            let round = |x: S::$iv, q: S::$iv| {
                let q = (q ^ sign_d) - sign_d;
                if FLOOR {
                    let exact = (q * d.value).simd_eq(x);
                    let opposite = (x ^ d.value).simd_lt(zero);
                    q - (!exact & opposite).select(S::$iv::splat(s, 1), zero)
                } else {
                    q
                }
            };
            let tail = |x| if FLOOR { d.floor(x) } else { d.divide(x) };
            match d.reduction {
                Reduction::PowerOfTwo(0) if d.value == 1 => {}
                Reduction::PowerOfTwo(shift) if FLOOR && d.value > 0 => {
                    // Signed arithmetic shift already rounds down.
                    for_blocks(s, values, |x: S::$iv| x >> shift, tail);
                }
                Reduction::PowerOfTwo(shift) if FLOOR => {
                    let mask = (((1 as $u) << shift) - 1) as $i;
                    let one = S::$iv::splat(s, 1);
                    for_blocks(
                        s,
                        values,
                        |x: S::$iv| {
                            // x = (x >> shift) * |d| + remainder.
                            // Negating the quotient rounds up unless the remainder is zero.
                            let inexact = (x & mask).simd_ne(zero);
                            zero - (x >> shift) - inexact.select(one, zero)
                        },
                        tail,
                    );
                }
                Reduction::PowerOfTwo(shift) => {
                    let mask = S::$iv::splat(s, (((1 as $u) << shift) - 1) as $i);
                    for_blocks(
                        s,
                        values,
                        |x: S::$iv| {
                            let bias = (x >> (<$i>::BITS - 1)) & mask;
                            round(x, (x + bias) >> shift)
                        },
                        tail,
                    );
                }
                Reduction::MultiplyHigh { multiplier, shift } => {
                    let m = S::$iv::splat(s, multiplier);
                    for_blocks(
                        s,
                        values,
                        |x: S::$iv| {
                            let hi = high_product!(S, S::$iv, $ih, x, m, <$i>::BITS);
                            let q = ((x + hi) >> shift) - (x >> (<$i>::BITS - 1));
                            round(x, q)
                        },
                        tail,
                    );
                }
            }
        }
    };
}

kernels!(u8, i8, u8, i8, u8s, i8s, mul_high_widen, mul_high_widen);
kernels!(u16, i16, u16, i16, u16s, i16s, mul_high_widen, mul_high_i16);
kernels!(
    u32,
    i32,
    u32,
    i32,
    u32s,
    i32s,
    mul_high_widen,
    mul_high_widen
);
kernels!(u64, i64, u64, i64, u64s, i64s, mul_high_u64, mul_high_i64);
