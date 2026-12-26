//! Inner products over logical input slices.

use fearless_simd::prelude::*;

#[cfg(feature = "half")]
pub use half::{bf16 as Bf16, f16 as F16};

// Pass the two slices directly through the target-feature boundary. Trim
// them inside the kernel so the vector loops share a single trip count.
macro_rules! dot_dispatch {
    ($(#[$doc:meta])* $name:ident, $kernel:ident, $input:ty => $output:ty, $fallback:expr) => {
        $(#[$doc])*
        #[inline]
        pub fn $name(a: &[$input], b: &[$input]) -> $output {
            macro_rules! run {
                ($token:ident, $backend:ident) => {{
                    fearless_simd::kernel!(
                        #[inline(always)]
                        fn run(s: $backend, a: &[$input], b: &[$input]) -> $output {
                            let n = a.len().min(b.len());
                            $kernel(s, &a[..n], &b[..n])
                        }
                    );
                    run($token, a, b)
                }};
            }
            fairytile::select_simd!(
                s,
                avx512 => run!(s, Avx512),
                avx2 => run!(s, Avx2),
                neon => run!(s, Neon),
                wasm => run!(s, WasmSimd128),
                scalar => ($fallback)(a, b),
            )
        }
    };
}

// Four independent sums hide multiply-add latency. If a full packet
// fits, the final partial packet also fits by ending it at the same
// boundary as the common prefix.
macro_rules! dot_kernel {
    ($(#[$doc:meta])* $name:ident, $vis:vis $kernel:ident, $lanes:ident, $indices:ident,
        $mac:expr, $scalar:expr) => {
        dot_dispatch!($(#[$doc])* $name, $kernel, $name => $name, $scalar);

        #[inline(always)]
        $vis fn $kernel<S: Simd>(s: S, a: &[$name], b: &[$name]) -> $name {
            let lanes = S::$lanes::LEN;
            if a.len() < lanes {
                return ($scalar)(a, b);
            }
            let zero = S::$lanes::splat(s, 0 as $name);
            let load = |x: &[$name]| S::$lanes::from_slice(s, &x[..lanes]);
            let mut sums = [zero; 4];
            let (mut x, mut y) = (a, b);
            while x.len() >= 4 * lanes {
                for (i, sum) in sums.iter_mut().enumerate() {
                    let offset = i * lanes;
                    *sum = ($mac)(load(&x[offset..]), load(&y[offset..]), *sum);
                }
                x = &x[4 * lanes..];
                y = &y[4 * lanes..];
            }
            // At most three complete vectors are left.
            for _ in 0..3 {
                if x.len() < lanes {
                    break;
                }
                sums[0] = ($mac)(load(x), load(y), sums[0]);
                x = &x[lanes..];
                y = &y[lanes..];
            }
            if !x.is_empty() {
                // Mask both factors: 0 * infinity would otherwise introduce
                // a NaN from an already counted lane.
                let start = a.len() - lanes;
                let skip = S::$indices::splat(s, (lanes - x.len()) as _);
                let keep = S::$indices::from_fn(s, |i| i as _).simd_ge(skip);
                let u = keep.select(load(&a[start..]), zero);
                let v = keep.select(load(&b[start..]), zero);
                sums[1] = ($mac)(u, v, sums[1]);
            }
            let [a, b, c, d] = sums;
            ((a + b) + (c + d)).reduce_sum()
        }
    };
}

macro_rules! float_dot {
    ($name:ident, $kernel:ident, $packet:ident, $indices:ident) => {
        dot_kernel!(
            #[doc = concat!("Inner product over the common prefix of two `", stringify!($name), "` slices.")]
            #[doc = "The reduction order and rounding depend on the SIMD width."]
            $name, pub(crate) $kernel, $packet, $indices,
            |x: S::$packet, y, acc| x.mul_add(y, acc),
            |a: &[$name], b: &[$name]| a.iter().zip(b).fold(0.0, |sum, (&x, &y)| sum + x * y)
        );
    };
}

float_dot!(f32, accumulate_f32, f32s, i32s);
float_dot!(f64, accumulate_f64, f64s, i64s);
dot_kernel!(
    /// Inner product over the common prefix of two `i32` slices, wrapping in 32 bits.
    i32,
    accumulate_i32,
    i32s,
    i32s,
    |x: S::i32s, y, acc| x * y + acc,
    i32_scalar
);

/// Scalar inner product with wrapping multiplication and accumulation.
pub fn i32_scalar(a: &[i32], b: &[i32]) -> i32 {
    a.iter()
        .zip(b)
        .fold(0i32, |acc, (&x, &y)| acc.wrapping_add(x.wrapping_mul(y)))
}

/// Byte inner product with a widened accumulator wrapping in 32 bits.
pub fn u8(a: &[u8], b: &[u8]) -> u32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    fairytile::select_simd!(
        s,
        avx512 => s.vectorize(#[inline(always)] || accumulate_u8(s, a, b)),
        avx2 => s.vectorize(#[inline(always)] || accumulate_u8(s, a, b)),
        neon => {
            if let Some(dot) = fearless_simd::NeonDotProd::new(s) {
                dot.vectorize(
                    #[inline(always)]
                    |dot| accumulate_u8x16(s, a, b, #[inline(always)] |acc, x, y| dot.dot_quads(acc, x, y)),
                )
            } else {
                s.vectorize(#[inline(always)] || accumulate_u8(s, a, b))
            }
        },
        wasm => s.vectorize(#[inline(always)] || accumulate_u8(s, a, b)),
        scalar => u8_scalar(a, b),
    )
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn accumulate_u8x16<S: Simd>(
    s: S,
    a: &[u8],
    b: &[u8],
    step: impl Fn(
        fearless_simd::u32x4<S>,
        fearless_simd::u8x16<S>,
        fearless_simd::u8x16<S>,
    ) -> fearless_simd::u32x4<S>,
) -> u32 {
    use fearless_simd::{u8x16, u32x4};

    let (a, a_tail) = a.as_chunks::<16>();
    let (b, b_tail) = b.as_chunks::<16>();
    let mut sum = u32x4::splat(s, 0);
    for (a, b) in a.iter().zip(b) {
        sum = step(
            sum,
            u8x16::load_array_ref(s, a),
            u8x16::load_array_ref(s, b),
        );
    }
    sum.reduce_sum().wrapping_add(u8_scalar(a_tail, b_tail))
}

/// Scalar byte inner product with the same wrapping result.
pub fn u8_scalar(a: &[u8], b: &[u8]) -> u32 {
    let len = a.len().min(b.len());
    let (a, a_tail) = a[..len].as_chunks::<16>();
    let (b, b_tail) = b[..len].as_chunks::<16>();
    // Keep independent partial sums in one fixed row so auto-vectorization
    // does not need to recognize a horizontal reduction inside the loop.
    let mut sums = [0u32; 16];
    for (a, b) in a.iter().zip(b) {
        for ((sum, &a), &b) in sums.iter_mut().zip(a).zip(b) {
            *sum = sum.wrapping_add(u32::from(a) * u32::from(b));
        }
    }
    let sum = sums.into_iter().fold(0, u32::wrapping_add);
    a_tail.iter().zip(b_tail).fold(sum, |sum, (&a, &b)| {
        sum.wrapping_add(u32::from(a) * u32::from(b))
    })
}

#[inline(always)]
fn accumulate_u8<S: Simd>(s: S, a: &[u8], b: &[u8]) -> u32 {
    let lanes = S::u8s::LEN;
    let mut a = a.chunks_exact(lanes);
    let mut b = b.chunks_exact(lanes);
    let mut sum = S::i32s::splat(s, 0);
    for (a, b) in a.by_ref().zip(b.by_ref()) {
        let (a0, a1) = S::u8s::from_slice(s, a).widen();
        let (b0, b1) = S::u8s::from_slice(s, b).widen();
        // Widened u8 values fit in i16, so signed pairwise products are exact.
        sum += a0.cast_signed().pairwise_dot_product(b0.cast_signed())
            + a1.cast_signed().pairwise_dot_product(b1.cast_signed());
    }
    sum.cast_unsigned()
        .reduce_sum()
        .wrapping_add(u8_scalar(a.remainder(), b.remainder()))
}

dot_dispatch!(
    /// Widening inner product over the common prefix, wrapping in 32 bits.
    i16, accumulate_i16, i16 => i32, i16_scalar
);
#[inline(always)]
fn accumulate_i16<S: fairway_simd::Native>(s: S, a: &[i16], b: &[i16]) -> i32 {
    let lanes = S::i16s::LEN;
    if a.len() < lanes {
        return i16_scalar(a, b);
    }
    let load = |x: &[i16]| S::i16s::from_slice(s, &x[..lanes]);
    let mut sums = [[S::i32s::splat(s, 0); 2]; 2];
    let (mut x, mut y) = (a, b);
    while x.len() >= 2 * lanes {
        for (i, sum) in sums.iter_mut().enumerate() {
            let offset = i * lanes;
            s.accumulate_i16_products(sum, load(&x[offset..]), load(&y[offset..]));
        }
        x = &x[2 * lanes..];
        y = &y[2 * lanes..];
    }
    if x.len() >= lanes {
        s.accumulate_i16_products(&mut sums[0], load(x), load(y));
        x = &x[lanes..];
    }
    if !x.is_empty() {
        // End the last load exactly at the end of the common prefix.
        // Masking just one factor cancels the already counted products.
        let start = a.len() - lanes;
        let keep = S::i16s::from_fn(s, |i| i as i16).simd_ge((lanes - x.len()) as i16);
        let last = keep.select(load(&a[start..]), S::i16s::splat(s, 0));
        s.accumulate_i16_products(&mut sums[1], last, load(&b[start..]));
    }
    let [[a, b], [c, d]] = sums;
    ((a + b) + (c + d)).reduce_sum()
}

fn i16_scalar(a: &[i16], b: &[i16]) -> i32 {
    a.iter().zip(b).fold(0i32, |acc, (&x, &y)| {
        acc.wrapping_add(i32::from(x) * i32::from(y))
    })
}

/// Inner product with binary16 inputs and result, accumulated in single precision.
#[cfg(feature = "half")]
pub fn f16(a: &[half::f16], b: &[half::f16]) -> half::f16 {
    let sum = a
        .iter()
        .zip(b)
        .fold(0.0, |acc, (&x, &y)| x.to_f32().mul_add(y.to_f32(), acc));
    half::f16::from_f32(sum)
}

#[cfg(feature = "half")]
use half::prelude::HalfFloatSliceExt;

/// Inner product of bfloat16 inputs, accumulated in single precision.
///
/// Native BF16 paths use the hardware rounding and treatment of subnormal
/// operands. As with other SIMD reductions, results can differ from a scalar
/// sum in accumulation order.
#[cfg(feature = "half")]
pub fn bf16(a: &[Bf16], b: &[Bf16]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    fairytile::select_simd!(
        s,
        avx512 => {
            if let Some(bf) = fairway_simd::Avx512Bf16::new(s) {
                bf.vectorize(#[inline(always)] |token| bf16_native_vector(token, a, b))
            } else {
                s.vectorize(#[inline(always)] || bf16_vector(s, a, b))
            }
        },
        avx2 => s.vectorize(#[inline(always)] || bf16_vector(s, a, b)),
        neon => {
            if let Some(bf) = fairway_simd::NeonBf16::new(s) {
                bf.vectorize(#[inline(always)] |token| bf16_neon_vector(token, a, b))
            } else {
                s.vectorize(#[inline(always)] || bf16_vector(s, a, b))
            }
        },
        wasm => s.vectorize(#[inline(always)] || bf16_vector(s, a, b)),
        scalar => bf16_scalar(a, b),
    )
}

#[cfg(feature = "half")]
#[inline(always)]
pub(crate) fn bf16_scalar(a: &[Bf16], b: &[Bf16]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x.to_f32() * y.to_f32())
        .sum()
}

#[cfg(feature = "half")]
#[inline(always)]
fn bf16_pair((&a, &b): (&u16, &u16)) -> f32 {
    Bf16::from_bits(a).to_f32() * Bf16::from_bits(b).to_f32()
}

#[cfg(feature = "half")]
#[inline(always)]
pub(crate) fn bf16_vector<S: Simd>(s: S, a: &[Bf16], b: &[Bf16]) -> f32 {
    accumulate_bf16(
        s,
        a.reinterpret_cast(),
        b.reinterpret_cast(),
        promote_bf16,
        bf16_pair,
    )
}

#[cfg(all(feature = "half", any(target_arch = "x86", target_arch = "x86_64")))]
#[inline(always)]
pub(crate) fn bf16_native_vector(token: fairway_simd::Avx512Bf16, a: &[Bf16], b: &[Bf16]) -> f32 {
    use fearless_simd::{f32x16, u16x32};

    accumulate_native_bf16::<_, u16x32<_>, f32x16<_>>(
        token.base(),
        a.reinterpret_cast(),
        b.reinterpret_cast(),
        #[inline(always)]
        |acc, a, b| token.dot_pairs(acc, a, b),
    )
}

#[cfg(all(feature = "half", target_arch = "aarch64"))]
#[inline(always)]
pub(crate) fn bf16_neon_vector(token: fairway_simd::NeonBf16, a: &[Bf16], b: &[Bf16]) -> f32 {
    use fearless_simd::{f32x4, u16x8};

    accumulate_native_bf16::<_, u16x8<_>, f32x4<_>>(
        token.base(),
        a.reinterpret_cast(),
        b.reinterpret_cast(),
        #[inline(always)]
        |acc, a, b| token.dot_pairs(acc, a, b),
    )
}

#[cfg(all(
    feature = "half",
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
#[inline(always)]
fn accumulate_native_bf16<S, U, F>(
    s: S,
    a: &[u16],
    b: &[u16],
    dot_pairs: impl Fn(F, U, U) -> F,
) -> f32
where
    S: Simd,
    U: SimdBase<S, Element = u16>,
    F: SimdFloat<S, Element = f32>,
{
    let lanes = U::LEN;
    let mut lo = F::splat(s, 0.0);
    let mut hi = lo;
    let mut aa = a.chunks_exact(2 * lanes);
    let mut bb = b.chunks_exact(2 * lanes);
    for (a, b) in aa.by_ref().zip(bb.by_ref()) {
        let (a0, a1) = a.split_at(lanes);
        let (b0, b1) = b.split_at(lanes);
        lo = dot_pairs(lo, U::from_slice(s, a0), U::from_slice(s, b0));
        hi = dot_pairs(hi, U::from_slice(s, a1), U::from_slice(s, b1));
    }
    let mut aa = aa.remainder().chunks_exact(lanes);
    let mut bb = bb.remainder().chunks_exact(lanes);
    for (x, y) in aa.by_ref().zip(bb.by_ref()) {
        lo = dot_pairs(lo, U::from_slice(s, x), U::from_slice(s, y));
    }
    (lo + hi).reduce_sum()
        + aa.remainder()
            .iter()
            .zip(bb.remainder())
            .map(bf16_pair)
            .sum::<f32>()
}

/// Mixed single-precision and bfloat16 inner product.
#[cfg(feature = "half")]
pub fn f32_bf16(a: &[f32], b: &[Bf16]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || f32_bf16_vector(s, a, b)),
        scalar => f32_bf16_scalar(a, b),
    )
}

#[cfg(feature = "half")]
#[inline(always)]
pub(crate) fn f32_bf16_scalar(a: &[f32], b: &[Bf16]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y.to_f32()).sum()
}

#[cfg(feature = "half")]
#[inline(always)]
pub(crate) fn f32_bf16_vector<S: Simd>(s: S, a: &[f32], b: &[Bf16]) -> f32 {
    accumulate_bf16(s, a, b.reinterpret_cast(), load_f32_pair, |(&x, &y)| {
        x * Bf16::from_bits(y).to_f32()
    })
}

#[cfg(feature = "half")]
#[inline(always)]
fn promote_bf16<S: Simd>(s: S, input: &[u16]) -> (S::f32s, S::f32s) {
    let (lo, hi) = S::u16s::from_slice(s, input).widen();
    (
        S::f32s::from_bits(lo << 16u32),
        S::f32s::from_bits(hi << 16u32),
    )
}

#[cfg(feature = "half")]
#[inline(always)]
fn load_f32_pair<S: Simd>(s: S, input: &[f32]) -> (S::f32s, S::f32s) {
    let (lo, hi) = input.split_at(S::f32s::LEN);
    (S::f32s::from_slice(s, lo), S::f32s::from_slice(s, hi))
}

#[cfg(feature = "half")]
#[inline(always)]
fn accumulate_bf16<S: Simd, A>(
    s: S,
    a: &[A],
    b: &[u16],
    load: impl Fn(S, &[A]) -> (S::f32s, S::f32s),
    tail: impl Fn((&A, &u16)) -> f32,
) -> f32 {
    let lanes = S::u16s::LEN;
    let zero = S::f32s::splat(s, 0.0);
    let mut sums = [zero; 4];
    let mut aa = a.chunks_exact(2 * lanes);
    let mut bb = b.chunks_exact(2 * lanes);
    for (a, b) in aa.by_ref().zip(bb.by_ref()) {
        macro_rules! mac {
            ($i:literal) => {
                let row = $i * lanes..($i + 1) * lanes;
                let (al, ah) = load(s, &a[row.clone()]);
                let (bl, bh) = promote_bf16(s, &b[row]);
                sums[2 * $i] = al.mul_add(bl, sums[2 * $i]);
                sums[2 * $i + 1] = ah.mul_add(bh, sums[2 * $i + 1]);
            };
        }
        fairytile::unroll!(2, mac!);
    }
    let [mut a0, mut a1, a2, a3] = sums;
    let mut aa = aa.remainder().chunks_exact(lanes);
    let mut bb = bb.remainder().chunks_exact(lanes);
    for (a, b) in aa.by_ref().zip(bb.by_ref()) {
        let (al, ah) = load(s, a);
        let (bl, bh) = promote_bf16(s, b);
        a0 = al.mul_add(bl, a0);
        a1 = ah.mul_add(bh, a1);
    }
    ((a0 + a1) + (a2 + a3)).reduce_sum()
        + aa.remainder()
            .iter()
            .zip(bb.remainder())
            .map(tail)
            .sum::<f32>()
}
