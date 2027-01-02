//! Inner products over logical input slices.

use fearless_simd::prelude::*;

#[cfg(feature = "half")]
pub use half::{bf16 as Bf16, f16 as F16};

/// Element pair supported by [`simd_dot`](crate::SimdSlice::simd_dot).
pub trait DotElement<Rhs = Self>: Sized {
    /// Result type, including widening for byte, i16 and bfloat16 inputs.
    type Output;

    /// Compute the inner product over the common prefix.
    fn dot(a: &[Self], b: &[Rhs]) -> Self::Output;
}

macro_rules! dot_element {
    ($left:ty, $right:ty => $out:ty, $kernel:ident) => {
        impl DotElement<$right> for $left {
            type Output = $out;
            #[inline]
            fn dot(a: &[Self], b: &[$right]) -> Self::Output {
                $kernel(a, b)
            }
        }
    };
}

dot_element!(u8, u8 => u32, u8);
#[cfg(feature = "half")]
dot_element!(Bf16, Bf16 => f32, bf16);
#[cfg(feature = "half")]
dot_element!(f32, Bf16 => f32, f32_bf16);

// Pass the two slices directly through the target-feature boundary. Trim
// them inside the kernel so the vector loops share a single trip count.
macro_rules! dot_dispatch {
    ($(#[$doc:meta])* $name:ident, $kernel:path, $input:ty => $output:ty, $fallback:expr) => {
        dot_element!($input, $input => $output, $name);
        $(#[$doc])*
        #[inline]
        pub fn $name(a: &[$input], b: &[$input]) -> $output {
            macro_rules! run {
                ($token:ident, $backend:ident) => {{
                    typed_kernel!($backend,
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
                portable => run!(s, Portable),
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
        dot_dispatch!($(#[$doc])* $name, $kernel::<false, _>, $name => $name, $scalar);

        #[inline(always)]
        $vis fn $kernel<const ROW: bool, S: fairway_simd::Native>(s: S, a: &[$name], b: &[$name]) -> $name {
            let lanes = S::$lanes::LEN;
            if a.len() < lanes {
                // Double precision has too few lanes to amortize a masked load.
                if size_of::<$name>() == 8 {
                    return ($scalar)(a, b);
                }
                let load = |v: &[$name]| {
                    s.load_i32_prefix(bytemuck::cast_slice(v)).bitcast::<S::$lanes>()
                };
                return (load(a) * load(b)).reduce_sum();
            }
            let zero = S::$lanes::splat(s, 0 as $name);
            // Keep tail loads inside the selected target, even when MatVec
            // inlines many row widths into the same function.
            #[inline(always)]
            fn load<S: Simd>(s: S, x: &[$name]) -> S::$lanes {
                S::$lanes::from_slice(s, &x[..S::$lanes::LEN])
            }
            let mut sums = [zero; 4];
            let (mut x, mut y) = (a, b);
            macro_rules! group {
                () => {{
                    for (i, sum) in sums.iter_mut().enumerate() {
                        let offset = i * lanes;
                        *sum = ($mac)(load(s, &x[offset..]), load(s, &y[offset..]), *sum);
                    }
                    x = &x[4 * lanes..];
                    y = &y[4 * lanes..];
                }};
            }
            // MatVec can keep these eight vector loads live across rows.
            if ROW && x.len() >= 8 * lanes {
                group!();
                group!();
            }
            while x.len() >= 4 * lanes {
                group!();
            }
            // At most three complete vectors are left.
            for _ in 0..3 {
                if x.len() < lanes {
                    break;
                }
                sums[0] = ($mac)(load(s, x), load(s, y), sums[0]);
                x = &x[lanes..];
                y = &y[lanes..];
            }
            if !x.is_empty() {
                // Mask both factors: 0 * infinity would otherwise introduce
                // a NaN from an already counted lane.
                let start = a.len() - lanes;
                let skip = S::$indices::splat(s, (lanes - x.len()) as _);
                let keep = S::$indices::from_fn(s, |i| i as _).simd_ge(skip);
                let u = keep.select(load(s, &a[start..]), zero);
                let v = keep.select(load(s, &b[start..]), zero);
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
    wrapping_dot
);

/// Wrapping scalar expressions. The compiler may auto-vectorize this
/// iterator for the selected CPU, as in the original tutorial.
pub fn i32_scalar(a: &[i32], b: &[i32]) -> i32 {
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || wrapping_dot(a, b)),
        scalar => wrapping_dot(a, b),
    )
}

#[inline(always)]
fn wrapping_dot(a: &[i32], b: &[i32]) -> i32 {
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
            let (aa, tail_a) = a.as_chunks::<16>();
            let (bb, tail_b) = b.as_chunks::<16>();
            if let Some(sum) = fairway_simd::neon::dot_bytes(s, aa, bb) {
                sum.wrapping_add(u8_scalar(tail_a, tail_b))
            } else {
                s.vectorize(#[inline(always)] || accumulate_u8(s, a, b))
            }
        },
        portable => s.vectorize(#[inline(always)] || accumulate_u8(s, a, b)),
        scalar => u8_scalar(a, b),
    )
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
        let load = |x: &[i16]| {
            s.load_u16_prefix(bytemuck::cast_slice(x))
                .bitcast::<S::i16s>()
        };
        let mut pair = [S::i32s::splat(s, 0); 2];
        s.accumulate_i16_products(&mut pair, load(a), load(b));
        return (pair[0] + pair[1]).reduce_sum();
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

#[cfg(feature = "half")]
dot_dispatch!(
    /// Binary16 inner product accumulated in single precision and rounded
    /// once to binary16. Reduction order depends on the SIMD width.
    f16, f16_vector, F16 => F16, f16_scalar
);

#[cfg(feature = "half")]
#[inline]
pub(crate) fn f16_scalar(a: &[F16], b: &[F16]) -> F16 {
    let sum = a
        .iter()
        .zip(b)
        .fold(0.0, |acc, (&x, &y)| x.to_f32().mul_add(y.to_f32(), acc));
    F16::from_f32(sum)
}

#[cfg(feature = "half")]
#[inline(always)]
pub(crate) fn f16_vector<S: fairway_simd::Native>(s: S, a: &[F16], b: &[F16]) -> F16 {
    let sum = accumulate_promoted::<false, _, _>(
        s,
        a.reinterpret_cast(),
        b.reinterpret_cast(),
        S::load_f16_pair,
        S::load_f16_pair,
    );
    F16::from_bits(s.demote_f16(sum))
}

#[cfg(feature = "half")]
use half::prelude::HalfFloatSliceExt;

// Bind the selected token and kernel once, outside any matrix row loop.
#[cfg(feature = "half")]
macro_rules! dispatch_bf16 {
    ($apply:ident) => {{
        use super::dot;
        macro_rules! run {
            ($s:ident, $backend:ident) => {
                $apply!(simd $s, $backend)
            };
            ($s:ident, $backend:ident, $feature:ident) => {
                if let Some(bf) = fairway_simd::$feature::new($s) {
                    bf.vectorize(#[inline(always)] |token| {
                        $apply!(dot::bf16_native_vector, token.base(),
                            #[inline(always)]
                            |acc, x, y| token.dot_pairs(acc, x, y))
                    })
                } else {
                    run!($s, $backend)
                }
            };
        }
        fairytile::select_simd!(
            s,
            avx512 => run!(s, Avx512, Avx512Bf16),
            avx2 => run!(s, Avx2),
            neon => run!(s, Neon, NeonBf16),
            portable => run!(s, Portable),
            scalar => $apply!(dot::bf16_scalar),
        )
    }};
}

#[cfg(feature = "half")]
pub(crate) use dispatch_bf16;

/// Inner product of bfloat16 inputs, accumulated in single precision.
///
/// Native BF16 paths use the hardware rounding and treatment of subnormal
/// operands. As with other SIMD reductions, results can differ from a scalar
/// sum in accumulation order.
#[cfg(feature = "half")]
pub fn bf16(a: &[Bf16], b: &[Bf16]) -> f32 {
    let n = a.len().min(b.len());
    macro_rules! apply {
        (simd $s:ident, $backend:ident) => {
            $s.vectorize(#[inline(always)] || bf16_vector::<false, _>($s, &a[..n], &b[..n]))
        };
        ($kernel:path $(, $arg:expr)*) => {
            $kernel($($arg,)* &a[..n], &b[..n])
        };
    }
    dispatch_bf16!(apply)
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
pub(crate) fn bf16_vector<const ROW: bool, S: fairway_simd::Native>(
    s: S,
    a: &[Bf16],
    b: &[Bf16],
) -> f32 {
    accumulate_promoted::<ROW, _, _>(
        s,
        a.reinterpret_cast(),
        b.reinterpret_cast(),
        split_bf16,
        split_bf16,
    )
}

// Only the two hardware BF16 tokens supply a pairwise dot instruction.
#[cfg(all(
    feature = "half",
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
#[inline(always)]
pub(crate) fn bf16_native_vector<S: fairway_simd::Native>(
    s: S,
    dot_pairs: impl Fn(S::f32s, S::u16s, S::u16s) -> S::f32s,
    a: &[Bf16],
    b: &[Bf16],
) -> f32 {
    let zero = S::f32s::splat(s, 0.0);
    let [lo, hi] = accumulate_pairs::<false, _, _, _>(
        s,
        a.reinterpret_cast(),
        b.reinterpret_cast(),
        zero,
        #[inline(always)]
        |acc, x, y| dot_pairs(acc, s.load_u16_prefix(x), s.load_u16_prefix(y)),
    );
    (lo + hi).reduce_sum()
}

/// Mixed single-precision and bfloat16 inner product.
#[cfg(feature = "half")]
pub fn f32_bf16(a: &[f32], b: &[Bf16]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || f32_bf16_vector::<false, _>(s, a, b)),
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
pub(crate) fn f32_bf16_vector<const ROW: bool, S: fairway_simd::Native>(
    s: S,
    a: &[f32],
    b: &[Bf16],
) -> f32 {
    accumulate_promoted::<ROW, _, _>(s, a, b.reinterpret_cast(), load_f32_pair, promote_bf16)
}

#[cfg(feature = "half")]
#[inline(always)]
fn split_bf16<S: fairway_simd::Native>(s: S, input: &[u16]) -> (S::f32s, S::f32s) {
    // On 128-bit packets the two widening shifts also handle a short
    // final packet without extracting alternating halfwords.
    if S::u16s::LEN == 8 {
        return promote_bf16(s, input);
    }
    // For two packed inputs only the product pairing matters. Extract
    // alternating values without widening or permuting either packet.
    let pairs = s.load_u16_prefix(input).bitcast::<S::u32s>();
    (
        S::f32s::from_bits(pairs << 16),
        S::f32s::from_bits(pairs & 0xffff_0000),
    )
}

#[cfg(feature = "half")]
#[inline(always)]
fn promote_bf16<S: fairway_simd::Native>(s: S, input: &[u16]) -> (S::f32s, S::f32s) {
    let lanes = if S::u16s::LEN == 8
        && let &[a, b, c] = input
    {
        let first = bytemuck::cast([a, b]);
        let second = bytemuck::cast([c, 0]);
        S::u32s::from_slice(s, &[first, second, 0, 0]).bitcast::<S::u16s>()
    } else if S::u16s::LEN == 8 && matches!(input.len(), 6 | 7) {
        // For a short 128-bit packet, two overlapping loads cover the
        // entire input. Shift duplicate halfwords out of the upper half.
        let head = bytemuck::cast::<[u16; 4], u64>(*input.first_chunk().unwrap());
        let last = bytemuck::cast::<[u16; 4], u64>(*input.last_chunk().unwrap());
        let tail = (u64::from_le(last) >> (16 * (8 - input.len()))).to_le();
        S::u64s::from_slice(s, &[head, tail]).bitcast::<S::u16s>()
    } else {
        s.load_u16_prefix(input)
    };
    let (lo, hi) = lanes.widen();
    (
        S::f32s::from_bits(lo << 16u32),
        S::f32s::from_bits(hi << 16u32),
    )
}

#[cfg(feature = "half")]
#[inline(always)]
fn load_f32_pair<S: fairway_simd::Native>(s: S, input: &[f32]) -> (S::f32s, S::f32s) {
    let (lo, hi) = input.split_at(input.len().min(S::f32s::LEN));
    let load = |x: &[f32]| {
        s.load_i32_prefix(bytemuck::cast_slice(x))
            .bitcast::<S::f32s>()
    };
    (load(lo), load(hi))
}

#[cfg(feature = "half")]
#[inline(always)]
fn accumulate_promoted<const ROW: bool, S: fairway_simd::Native, A>(
    s: S,
    a: &[A],
    b: &[u16],
    load_a: impl Fn(S, &[A]) -> (S::f32s, S::f32s),
    load_b: impl Fn(S, &[u16]) -> (S::f32s, S::f32s),
) -> f32 {
    let zero = S::f32s::splat(s, 0.0);
    let [[a0, a1], [a2, a3]] = accumulate_pairs::<ROW, _, _, _>(
        s,
        a,
        b,
        [zero; 2],
        #[inline(always)]
        |[lo, hi], x, y| {
            let (al, ah) = load_a(s, x);
            let (bl, bh) = load_b(s, y);
            [al.mul_add(bl, lo), ah.mul_add(bh, hi)]
        },
    );
    ((a0 + a1) + (a2 + a3)).reduce_sum()
}

// Both hardware pairwise dot products and widened FMAs consume one packed
// packet per step. Keep the last full packet distinct from a zero-filled tail.
// In debug builds keep the tail cases out of the 64 inlined MatVec widths.
#[cfg(feature = "half")]
#[cfg_attr(not(debug_assertions), inline(always))]
fn accumulate_pairs<const ROW: bool, S: fairway_simd::Native, A, R: Copy>(
    _s: S,
    a: &[A],
    b: &[u16],
    zero: R,
    step: impl Fn(R, &[A], &[u16]) -> R,
) -> [R; 2] {
    let lanes = S::u16s::LEN;
    let (mut lo, mut hi) = (zero, zero);
    let mut aa = a.chunks_exact(2 * lanes);
    let mut bb = b.chunks_exact(2 * lanes);
    macro_rules! group {
        ($a:expr, $b:expr) => {{
            let (a0, a1) = $a.split_at(lanes);
            let (b0, b1) = $b.split_at(lanes);
            lo = step(lo, a0, b0);
            hi = step(hi, a1, b1);
        }};
    }
    // Expose a fixed prefix to the outer row loop, even for dynamic widths.
    if ROW && lanes <= 16 && a.len() >= 64 {
        for _ in 0..64 / (2 * lanes) {
            group!(aa.next().unwrap(), bb.next().unwrap());
        }
    }
    for (a, b) in aa.by_ref().zip(bb.by_ref()) {
        group!(a, b);
    }
    let (mut x, mut y) = (aa.remainder(), bb.remainder());
    if x.len() >= lanes {
        lo = step(lo, &x[..lanes], &y[..lanes]);
        x = &x[lanes..];
        y = &y[lanes..];
    }
    // One dispatch gives both loads a constant tail length. On 256-bit
    // packets, leave the already specialized 1..=64 rows alone.
    if lanes == 8 || (ROW && lanes == 16 && a.len() > 64) {
        macro_rules! tail {
            ($($n:literal),+) => {
                match x.len() {
                    0 => hi,
                    $($n => step(hi, &x[..$n], &y[..$n]),)+
                    _ => unreachable!(),
                }
            };
        }
        hi = tail!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    } else if !x.is_empty() {
        hi = step(hi, x, y);
    }
    [lo, hi]
}
