//! Shared element semantics and native vector kernels for slice algorithms.
use super::Equal;
use fearless_simd::prelude::*;
use std::alloc::Allocator;

/// Lane types supported by slice scans and filtering.
pub trait FindElement: sealed::FindElement {}

pub(super) const COUNT: u8 = 0;
pub(super) const FIRST: u8 = 1;
pub(super) const LAST: u8 = 2;
pub(super) const FIRST_FALSE: u8 = 3;

mod sealed {
    use super::{Allocator, FindPredicate, IsSortedComparator};

    pub trait FindElement: Copy + PartialEq {
        fn extend_filtered(
            dst: &mut Vec<Self, impl Allocator>,
            input: &[Self],
            keep: impl FnMut(&Self) -> bool,
        );
        fn retain_mut(input: &mut Vec<Self, impl Allocator>, keep: impl FnMut(&mut Self) -> bool);
        fn scan<const MODE: u8, P: FindPredicate<Self>>(input: &[Self], predicate: P) -> usize;
        fn equal_span(left: &[Self], right: &[Self]) -> bool;
        fn is_sorted<C: IsSortedComparator<Self>>(input: &[Self], compare: C) -> bool;
        fn replace_if<P: FindPredicate<Self>>(input: &mut [Self], new_value: Self, predicate: P);
    }
}

/// A lane-wise predicate. Scalar and SIMD evaluations must agree.
pub trait FindPredicate<T> {
    fn test(&self, value: T) -> bool;

    fn mask<S: Simd, V: SimdBase<S, Element = T>>(&self, simd: S, row: V) -> V::Mask
    where
        T: SimdElement;
}

impl<T: PartialEq> FindPredicate<T> for Equal<T> {
    #[inline(always)]
    fn test(&self, value: T) -> bool {
        value == self.0
    }

    #[inline(always)]
    fn mask<S: Simd, V: SimdBase<S, Element = T>>(&self, simd: S, row: V) -> V::Mask
    where
        T: SimdElement,
    {
        row.simd_eq(V::splat(simd, self.0))
    }
}

/// Select a lane if it is strictly greater than the argument.
pub struct GreaterThan<T>(pub T);

impl<T: PartialOrd> FindPredicate<T> for GreaterThan<T> {
    #[inline(always)]
    fn test(&self, value: T) -> bool {
        value > self.0
    }

    #[inline(always)]
    fn mask<S: Simd, V: SimdBase<S, Element = T>>(&self, simd: S, row: V) -> V::Mask
    where
        T: SimdElement,
    {
        row.simd_gt(V::splat(simd, self.0))
    }
}

use super::IsSortedComparator;
macro_rules! elements {
    ($($ty:ty => $vector:ident),+ $(,)?) => {$(
        impl FindElement for $ty {}
        impl sealed::FindElement for $ty {
            #[inline]
            fn extend_filtered(dst: &mut Vec<Self, impl Allocator>, input: &[Self], keep: impl FnMut(&Self) -> bool) {
                fairytile::select_simd!(
                    s,
                    simd => {
                        #[inline(always)]
                        fn run<S: Simd>(s: S, dst: &mut Vec<$ty, impl Allocator>, input: &[$ty], keep: impl FnMut(&$ty) -> bool) {
                            s.vectorize(#[inline(always)] || filter_vectors::<S, S::$vector, {2048 / size_of::<$ty>()}>(s, dst, input, keep))
                        }
                        run(s, dst, input, keep)
                    },
                    scalar => {
                        let mut keep = keep;
                        dst.extend(input.iter().filter(|&x| keep(x)).copied());
                    },
                )
            }

            #[inline]
            fn retain_mut(input: &mut Vec<Self, impl Allocator>, keep: impl FnMut(&mut Self) -> bool) {
                fairytile::select_simd!(
                    s,
                    simd => {
                        #[inline(always)]
                        fn run<S: Simd>(s: S, input: &mut Vec<$ty, impl Allocator>, keep: impl FnMut(&mut $ty) -> bool) {
                            s.vectorize(#[inline(always)] || retain_vectors::<S, S::$vector>(s, input, keep))
                        }
                        run(s, input, keep)
                    },
                    scalar => input.retain_mut(keep),
                )
            }
            #[inline]
            fn scan<const MODE: u8, P: FindPredicate<Self>>(input: &[Self], predicate: P) -> usize {
                fairytile::select_simd!(
                    s,
                    simd => {
                        #[inline(always)]
                        fn run<S: Simd, const MODE: u8, P: FindPredicate<$ty>>(
                            s: S, input: &[$ty], predicate: &P,
                        ) -> usize {
                            s.vectorize(|| scan_vectors::<S, S::$vector, MODE, P>(s, input, predicate))
                        }
                        run::<_, MODE, _>(s, input, &predicate)
                    },
                    scalar => scan_tail::<MODE, _>(input, &predicate),
                )
            }

            #[inline]
            fn equal_span(left: &[Self], right: &[Self]) -> bool {
                fairytile::select_simd!(
                    s,
                    simd => {
                        #[inline(always)]
                        fn run<S: Simd>(s: S, left: &[$ty], right: &[$ty]) -> bool {
                            s.vectorize(|| equal_vectors::<S, S::$vector>(s, left, right))
                        }
                        run(s, left, right)
                    },
                    scalar => left == right,
                )
            }
            #[inline]
            fn is_sorted<C: IsSortedComparator<Self>>(input: &[Self], compare: C) -> bool {
                fairytile::select_simd!(
                    s,
                    simd => {
                        #[inline(always)]
                        fn run<S: Simd, C: IsSortedComparator<$ty>>(s: S, input: &[$ty], compare: &C) -> bool {
                            s.vectorize(|| sorted_vectors::<S, S::$vector, C>(s, input, compare))
                        }
                        run(s, input, &compare)
                    },
                    scalar => sorted_tail(input, &compare),
                )
            }
            #[inline]
            fn replace_if<P: FindPredicate<Self>>(input: &mut [Self], new_value: Self, predicate: P) {
                fairytile::select_simd!(
                    s,
                    simd => {
                        #[inline(always)]
                        fn run<S: Simd, P: FindPredicate<$ty>>(s: S, input: &mut [$ty], new_value: $ty, predicate: &P) {
                            s.vectorize(|| replace_vectors::<S, S::$vector, P>(s, input, new_value, predicate))
                        }
                        run(s, input, new_value, &predicate)
                    },
                    scalar => replace_tail(input, new_value, &predicate),
                )
            }
        }
    )+};
}

elements!(
    i8 => i8s, u8 => u8s,
    i16 => i16s, u16 => u16s,
    i32 => i32s, u32 => u32s,
    i64 => i64s, u64 => u64s,
    f32 => f32s, f64 => f64s,
);

#[cfg(feature = "half")]
impl FindElement for half::f16 {}

#[cfg(feature = "half")]
impl sealed::FindElement for half::f16 {
    fn extend_filtered(
        dst: &mut Vec<Self, impl Allocator>,
        input: &[Self],
        mut keep: impl FnMut(&Self) -> bool,
    ) {
        dst.extend(input.iter().filter(|&x| keep(x)).copied());
    }

    fn retain_mut(input: &mut Vec<Self, impl Allocator>, keep: impl FnMut(&mut Self) -> bool) {
        input.retain_mut(keep);
    }

    #[inline]
    fn scan<const MODE: u8, P: FindPredicate<Self>>(input: &[Self], predicate: P) -> usize {
        // Fearless does not expose an f16 vector type.
        scan_tail::<MODE, _>(input, &predicate)
    }

    fn equal_span(left: &[Self], right: &[Self]) -> bool {
        left == right
    }

    fn is_sorted<C: IsSortedComparator<Self>>(input: &[Self], compare: C) -> bool {
        sorted_tail(input, &compare)
    }

    fn replace_if<P: FindPredicate<Self>>(input: &mut [Self], new_value: Self, predicate: P) {
        replace_tail(input, new_value, &predicate);
    }
}

#[inline(always)]
fn filter_vectors<S: Simd, V: SimdBase<S>, const BLOCK: usize>(
    s: S,
    dst: &mut Vec<V::Element, impl Allocator>,
    input: &[V::Element],
    mut keep: impl FnMut(&V::Element) -> bool,
) {
    let mut buffer = [V::Element::default(); BLOCK];
    let (full, tail) = input.split_at(input.len() / V::LEN * V::LEN);
    for block in full.chunks(BLOCK) {
        let len = super::copy::compress_block::<S, V>(s, block, &mut buffer, |chunk, _| {
            let lanes = <V::Mask as SimdMask<S>>::Ints::from_fn(s, |i| {
                <V::Mask as SimdMask<S>>::Element::from(keep(&chunk[i]))
            });
            V::Mask::from_vector(-lanes)
        });
        dst.extend_from_slice(&buffer[..len]);
    }
    dst.extend(tail.iter().filter(|&x| keep(x)).copied());
}

// Commit one packet at a time. On unwind, close the gap before the
// unfinished packet. On normal completion the unread range is empty.
struct Retained<'a, T: Copy, A: Allocator> {
    values: &'a mut Vec<T, A>,
    read: usize,
    written: usize,
}

impl<T: Copy, A: Allocator> Drop for Retained<'_, T, A> {
    #[inline]
    fn drop(&mut self) {
        let unread = self.values.len() - self.read;
        self.values.copy_within(self.read.., self.written);
        self.values.truncate(self.written + unread);
    }
}

#[inline(always)]
fn retain_vectors<S: Simd, V: SimdBase<S>>(
    s: S,
    input: &mut Vec<V::Element, impl Allocator>,
    mut keep: impl FnMut(&mut V::Element) -> bool,
) {
    let mut buf = Retained {
        values: input,
        read: 0,
        written: 0,
    };
    retain_packets::<S, V>(s, &mut buf, &mut keep);
    // On wide backends, consume any remaining 128-bit blocks before
    // invoking the predicate on the last few scalar elements.
    if V::LEN > V::Block::LEN {
        retain_packets::<S, V::Block>(s, &mut buf, &mut keep);
    }
    while buf.read < buf.values.len() {
        if keep(&mut buf.values[buf.read]) {
            buf.values[buf.written] = buf.values[buf.read];
            buf.written += 1;
        }
        buf.read += 1;
    }
}

#[inline(always)]
fn retain_packets<S: Simd, V: SimdBase<S>>(
    s: S,
    buf: &mut Retained<'_, V::Element, impl Allocator>,
    keep: &mut impl FnMut(&mut V::Element) -> bool,
) {
    while buf.values.len() - buf.read >= V::LEN {
        let src = &mut buf.values[buf.read..buf.read + V::LEN];
        // from_fn visits lanes in increasing order. Pure comparisons can
        // become a vector predicate without a separate user-defined mask.
        let lanes = <V::Mask as SimdMask<S>>::Ints::from_fn(s, |i| {
            <V::Mask as SimdMask<S>>::Element::from(keep(&mut src[i]))
        });
        let mask = V::Mask::from_vector(-lanes);
        let row = V::from_slice(s, src);
        row.compress(mask)
            .store_slice(&mut buf.values[buf.written..buf.written + V::LEN]);
        buf.written += mask.to_bitmask().count_ones() as usize;
        buf.read += V::LEN;
    }
}

#[inline(always)]
fn scan_vectors<S: Simd, V: SimdBase<S>, const MODE: u8, P: FindPredicate<V::Element>>(
    s: S,
    input: &[V::Element],
    predicate: &P,
) -> usize {
    let mut rows = input.chunks_exact(V::LEN);
    if MODE == COUNT {
        let mut count = 0;
        for chunk in &mut rows {
            let row = V::from_slice(s, chunk);
            count += predicate.mask(s, row).to_bitmask().count_ones() as usize;
        }
        return count + scan_tail::<MODE, _>(rows.remainder(), predicate);
    }
    let tail = rows.remainder();
    let tail_start = input.len() - tail.len();
    if MODE == LAST {
        let last = scan_tail::<LAST, _>(tail, predicate);
        if last != tail.len() {
            return tail_start + last;
        }
        while let Some(chunk) = rows.next_back() {
            let mask = predicate.mask(s, V::from_slice(s, chunk)).to_bitmask();
            if mask != 0 {
                let lane = (u64::BITS - 1 - mask.leading_zeros()) as usize;
                return rows.len() * V::LEN + lane;
            }
        }
        return input.len();
    }
    for (index, chunk) in rows.enumerate() {
        let mask = predicate.mask(s, V::from_slice(s, chunk));
        let bits = if MODE == FIRST_FALSE { !mask } else { mask }.to_bitmask();
        if bits != 0 {
            return index * V::LEN + bits.trailing_zeros() as usize;
        }
    }
    tail_start + scan_tail::<MODE, _>(tail, predicate)
}

#[inline(always)]
fn scan_tail<const MODE: u8, T: Copy>(input: &[T], predicate: &impl FindPredicate<T>) -> usize {
    if MODE == COUNT {
        return input
            .iter()
            .copied()
            .filter(|&value| predicate.test(value))
            .count();
    }
    let mut values = input.iter().copied();
    let index = if MODE == LAST {
        values.rposition(|value| predicate.test(value))
    } else {
        values.position(|value| predicate.test(value) != (MODE == FIRST_FALSE))
    };
    index.unwrap_or(input.len())
}

#[inline(always)]
fn equal_vectors<S: Simd, V: SimdBase<S>>(s: S, left: &[V::Element], right: &[V::Element]) -> bool {
    let mut a = left.chunks_exact(V::LEN);
    let mut b = right.chunks_exact(V::LEN);
    a.by_ref().zip(b.by_ref()).all(|(left, right)| {
        V::from_slice(s, left)
            .simd_eq(V::from_slice(s, right))
            .all_true()
    }) && a.remainder() == b.remainder()
}

#[inline(always)]
pub(crate) fn sorted_vectors<S: Simd, V: SimdBase<S>, C: IsSortedComparator<V::Element>>(
    s: S,
    input: &[V::Element],
    compare: &C,
) -> bool {
    let (previous, next) = (&input[..input.len() - 1], &input[1..]);
    let mut a = previous.chunks_exact(V::LEN);
    let mut b = next.chunks_exact(V::LEN);
    for (left, right) in a.by_ref().zip(&mut b) {
        let prior = V::from_slice(s, left);
        let successor = V::from_slice(s, right);
        if !compare.mask(successor, prior).all_false() {
            return false;
        }
    }
    // Keep the predecessor of the first scalar successor.
    sorted_tail(&input[previous.len() - a.remainder().len()..], compare)
}

#[inline(always)]
fn sorted_tail<T: Copy>(input: &[T], compare: &impl IsSortedComparator<T>) -> bool {
    input
        .windows(2)
        .all(|pair| !compare.precedes(pair[1], pair[0]))
}

#[inline(always)]
fn replace_vectors<S: Simd, V: SimdBase<S>, P: FindPredicate<V::Element>>(
    s: S,
    input: &mut [V::Element],
    new_value: V::Element,
    predicate: &P,
) {
    let mut rows = input.chunks_exact_mut(V::LEN);
    let replacement = V::splat(s, new_value);
    for chunk in &mut rows {
        let row = V::from_slice(s, chunk);
        predicate
            .mask(s, row)
            .select(replacement, row)
            .store_slice(chunk);
    }
    replace_tail(rows.into_remainder(), new_value, predicate);
}

#[inline(always)]
fn replace_tail<T: Copy>(input: &mut [T], new_value: T, predicate: &impl FindPredicate<T>) {
    for element in input {
        if predicate.test(*element) {
            *element = new_value;
        }
    }
}
