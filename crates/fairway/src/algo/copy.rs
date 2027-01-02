//! Highway contrib/algo/copy-inl.h.
use core::mem::MaybeUninit;
use fearless_simd::prelude::*;

/// Integer lanes accepted by conditional copy.
pub trait CopyElement: sealed::CopyElement {}

/// Destination slot for a conditional copy: initialized or uninitialized.
pub trait CopyOutput<T: Copy>:
    sealed::CopyOutput<T> + fairway_simd::CompressDestination<T>
{
}
impl<T: Copy> CopyOutput<T> for T {}
impl<T: Copy> CopyOutput<T> for MaybeUninit<T> {}

mod sealed {
    use core::mem::MaybeUninit;

    pub trait CopyOutput<T: Copy>: Sized {
        fn store_slice(dst: &mut [Self], src: &[T]);
        fn store(&mut self, value: T);
    }

    impl<T: Copy> CopyOutput<T> for T {
        #[inline(always)]
        fn store_slice(dst: &mut [Self], src: &[T]) {
            dst.copy_from_slice(src);
        }

        #[inline(always)]
        fn store(&mut self, value: T) {
            *self = value;
        }
    }

    impl<T: Copy> CopyOutput<T> for MaybeUninit<T> {
        #[inline(always)]
        fn store_slice(dst: &mut [Self], src: &[T]) {
            dst.write_copy_of_slice(src);
        }

        #[inline(always)]
        fn store(&mut self, value: T) {
            self.write(value);
        }
    }

    use super::CopyPredicate;
    use fearless_simd::prelude::SimdIntElement;

    pub trait CopyElement: SimdIntElement {
        fn copy_if<P: CopyPredicate<Self>, O: super::CopyOutput<Self>>(
            input: &[Self],
            output: &mut [O],
            predicate: P,
        ) -> Option<usize>;
    }
}

/// A lane-wise integer predicate. The two methods must select the same values.
pub trait CopyPredicate<T: SimdIntElement> {
    fn test(&self, value: T) -> bool;

    fn mask<S: Simd, V: SimdInt<S, Element = T>>(&self, s: S, row: V) -> V::Mask;

    /// Return the key if this predicate is exactly a value comparison.
    ///
    /// For `Some(key)`, both selection methods must select a value if and only
    /// if it equals `key`. Conditional copy may then compare directly with the
    /// key instead of calling those methods.
    fn equality_key(&self) -> Option<T> {
        None
    }
}

/// Select elements equal to the given value.
pub struct Equal<T>(pub T);

impl<T: SimdIntElement> CopyPredicate<T> for Equal<T> {
    #[inline(always)]
    fn test(&self, value: T) -> bool {
        value == self.0
    }

    #[inline(always)]
    fn mask<S: Simd, V: SimdInt<S, Element = T>>(&self, s: S, row: V) -> V::Mask {
        row.simd_eq(V::splat(s, self.0))
    }

    #[inline(always)]
    fn equality_key(&self) -> Option<T> {
        Some(self.0)
    }
}

/// Copy selected elements in input order and return the number written.
///
/// Only the selected prefix of the output is written. If the output is too
/// small, return None; a prefix of selected elements may have been written.
pub fn copy_if<T: CopyElement>(
    input: &[T],
    output: &mut [impl CopyOutput<T>],
    predicate: impl CopyPredicate<T>,
) -> Option<usize> {
    T::copy_if(input, output, predicate)
}

macro_rules! elements {
    ($($ty:ty => $vector:ident  , $native:ident);+ $(;)?) => {$(
        impl CopyElement for $ty {}
        impl sealed::CopyElement for $ty {
            #[inline]
            fn copy_if<P: CopyPredicate<Self>, O: CopyOutput<Self>>(
                input: &[Self], output: &mut [O], predicate: P,
            ) -> Option<usize> {
                fairytile::select_simd!(
                    s,
                    avx512 => s.vectorize(|| copy_vectors(s, input, output, predicate,
                        |s: fearless_simd::Avx512, row, mask, output| fairway_simd::x86::$native(s, row, mask, output))),
                    avx2 => {
                        #[inline(always)]
                        fn run_blocks<S: Simd, P: CopyPredicate<$ty>, O: CopyOutput<$ty>>(
                            s: S, input: &[$ty], output: &mut [O], predicate: P,
                        ) -> Option<usize> {
                            if size_of::<$ty>() >= 4
                                && let Some(key) = predicate.equality_key()
                            {
                                return s.vectorize(#[inline(always)] move || {
                                    copy_equal(input, output, key)
                                });
                            }
                            s.vectorize(|| copy_blocks::<S, S::$vector, P, O, { 2048 / size_of::<$ty>() }>(
                                s, input, output, predicate,
                            ))
                        }
                        run_blocks(s, input, output, predicate)
                    },
                    neon => {
                        if let Some(key) = predicate.equality_key() {
                            s.vectorize(#[inline(always)] move || copy_equal(input, output, key))
                        } else {
                            s.vectorize(|| copy_blocks::<
                                _, <fearless_simd::Neon as Simd>::$vector, _, _, { 2048 / size_of::<$ty>() },
                            >(s, input, output, predicate))
                        }
                    },
                    wasm => elements!(@wasm s, input, output, predicate, $ty, $vector),
                    scalar => copy_tail(input, output, &predicate),
                )
            }
        }
    )+};
    (@wasm $s:ident, $input:ident, $output:ident, $predicate:ident, $ty:ty, $vector:ident) => {{
        #[inline(always)]
        fn run<S: Simd, P: CopyPredicate<$ty>, O: CopyOutput<$ty>>(
            s: S, input: &[$ty], output: &mut [O], predicate: P,
        ) -> Option<usize> {
            s.vectorize(|| copy_vectors::<S, S::$vector, P, O>(s, input, output, predicate, exact_store))
        }
        run($s, $input, $output, $predicate)
    }};

}

elements! {
    i16 => i16s, compress_store_i16x32;
    u16 => u16s, compress_store_u16x32;
    i32 => i32s, compress_store_i32x16;
    u32 => u32s, compress_store_u32x16;
    i64 => i64s, compress_store_i64x8;
    u64 => u64s, compress_store_u64x8;
}

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
fn copy_vectors<S, V, P, O>(
    s: S,
    input: &[V::Element],
    mut output: &mut [O],
    predicate: P,
    store: impl Fn(S, V, V::Mask, &mut [O]) -> Option<(usize, &mut [O])>,
) -> Option<usize>
where
    S: Simd,
    V: SimdInt<S>,
    P: CopyPredicate<V::Element>,
    O: CopyOutput<V::Element>,
{
    let mut rows = input.chunks_exact(V::LEN);
    let mut written = 0;
    for chunk in &mut rows {
        let row = V::from_slice(s, chunk);
        let mask = predicate.mask(s, row);
        let (count, rest) = store(s, row, mask, output)?;
        written += count;
        output = rest;
    }
    Some(written + copy_tail(rows.remainder(), output, &predicate)?)
}

// A matching value is always the same. Count matches first, then fill
// exactly the requested output prefix without any permutation or scratch copy.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn copy_equal<T: SimdIntElement, O: CopyOutput<T>>(
    input: &[T],
    output: &mut [O],
    key: T,
) -> Option<usize> {
    // Keep counts in 32-bit lanes; widen once per chunk rather than
    // widening every comparison to the machine word width.
    let count = input
        .chunks(u32::MAX as usize)
        .map(|chunk| {
            chunk
                .iter()
                .map(|&value| u32::from(value == key))
                .sum::<u32>() as usize
        })
        .sum();
    for slot in output.get_mut(..count)? {
        slot.store(key);
    }
    Some(count)
}

// Stage full-width stores: output never advances beyond the consumed
// input. Only the live prefix is copied to the final destination.
#[inline(always)]
pub(super) fn compress_block<S: Simd, V: SimdBase<S>>(
    s: S,
    block: &[V::Element],
    scratch: &mut [V::Element],
    mut predicate: impl FnMut(&[V::Element], V) -> V::Mask,
) -> usize {
    let mut count = 0;
    for chunk in block.chunks_exact(V::LEN) {
        let row = V::from_slice(s, chunk);
        let mask = predicate(chunk, row);
        row.compress(mask)
            .store_slice(&mut scratch[count..count + V::LEN]);
        count += mask.to_bitmask().count_ones() as usize;
    }
    count
}

// AVX2 and Neon lack a native exact compress-store. Stage full-width writes
// and copy the live prefix once per block, as in Highway.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn copy_blocks<S, V, P, O, const BLOCK: usize>(
    s: S,
    input: &[V::Element],
    mut output: &mut [O],
    predicate: P,
) -> Option<usize>
where
    S: Simd,
    V: SimdInt<S>,
    P: CopyPredicate<V::Element>,
    O: CopyOutput<V::Element>,
{
    #[repr(align(32))]
    struct Scratch<T, const N: usize>([T; N]);

    let mut scratch = Scratch([V::Element::default(); BLOCK]);
    let (vectors, tail) = input.split_at(input.len() / V::LEN * V::LEN);
    let mut written = 0;
    for block in vectors.chunks(BLOCK) {
        let count =
            compress_block::<S, V>(s, block, &mut scratch.0, |_, row| predicate.mask(s, row));
        let (prefix, rest) = output.split_at_mut_checked(count)?;
        O::store_slice(prefix, &scratch.0[..count]);
        written += count;
        output = rest;
    }
    Some(written + copy_tail(tail, output, &predicate)?)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn exact_store<S: Simd, V: SimdInt<S>, O: CopyOutput<V::Element>>(
    _: S,
    row: V,
    mask: V::Mask,
    output: &mut [O],
) -> Option<(usize, &mut [O])> {
    let count = mask.to_bitmask().count_ones() as usize;
    let (prefix, rest) = output.split_at_mut_checked(count)?;
    O::store_slice(prefix, &row.compress(mask).as_slice()[..count]);
    Some((count, rest))
}

#[inline(always)]
fn copy_tail<T: SimdIntElement>(
    input: &[T],
    output: &mut [impl CopyOutput<T>],
    predicate: &impl CopyPredicate<T>,
) -> Option<usize> {
    let mut dst = output.iter_mut();
    let mut written = 0;
    for &value in input {
        if predicate.test(value) {
            dst.next()?.store(value);
            written += 1;
        }
    }
    Some(written)
}

/// Write value to every destination element.
pub fn fill<T: Copy>(destination: &mut [impl CopyOutput<T>], value: T) {
    for slot in destination {
        slot.store(value);
    }
}

/// Copy input into the destination prefix. If it does not fit, write nothing.
pub fn copy<T: Copy>(input: &[T], destination: &mut [impl CopyOutput<T>]) -> Option<()> {
    sealed::CopyOutput::store_slice(destination.get_mut(..input.len())?, input);
    Some(())
}

/// Lane types supported by in-place reversal.
pub trait ReverseSpanElement: reverse_element::ReverseSpanElement {}

mod reverse_element {
    pub trait ReverseSpanElement: Copy {
        fn reverse(input: &mut [Self]);
    }
}

/// Reverse the entire slice in place.
pub fn reverse_span<T: ReverseSpanElement>(input: &mut [T]) {
    T::reverse(input);
}

macro_rules! elements {
    ($($ty:ty => $vector:ident),+ $(,)?) => {$(
        impl ReverseSpanElement for $ty {}
        impl reverse_element::ReverseSpanElement for $ty {
            #[inline]
            fn reverse(input: &mut [Self]) {
                fairytile::select_simd!(
                    s,
                    simd => {
                        #[inline(always)]
                        fn run<S: Simd>(s: S, input: &mut [$ty]) {
                            s.vectorize(|| reverse_vectors::<S, S::$vector>(s, input))
                        }
                        run(s, input)
                    },
                    scalar => input.reverse(),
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
impl ReverseSpanElement for half::f16 {}
#[cfg(feature = "half")]
impl reverse_element::ReverseSpanElement for half::f16 {
    fn reverse(input: &mut [Self]) {
        input.reverse();
    }
}

#[inline(always)]
fn reverse_vectors<S: Simd, V: SimdBase<S>>(s: S, mut input: &mut [V::Element]) {
    let n = V::LEN;
    while input.len() >= 2 * n {
        let (left, rest) = input.split_at_mut(n);
        let (middle, right) = rest.split_at_mut(rest.len() - n);
        let reversed_left = V::from_slice(s, left).reverse();
        let reversed_right = V::from_slice(s, right).reverse();
        reversed_right.store_slice(left);
        reversed_left.store_slice(right);
        input = middle;
    }
    if input.len() >= n {
        // The last two rows may overlap. Load both before writing either.
        let right = input.len() - n;
        let reversed_left = V::from_slice(s, &input[..n]).reverse();
        let reversed_right = V::from_slice(s, &input[right..]).reverse();
        reversed_right.store_slice(&mut input[..n]);
        reversed_left.store_slice(&mut input[right..]);
    } else {
        input.reverse();
    }
}
