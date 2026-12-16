//! Highway contrib/algo/transform-inl.h.
use super::CopyOutput;
use super::{Equal, FindElement, FindPredicate};
use fearless_simd::prelude::*;

/// Element types supported by in-place transforms.
pub trait TransformElement: sealed::TransformElement {}

mod sealed {
    use super::{CopyOutput, ForeachVisitor, GenerateKernel, TransformKernel};

    pub trait TransformElement: Copy {
        fn apply<const N: usize, K: TransformKernel<Self, N>>(
            output: &mut [Self],
            inputs: [&[Self]; N],
            kernel: K,
        );
        fn for_each<V: ForeachVisitor<Self>>(
            input: &[Self],
            padding: impl Fn(usize) -> Self,
            visitor: &mut V,
        );
    }

    pub trait GenerateElement: Copy {
        fn generate<O: CopyOutput<Self>, K: GenerateKernel<Self>>(output: &mut [O], kernel: K)
        where
            Self: super::GenerateElement;
    }
}

/// Element types with a same-width unsigned index for Generate.
pub trait GenerateElement: sealed::GenerateElement {
    type Index: SimdIntElement;

    #[doc(hidden)]
    fn index_from_usize(index: usize) -> Self::Index;
}

/// Produce output rows from unsigned indices that wrap at the lane width.
pub trait GenerateKernel<T: GenerateElement> {
    fn scalar(&mut self, index: T::Index) -> T;

    fn vector<S: Simd, V: SimdBase<S, Element = T>>(
        &mut self,
        simd: S,
        indices: <T::Index as SimdIntElement>::Native<S>,
    ) -> V
    where
        T: SimdElement;
}

/// Visit input rows, including the caller-padded final vector.
pub trait ForeachVisitor<T> {
    fn scalar(&mut self, value: T);

    fn vector<S: Simd, V: SimdBase<S, Element = T>>(&mut self, simd: S, values: V)
    where
        T: SimdElement;
}

/// Generate all output elements. Padded index lanes are not written.
pub fn generate<T: GenerateElement>(
    output: &mut [impl CopyOutput<T>],
    kernel: impl GenerateKernel<T>,
) {
    T::generate(output, kernel);
}

/// Visit each row. The last row's absent lanes come from padding(lane).
pub fn foreach<T: TransformElement>(
    input: &[T],
    padding: impl Fn(usize) -> T,
    visitor: &mut impl ForeachVisitor<T>,
) {
    T::for_each(input, padding, visitor);
}

/// A transform over the destination and N equally indexed input slices.
///
/// The SIMD callback receives one final, zero-padded row when needed.
/// Only real destination lanes are written. On the scalar fallback,
/// the callback sees one real lane at a time.
pub trait TransformKernel<T, const N: usize> {
    fn scalar(&self, current: T, inputs: [T; N]) -> T;

    fn vector<S: Simd, V: SimdBase<S, Element = T>>(
        &self,
        simd: S,
        current: V,
        inputs: [V; N],
    ) -> V
    where
        T: SimdElement;
}

/// Transform the destination in place.
pub fn transform<T: TransformElement>(output: &mut [T], kernel: impl TransformKernel<T, 0>) {
    T::apply(output, [], kernel);
}

/// Transform with one auxiliary input. Return None without writing if it is too short.
pub fn transform1<T: TransformElement>(
    output: &mut [T],
    input: &[T],
    kernel: impl TransformKernel<T, 1>,
) -> Option<()> {
    apply_with_inputs(output, [input], kernel)
}

/// Transform with two auxiliary inputs. Return None without writing if either is too short.
pub fn transform2<T: TransformElement>(
    output: &mut [T],
    first: &[T],
    second: &[T],
    kernel: impl TransformKernel<T, 2>,
) -> Option<()> {
    apply_with_inputs(output, [first, second], kernel)
}

#[inline]
fn apply_with_inputs<T: TransformElement, const N: usize>(
    output: &mut [T],
    inputs: [&[T]; N],
    kernel: impl TransformKernel<T, N>,
) -> Option<()> {
    if inputs.iter().any(|source| source.len() < output.len()) {
        return None;
    }
    T::apply(output, inputs, kernel);
    Some(())
}

macro_rules! elements {
    ($($ty:ty => $vector:ident, $index:ty);+ $(;)?) => {$(
        impl TransformElement for $ty {}
        impl sealed::TransformElement for $ty {
            #[inline]
            fn apply<const N: usize, K: TransformKernel<Self, N>>(
                output: &mut [Self], inputs: [&[Self]; N], kernel: K,
            ) {
                fairytile::select_simd!(
                    s,
                    simd => {
                        #[inline(always)]
                        fn run<S: Simd, const N: usize, K: TransformKernel<$ty, N>>(
                            s: S, output: &mut [$ty], inputs: [&[$ty]; N], kernel: &K,
                        ) {
                            s.vectorize(|| transform_vectors::<S, S::$vector, N>(s, output, inputs, kernel));
                        }
                        run(s, output, inputs, &kernel)
                    },
                    scalar => transform_scalar(output, inputs, &kernel),
                )
            }
            #[inline]
            fn for_each<R: ForeachVisitor<Self>>(
                input: &[Self], padding: impl Fn(usize) -> Self, visitor: &mut R,
            ) {
                fairytile::select_simd!(
                    s,
                    simd => {
                        #[inline(always)]
                        fn run<S: Simd, R: ForeachVisitor<$ty>>(
                            s: S, input: &[$ty], padding: impl Fn(usize) -> $ty, visitor: &mut R,
                        ) {
                            s.vectorize(|| visit_vectors::<S, S::$vector>(s, input, padding, visitor));
                        }
                        run(s, input, padding, visitor)
                    },
                    scalar => visit_scalar(input, visitor),
                )
            }
        }
        impl GenerateElement for $ty {
            type Index = $index;
            #[inline(always)]
            fn index_from_usize(index: usize) -> Self::Index {
                index as Self::Index
            }
        }
        impl sealed::GenerateElement for $ty {
            #[inline]
            fn generate<O: CopyOutput<Self>, K: GenerateKernel<Self>>(output: &mut [O], mut kernel: K) {
                fairytile::select_simd!(
                    s,
                    simd => {
                        #[inline(always)]
                        fn run<S: Simd, O: CopyOutput<$ty>, K: GenerateKernel<$ty>>(
                            s: S, out: &mut [O], kernel: &mut K,
                        ) {
                            s.vectorize(|| generate_vectors::<S, S::$vector, O>(s, out, kernel));
                        }
                        run(s, output, &mut kernel)
                    },
                    scalar => generate_scalar(output, &mut kernel),
                )
            }
        }
    )+};
}

elements! {
    i8 => i8s, u8; u8 => u8s, u8;
    i16 => i16s, u16; u16 => u16s, u16;
    i32 => i32s, u32; u32 => u32s, u32;
    i64 => i64s, u64; u64 => u64s, u64;
    f32 => f32s, u32; f64 => f64s, u64;
}

#[cfg(feature = "half")]
impl TransformElement for half::f16 {}
#[cfg(feature = "half")]
impl sealed::TransformElement for half::f16 {
    fn apply<const N: usize, K: TransformKernel<Self, N>>(
        output: &mut [Self],
        inputs: [&[Self]; N],
        kernel: K,
    ) {
        transform_scalar(output, inputs, &kernel);
    }

    fn for_each<R: ForeachVisitor<Self>>(
        input: &[Self],
        _padding: impl Fn(usize) -> Self,
        visitor: &mut R,
    ) {
        visit_scalar(input, visitor);
    }
}

#[cfg(feature = "half")]
impl GenerateElement for half::f16 {
    type Index = u16;
    fn index_from_usize(index: usize) -> Self::Index {
        index as u16
    }
}

#[cfg(feature = "half")]
impl sealed::GenerateElement for half::f16 {
    fn generate<O: CopyOutput<Self>, K: GenerateKernel<Self>>(output: &mut [O], mut kernel: K) {
        generate_scalar(output, &mut kernel);
    }
}

#[inline(always)]
fn visit_scalar<T: Copy>(input: &[T], visitor: &mut impl ForeachVisitor<T>) {
    for &value in input {
        visitor.scalar(value);
    }
}

#[inline(always)]
fn visit_vectors<S: Simd, V: SimdBase<S>>(
    s: S,
    input: &[V::Element],
    padding: impl Fn(usize) -> V::Element,
    visitor: &mut impl ForeachVisitor<V::Element>,
) {
    let mut rows = input.chunks_exact(V::LEN);
    for chunk in &mut rows {
        visitor.vector(s, V::from_slice(s, chunk));
    }
    let tail = rows.remainder();
    if !tail.is_empty() {
        visitor.vector(
            s,
            V::from_fn(s, |lane| {
                tail.get(lane).copied().unwrap_or_else(|| padding(lane))
            }),
        );
    }
}

#[inline(always)]
fn generate_scalar<T: GenerateElement>(
    output: &mut [impl CopyOutput<T>],
    kernel: &mut impl GenerateKernel<T>,
) {
    for (i, value) in output.iter_mut().enumerate() {
        value.store(kernel.scalar(T::index_from_usize(i)));
    }
}

#[inline(always)]
fn generate_vectors<S: Simd, V: SimdBase<S>, O: CopyOutput<V::Element>>(
    s: S,
    output: &mut [O],
    kernel: &mut impl GenerateKernel<V::Element>,
) where
    V::Element: GenerateElement,
{
    type IndexVector<T, S> = <<T as GenerateElement>::Index as SimdIntElement>::Native<S>;
    let mut indices = IndexVector::<V::Element, S>::from_fn(s, V::Element::index_from_usize);
    let stride = IndexVector::<V::Element, S>::splat(s, V::Element::index_from_usize(V::LEN));
    let mut rows = output.chunks_exact_mut(V::LEN);
    for row in &mut rows {
        O::store_slice(row, kernel.vector::<S, V>(s, indices).as_slice());
        indices += stride;
    }
    let tail = rows.into_remainder();
    if !tail.is_empty() {
        O::store_slice(
            tail,
            &kernel.vector::<S, V>(s, indices).as_slice()[..tail.len()],
        );
    }
}

#[inline(always)]
fn transform_scalar<T: Copy, const N: usize>(
    output: &mut [T],
    inputs: [&[T]; N],
    kernel: &impl TransformKernel<T, N>,
) {
    for (i, value) in output.iter_mut().enumerate() {
        *value = kernel.scalar(*value, inputs.map(|source| source[i]));
    }
}

#[inline(always)]
fn transform_vectors<S: Simd, V: SimdBase<S>, const N: usize>(
    s: S,
    output: &mut [V::Element],
    inputs: [&[V::Element]; N],
    kernel: &impl TransformKernel<V::Element, N>,
) {
    let mut rows = output.chunks_exact_mut(V::LEN);
    let mut index = 0;
    for chunk in &mut rows {
        let current = V::from_slice(s, chunk);
        let sources = inputs.map(|source| V::from_slice(s, &source[index..index + V::LEN]));
        kernel.vector(s, current, sources).store_slice(chunk);
        index += V::LEN;
    }
    let tail = rows.into_remainder();
    if !tail.is_empty() {
        let live = tail.len();
        let current = V::from_fn(s, |lane| tail.get(lane).copied().unwrap_or_default());
        let sources = inputs.map(|source| {
            let source = &source[index..index + live];
            V::from_fn(s, |lane| source.get(lane).copied().unwrap_or_default())
        });
        tail.copy_from_slice(&kernel.vector(s, current, sources).as_slice()[..live]);
    }
}

/// Replace occurrences of old_value with new_value.
pub fn replace<T: FindElement>(input: &mut [T], old_value: T, new_value: T) {
    replace_if(input, new_value, Equal(old_value));
}

/// Replace each matching element with new_value.
pub fn replace_if<T: FindElement>(input: &mut [T], new_value: T, predicate: impl FindPredicate<T>) {
    T::replace_if(input, new_value, predicate);
}
