use fearless_simd::prelude::*;
use sealed::MinMaxElement as _;

/// Numeric lane types supported by extrema reductions.
pub trait MinMaxElement: sealed::MinMaxElement {}

mod sealed {
    pub trait MinMaxElement: Copy + PartialOrd {
        const LOW: Self;
        const HIGH: Self;
        fn values<const MIN: bool, const MAX: bool>(input: &[Self]) -> (Self, Self);
        fn indices<const MIN: bool, const MAX: bool>(input: &[Self]) -> (usize, usize);
    }
}

/// Return the minimum (the type's upper sentinel when empty).
pub fn min_value<T: MinMaxElement>(input: &[T]) -> T {
    T::values::<true, false>(input).0
}

/// Return the maximum (the type's lower sentinel when empty).
pub fn max_value<T: MinMaxElement>(input: &[T]) -> T {
    T::values::<false, true>(input).1
}

/// Return the minimum and maximum in one pass.
/// Empty input returns the upper and lower sentinels respectively.
pub fn min_max_value<T: MinMaxElement>(input: &[T]) -> (T, T) {
    T::values::<true, true>(input)
}

/// Return the first index of the minimum, or None for empty input.
pub fn index_of_min<T: MinMaxElement>(input: &[T]) -> Option<usize> {
    (!input.is_empty()).then(|| T::indices::<true, false>(input).0)
}

/// Return the first index of the maximum, or None for empty input.
pub fn index_of_max<T: MinMaxElement>(input: &[T]) -> Option<usize> {
    (!input.is_empty()).then(|| T::indices::<false, true>(input).1)
}

/// Return the first index of each extremum, or None for empty input.
pub fn index_of_min_max<T: MinMaxElement>(input: &[T]) -> Option<(usize, usize)> {
    (!input.is_empty()).then(|| T::indices::<true, true>(input))
}

macro_rules! elements {
    ($($ty:ty => $vector:ident, $low:path, $high:path);+ $(;)?) => {$(
        impl MinMaxElement for $ty {}
        impl sealed::MinMaxElement for $ty {
            const LOW: Self = $low;
            const HIGH: Self = $high;
            #[inline]
            fn values<const MIN: bool, const MAX: bool>(input: &[Self]) -> (Self, Self) {
                fairytile::select_simd!(
                    s,
                    simd => {
                        #[inline(always)]
                        fn run<S: Simd, const MIN: bool, const MAX: bool>(s: S, input: &[$ty]) -> ($ty, $ty) {
                            s.vectorize(|| value_vectors::<S, S::$vector, MIN, MAX>(s, input))
                        }
                        run::<_, MIN, MAX>(s, input)
                    },
                    scalar => value_tail::<Self, MIN, MAX>(input, Self::HIGH, Self::LOW),
                )
            }
            #[inline]
            fn indices<const MIN: bool, const MAX: bool>(input: &[Self]) -> (usize, usize) {
                fairytile::select_simd!(
                    s,
                    simd => {
                        #[inline(always)]
                        fn run<S: Simd, const MIN: bool, const MAX: bool>(s: S, input: &[$ty]) -> (usize, usize) {
                            s.vectorize(|| index_vectors::<S, S::$vector, MIN, MAX>(s, input))
                        }
                        run::<_, MIN, MAX>(s, input)
                    },
                    scalar => index_tail::<Self, MIN, MAX>(input, 0, (Self::HIGH, 0), (Self::LOW, 0)),
                )
            }
        }
    )+};
}

elements! {
    i8 => i8s, i8::MIN, i8::MAX;
    u8 => u8s, u8::MIN, u8::MAX;
    i16 => i16s, i16::MIN, i16::MAX;
    u16 => u16s, u16::MIN, u16::MAX;
    i32 => i32s, i32::MIN, i32::MAX;
    u32 => u32s, u32::MIN, u32::MAX;
    i64 => i64s, i64::MIN, i64::MAX;
    u64 => u64s, u64::MIN, u64::MAX;
    f32 => f32s, f32::NEG_INFINITY, f32::INFINITY;
    f64 => f64s, f64::NEG_INFINITY, f64::INFINITY;
}

#[cfg(feature = "half")]
impl MinMaxElement for half::f16 {}
#[cfg(feature = "half")]
impl sealed::MinMaxElement for half::f16 {
    const LOW: Self = Self::NEG_INFINITY;
    const HIGH: Self = Self::INFINITY;

    fn values<const MIN: bool, const MAX: bool>(input: &[Self]) -> (Self, Self) {
        value_tail::<Self, MIN, MAX>(input, Self::HIGH, Self::LOW)
    }

    fn indices<const MIN: bool, const MAX: bool>(input: &[Self]) -> (usize, usize) {
        index_tail::<Self, MIN, MAX>(input, 0, (Self::HIGH, 0), (Self::LOW, 0))
    }
}

#[inline(always)]
fn value_vectors<S: Simd, V: SimdBase<S>, const MIN: bool, const MAX: bool>(
    s: S,
    input: &[V::Element],
) -> (V::Element, V::Element)
where
    V::Element: MinMaxElement,
{
    let high = V::Element::HIGH;
    let low = V::Element::LOW;
    let (mut min, mut max) = (V::splat(s, high), V::splat(s, low));
    let mut vectors = input.chunks_exact(V::LEN);
    for chunk in &mut vectors {
        let row = V::from_slice(s, chunk);
        if MIN {
            min = min.min_precise(row);
        }
        if MAX {
            max = max.max_precise(row);
        }
    }
    value_tail::<_, MIN, MAX>(
        vectors.remainder(),
        if MIN { min.reduce_min_precise() } else { high },
        if MAX { max.reduce_max_precise() } else { low },
    )
}

#[inline(always)]
fn value_tail<T: Copy + PartialOrd, const MIN: bool, const MAX: bool>(
    input: &[T],
    mut min: T,
    mut max: T,
) -> (T, T) {
    for &value in input {
        if MIN && value < min {
            min = value;
        }
        if MAX && value > max {
            max = value;
        }
    }
    (min, max)
}

#[inline(always)]
fn index_vectors<S: Simd, V: SimdBase<S>, const MIN: bool, const MAX: bool>(
    s: S,
    input: &[V::Element],
) -> (usize, usize)
where
    V::Element: MinMaxElement,
{
    let (mut min, mut max) = (V::Element::HIGH, V::Element::LOW);
    let (mut imin, mut imax) = (0, 0);
    let mut rows = input.chunks_exact(V::LEN);
    for (i, chunk) in rows.by_ref().enumerate() {
        let row = V::from_slice(s, chunk);
        if MIN {
            let current = V::splat(s, min);
            let improved = row.simd_lt(current);
            if improved.any_true() {
                // Filter unordered lanes before reduction; the selected result
                // necessarily occurs in the original row.
                min = improved.select(row, current).reduce_min_precise();
                imin = i * V::LEN
                    + row.simd_eq(V::splat(s, min)).to_bitmask().trailing_zeros() as usize;
            }
        }
        if MAX {
            let current = V::splat(s, max);
            let improved = row.simd_gt(current);
            if improved.any_true() {
                max = improved.select(row, current).reduce_max_precise();
                imax = i * V::LEN
                    + row.simd_eq(V::splat(s, max)).to_bitmask().trailing_zeros() as usize;
            }
        }
    }
    let tail = rows.remainder();
    index_tail::<_, MIN, MAX>(tail, input.len() - tail.len(), (min, imin), (max, imax))
}

#[inline(always)]
fn index_tail<T: Copy + PartialOrd, const MIN: bool, const MAX: bool>(
    input: &[T],
    offset: usize,
    mut min: (T, usize),
    mut max: (T, usize),
) -> (usize, usize) {
    for (i, &value) in input.iter().enumerate() {
        if MIN && value < min.0 {
            min = (value, offset + i);
        }
        if MAX && value > max.0 {
            max = (value, offset + i);
        }
    }
    (min.1, max.1)
}
