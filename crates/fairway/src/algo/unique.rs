//! Adjacent-run compaction and duplicate detection.
use fearless_simd::prelude::*;

/// Numeric lane types supported by consecutive deduplication.
pub trait UniqueElement: sealed::UniqueElement {}

mod sealed {
    pub trait UniqueElement: Copy + PartialEq {
        fn unique(input: &mut [Self]) -> usize;
        fn all_unique(input: &[Self]) -> bool;
    }
}

/// Keep the first element of each consecutive run in place.
///
/// Returns the length of the compacted prefix. Non-consecutive duplicates
/// are not removed, and the remainder of the slice has no specified contents.
pub fn unique<T: UniqueElement>(input: &mut [T]) -> usize {
    if input.len() <= 1 {
        return input.len();
    }
    T::unique(input)
}

/// Return whether the input contains no consecutive equal elements.
///
/// To check global uniqueness, the input must be sorted or grouped.
pub fn all_unique<T: UniqueElement>(input: &[T]) -> bool {
    input.len() <= 1 || T::all_unique(input)
}

macro_rules! lanes {
    ($($ty:ty => $vector:ident $(, avx2 = $shift2:literal)? $(, avx512 = $shift512:tt)?, portable = $portable:ident);+ $(;)?) => {$(
        impl UniqueElement for $ty {}
        impl sealed::UniqueElement for $ty {
            #[inline]
            fn unique(input: &mut [Self]) -> usize {
                fairytile::select_simd!(
                    s,
                    avx512 => lanes!(@target Avx512, s, input, $ty, $vector $(, $shift512)?),
                    avx2 => lanes!(@target Avx2, s, input, $ty, $vector $(, $shift2)?),
                    portable => lanes!(@portable s, input, $ty, $vector, $portable),
                    scalar => unique_tail(input, 1, 1),
                )
            }

            #[inline]
            fn all_unique(input: &[Self]) -> bool {
                fairytile::select_simd!(
                    s,
                    simd => {
                        fn run<S: Simd>(s: S, input: &[$ty]) -> bool {
                            s.vectorize(|| all_unique_vectors::<S, S::$vector>(s, input))
                        }
                        run(s, input)
                    },
                    scalar => input.windows(2).all(|pair| pair[0] != pair[1]),
                )
            }
        }
    )+};
    (@general $s:ident, $input:ident, $ty:ty, $vector:ident) => {{
        #[inline(always)]
        fn run<S: Simd>(s: S, input: &mut [$ty]) -> usize {
            s.vectorize(|| unique_vectors::<S, S::$vector>(s, input))
        }
        run($s, $input)
    }};
    (@target $target:ident, $s:ident, $input:ident, $ty:ty, $vector:ident) => {
        lanes!(@general $s, $input, $ty, $vector)
    };
    (@target Avx2, $s:ident, $input:ident, $ty:ty, $vector:ident, $shift:literal) => {
        if size_of::<$ty>() == 1 {
            $s.vectorize(|| unique_avx2_bytes($s, bytemuck::cast_slice_mut($input)))
        } else {
            $s.vectorize(|| unique_avx2_wide::<_, <fearless_simd::Avx2 as Simd>::$vector, $shift>($s, $input))
        }
    };
    (@target Avx512, $s:ident, $input:ident, $ty:ty, $vector:ident, qwords) => {
        $s.vectorize(|| unique_avx512_qwords($s, bytemuck::cast_slice_mut($input)))
    };
    (@target $target:ident, $s:ident, $input:ident, $ty:ty, $vector:ident, $shift:literal) => {
        $s.vectorize(|| unique_shifted::<_, <fearless_simd::$target as Simd>::$vector, $shift>($s, $input))
    };
    (@portable $s:ident, $input:ident, $ty:ty, $vector:ident, bytes) => {
        $s.vectorize(|| unique_128_bytes($s, bytemuck::cast_slice_mut($input)))
    };
    (@portable $s:ident, $input:ident, $ty:ty, $vector:ident, halfwords) => {
        $s.vectorize(|| unique_masked_runs::<_, fearless_simd::u16x8<_>, fearless_simd::u16x16<_>, 16, 7>($s, bytemuck::cast_slice_mut($input)))
    };
    (@portable $s:ident, $input:ident, $ty:ty, $vector:ident, words) => {
        $s.vectorize(|| unique_masked_runs::<_, fearless_simd::u32x4<_>, fearless_simd::u32x16<_>, 16, 3>($s, bytemuck::cast_slice_mut($input)))
    };
    (@portable $s:ident, $input:ident, $ty:ty, $vector:ident, qwords) => {
        $s.vectorize(|| unique_masked_runs::<_, fearless_simd::u64x2<_>, fearless_simd::u64x8<_>, 8, 1>($s, bytemuck::cast_slice_mut($input)))
    };
    (@portable $s:ident, $input:ident, $ty:ty, $vector:ident, $packet:ident) => {
        $s.vectorize(|| unique_shifted::<_, fearless_simd::$packet<_>, {16 / size_of::<$ty>() - 1}>($s, $input))
    };
}

lanes! {
    i8 => i8s, avx2 = 31, avx512 = 63, portable = bytes;
    u8 => u8s, avx2 = 31, avx512 = 63, portable = bytes;
    i16 => i16s, avx2 = 15, avx512 = 31, portable = halfwords;
    u16 => u16s, avx2 = 15, avx512 = 31, portable = halfwords;
    i32 => i32s, avx2 = 7, portable = words;
    u32 => u32s, avx2 = 7, portable = words;
    i64 => i64s, avx2 = 3, avx512 = qwords, portable = qwords;
    u64 => u64s, avx2 = 3, avx512 = qwords, portable = qwords;
    // A float run must retain the original first lane, even for +/-0.
    // Never reconstruct its contents from an alternating pair of values.
    f32 => f32s, avx2 = 7, avx512 = 15, portable = f32x4;
    f64 => f64s, avx2 = 3, avx512 = 7, portable = f64x2;
}

#[cfg(target_pointer_width = "64")]
type Word = u64;
#[cfg(target_pointer_width = "32")]
type Word = u32;

macro_rules! native_words {
    ($($ty:ty),*) => {$(
        impl UniqueElement for $ty {}
        impl sealed::UniqueElement for $ty {
            #[inline]
            fn unique(input: &mut [Self]) -> usize {
                <Word as sealed::UniqueElement>::unique(bytemuck::cast_slice_mut(input))
            }
            #[inline]
            fn all_unique(input: &[Self]) -> bool {
                <Word as sealed::UniqueElement>::all_unique(bytemuck::cast_slice(input))
            }
        }
    )*};
}
native_words!(usize, isize);

#[inline(always)]
fn run_heads<S: Simd, V: SimdBase<S>>(s: S, window: &[V::Element]) -> (V, V::Mask) {
    let previous = V::from_slice(s, &window[..V::LEN]);
    let current = V::from_slice(s, &window[1..]);
    (current, current.simd_ne(previous))
}

#[inline(always)]
fn unique_vectors<S, V>(s: S, input: &mut [V::Element]) -> usize
where
    S: Simd,
    V: SimdBase<S>,
    V::Element: PartialEq,
{
    let width = V::LEN;
    if input.len() <= width {
        return unique_tail(input, 1, 1);
    }

    let (mut read, mut written) = (1, 1);
    let mut current = run_heads::<S, V>(s, &input[..width + 1]);
    while input.len() - read >= 2 * width {
        let next_read = read + width;
        // The next comparison needs the last lane of this row. Load it
        // before the full store, which may replace that lane.
        let next = run_heads::<S, V>(s, &input[next_read - 1..next_read + width]);
        written += store_row::<S, V>(current, &mut input[written..written + width]);
        current = next;
        read = next_read;
    }
    let previous = current.0[width - 1];
    written += store_row::<S, V>(current, &mut input[written..written + width]);
    finish_tail(input, read + width, written, previous)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn unique_avx2_bytes(s: fearless_simd::Avx2, input: &mut [u8]) -> usize {
    use fearless_simd::u8x32;
    let Some(first) = input.get(..33) else {
        return unique_tail(input, 1, 1);
    };
    let (_, heads) = run_heads::<_, u8x32<_>>(s, first);
    let bits = heads.to_bitmask() as u32;
    if bits == u32::MAX {
        // The prefix is already unique. Leave its last byte as the
        // anchor of the suffix, and never write the preceding bytes.
        let mut from = 32;
        while input.len() - from > 32 {
            if !run_heads::<_, u8x32<_>>(s, &input[from..from + 33])
                .1
                .all_true()
            {
                break;
            }
            from += 32;
        }
        return from + unique_shifted::<_, u8x32<_>, 31>(s, &mut input[from..]);
    }
    unique_masked_runs::<_, u8x32<_>, u8x32<_>, 32, 31>(s, input)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn unique_avx2_wide<S, V, const SHIFT: usize>(s: S, input: &mut [V::Element]) -> usize
where
    S: Simd,
    V: SimdBase<S>,
    V::Element: PartialEq,
{
    let width = V::LEN;
    let mut previous = V::splat(s, input[0]);
    let (mut read, mut written) = (1, 1);
    while input.len() - read >= 4 * width {
        // Only the first packet needs the previous block's saved lane.
        // Load the other three overlapping windows before any stores.
        let block = &input[read..read + 4 * width];
        let a = V::from_slice(s, &block[..width]);
        let first = (a, a.simd_ne(previous.slide::<SHIFT>(a)));
        let b = run_heads::<S, V>(s, &block[width - 1..2 * width]);
        let c = run_heads::<S, V>(s, &block[2 * width - 1..3 * width]);
        let d = run_heads::<S, V>(s, &block[3 * width - 1..]);
        previous = d.0;
        for row in [first, b, c, d] {
            written += store_row::<S, V>(row, &mut input[written..written + width]);
        }
        read += 4 * width;
    }
    unique_shifted_from::<S, V, SHIFT>(s, input, read, written, previous)
}

#[inline(always)]
fn unique_shifted<S, V, const SHIFT: usize>(s: S, input: &mut [V::Element]) -> usize
where
    S: Simd,
    V: SimdBase<S>,
    V::Element: PartialEq,
{
    let previous = V::splat(s, input[0]);
    unique_shifted_from::<S, V, SHIFT>(s, input, 1, 1, previous)
}

#[inline(always)]
fn unique_shifted_from<S, V, const SHIFT: usize>(
    s: S,
    input: &mut [V::Element],
    mut read: usize,
    mut written: usize,
    mut previous: V,
) -> usize
where
    S: Simd,
    V: SimdBase<S>,
    V::Element: PartialEq,
{
    let width = V::LEN;
    // AVX2 byte compaction uses a shuffle sequence even when the mask is empty.
    let skip_empty = width == 32 && size_of::<V::Element>() == 1;
    while input.len() - read >= width {
        let row = V::from_slice(s, &input[read..read + width]);
        let heads = row.simd_ne(previous.slide::<SHIFT>(row));
        if !skip_empty || heads.to_bitmask() != 0 {
            written += store_row::<S, V>((row, heads), &mut input[written..written + width]);
        }
        // Keep the original row in registers; its last lane may have been overwritten.
        previous = row;
        read += width;
    }
    finish_tail(input, read, written, previous[width - 1])
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn unique_avx512_qwords(s: fearless_simd::Avx512, input: &mut [u64]) -> usize {
    use fearless_simd::u64x8;

    const LANES: usize = 8;
    const BLOCK: usize = 4 * LANES;
    if input.len() <= BLOCK {
        return unique_vectors::<_, u64x8<_>>(s, input);
    }

    let first = input[0];
    let anchor = u64x8::splat(s, first);
    let (mut read, mut written) = (1, 1);
    let second = loop {
        let Some(packet) = input[read..].first_chunk::<LANES>() else {
            return finish_tail(input, read, written, first);
        };
        let row = u64x8::from_slice(s, packet);
        let different = row.simd_ne(anchor).to_bitmask();
        if different != 0 {
            break row[different.trailing_zeros() as usize];
        }
        read += LANES;
    };

    let other = u64x8::splat(s, second);
    let mut last_a = 1;
    while let Some(block) = input[read..].first_chunk::<BLOCK>() {
        let a = u64x8::from_slice(s, &block[..LANES]);
        let b = u64x8::from_slice(s, &block[LANES..2 * LANES]);
        let c = u64x8::from_slice(s, &block[2 * LANES..3 * LANES]);
        let d = u64x8::from_slice(s, &block[3 * LANES..]);
        let aa = a.simd_eq(anchor);
        let ba = b.simd_eq(anchor);
        let ca = c.simd_eq(anchor);
        let da = d.simd_eq(anchor);
        if !((aa | a.simd_eq(other))
            & (ba | b.simd_eq(other))
            & (ca | c.simd_eq(other))
            & (da | d.simd_eq(other)))
        .all_true()
        {
            break;
        }
        // After proving the block contains only these two values, its run
        // boundaries are precisely the transitions in their 32-bit bitmap.
        let bits = (aa.to_bitmask() as u32)
            | (ba.to_bitmask() as u32) << LANES
            | (ca.to_bitmask() as u32) << (2 * LANES)
            | (da.to_bitmask() as u32) << (3 * LANES);
        written += (bits ^ ((bits << 1) | last_a)).count_ones() as usize;
        last_a = bits >> (BLOCK - 1);
        read += BLOCK;
    }
    if written != read && written != 1 {
        let (rows, tail) = input[..written].as_chunks_mut::<LANES>();
        let pattern = u64x8::from_fn(s, |i| if i % 2 == 0 { first } else { second });
        for row in rows {
            pattern.store_slice(row);
        }
        tail.copy_from_slice(&pattern.as_slice()[..tail.len()]);
    }

    let previous = u64x8::splat(s, if last_a != 0 { first } else { second });
    unique_shifted_from::<_, u64x8<_>, { LANES - 1 }>(s, input, read, written, previous)
}

#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
#[inline(always)]
fn unique_128_bytes<S: Simd>(s: S, input: &mut [u8]) -> usize {
    use fearless_simd::u8x16;

    const LANES: usize = 16;
    const BLOCK: usize = 4 * LANES;
    if input.len() <= BLOCK {
        return unique_vectors::<_, u8x16<_>>(s, input);
    }

    let first = input[0];
    let anchor = u8x16::splat(s, first);
    let (mut read, mut written) = (1, 1);
    let second = loop {
        let Some(packet) = input[read..].first_chunk::<LANES>() else {
            return finish_tail(input, read, written, first);
        };
        let row = u8x16::from_slice(s, packet);
        let different = row.simd_ne(anchor);
        if different.any_true() {
            break row[different.to_bitmask().trailing_zeros() as usize];
        }
        read += LANES;
    };

    let other = u8x16::splat(s, second);
    let one = u8x16::splat(s, 1);
    let zero = u8x16::splat(s, 0);
    let allowed = |row: u8x16<_>| row.simd_eq(anchor) | row.simd_eq(other);
    let heads = |row: u8x16<_>, prev: u8x16<_>| row.simd_ne(prev.slide::<{ LANES - 1 }>(row));
    let mut previous = anchor;
    while let Some(block) = input[read..].first_chunk::<BLOCK>() {
        let a = u8x16::from_slice(s, &block[..LANES]);
        let b = u8x16::from_slice(s, &block[LANES..2 * LANES]);
        let c = u8x16::from_slice(s, &block[2 * LANES..3 * LANES]);
        let d = u8x16::from_slice(s, &block[3 * LANES..]);
        if !(allowed(a) & allowed(b) & allowed(c) & allowed(d)).all_true() {
            break;
        }
        // Four packets need one horizontal reduction, not four bitmask
        // extractions and shuffles. Two-value run heads alternate exactly.
        let ab = heads(a, previous).select(one, zero) + heads(b, a).select(one, zero);
        let cd = heads(c, b).select(one, zero) + heads(d, c).select(one, zero);
        written += (ab + cd).reduce_sum() as usize;
        previous = d;
        read += BLOCK;
    }
    if written != read && written != 1 {
        let (rows, tail) = input[..written].as_chunks_mut::<LANES>();
        let pattern = u8x16::from_fn(s, |i| if i % 2 == 0 { first } else { second });
        for row in rows {
            pattern.store_slice(row);
        }
        tail.copy_from_slice(&pattern.as_slice()[..tail.len()]);
    }
    unique_shifted_from::<_, u8x16<_>, { LANES - 1 }>(s, input, read, written, previous)
}

#[inline(always)]
fn unique_masked_runs<S: Simd, V, W, const BLOCK: usize, const SHIFT: usize>(
    s: S,
    input: &mut [V::Element],
) -> usize
where
    V: SimdBase<S>,
    V::Element: Eq,
    W: SimdBase<S, Element = V::Element>,
{
    if input.len() <= BLOCK {
        return unique_vectors::<_, V>(s, input);
    }

    let first = input[0];
    let anchor = W::splat(s, first);
    let (mut read, mut written) = (1, 1);
    let second = loop {
        let Some(block) = input[read..].first_chunk::<BLOCK>() else {
            return finish_tail(input, read, written, first);
        };
        let row = W::from_slice(s, block);
        let different = row.simd_ne(anchor).to_bitmask();
        if different != 0 {
            break row[different.trailing_zeros() as usize];
        }
        read += BLOCK;
    };

    let other = W::splat(s, second);
    let mut last_first = 1u64;
    let width = 2 * BLOCK;
    while let Some(pair) = input[read..].get(..width) {
        let a = W::from_slice(s, &pair[..BLOCK]);
        let b = W::from_slice(s, &pair[BLOCK..]);
        let lo = a.simd_eq(anchor);
        let hi = b.simd_eq(anchor);
        if !((lo | a.simd_eq(other)) & (hi | b.simd_eq(other))).all_true() {
            break;
        }
        // Concatenating the masks turns the boundary between packets
        // into an ordinary transition, with a single carry per pair.
        let bits = lo.to_bitmask() | (hi.to_bitmask() << BLOCK);
        let heads = (bits ^ ((bits << 1) | last_first)) & (u64::MAX >> (64 - width));
        written += heads.count_ones() as usize;
        last_first = bits >> (width - 1);
        read += width;
    }
    if written != read && written != 1 {
        let (rows, tail) = input[..written].as_chunks_mut::<BLOCK>();
        let pattern = W::from_fn(s, |i| if i % 2 == 0 { first } else { second });
        for row in rows {
            pattern.store_slice(row);
        }
        tail.copy_from_slice(&pattern.as_slice()[..tail.len()]);
    }

    let previous = V::splat(s, if last_first != 0 { first } else { second });
    unique_shifted_from::<_, V, SHIFT>(s, input, read, written, previous)
}

#[inline(always)]
fn store_row<S: Simd, V: SimdBase<S>>(
    (row, heads): (V, V::Mask),
    destination: &mut [V::Element],
) -> usize {
    // Only the compacted prefix is live. The rest of this full-width store
    // can touch consumed lanes, but never unread input.
    row.compress(heads).store_slice(destination);
    heads.to_bitmask().count_ones() as usize
}

#[inline(always)]
fn unique_tail<T: Copy + PartialEq>(input: &mut [T], read: usize, written: usize) -> usize {
    finish_tail(input, read, written, input[read - 1])
}

#[inline(always)]
fn finish_tail<T: Copy + PartialEq>(
    input: &mut [T],
    read: usize,
    mut written: usize,
    mut previous: T,
) -> usize {
    for i in read..input.len() {
        let current = input[i];
        if current != previous {
            input[written] = current;
            written += 1;
        }
        previous = current;
    }
    written
}

#[inline(always)]
fn all_unique_vectors<S, V>(s: S, input: &[V::Element]) -> bool
where
    S: Simd,
    V: SimdBase<S>,
    V::Element: PartialEq,
{
    let mut read = 1;
    while input.len() - read >= V::LEN {
        let (_, heads) = run_heads::<S, V>(s, &input[read - 1..read + V::LEN]);
        if (!heads).to_bitmask() != 0 {
            return false;
        }
        read += V::LEN;
    }
    input[read - 1..].windows(2).all(|pair| pair[0] != pair[1])
}
