//! Adjacent-run compaction and duplicate detection.
use fearless_simd::prelude::*;

/// UniqueElement lane types supported by consecutive deduplication.
pub trait UniqueElement: sealed::UniqueElement {}

mod sealed {
    pub trait UniqueElement: Copy + Eq {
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

macro_rules! integers {
    ($($ty:ty => $vector:ident $(, avx2 = $shift2:literal)? $(, avx512 = $shift512:literal)? $(, neon = $neon:ident)?);+ $(;)?) => {$(
        impl UniqueElement for $ty {}
        impl sealed::UniqueElement for $ty {
            #[inline]
            fn unique(input: &mut [Self]) -> usize {
                fairytile::select_simd!(
                    s,
                    avx512 => integers!(@target Avx512, s, input, $ty, $vector $(, $shift512)?),
                    avx2 => integers!(@target Avx2, s, input, $ty, $vector $(, $shift2)?),
                    neon => integers!(@neon s, input, $ty, $vector $(, $neon)?),
                    wasm => integers!(@general s, input, $ty, $vector),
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
        integers!(@general $s, $input, $ty, $vector)
    };
    (@target $target:ident, $s:ident, $input:ident, $ty:ty, $vector:ident, $shift:literal) => {
        $s.vectorize(|| unique_shifted::<_, <fearless_simd::$target as Simd>::$vector, $shift>($s, $input))
    };
    (@neon $s:ident, $input:ident, $ty:ty, $vector:ident) => {
        integers!(@general $s, $input, $ty, $vector)
    };
    (@neon $s:ident, $input:ident, $ty:ty, $vector:ident, qwords) => {
        $s.vectorize(|| unique_neon_qwords($s, bytemuck::cast_slice_mut($input)))
    };
}

integers! {
    i8 => i8s, avx2 = 31, avx512 = 63;
    u8 => u8s, avx2 = 31, avx512 = 63;
    i16 => i16s, avx512 = 31;
    u16 => u16s, avx512 = 31;
    i32 => i32s;
    u32 => u32s;
    i64 => i64s, avx2 = 3, neon = qwords;
    u64 => u64s, avx2 = 3, neon = qwords;
}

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
    V::Element: Eq,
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
fn unique_shifted<S, V, const SHIFT: usize>(s: S, input: &mut [V::Element]) -> usize
where
    S: Simd,
    V: SimdBase<S>,
    V::Element: Eq,
{
    let width = V::LEN;
    // AVX2 byte compaction uses a shuffle sequence even when the mask is empty.
    let skip_empty = width == 32 && size_of::<V::Element>() == 1;
    let mut previous = V::splat(s, input[0]);
    let (mut read, mut written) = (1, 1);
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

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn unique_neon_qwords(s: fearless_simd::Neon, input: &mut [u64]) -> usize {
    use fearless_simd::{u64x2, u64x8};

    const BLOCK: usize = 8;
    const PACKET: usize = 2;
    if input.len() <= BLOCK {
        return unique_vectors::<_, u64x2<_>>(s, input);
    }

    let first = input[0];
    let anchor = u64x8::splat(s, first);
    let (mut read, mut written) = (1, 1);
    let second = loop {
        let Some(block) = input[read..].first_chunk::<BLOCK>() else {
            return finish_tail(input, read, written, first);
        };
        let row = u64x8::from_slice(s, block);
        let different = row.simd_ne(anchor).to_bitmask();
        if different != 0 {
            break row[different.trailing_zeros() as usize];
        }
        read += BLOCK;
    };

    let other = u64x8::splat(s, second);
    let mut last_first = 1u32;
    let live_lanes = (1u32 << BLOCK) - 1;
    while let Some(block) = input[read..].first_chunk::<BLOCK>() {
        let row = u64x8::from_slice(s, block);
        let is_first = row.simd_eq(anchor);
        if !(is_first | row.simd_eq(other)).all_true() {
            break;
        }
        // A membership transition is a run head in a two-key block.
        // Keep the boundary bit for the next block or the unrestricted tail.
        let bits = is_first.to_bitmask() as u32;
        let heads = (bits ^ ((bits << 1) | last_first)) & live_lanes;
        written += heads.count_ones() as usize;
        last_first = bits >> (BLOCK - 1);
        read += BLOCK;
    }
    if written != read && written != 1 {
        let (rows, tail) = input[..written].as_chunks_mut::<BLOCK>();
        let pattern = u64x8::from_fn(s, |i| if i % 2 == 0 { first } else { second });
        for row in rows {
            pattern.store_slice(row);
        }
        tail.copy_from_slice(&pattern.as_slice()[..tail.len()]);
    }

    let mut previous = u64x2::splat(s, if last_first != 0 { first } else { second });
    while let Some(packet) = input[read..].first_chunk::<PACKET>() {
        let row = u64x2::from_slice(s, packet);
        let heads = row.simd_ne(previous.slide::<{ PACKET - 1 }>(row));
        written += store_row::<_, u64x2<_>>((row, heads), &mut input[written..written + PACKET]);
        previous = row;
        read += PACKET;
    }
    finish_tail(input, read, written, previous[PACKET - 1])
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
fn unique_tail<T: Copy + Eq>(input: &mut [T], read: usize, written: usize) -> usize {
    finish_tail(input, read, written, input[read - 1])
}

#[inline(always)]
fn finish_tail<T: Copy + Eq>(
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
    V::Element: Eq,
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
