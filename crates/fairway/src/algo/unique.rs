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
    ($($ty:ty => $vector:ident $(, avx2 = $shift2:literal)? $(, avx512 = $shift512:tt)? $(, neon = $neon:ident)?);+ $(;)?) => {$(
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
    (@target Avx2, $s:ident, $input:ident, $ty:ty, $vector:ident, $shift:literal) => {
        if size_of::<$ty>() == 1 {
            $s.vectorize(|| unique_avx2_bytes($s, bytemuck::cast_slice_mut($input)))
        } else {
            $s.vectorize(|| unique_shifted::<_, <fearless_simd::Avx2 as Simd>::$vector, $shift>($s, $input))
        }
    };
    (@target Avx512, $s:ident, $input:ident, $ty:ty, $vector:ident, qwords) => {
        $s.vectorize(|| unique_avx512_qwords($s, bytemuck::cast_slice_mut($input)))
    };
    (@target $target:ident, $s:ident, $input:ident, $ty:ty, $vector:ident, $shift:literal) => {
        $s.vectorize(|| unique_shifted::<_, <fearless_simd::$target as Simd>::$vector, $shift>($s, $input))
    };
    (@neon $s:ident, $input:ident, $ty:ty, $vector:ident) => {
        integers!(@general $s, $input, $ty, $vector)
    };
    (@neon $s:ident, $input:ident, $ty:ty, $vector:ident, bytes) => {
        $s.vectorize(|| unique_neon_bytes($s, bytemuck::cast_slice_mut($input)))
    };
    (@neon $s:ident, $input:ident, $ty:ty, $vector:ident, halfwords) => {
        $s.vectorize(|| unique_neon_halfwords::<<fearless_simd::Neon as Simd>::$vector>($s, $input))
    };
    (@neon $s:ident, $input:ident, $ty:ty, $vector:ident, qwords) => {
        $s.vectorize(|| unique_neon_qwords($s, bytemuck::cast_slice_mut($input)))
    };
    (@neon $s:ident, $input:ident, $ty:ty, $vector:ident, words) => {
        $s.vectorize(|| unique_neon_words($s, bytemuck::cast_slice_mut($input)))
    };
}

integers! {
    i8 => i8s, avx2 = 31, avx512 = 63, neon = bytes;
    u8 => u8s, avx2 = 31, avx512 = 63, neon = bytes;
    i16 => i16s, avx512 = 31, neon = halfwords;
    u16 => u16s, avx512 = 31, neon = halfwords;
    i32 => i32s, avx2 = 7, neon = words;
    u32 => u32s, avx2 = 7, neon = words;
    i64 => i64s, avx2 = 3, avx512 = qwords, neon = qwords;
    u64 => u64s, avx2 = 3, avx512 = qwords, neon = qwords;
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
fn unique_avx2_bytes(s: fearless_simd::Avx2, input: &mut [u8]) -> usize {
    use fearless_simd::u8x32;
    let Some(first) = input.get(..33) else {
        return unique_tail(input, 1, 1);
    };
    let (row, heads) = run_heads::<_, u8x32<_>>(s, first);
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
    // Frequent transitions make a two-value stream worth checking.
    // Long constant runs and other inputs keep normal compression.
    if bits.count_ones() >= 8 {
        let a = first[0];
        let b = first[1 + bits.trailing_zeros() as usize];
        let allowed = row.simd_eq(u8x32::splat(s, a)) | row.simd_eq(u8x32::splat(s, b));
        if allowed.all_true() {
            return unique_binary_bytes(s, input, a, b);
        }
    }
    unique_shifted::<_, u8x32<_>, 31>(s, input)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(never)]
fn unique_binary_bytes(s: fearless_simd::Avx2, input: &mut [u8], a: u8, b: u8) -> usize {
    use fearless_simd::{mask8x32, u8x32};
    s.vectorize(
        #[inline(always)]
        || {
            let aa = u8x32::splat(s, a);
            let bb = u8x32::splat(s, b);
            let a_first = u8x32::from_fn(s, |i| if i % 2 == 0 { a } else { b });
            let b_first = a_first.slide::<1>(a_first);
            let (mut read, mut written) = (1, 1);
            let mut last_a = 1;
            while input.len() - read >= 32 {
                let row = u8x32::from_slice(s, &input[read..read + 32]);
                let is_a = row.simd_eq(aa);
                if !(is_a | row.simd_eq(bb)).all_true() {
                    break;
                }
                // The new run heads in a proved two-value row alternate.
                // Count transitions by shifting the bitset, including the
                // last lane of the previous row, instead of shuffling bytes.
                let bits = is_a.to_bitmask() as u32;
                let heads = bits ^ ((bits << 1) | last_a);
                if heads != 0 {
                    mask8x32::splat(s, last_a != 0)
                        .select(b_first, a_first)
                        .store_slice(&mut input[written..written + 32]);
                    written += heads.count_ones() as usize;
                }
                last_a = bits >> 31;
                read += 32;
            }
            let previous = if last_a != 0 { a } else { b };
            // The first row containing a third value is still unread.
            // Resume at the same frontiers so that its output is moved once.
            unique_shifted_from::<_, u8x32<_>, 31>(
                s,
                input,
                read,
                written,
                u8x32::splat(s, previous),
            )
        },
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn unique_shifted<S, V, const SHIFT: usize>(s: S, input: &mut [V::Element]) -> usize
where
    S: Simd,
    V: SimdBase<S>,
    V::Element: Eq,
{
    let previous = V::splat(s, input[0]);
    unique_shifted_from::<S, V, SHIFT>(s, input, 1, 1, previous)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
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
    V::Element: Eq,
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

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn unique_neon_bytes(s: fearless_simd::Neon, input: &mut [u8]) -> usize {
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
    while let Some(packet) = input[read..].first_chunk::<LANES>() {
        let row = u8x16::from_slice(s, packet);
        written += store_row::<_, u8x16<_>>(
            (row, heads(row, previous)),
            &mut input[written..written + LANES],
        );
        previous = row;
        read += LANES;
    }
    finish_tail(input, read, written, previous[LANES - 1])
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn unique_neon_halfwords<V>(s: fearless_simd::Neon, input: &mut [V::Element]) -> usize
where
    V: SimdInt<fearless_simd::Neon>,
    V::Element: From<u8> + Into<i32>,
{
    const LANES: usize = 8;
    const BLOCK: usize = 4 * LANES;
    let (mut read, mut written) = (1, 1);
    let first = input[0];
    let anchor = V::splat(s, first);
    let mut previous = anchor;
    // A run of the first value needs no writes. Find the next distinct
    // value before choosing whether the prefix admits an alternating output.
    let second = loop {
        if input.len() - read < LANES {
            return finish_tail(input, read, written, first);
        }
        let row = V::from_slice(s, &input[read..read + LANES]);
        let different = row.simd_ne(anchor).to_bitmask();
        if different != 0 {
            break row[different.trailing_zeros() as usize];
        }
        read += LANES;
    };

    // For any prefix containing only those two values, counting transitions
    // is enough: the surviving runs alternate, even when run lengths vary.
    let other = V::splat(s, second);
    let one = V::splat(s, 1u8.into());
    let zero = V::splat(s, 0u8.into());
    let binary = |row: V| row.simd_eq(anchor) | row.simd_eq(other);
    let heads = |row: V, before: V| row.simd_ne(before.slide::<{ LANES - 1 }>(row));
    while let Some(block) = input[read..].first_chunk::<BLOCK>() {
        let a = V::from_slice(s, &block[..LANES]);
        let b = V::from_slice(s, &block[LANES..2 * LANES]);
        let c = V::from_slice(s, &block[2 * LANES..3 * LANES]);
        let d = V::from_slice(s, &block[3 * LANES..]);
        if !(binary(a) & binary(b) & binary(c) & binary(d)).all_true() {
            break;
        }
        // Sum the run boundaries in the vector registers; every lane
        // contributes at most four counts, regardless of the key values.
        let ab = heads(a, previous).select(one, zero) + heads(b, a).select(one, zero);
        let cd = heads(c, b).select(one, zero) + heads(d, c).select(one, zero);
        let count: i32 = (ab + cd).reduce_sum().into();
        written += count as usize;
        previous = d;
        read += BLOCK;
    }
    if written != read && written != 1 {
        let (rows, tail) = input[..written].as_chunks_mut::<LANES>();
        let pattern = V::from_fn(s, |lane| if lane % 2 == 0 { first } else { second });
        for row in rows {
            pattern.store_slice(row);
        }
        tail.copy_from_slice(&pattern.as_slice()[..tail.len()]);
    }

    // After a third value, avoid branching on the per-packet run mask.
    while input.len() - read >= LANES {
        let row = V::from_slice(s, &input[read..read + LANES]);
        let heads = row.simd_ne(previous.slide::<{ LANES - 1 }>(row));
        written += store_row::<_, V>((row, heads), &mut input[written..written + LANES]);
        previous = row;
        read += LANES;
    }
    finish_tail(input, read, written, previous[LANES - 1])
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn unique_neon_words(s: fearless_simd::Neon, input: &mut [u32]) -> usize {
    use fearless_simd::{u32x4, u32x16};

    const SCAN: usize = 16;
    const PACKET: usize = 4;
    if input.len() <= SCAN {
        return unique_vectors::<_, u32x4<_>>(s, input);
    }

    let first = input[0];
    let anchor = u32x16::splat(s, first);
    let (mut read, mut written) = (1, 1);
    let second = loop {
        if input.len() - read < SCAN {
            return finish_tail(input, read, written, first);
        }
        let row = u32x16::from_slice(s, &input[read..read + SCAN]);
        let different = row.simd_ne(anchor).to_bitmask();
        if different != 0 {
            break row[different.trailing_zeros() as usize];
        }
        read += SCAN;
    };

    // Count transitions across four NEON registers at once. Until the
    // first third key, no per-packet permutation or overlapping store is needed.
    let other = u32x16::splat(s, second);
    let mut last_first = 1u32;
    let live_lanes = (1u32 << SCAN) - 1;
    while let Some(block) = input[read..].first_chunk::<SCAN>() {
        let row = u32x16::from_slice(s, block);
        let is_first = row.simd_eq(anchor);
        if !(is_first | row.simd_eq(other)).all_true() {
            break;
        }
        // In a two-key block, a membership-bit transition is exactly a run head.
        let bits = is_first.to_bitmask() as u32;
        let heads = (bits ^ ((bits << 1) | last_first)) & live_lanes;
        written += heads.count_ones() as usize;
        last_first = bits >> (SCAN - 1);
        read += SCAN;
    }
    if written != read && written != 1 {
        let (rows, tail) = input[..written].as_chunks_mut::<SCAN>();
        let pattern = u32x16::from_fn(s, |i| if i % 2 == 0 { first } else { second });
        for row in rows {
            pattern.store_slice(row);
        }
        tail.copy_from_slice(&pattern.as_slice()[..tail.len()]);
    }

    // Use single-register native compaction for the unrestricted suffix.
    let mut previous = u32x4::splat(s, input[read - 1]);
    while input.len() - read >= PACKET {
        let row = u32x4::from_slice(s, &input[read..read + PACKET]);
        let heads = row.simd_ne(previous.slide::<{ PACKET - 1 }>(row));
        written += store_row::<_, u32x4<_>>((row, heads), &mut input[written..written + PACKET]);
        previous = row;
        read += PACKET;
    }
    finish_tail(input, read, written, previous[PACKET - 1])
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
    const WIDE: usize = 2 * BLOCK;
    let live_lanes = (1u32 << WIDE) - 1;
    while let Some(block) = input[read..].first_chunk::<WIDE>() {
        let (head, tail) = block.split_at(BLOCK);
        let lo = u64x8::from_slice(s, head);
        let hi = u64x8::from_slice(s, tail);
        let lo_first = lo.simd_eq(anchor);
        let hi_first = hi.simd_eq(anchor);
        if !((lo_first | lo.simd_eq(other)) & (hi_first | hi.simd_eq(other))).all_true() {
            break;
        }
        // Join two membership packets before counting their run boundaries.
        let bits = (lo_first.to_bitmask() | (hi_first.to_bitmask() << BLOCK)) as u32;
        let heads = (bits ^ ((bits << 1) | last_first)) & live_lanes;
        written += heads.count_ones() as usize;
        last_first = bits >> (WIDE - 1);
        read += WIDE;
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
