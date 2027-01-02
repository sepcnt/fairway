//! SIMD membership and bounds within a single packed leaf.
use crate::btree::{Leaf, TreeKey, TreeValue, leaf::Mode};
use fearless_simd::prelude::*;

#[inline(always)]
pub(in crate::btree) fn find_value<K: TreeKey, V: TreeValue, S: Simd>(
    s: S,
    leaf: &Leaf,
    key: u64,
) -> Option<&V> {
    let (mode, slot) = find_value_slot::<K, V, _>(s, leaf, key)?;
    Some(leaf.value_ref_in_mode::<K, V>(mode, slot))
}

// Value access, unlike insertion, doesn't need the rank of a missing key.
// For zero-sized values any live slot shares the same address.
#[inline(always)]
pub(in crate::btree) fn find_value_slot<K: TreeKey, V: TreeValue, S: Simd>(
    s: S,
    leaf: &Leaf,
    key: u64,
) -> Option<(Mode, usize)> {
    let delta = key.checked_sub(leaf.first_key())?;
    macro_rules! find_in {
        ($mode:ident, $word:ty, $vector:ty, $needle:expr) => {{
            let offset = <$word>::try_from($needle).ok()?;
            let capacity = Mode::$mode.capacity::<K, V>();
            let column = &leaf.search_payload()[..capacity];
            // Unit values share an address. Only the largest offset can
            // match padding; if live, it must be the last sorted key.
            let slot = if size_of::<V>() == 0 {
                let hit = if offset == <$word>::MAX {
                    column[..leaf.len()].last() == Some(&offset)
                } else {
                    has_offset::<_, $vector>(s, column, offset)
                };
                hit.then_some(0)?
            } else {
                let slot = find_offset::<_, $vector>(s, column, offset)?;
                (slot < leaf.len()).then_some(slot)?
            };
            Some((Mode::$mode, slot))
        }};
    }
    let mode = leaf.allocation_mode();
    // Reduce NEON matches to the first live position directly. No
    // movemask or separate handling of a maximum byte next to padding.
    #[cfg(target_arch = "aarch64")]
    if mode == Mode::Offset8 && size_of::<V>() != 0 {
        let n = Mode::Offset8.capacity::<K, V>();
        let column = &leaf.search_payload::<u8>()[..n];
        // The last live offset bounds the narrowing conversion. A probe
        // for 255 can reach the scan only if 255 is itself a live key.
        if delta > u64::from(column[leaf.len() - 1]) {
            return None;
        }
        return first_byte(s, column, delta as u8).map(|slot| (mode, slot));
    }
    // Dispatch short columns together. Below the halfword sentinel a
    // 16-bit offset always fits and cannot hit padding.
    if matches!(mode, Mode::Offset8 | Mode::Offset16) {
        if delta < u64::from(u16::MAX) {
            if mode == Mode::Offset8 {
                // A short map column holds 54 offsets. Use overlapping
                // 32-byte rows even on backends with 64-byte registers.
                return find_in!(Offset8, u8, fearless_simd::u8x32<S>, delta);
            }
            return find_in!(Offset16, u16, S::u16s, delta);
        }
        // Only a live u16::MAX can still match in either short encoding.
        if mode == Mode::Offset8 {
            return None;
        }
        find_in!(Offset16, u16, S::u16s, delta)
    } else if mode == Mode::Raw64 {
        find_in!(Raw64, u64, S::u64s, key)
    } else {
        // Raw and relative 32-bit keys have the same physical layout.
        let word = if mode == Mode::Raw32 { key } else { delta };
        find_in!(Offset32, u32, S::u32s, word)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn first_byte<S: Simd>(s: S, column: &[u8], offset: u8) -> Option<usize> {
    use fearless_simd::u8x16;
    let needle = u8x16::splat(s, offset);
    let lanes = u8x16::from_slice(s, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    // The final row overlaps the preceding row. Earlier matches win,
    // including a real maximum offset followed by identical padding.
    let mut best = u8x16::splat(s, u8::MAX);
    for i in (0..column.len().div_ceil(16)).rev() {
        let start = (16 * i).min(column.len() - 16);
        let hits = u8x16::from_slice(s, &column[start..start + 16]).simd_eq(needle);
        best = hits.select(lanes + start as u8, best);
    }
    let slot = best.reduce_min();
    (slot != u8::MAX).then_some(usize::from(slot))
}

#[inline(always)]
fn has_offset<S: Simd, V: SimdInt<S>>(s: S, column: &[V::Element], key: V::Element) -> bool {
    // Narrow a sorted column to at most four vectors. Rounding up the
    // half-window keeps both sides the same size without skipping a key.
    let mut column = column;
    while column.len() > 4 * V::LEN {
        let span = column.len().div_ceil(2 * V::LEN) * V::LEN;
        let pivot = column.len() - span;
        let start = usize::from(key >= column[pivot]) * pivot;
        column = &column[start..start + span];
    }
    let Some((blocks, tail)) = fairytile::overlapping_tail(column, V::LEN) else {
        return column.contains(&key);
    };
    let key = V::splat(s, key);
    let mut hits = V::Mask::splat(s, false);
    for block in blocks.chunks_exact(V::LEN) {
        hits |= V::from_slice(s, block).simd_eq(key);
    }
    if let Some(tail) = tail {
        hits |= V::from_slice(s, tail).simd_eq(key);
    }
    hits.any_true()
}

#[inline(always)]
pub(super) fn find_offset<S: Simd, V: SimdInt<S>>(
    s: S,
    column: &[V::Element],
    key: V::Element,
) -> Option<usize> {
    let Some((blocks, tail)) = fairytile::overlapping_tail(column, V::LEN) else {
        // Own a real MAX before any identical pad lanes.
        let slot = column.partition_point(|&value| value < key);
        return (column.get(slot) == Some(&key)).then_some(slot);
    };
    let key = V::splat(s, key);
    // A short column fits in one bitmask. Merge an overlapping tail at
    // its actual offset so repeated lanes still denote the same slot.
    if column.len() <= 64 {
        let mut mask = 0;
        for (i, block) in blocks.chunks_exact(V::LEN).enumerate() {
            mask |= V::from_slice(s, block).simd_eq(key).to_bitmask() << (i * V::LEN);
        }
        if let Some(tail) = tail {
            mask |= V::from_slice(s, tail).simd_eq(key).to_bitmask() << (column.len() - V::LEN);
        }
        return (mask != 0).then(|| mask.trailing_zeros() as usize);
    }
    for (index, block) in blocks.chunks_exact(V::LEN).enumerate() {
        let mask = V::from_slice(s, block).simd_eq(key).to_bitmask();
        if mask != 0 {
            return Some(index * V::LEN + mask.trailing_zeros() as usize);
        }
    }
    let mask = V::from_slice(s, tail?).simd_eq(key).to_bitmask();
    (mask != 0).then(|| column.len() - V::LEN + mask.trailing_zeros() as usize)
}

#[inline(always)]
pub(in crate::btree) fn leaf_locate<K: TreeKey, V: TreeValue, S: Simd>(
    s: S,
    leaf: &Leaf,
    key: u64,
) -> Result<usize, usize> {
    let (slot, equal) = rank_and_probe::<K, V, _, true>(s, leaf, key, false);
    if equal { Ok(slot) } else { Err(slot) }
}

#[inline(always)]
pub(in crate::btree) fn leaf_bound<K: TreeKey, V: TreeValue, S>(
    s: S,
    leaf: &Leaf,
    key: u64,
    upper: bool,
) -> usize
where
    S: Simd,
{
    let capacity = Mode::Offset16.capacity::<K, V>();
    // With 32 halfwords per line, both set and map bounds can count
    // aligned masks. The 16-lane path handles exact three-row columns.
    if !upper
        && ((capacity == 48 && S::u16s::LEN == 16)
            || (S::u16s::LEN == 32 && (capacity == 48 || size_of::<V>() == 0)))
        && leaf.allocation_mode() == Mode::Offset16
    {
        let Some(delta) = key.checked_sub(leaf.first_key()) else {
            return 0;
        };
        let Ok(delta) = u16::try_from(delta) else {
            return leaf.len();
        };
        if S::u16s::LEN == 32 {
            return rank_halfword_lines(s, leaf, capacity, delta);
        }
        // The 48-key column fills three whole 16-lane vectors.
        let keys = leaf.search_payload::<u16>();
        let needle = S::u16s::splat(s, delta);
        let mask = |p: usize| {
            S::u16s::from_slice(s, &keys[p..p + 16])
                .simd_lt(needle)
                .to_bitmask()
        };
        return (mask(0) | (mask(16) << 16) | (mask(32) << 32)).count_ones() as usize;
    }
    rank_and_probe::<K, V, S, false>(s, leaf, key, upper).0
}

#[inline(always)]
fn rank_and_probe<K: TreeKey, V: TreeValue, S: Simd, const LOCATE: bool>(
    s: S,
    leaf: &Leaf,
    key: u64,
    upper: bool,
) -> (usize, bool) {
    // One comparison against the leaf bias establishes that the
    // inclusive threshold can be formed without underflow.
    let bias = leaf.bias();
    if if upper { key < bias } else { key <= bias } {
        return (0, LOCATE && leaf.len() != 0 && key == leaf.first_key());
    }
    let offset = key - bias - u64::from(!upper);
    macro_rules! typed {
        ($mode:ident, $word:ty, $vec:ty) => {{
            if offset >= <$word>::MAX as u64 {
                return (leaf.len(), false);
            }
            let payload = leaf.search_payload::<$word>();
            let threshold = offset as $word;
            let slot =
                rank_padded::<_, $vec>(s, payload, Mode::$mode.capacity::<K, V>(), threshold);
            (
                slot,
                LOCATE && slot < leaf.len() && payload[slot] == threshold + 1,
            )
        }};
    }
    match leaf.allocation_mode() {
        Mode::Offset8 => typed!(Offset8, u8, S::u8s),
        Mode::Offset16 if Mode::Offset16.capacity::<K, V>() == 48 => {
            if offset >= u16::MAX as u64 {
                return (leaf.len(), false);
            }
            let payload = leaf.search_payload::<u16>();
            let threshold = offset as u16;
            let slot = match s.level() {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                fearless_simd::Level::Avx512(token) => {
                    if LOCATE {
                        rank_halfword_lines(s, leaf, 48, threshold + 1)
                    } else {
                        rank_exact_48_halfwords(token, payload, threshold)
                    }
                }
                _ => rank_48_halfwords(s, payload, threshold),
            };
            (
                slot,
                LOCATE && slot < leaf.len() && payload[slot] == threshold + 1,
            )
        }
        Mode::Offset16 => typed!(Offset16, u16, S::u16s),
        Mode::Offset32 | Mode::Raw32 => typed!(Offset32, u32, S::u32s),
        Mode::Raw64 => typed!(Raw64, u64, S::u64s),
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn rank_exact_48_halfwords(s: fearless_simd::Avx512, payload: &[u16], key: u16) -> usize {
    use fearless_simd::{u16x16, u16x32};
    s.vectorize(
        #[inline(always)]
        || {
            let (head, tail) = payload
                .first_chunk::<48>()
                .expect("48 packed offsets")
                .split_at(32);
            let a = u16x32::from_slice(s, head)
                .simd_le(u16x32::splat(s, key))
                .to_bitmask();
            let b = u16x16::from_slice(s, tail)
                .simd_le(u16x16::splat(s, key))
                .to_bitmask();
            (a.count_ones() + b.count_ones()) as usize
        },
    )
}

// The first 32-lane load includes the header; the last can include
// values or trailing padding. Only the key lanes contribute to the rank.
#[inline(always)]
fn rank_halfword_lines<S: Simd>(s: S, leaf: &Leaf, capacity: usize, delta: u16) -> usize {
    use zerocopy::IntoBytes;
    const SKIP: usize = core::mem::offset_of!(Leaf, packed) / 2;
    const ROW: usize = 32;
    let needle = S::u16s::splat(s, delta);
    let mask = |i: usize| {
        S::u8s::from_slice(s, &leaf.as_bytes()[64 * i..64 * i + 64])
            .bitcast::<S::u16s>()
            .simd_lt(needle)
            .to_bitmask()
    };
    if capacity == 48 {
        // The 48 halfwords occupy one contiguous span in the two masks.
        const KEYS: u64 = ((1 << 48) - 1) << SKIP;
        let both = mask(0) | (mask(1) << ROW);
        return (both & KEYS).count_ones() as usize;
    }
    // The final key of the first half selects four consecutive lines.
    const MID: usize = 4 * ROW - SKIP;
    let half = usize::from(leaf.search_payload::<u16>()[MID - 1] < delta);
    let row = 4 * half;
    let lo = (mask(row) | (mask(row + 1) << ROW)) >> ((1 - half) * SKIP);
    let hi = (mask(row + 2) | (mask(row + 3) << ROW))
        & (u64::MAX >> (half * (8 * ROW - SKIP - capacity)));
    half * MID + (lo.count_ones() + hi.count_ones()) as usize
}

#[inline(always)]
fn rank_48_halfwords<S: Simd>(s: S, payload: &[u16], offset: u16) -> usize {
    if !48usize.is_multiple_of(S::u16s::LEN) {
        return rank_padded::<_, S::u16s>(s, payload, 48, offset);
    }
    count_le(&payload[..48], S::u16s::splat(s, offset))
}

// For short columns of whole vectors, count all-ones masks in the lanes
// instead of extracting a bitmask per row. At most 64 matches in total,
// so summing the byte view is exact on either endian.
#[inline(always)]
pub(in crate::btree) fn count_le<S: Simd, V: SimdInt<S>>(words: &[V::Element], key: V) -> usize {
    let s = key.token();
    let mut counts = V::Mask::splat(s, false).to_vector();
    for row in words.chunks_exact(V::LEN) {
        counts -= V::from_slice(s, row).simd_le(key).to_vector();
    }
    counts.to_bytes().reduce_sum() as usize
}

// The key slots after len are padded with the unsigned maximum. The caller
// excludes that threshold, so the kernel can scan a static capacity and
// simply ignore bytes beyond the key column.
#[inline(always)]
fn rank_padded<S: Simd, V: SimdInt<S>>(
    s: S,
    payload: &[V::Element],
    capacity: usize,
    offset: V::Element,
) -> usize
where
    V::Element: Ord,
{
    let window = capacity.min(4 * V::LEN);
    let mut start = 0;
    // Test fixed fences independently. Only the last window may overlap.
    for edge in (window..capacity).step_by(window) {
        let next = edge.min(capacity - window);
        if payload[next - 1] <= offset {
            start = next;
        }
    }
    let capacity = window;
    let payload = &payload[start..];
    let threshold = V::splat(s, offset);
    let remainder = capacity % V::LEN;
    let covered = capacity - remainder;
    if S::u8s::LEN == 16 && remainder == 0 {
        return start + count_le(&payload[..covered], threshold);
    }
    let mut total = 0;
    if V::LEN == 32 && core::mem::size_of::<V::Element>() == 2 {
        // Pair two 32-bit masks; their lanes are independent and disjoint.
        let pairs = payload[..covered].chunks_exact(2 * V::LEN);
        let rest = pairs.remainder();
        for pair in pairs {
            let a = V::from_slice(s, &pair[..V::LEN])
                .simd_le(threshold)
                .to_bitmask();
            let b = V::from_slice(s, &pair[V::LEN..])
                .simd_le(threshold)
                .to_bitmask();
            total += (a | (b << 32)).count_ones();
        }
        if !rest.is_empty() {
            total += V::from_slice(s, rest)
                .simd_le(threshold)
                .to_bitmask()
                .count_ones();
        }
    } else {
        for block in payload[..covered].chunks_exact(V::LEN) {
            total += V::from_slice(s, block)
                .simd_le(threshold)
                .to_bitmask()
                .count_ones();
        }
    }
    if remainder != 0 {
        let tail = if let Some(block) = payload.get(covered..covered + V::LEN) {
            let matched = V::from_slice(s, block).simd_le(threshold).to_bitmask();
            matched & (u64::MAX >> (64 - remainder))
        } else {
            let block = &payload[capacity - V::LEN..capacity];
            let matched = V::from_slice(s, block).simd_le(threshold).to_bitmask();
            matched >> (V::LEN - remainder)
        };
        total += tail.count_ones();
    }
    start + total as usize
}
