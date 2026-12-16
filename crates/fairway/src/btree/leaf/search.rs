//! SIMD membership and bounds within a single packed leaf.
use crate::btree::{Leaf, TreeKey, TreeValue, leaf::Mode};
use fearless_simd::prelude::*;

#[inline(always)]
pub(in crate::btree) fn find_value<K: TreeKey, V: TreeValue, S: Simd>(
    s: S,
    leaf: &Leaf,
    key: u64,
) -> Option<&V> {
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
            Some(leaf.value_ref_in_mode::<K, V>(Mode::$mode, slot))
        }};
    }
    match leaf.allocation_mode() {
        Mode::Offset8 => find_in!(Offset8, u8, S::u8s, delta),
        Mode::Offset16 => find_in!(Offset16, u16, S::u16s, delta),
        Mode::Offset32 => find_in!(Offset32, u32, S::u32s, delta),
        Mode::Raw32 => find_in!(Raw32, u32, S::u32s, key),
        Mode::Raw64 => find_in!(Raw64, u64, S::u64s, key),
    }
}

#[inline(always)]
fn has_offset<S: Simd, V: SimdInt<S>>(s: S, column: &[V::Element], key: V::Element) -> bool {
    // Use the middle fence of a long, sorted column to discard half of
    // its vectors. Overlap the two windows so their lengths are identical.
    let span = column.len().div_ceil(2 * V::LEN) * V::LEN;
    let column = if span >= 4 * V::LEN {
        let pivot = column.len() - span;
        let start = usize::from(key >= column[pivot]) * pivot;
        &column[start..start + span]
    } else {
        column
    };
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
fn find_offset<S: Simd, V: SimdInt<S>>(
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
        Mode::Offset16 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if !LOCATE
                && let fearless_simd::Level::Avx512(token) = s.level()
                && Mode::Offset16.capacity::<K, V>() == 48
            {
                if offset >= u16::MAX as u64 {
                    return (leaf.len(), false);
                }
                let slot =
                    rank_exact_48_halfwords(token, leaf.search_payload::<u16>(), offset as u16);
                return (slot, false);
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if LOCATE
                && let fearless_simd::Level::Avx512(token) = s.level()
                && Mode::Offset16.capacity::<K, V>() == 48
            {
                if offset >= u16::MAX as u64 {
                    return (leaf.len(), false);
                }
                let threshold = offset as u16;
                let slot = rank_aligned_48_halfwords(token, leaf, threshold);
                let payload = leaf.search_payload::<u16>();
                return (
                    slot,
                    LOCATE && slot < leaf.len() && payload[slot] == threshold + 1,
                );
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if matches!(s.level(), fearless_simd::Level::Avx2(_))
                && Mode::Offset16.capacity::<K, V>() == 48
            {
                if offset >= u16::MAX as u64 {
                    return (leaf.len(), false);
                }
                let payload = leaf.search_payload::<u16>();
                let threshold = offset as u16;
                let slot = rank_48_halfwords(s, payload, threshold);
                return (
                    slot,
                    LOCATE && slot < leaf.len() && payload[slot] == threshold + 1,
                );
            }
            typed!(Offset16, u16, S::u16s)
        }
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn rank_aligned_48_halfwords(s: fearless_simd::Avx512, leaf: &Leaf, offset: u16) -> usize {
    use fearless_simd::{u8x64, u16x32};
    use zerocopy::IntoBytes;

    const HEAD_SKIP: usize = core::mem::offset_of!(Leaf, packed) / 2;
    const ROW: usize = 32;
    const TAIL_KEYS: usize = 48 - (ROW - HEAD_SKIP);
    s.vectorize(
        #[inline(always)]
        || {
            let (head, rest) = leaf.as_bytes().split_at(64);
            let threshold = u16x32::splat(s, offset);
            let rank = |line| {
                u8x64::from_slice(s, line)
                    .bitcast::<u16x32<_>>()
                    .simd_le(threshold)
                    .to_bitmask()
            };
            // Drop the header in line one and any value bytes in line two.
            // The logical rank still counts the same 48 packed halfwords.
            let head = rank(head) >> HEAD_SKIP;
            let tail = rank(&rest[..64]) & ((1u64 << TAIL_KEYS) - 1);
            (head | (tail << (ROW - HEAD_SKIP))).count_ones() as usize
        },
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn rank_48_halfwords<S: Simd>(s: S, payload: &[u16], offset: u16) -> usize {
    let threshold = S::u16s::splat(s, offset);
    let [a, b, c]: &[[u16; 16]; 3] = payload
        .first_chunk::<48>()
        .expect("48 packed halfwords")
        .as_chunks::<16>()
        .0
        .try_into()
        .expect("three halfword rows");
    let matches = |row: &[u16; 16]| S::u16s::from_slice(s, row).simd_le(threshold).to_vector();
    // The AVX2 callers are already in a feature scope. Each positive
    // halfword has a zero high byte and the total is at most 48.
    let counts = S::i16s::splat(s, 0) - (matches(a) + matches(b) + matches(c));
    counts.bitcast::<S::u8s>().reduce_sum() as usize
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
