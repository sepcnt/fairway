//! Interleaved two-lane records. All comparisons, layout changes and
//! compaction decisions operate on complete records, never one lane alone.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use fairway_simd::Partition;
use fairytile::{CompressWindow, network::NetworkLanes};
use fearless_simd::prelude::*;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
use fearless_simd::u64x2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::{Avx2, Avx512, u64x4, u64x8};

use super::{
    K64V64, Order,
    vqsort::pivot::{State, draw_samples},
    vqsort::{self, Settled, Split},
};

pub(super) trait Record: Copy {
    fn word(self) -> u128;
    fn from_word(word: u128) -> Self;

    #[inline(always)]
    fn load<S: Simd, V: SimdInt<S, Element = u64>>(s: S, src: &[Self]) -> V {
        V::from_fn(s, |lane| {
            let word = src[lane / 2].word();
            (word >> ((lane & 1) * 64)) as u64
        })
    }

    #[inline(always)]
    fn store<S: Simd, V: SimdInt<S, Element = u64>>(v: V, dst: &mut [Self]) {
        for (slot, pair) in dst.iter_mut().zip(v.as_slice().as_chunks::<2>().0) {
            *slot = Self::from_word(join(pair[0], pair[1]));
        }
    }
}

impl Record for u128 {
    #[inline(always)]
    fn word(self) -> u128 {
        self
    }
    #[inline(always)]
    fn from_word(word: u128) -> Self {
        word
    }

    #[cfg(target_endian = "little")]
    #[inline(always)]
    fn load<S: Simd, V: SimdInt<S, Element = u64>>(s: S, src: &[Self]) -> V {
        V::from_slice(s, bytemuck::cast_slice(src))
    }

    #[cfg(target_endian = "little")]
    #[inline(always)]
    fn store<S: Simd, V: SimdInt<S, Element = u64>>(v: V, dst: &mut [Self]) {
        v.store_slice(bytemuck::cast_slice_mut(dst));
    }
}

#[cfg(not(target_endian = "little"))]
impl Record for K64V64 {
    #[inline(always)]
    fn word(self) -> u128 {
        join(self.value, self.key)
    }

    #[inline(always)]
    fn from_word(word: u128) -> Self {
        Self {
            value: word as u64,
            key: (word >> 64) as u64,
        }
    }
}

#[inline(always)]
const fn join(lo: u64, hi: u64) -> u128 {
    ((hi as u128) << 64) | lo as u128
}

#[cfg(target_endian = "little")]
pub(super) fn sort_shared_prefix(keys: &mut [u128], sort: impl FnOnce(&mut [i64]) -> bool) -> bool {
    if keys.len() <= 16 {
        return false;
    }
    fairytile::select_simd!(
        s,
        avx512 => { let _ = s; false },
        avx2 => keys.len() > 32 && compact(s, keys, sort),
        portable => compact(s, keys, sort),
        scalar => false,
    )
}

#[cfg(target_endian = "little")]
#[inline(always)]
fn compact<S: Simd>(s: S, keys: &mut [u128], sort: impl FnOnce(&mut [i64]) -> bool) -> bool {
    use fearless_simd::u32x8;

    // Four records are sixteen alternating low/high dwords. Keep only
    // the low dwords if the other eight repeat the same two prefixes.
    // A sign flip maps each unsigned packed rank to signed lane order.
    let words: &mut [u32] = bytemuck::cast_slice_mut(keys);
    // Take the prefix from the far end so a differing tail is detected
    // before the first block is overwritten.
    let tail = &words[words.len() - 4..];
    let prefix = u32x8::from_fn(s, |i| tail[1 + 2 * (i & 1)]);
    let bias = u32x8::from_fn(s, |i| ((i & 1) as u32) << 31);
    vqsort::sort_shared_prefix_words(s, words, prefix, bias, |words| {
        sort(bytemuck::cast_slice_mut(words))
    })
}

pub(super) fn order_key_value128<const SELECT: bool>(
    keys: &mut [K64V64],
    order: Order,
    rank: usize,
) -> bool {
    #[cfg(target_endian = "little")]
    let keys = {
        use zerocopy::{FromBytes, IntoBytes};
        // Borrow the packed view once, before entering the record driver.
        <[u128]>::mut_from_bytes(keys.as_mut_bytes()).expect("fixed 16-byte key/value layout")
    };
    #[cfg(target_endian = "little")]
    if !SELECT
        && sort_shared_prefix(keys, |words| {
            super::traits::lane64::vector_order::<32, false>(words, order, 0)
        })
    {
        return true;
    }
    order_key128::<_, true, SELECT>(keys, order, rank)
}

pub(super) fn order_key128<R: Record, const KEY_ONLY: bool, const SELECT: bool>(
    keys: &mut [R],
    order: Order,
    rank: usize,
) -> bool {
    if keys.len() < 2 {
        return true;
    }
    fairytile::select_simd!(
        s,
        avx512 => {
            if keys.len() <= 16 {
                short_enter(s, keys, order);
            } else {
                enter::<_, u64x8<_>, _, 16, KEY_ONLY, SELECT>(s, keys, order, rank, pack_wide);
            }
            true
        },
        avx2 => {
            if keys.len() <= 16 {
                short_enter(s, keys, order);
            } else {
                enter::<_, u64x4<_>, _, 8, KEY_ONLY, SELECT>(s, keys, order, rank, pack_two_records);
            }
            true
        },
        portable => {
            enter::<_, u64x2<_>, _, 4, KEY_ONLY, SELECT>(s, keys, order, rank, |v, m| v.partition(m));
            true
        },
        scalar => {
            let _ = (order, rank);
            false
        },
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn pack_wide(
    v: u64x8<Avx512>,
    mask: <u64x8<Avx512> as SimdBase<Avx512>>::Mask,
) -> (u64x8<Avx512>, usize) {
    let (packed, count) =
        fairway_simd::x86::partition_u128x4_by_odd_lanes(v.token(), v.cast_signed(), mask);
    (packed.cast_unsigned(), count * 2)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn pack_two_records(
    value: u64x4<Avx2>,
    mask: <u64x4<Avx2> as SimdBase<Avx2>>::Mask,
) -> (u64x4<Avx2>, usize) {
    let (packed, count) =
        fairway_simd::x86::partition_u128x2_by_odd_lanes(value.token(), value.cast_signed(), mask);
    (packed.cast_unsigned(), count * 2)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn short_enter<S: Simd, R: Record>(s: S, keys: &mut [R], order: Order) {
    // Match Highway's capped base-case tiles: one record per row
    // through eight keys, two records per row through sixteen.
    if let Ok(pair) = <&mut [R; 2]>::try_from(&mut *keys) {
        s.vectorize(
            #[inline(always)]
            || {
                crate::sort::order::with_order!(order, DESC => {
                    compare_two::<S, R, DESC>(s, pair)
                })
            },
        );
        return;
    }
    s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                short_base_case::<S, R, DESC>(s, keys)
            })
        },
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn compare_two<S: Simd, R: Record, const DESC: bool>(s: S, [left, right]: &mut [R; 2]) {
    let a = R::load::<S, u64x2<S>>(s, core::slice::from_ref(left));
    let b = R::load::<S, u64x2<S>>(s, core::slice::from_ref(right));
    let (a, b) = exchange::<S, u64x2<S>, DESC, false>(a, b);
    R::store::<S, u64x2<S>>(a, core::slice::from_mut(left));
    R::store::<S, u64x2<S>>(b, core::slice::from_mut(right));
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn short_base_case<S: Simd, R: Record, const DESC: bool>(s: S, keys: &mut [R]) {
    if keys.len() <= 4 {
        tile::<S, u64x2<S>, R, 4, DESC>(s, keys);
    } else if keys.len() <= 8 {
        tile::<S, u64x2<S>, R, 8, DESC>(s, keys);
    } else {
        tile::<S, u64x4<S>, R, 8, DESC>(s, keys);
    }
}

fn enter<
    S: Simd,
    V: SimdInt<S, Element = u64>,
    R: Record,
    const BLOCK: usize,
    const KEY_ONLY: bool,
    const SELECT: bool,
>(
    s: S,
    keys: &mut [R],
    order: Order,
    rank: usize,
    pack: impl Fn(V, V::Mask) -> (V, usize),
) {
    s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                recurse_lanes::<S, V, R, BLOCK, KEY_ONLY, SELECT, DESC>(s, keys, rank, pack)
            })
        },
    );
}

#[inline(always)]
fn broadcast<S: Simd, V: SimdInt<S, Element = u64>>(s: S, word: u128) -> V {
    V::from_fn(s, |lane| (word >> ((lane & 1) * 64)) as u64)
}

// Both lanes of every record share a predicate. The even bits index
// records; the odd bits are copies, so stable compaction cannot split one.
#[inline(always)]
fn before<
    S: Simd,
    V: SimdInt<S, Element = u64>,
    const KEY_ONLY: bool,
    const DESC: bool,
    const TILE: bool,
>(
    a: V,
    b: V,
) -> V::Mask {
    // One complete record fits a 128-bit vector. Compare it once, then
    // use the same decision for both halves of the exchange.
    if V::LEN == 2 && S::u64s::LEN == 2 {
        let rank = |x: V| {
            if KEY_ONLY {
                u128::from(x[1])
            } else {
                join(x[0], x[1])
            }
        };
        let take_a = if DESC {
            rank(a) > rank(b)
        } else {
            rank(a) < rank(b)
        };
        return V::Mask::from_bitmask(a.token(), if take_a { 3 } else { 0 });
    }
    let (a, b) = if DESC { (b, a) } else { (a, b) };
    let strict = if TILE && signed_tile::<S, V>() {
        a.cast_signed().simd_lt(b.cast_signed())
    } else {
        a.simd_lt(b)
    };
    if V::LEN == 8 {
        // Form the lexicographic result in the odd bits before
        // broadcasting it to both qwords of each record.
        let strict = strict.to_bitmask();
        let high = if KEY_ONLY {
            strict
        } else {
            strict | (a.simd_eq(b).to_bitmask() & (strict << 1))
        } & 0xaa;
        return V::Mask::from_bitmask(a.token(), high | (high >> 1));
    }
    let strict_lanes = strict.to_vector();
    let high_decisions = if KEY_ONLY {
        strict_lanes
    } else {
        let low = repeat_lane::<S, _, false>(strict);
        strict_lanes | (a.simd_eq(b).to_vector() & low)
    };
    let repeated = <V::Mask as SimdMask<S>>::Ints::from_fn(a.token(), |i| high_decisions[i | 1]);
    V::Mask::from_vector(repeated)
}

// The x86 record packers read only the high decision lane of each
// record. Avoid broadcasting each comparison before passing its mask.
#[inline(always)]
fn partition_left<S: Simd, V: SimdInt<S, Element = u64>, const KEY_ONLY: bool, const DESC: bool>(
    pivot: V,
    values: V,
) -> V::Mask {
    if V::LEN <= 2 {
        return !before::<S, V, KEY_ONLY, DESC, false>(pivot, values);
    }
    let strict = if DESC {
        pivot.simd_gt(values)
    } else {
        pivot.simd_lt(values)
    };
    if KEY_ONLY {
        !strict
    } else if V::LEN == 8 {
        let bits = strict.to_bitmask();
        let equal = pivot.simd_eq(values).to_bitmask();
        !V::Mask::from_bitmask(pivot.token(), bits | (equal & (bits << 1)))
    } else {
        let low = repeat_lane::<S, _, false>(strict);
        let high = strict.to_vector() | (pivot.simd_eq(values).to_vector() & low);
        !V::Mask::from_vector(high)
    }
}

#[inline(always)]
fn repeat_lane<S: Simd, M: SimdMask<S>, const HIGH: bool>(mask: M) -> M::Ints {
    let lanes = mask.to_vector();
    M::Ints::from_fn(mask.token(), |i| lanes[(i & !1) | usize::from(HIGH)])
}

#[inline(always)]
fn exchange<S: Simd, V: SimdInt<S, Element = u64>, const DESC: bool, const TILE: bool>(
    a: V,
    b: V,
) -> (V, V) {
    let earlier = before::<S, V, false, DESC, TILE>(a, b);
    (earlier.select(a, b), earlier.select(b, a))
}

// Expose the production whole-record leaf without sampling or partitioning.
pub(super) fn network_only(keys: &mut [u128], order: Order) -> bool {
    if keys.len() < 2 {
        return true;
    }
    fairytile::select_simd!(
        s,
        avx512 => network_only_with::<_, u64x8<_>>(s, keys, order),
        avx2 => network_only_with::<_, u64x4<_>>(s, keys, order),
        portable => network_only_with::<_, u64x2<_>>(s, keys, order),
        scalar => { let _ = (keys, order); false },
    )
}

fn network_only_with<S: Simd, V: SimdInt<S, Element = u64>>(
    s: S,
    keys: &mut [u128],
    order: Order,
) -> bool {
    if keys.len() > 16 * (V::LEN / 2) {
        return false;
    }
    crate::sort::order::with_order!(order, DESC => {
        base_case::<S, V, u128, DESC>(s, keys);
    });
    true
}

#[inline(never)]
fn base_case<S: Simd, V: SimdInt<S, Element = u64>, R: Record, const DESC: bool>(
    s: S,
    keys: &mut [R],
) {
    // Sort and select use the same whole-record leaf. Keep one network
    // per shape and direction, crossing the feature boundary with a slice.
    s.vectorize(
        #[inline(always)]
        || base_case_rows::<S, V, R, DESC>(s, keys),
    );
}

#[inline(always)]
fn base_case_rows<S: Simd, V: SimdInt<S, Element = u64>, R: Record, const DESC: bool>(
    s: S,
    keys: &mut [R],
) {
    match keys.len().div_ceil(V::LEN / 2).next_power_of_two() {
        1 => tile::<S, V, R, 1, DESC>(s, keys),
        2 => tile::<S, V, R, 2, DESC>(s, keys),
        4 => tile::<S, V, R, 4, DESC>(s, keys),
        8 => tile::<S, V, R, 8, DESC>(s, keys),
        _ => tile::<S, V, R, 16, DESC>(s, keys),
    }
}

#[inline(always)]
fn signed_tile<S: Simd, V: SimdInt<S, Element = u64>>() -> bool {
    V::LEN == 4 && S::u64s::LEN == 4
}

#[inline(always)]
fn tile<S: Simd, V: SimdInt<S, Element = u64>, R: Record, const ROWS: usize, const DESC: bool>(
    s: S,
    keys: &mut [R],
) {
    // Bias both qwords once on load and undo it on store. The two-record
    // network can then compare signed lanes at every exchange.
    let flip = |row: V| {
        if signed_tile::<S, V>() {
            row ^ V::splat(s, 1 << 63)
        } else {
            row
        }
    };
    let padding = if DESC { 0 } else { u128::MAX };
    macro_rules! memory {
        (load, $words:expr) => {
            flip(R::load::<S, V>(s, $words))
        };
        (store, $row:expr, $words:expr) => {
            R::store::<S, V>(flip($row), $words)
        };
        (load_n, $prefix:expr) => {
            flip(V::from_fn(s, |lane| {
                let word = $prefix.get(lane / 2).map_or(padding, |key| key.word());
                (word >> ((lane & 1) * 64)) as u64
            }))
        };
        (store_n, $row:expr, $prefix:expr) => {
            for (value, lanes) in $prefix
                .iter_mut()
                .zip(flip($row).as_slice().as_chunks::<2>().0)
            {
                *value = R::from_word(join(lanes[0], lanes[1]));
            }
        };
        (pad) => {
            flip(broadcast::<S, V>(s, padding))
        };
    }
    fairytile::base_case_networks!(
        match (V::LEN / 2, ROWS),
        max_lanes = 4, max_rows = 16,
        ops = Key128Lanes<S, DESC>, keys = keys, memory = memory!,
    );
}

// A debug build otherwise reserves one stack slot per temporary in
// every unrolled exchange. Only inline the primitives in release.
struct Key128Lanes<S, const DESC: bool>(core::marker::PhantomData<S>);
impl<S: Simd, V: SimdInt<S, Element = u64>, const DESC: bool> NetworkLanes<V>
    for Key128Lanes<S, DESC>
{
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn sort2(a: V, b: V) -> (V, V) {
        exchange::<S, V, DESC, true>(a, b)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn reverse_keys<const XOR: usize>(row: V) -> V {
        mirror::<S, V, XOR>(row)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn sort_pairs_reverse<const XOR: usize>(row: V) -> V {
        lane_pair::<S, V, XOR, DESC>(row)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn sort_pairs_distance<const D: usize>(row: V) -> V {
        lane_pair::<S, V, D, DESC>(row)
    }
}
#[inline(always)]
fn record_layout<S: Simd, V: SimdInt<S, Element = u64>, const RECORD_XOR: usize>()
-> (fairytile::LaneXor, u64) {
    let compiled = const {
        match fairytile::LaneXor::try_new(V::LEN / 2, RECORD_XOR) {
            Some(records) => {
                let lanes = records.lift_records(2);
                Some((lanes, lanes.pair_lower_mask()))
            }
            None => None,
        }
    };
    // Unsupported widths only occur in the unselected generic branch.
    compiled.expect("record merge is selected only for supporting widths")
}

#[inline(always)]
fn mirror<S: Simd, V: SimdInt<S, Element = u64>, const RECORD_XOR: usize>(row: V) -> V {
    record_layout::<S, V, RECORD_XOR>()
        .0
        .materialize(row, |value, distance| {
            V::from_fn(value.token(), |lane| value[lane ^ distance])
        })
}

#[inline(always)]
fn lane_pair<S: Simd, V: SimdInt<S, Element = u64>, const RECORD_XOR: usize, const DESC: bool>(
    row: V,
) -> V {
    let mirrored = mirror::<S, V, RECORD_XOR>(row);
    let (earlier, later) = exchange::<S, V, DESC, true>(row, mirrored);
    let lower = record_layout::<S, V, RECORD_XOR>().1;
    V::Mask::from_bitmask(row.token(), lower).select(earlier, later)
}

#[inline(always)]
fn median<S: Simd, V: SimdInt<S, Element = u64>, const DESC: bool>(a: V, b: V, c: V) -> V {
    // Highway's independent min/max chains avoid a serial compare-exchange
    // chain. XOR discards the two extrema without disturbing either qword.
    let (first, last) = exchange::<S, V, DESC, false>(a, b);
    let min = exchange::<S, V, DESC, false>(first, c).0;
    let max = exchange::<S, V, DESC, false>(last, c).1;
    a ^ b ^ c ^ min ^ max
}

#[inline(always)]
fn all_equal<S: Simd, V: SimdInt<S, Element = u64>, R: Record, const KEY_ONLY: bool>(
    s: S,
    keys: &[R],
    word: u128,
) -> bool {
    let width = V::LEN / 2;
    let expected = broadcast::<S, V>(s, word);
    let relevant = if KEY_ONLY {
        0xaaaa_aaaa_aaaa_aaaau64
    } else {
        u64::MAX
    };
    let mut complete = keys.chunks_exact(width);
    for row in &mut complete {
        if R::load::<S, V>(s, row).simd_ne(expected).to_bitmask() & relevant != 0 {
            return false;
        }
    }
    let rank = |record: u128| if KEY_ONLY { record >> 64 } else { record };
    complete
        .remainder()
        .iter()
        .all(|key| rank(key.word()) == rank(word))
}

#[inline(always)]
fn pivot<
    S: Simd,
    V: SimdInt<S, Element = u64>,
    R: Record,
    const KEY_ONLY: bool,
    const DESC: bool,
>(
    s: S,
    keys: &[R],
    random: &mut State,
) -> Option<u128> {
    // For a few leaf tiles one draw is enough to sample all three
    // thirds. Avoid sorting a second, eight-record network for the pivot.
    if V::LEN == 4 && keys.len() < 128 {
        let step = keys.len() / 3;
        let start = ((random.next() as u32 as u64 * step as u64) >> 32) as usize;
        let a = keys[start].word();
        let b = keys[start + step].word();
        let c = keys[start + 2 * step].word();
        let mid = a.min(b).max(c.min(a.max(b)));
        let tied = if KEY_ONLY {
            ((a ^ b) | (a ^ c)) >> 64 == 0
        } else {
            a == b && b == c
        };
        return (!tied || !all_equal::<S, V, R, KEY_ONLY>(s, keys, mid)).then_some(mid);
    }
    const CHUNK: usize = 4;
    let width = V::LEN / 2;
    let gap = ((keys.as_ptr() as usize) / size_of::<R>()) & (CHUNK - 1);
    // Alignment applies only to drawing complete cache-line samples.
    // The equal-key proof must cover the whole original range.
    let aligned = &keys[(CHUNK - gap) & (CHUNK - 1)..];
    let offsets = draw_samples::<CHUNK>(aligned.len() / CHUNK, random);
    let mut samples = [R::from_word(0); 2 * CHUNK];
    for (dst, group) in samples
        .as_chunks_mut::<CHUNK>()
        .0
        .iter_mut()
        .zip(offsets.as_chunks::<3>().0)
    {
        for offset in (0..CHUNK).step_by(width) {
            let a = R::load::<S, V>(s, &aligned[group[0] + offset..][..width]);
            let b = R::load::<S, V>(s, &aligned[group[1] + offset..][..width]);
            let c = R::load::<S, V>(s, &aligned[group[2] + offset..][..width]);
            R::store::<S, V>(median::<S, V, DESC>(a, b, c), &mut dst[offset..][..width]);
        }
    }
    let rank = |x: u128| if KEY_ONLY { x >> 64 } else { x };
    let first = samples[0].word();
    if samples[1..]
        .iter()
        .all(|sample| rank(sample.word()) == rank(first))
    {
        // As in Highway, an all-equal sample only triggers a check; it
        // cannot establish equality of the range or replace a payload.
        return (!all_equal::<S, V, R, KEY_ONLY>(s, keys, first)).then_some(first);
    }
    // Keep the fixed sample on its existing width-specialized path.
    if V::LEN == 8 {
        base_case::<S, V, R, DESC>(s, &mut samples);
    } else {
        base_case_rows::<S, V, R, DESC>(s, &mut samples);
    }
    let middle = samples[CHUNK].word();
    let prior = samples[..CHUNK]
        .iter()
        .rposition(|x| rank(x.word()) != rank(middle));
    let next = samples[CHUNK + 1..]
        .iter()
        .position(|x| rank(x.word()) != rank(middle));
    Some(match (prior, next) {
        (None, _) => samples[0].word(),
        (Some(p), Some(n)) if n + 1 < CHUNK - p => middle,
        (Some(p), _) => samples[p].word(),
    })
}

#[inline(always)]
fn recurse_lanes<
    S: Simd,
    V: SimdInt<S, Element = u64>,
    R: Record,
    const BLOCK: usize,
    const KEY_ONLY: bool,
    const SELECT: bool,
    const DESC: bool,
>(
    s: S,
    keys: &mut [R],
    rank: usize,
    pack: impl Fn(V, V::Mask) -> (V, usize),
) {
    vqsort::recurse(
        keys,
        SELECT.then_some(rank),
        // Keep single-record partitioning on narrow tiers, but allow
        // two records per row before paying for a pivot and another split.
        8 * V::LEN.max(4),
        #[inline(always)]
        |xs| {
            if V::LEN == 2 && xs.len() > 16 {
                base_case::<S, fearless_simd::u64x4<S>, R, DESC>(s, xs);
            } else {
                base_case::<S, V, R, DESC>(s, xs);
            }
        },
        #[inline(always)]
        |xs, random| split_range::<S, V, R, BLOCK, KEY_ONLY, DESC>(s, xs, random, &pack),
        #[inline(always)]
        |a, b| {
            let key = |word: u128| if KEY_ONLY { word >> 64 } else { word };
            let order = key(a.word()).cmp(&key(b.word()));
            if DESC { order.reverse() } else { order }
        },
    );
}

// Share split/pivot code between sort and select without passing
// SIMD records across the target-feature boundary.
#[inline(never)]
fn split_range<
    S: Simd,
    V: SimdInt<S, Element = u64>,
    R: Record,
    const BLOCK: usize,
    const KEY_ONLY: bool,
    const DESC: bool,
>(
    s: S,
    xs: &mut [R],
    random: &mut State,
    pack: &impl Fn(V, V::Mask) -> (V, usize),
) -> Option<Split> {
    s.vectorize(
        #[inline(always)]
        || {
            let chosen = pivot::<S, V, R, KEY_ONLY, DESC>(s, xs, random)?;
            let p = if KEY_ONLY {
                if DESC {
                    chosen & !(u64::MAX as u128)
                } else {
                    chosen | u64::MAX as u128
                }
            } else {
                chosen
            };
            let step = if KEY_ONLY { 1u128 << 64 } else { 1 };
            let bound = vqsort::partition_at(
                xs,
                p,
                #[inline(always)]
                |keys, pivot| partition::<S, V, R, BLOCK, KEY_ONLY, DESC>(s, keys, pivot, pack),
                #[inline(always)]
                |pivot| {
                    if DESC {
                        pivot.checked_add(step)
                    } else {
                        pivot.checked_sub(step)
                    }
                },
            )?;
            Some(Split {
                bound,
                settled: Settled::Neither,
            })
        },
    )
}

#[inline(always)]
fn partition<
    S: Simd,
    V: SimdInt<S, Element = u64>,
    R: Record,
    const BLOCK: usize,
    const KEY_ONLY: bool,
    const DESC: bool,
>(
    s: S,
    keys: &mut [R],
    pivot: u128,
    pack: &impl Fn(V, V::Mask) -> (V, usize),
) -> usize {
    let width = V::LEN / 2;
    let n = keys.len();
    let load = |source: &[R; BLOCK]| {
        core::array::from_fn::<V, 4, _>(|i| R::load::<S, V>(s, &source[i * width..][..width]))
    };
    let first = load(keys.first_chunk().unwrap());
    let last = load(keys.last_chunk().unwrap());
    let p = broadcast::<S, V>(s, pivot);
    let mut window = CompressWindow::new::<BLOCK>(n);
    while let Some((at, ahead)) = if V::LEN == 4 {
        window.next_refill_with_lookahead::<BLOCK, 3>()
    } else {
        window.next_refill_with_lookahead::<BLOCK, 0>()
    } {
        let batch = load(keys[at..].first_chunk().unwrap());
        if V::LEN == 4
            && let Some(next) = keys.get(ahead)
        {
            fearless_simd::prefetch_read(next);
        }
        let packed = |vector| pack(vector, partition_left::<S, V, KEY_ONLY, DESC>(p, vector));
        let store = |(packed, count), left: &mut [R], right: &mut [R]| {
            R::store::<S, V>(packed, left);
            R::store::<S, V>(packed, right);
            count / 2
        };
        if V::LEN == 4 {
            // Keep all four packets inside the surrounding target-feature
            // function. array::map outlined try_map and forced the AVX2
            // packer to round-trip through its stack ABI for every packet.
            let [a, b, c, d] = batch;
            let packets = [packed(a), packed(b), packed(c), packed(d)];
            window.write_block::<_, _, BLOCK>(keys, packets, width, store);
        } else {
            window.write_block::<_, _, BLOCK>(
                keys,
                batch,
                width,
                #[inline(always)]
                |vector, left, right| store(packed(vector), left, right),
            );
        }
    }

    let mut tail = [R::from_word(0); BLOCK];
    let rest = &keys[window.read_left..window.read_right];
    let count = rest.len();
    tail[..count].copy_from_slice(rest);
    let mut packets = tail[..count].chunks_exact(width);
    for packet in &mut packets {
        let vector = R::load::<S, V>(s, packet);
        let (packed, count) = pack(vector, partition_left::<S, V, KEY_ONLY, DESC>(p, vector));
        window.write_saved(keys, width, count / 2, packed, R::store::<S, V>);
    }
    for &x in packets.remainder() {
        let goes_left = if DESC {
            x.word() >= pivot
        } else {
            x.word() <= pivot
        };
        if goes_left {
            keys[window.write_left] = x;
            window.write_left += 1;
        } else {
            window.write_right -= 1;
            keys[window.write_right] = x;
        }
    }
    for vector in first.into_iter().chain(last) {
        let (packed, count) = pack(vector, partition_left::<S, V, KEY_ONLY, DESC>(p, vector));
        window.write_saved(keys, width, count / 2, packed, R::store::<S, V>);
    }
    window.write_left
}
