//! Direct halfword sort: keep the keys narrow in both the partition and the base case.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::u16x32;
use fearless_simd::{prelude::*, u16x8, u16x16};

use crate::sort::{
    Order,
    traits::{BaseCase, GenericBaseCase},
    vqsort::partition::{PartitionStore, partition},
    vqsort::recurse_lanes,
};

struct Halfwords;

impl<S: Simd, V: SimdInt<S, Element = u16>> PartitionStore<S, V> for Halfwords {
    #[inline(always)]
    fn pack(block: V, mask: V::Mask) -> (V, usize) {
        // Compress zero-fills unused lanes. Reversing the rejected group
        // puts it flush right; neither group needs to be stable.
        let packed = block.compress(mask) | block.compress(!mask).reverse();
        (packed, mask.to_bitmask().count_ones() as usize)
    }
}

pub(in crate::sort) fn sort(keys: &mut [u16], order: Order) -> bool {
    // The 16-column base case covers 256 keys, enough to stage two banks
    // even when the partition uses 32 lanes per vector.
    fairytile::select_simd!(
        s,
        avx512 => sort_with::<_, u16x32<_>, 128>(s, keys, order),
        avx2 => sort_with::<_, u16x8<_>, 32>(s, keys, order),
        portable => sort_with::<_, u16x8<_>, 32>(s, keys, order),
        scalar => false,
    )
}

fn sort_with<S: Simd, P: SimdInt<S, Element = u16>, const BLOCK: usize>(
    s: S,
    keys: &mut [u16],
    order: Order,
) -> bool {
    s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                order_bits::<S, P, BLOCK, DESC>(s, keys, None)
            })
        },
    );
    true
}

#[inline(always)]
fn order_bits<S: Simd, P: SimdInt<S, Element = u16>, const BLOCK: usize, const DESC: bool>(
    s: S,
    keys: &mut [u16],
    rank: Option<usize>,
) {
    let split = |xs: &mut [u16], pivot| partition::<S, P, Halfwords, BLOCK, DESC>(s, xs, pivot);
    if S::u16s::LEN == 8 {
        recurse_lanes::<S, u16x16<S>, Halfwords, 16, 0, DESC>(s, keys, rank, split);
    } else {
        recurse_lanes::<S, u16x16<S>, GenericBaseCase, 16, 0, DESC>(s, keys, rank, split);
    }
}

// On 128-bit targets, keep each row in one register through 128 keys.
// Widen only the last tile to avoid another partition for 129..=256.
impl<S: Simd> BaseCase<S, u16x16<S>> for Halfwords {
    #[inline(always)]
    fn sort<const DESC: bool>(s: S, keys: &mut [u16]) {
        use crate::sort::sorting_networks::base_case;
        match keys.len() {
            9..=16 => base_case::<_, u16x8<_>, 8, 2, DESC>(s, keys),
            17..=32 => base_case::<_, u16x8<_>, 8, 4, DESC>(s, keys),
            33..=64 => base_case::<_, u16x8<_>, 8, 8, DESC>(s, keys),
            65..=128 => base_case::<_, u16x8<_>, 8, 16, DESC>(s, keys),
            129.. => base_case::<_, u16x16<_>, 16, 16, DESC>(s, keys),
            _ => <GenericBaseCase as BaseCase<S, u16x8<S>>>::sort::<DESC>(s, keys),
        }
    }
}

#[cfg(feature = "half")]
pub(in crate::sort) fn order_f16(keys: &mut [u16], order: Order, rank: Option<usize>) -> bool {
    fairytile::select_simd!(
        s,
        avx512 => order_f16_with::<_, u16x32<_>, 128>(s, keys, order, rank),
        avx2 => order_f16_with::<_, u16x8<_>, 32>(s, keys, order, rank),
        portable => order_f16_with::<_, u16x8<_>, 32>(s, keys, order, rank),
        scalar => false,
    )
}

#[cfg(feature = "half")]
fn order_f16_with<S: Simd, P: SimdInt<S, Element = u16>, const BLOCK: usize>(
    s: S,
    keys: &mut [u16],
    order: Order,
    rank: Option<usize>,
) -> bool {
    s.vectorize(
        #[inline(always)]
        || {
            // Nonnegative binary16 values (including +infinity, but not
            // NaNs) have unsigned bit order. Reuse the integer sorter
            // without two rank-conversion passes. With eight lanes this
            // pays off as soon as the keys span more than one vector.
            let probe_from = if S::u16s::LEN == 8 { 9 } else { 1024 };
            if rank.is_none() && keys.len() >= probe_from && f16_can_sort_bits::<S, P>(s, keys) {
                sort_with::<S, P, BLOCK>(s, keys, order);
                return;
            }
            crate::sort::order::with_order!(order, DESC => {
                if f16_tiny::<S, DESC>(s, keys) {
                    return;
                }
                f16_ranks::<S, P, DESC, false>(s, keys);
                order_bits::<S, P, BLOCK, false>(s, keys, rank);
                f16_ranks::<S, P, DESC, true>(s, keys);
            })
        },
    );
    true
}

#[cfg(feature = "half")]
#[inline(always)]
fn f16_can_sort_bits<S: Simd, P: SimdInt<S, Element = u16>>(s: S, keys: &[u16]) -> bool {
    const POSITIVE_INFINITY: u16 = 0x7c00;
    let bound = P::splat(s, POSITIVE_INFINITY);
    let blocks = keys.chunks_exact(P::LEN);
    let tail = blocks.remainder();
    blocks
        .into_iter()
        .all(|block| P::from_slice(s, block).simd_gt(bound).to_bitmask() == 0)
        && tail.iter().all(|&bits| bits <= POSITIVE_INFINITY)
}

#[cfg(feature = "half")]
#[inline(always)]
fn f16_tiny<S: Simd, const DESC: bool>(s: S, keys: &mut [u16]) -> bool {
    match keys {
        [] | [_] => (),
        [a, b] => {
            let y = f16_tiny_row::<S, DESC, true>(s, [*a, *b, 0, 0, 0, 0, 0, 0]);
            [*a, *b] = [y[0], y[1]];
        }
        [a, b, c] => {
            let pad = if DESC { 0x7c01 } else { 0xfc01 };
            let y = f16_tiny_row::<S, DESC, false>(s, [*a, *b, *c, pad, 0, 0, 0, 0]);
            [*a, *b, *c] = [y[0], y[1], y[2]];
        }
        [a, b, c, d] => {
            let y = f16_tiny_row::<S, DESC, false>(s, [*a, *b, *c, *d, 0, 0, 0, 0]);
            [*a, *b, *c, *d] = [y[0], y[1], y[2], y[3]];
        }
        _ => return false,
    }
    true
}

#[cfg(feature = "half")]
#[inline(always)]
fn f16_tiny_row<S: Simd, const DESC: bool, const TWO: bool>(s: S, words: [u16; 8]) -> u16x8<S> {
    use crate::sort::sorting_networks::{sort_four_order, sort_two_order};
    let x = u16x8::<S>::from_slice(s, &words);
    let ranks = f16_rank_vector::<S, _, DESC, false>(s, x);
    let sorted = if TWO {
        sort_two_order::<S, _>(ranks, Order::Ascending)
    } else {
        sort_four_order::<S, _>(ranks, Order::Ascending)
    };
    f16_rank_vector::<S, _, DESC, true>(s, sorted)
}

#[cfg(feature = "half")]
#[inline(always)]
fn f16_rank_vector<S: Simd, P: SimdInt<S, Element = u16>, const DESC: bool, const DECODE: bool>(
    s: S,
    x: P,
) -> P {
    let sign = P::splat(s, 0x8000);
    let bias = P::splat(s, 0x03ff);
    let all = P::splat(s, u16::MAX);
    if DECODE {
        let t = x + bias;
        let t = if DESC { !t } else { t };
        t ^ t.simd_ge(sign).select(sign, all)
    } else {
        let t = x ^ x.simd_ge(sign).select(all, sign);
        let t = if DESC { !t } else { t };
        t - bias
    }
}

// The sign-adjusted ±infinity interval is [0x03ff, 0xfc00] in either
// direction. Rotate it to zero; all NaN bit patterns then follow it.
// Inverting the bijection preserves every payload and signed zero.
#[cfg(feature = "half")]
#[inline(always)]
fn f16_ranks<S: Simd, P: SimdInt<S, Element = u16>, const DESC: bool, const DECODE: bool>(
    s: S,
    keys: &mut [u16],
) {
    const SIGN: u16 = 0x8000;
    const BIAS: u16 = 0x03ff;
    let mut chunks = keys.chunks_exact_mut(P::LEN);
    for chunk in &mut chunks {
        let x = P::from_slice(s, chunk);
        f16_rank_vector::<S, P, DESC, DECODE>(s, x).store_slice(chunk);
    }
    for x in chunks.into_remainder() {
        *x = if DECODE {
            let t = x.wrapping_add(BIAS);
            let t = if DESC { !t } else { t };
            t ^ if t >= SIGN { SIGN } else { u16::MAX }
        } else {
            let t = *x ^ if *x >= SIGN { u16::MAX } else { SIGN };
            let t = if DESC { !t } else { t };
            t.wrapping_sub(BIAS)
        };
    }
}
