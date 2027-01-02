//! Signed 32-bit keys using the shared VQSort range, pivot and base-case schedule.
//! Float32 feeds the same integer kernel through an order-preserving bit view.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fairway_simd::Partition;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fairytile::CompressWindow;
use fearless_simd::i32x4;
use fearless_simd::prelude::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::{Avx2, Avx512, i32x8, i32x16};

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "wasm32"))]
use crate::sort::traits::GenericBaseCase;
use crate::sort::{
    Order,
    traits::{BaseCase, KeyLane},
    vqsort::partition::{PackedStore, PartitionStore, partition},
    vqsort::{recurse_lanes, sort_base_case},
};

pub(in crate::sort) fn partition_f32(keys: &mut [i32], pivot: i32, order: Order) -> Option<usize> {
    if pivot & i32::MAX > 0x7f80_0000 {
        return Some(keys.len());
    }
    fairytile::select_simd!(
        s,
        avx512 => partition_lanes::<_, i32x16<_>, Avx512Store<true>, 64>(s, keys, pivot, order),
        avx2 => partition_lanes::<_, i32x8<_>, Avx2Store<true>, 32>(s, keys, pivot, order),
        portable => partition_float_with::<_, i32x4<_>, PackedStore, 16>(s, keys, pivot, order),
        scalar => None,
    )
}

#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
fn partition_float_with<
    S: Simd,
    V: SimdInt<S, Element = i32>,
    P: PartitionStore<S, V>,
    const BLOCK: usize,
>(
    s: S,
    keys: &mut [i32],
    pivot: i32,
    order: Order,
) -> Option<usize> {
    if keys.len() < 2 * BLOCK {
        return None;
    }
    s.vectorize(#[inline(always)] || {
        let (numeric, encoded) = prepare_float_words::<S, V>(s, keys);
        let live = &mut keys[..numeric];
        let boundary = (numeric >= 2 * BLOCK).then(|| {
            crate::sort::order::with_order!(order, DESC => {
                // Both signed zeros compare equal and must be left of the boundary.
                let pivot = if pivot & i32::MAX == 0 { if DESC { -1 } else { 0 } } else { ordered_bits(pivot) };
                partition::<S, V, P, BLOCK, DESC>(s, live, pivot)
            })
        });
        if encoded { decode_floats::<S, V>(s, live); }
        boundary
    })
}

// Standalone partition visits each key only once. Compare unsigned lanes
// directly rather than encoding and decoding the entire input for one cut.
pub(in crate::sort) fn partition_u32(keys: &mut [u32], pivot: u32, order: Order) -> Option<usize> {
    fairytile::select_simd!(
        s,
        avx512 => partition_lanes::<_, fearless_simd::u32x16<_>, PackedStore, 64>(s, keys, pivot, order),
        avx2 => partition_lanes::<_, fearless_simd::u32x8<_>, PackedStore, 32>(s, keys, pivot, order),
        portable => partition_lanes::<_, fearless_simd::u32x4<_>, PackedStore, 16>(s, keys, pivot, order),
        scalar => None,
    )
}

pub(in crate::sort) fn partition_i32(keys: &mut [i32], pivot: i32, order: Order) -> Option<usize> {
    fairytile::select_simd!(
        s,
        avx512 => partition_lanes::<_, i32x16<_>, Avx512Store, 64>(s, keys, pivot, order),
        avx2 => partition_i32_avx2(s, keys, pivot, order),
        portable => partition_lanes::<_, i32x4<_>, PackedStore, 16>(s, keys, pivot, order),
        scalar => None,
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn partition_i32_avx2(s: Avx2, keys: &mut [i32], pivot: i32, order: Order) -> Option<usize> {
    // Shift the inclusive test to a strict cut once, rather than invert
    // the AVX2 comparison mask for every packet.
    let cut = crate::sort::order::with_order!(order, DESC => { strict_cut::<DESC>(pivot) });
    if let Some(cut) = cut {
        partition_lanes::<_, i32x8<_>, Avx2Store<false, true>, 32>(s, keys, cut, order)
    } else {
        // All representable keys are on the selected side at this endpoint.
        Some(keys.len())
    }
}

#[inline(always)]
fn strict_cut<const DESC: bool>(pivot: i32) -> Option<i32> {
    if DESC {
        pivot.checked_sub(1)
    } else {
        pivot.checked_add(1)
    }
}

#[inline(always)]
fn partition_lanes<
    S: Simd,
    V: SimdBase<S, Element: KeyLane>,
    P: PartitionStore<S, V>,
    const BLOCK: usize,
>(
    s: S,
    keys: &mut [V::Element],
    pivot: V::Element,
    order: Order,
) -> Option<usize> {
    // The vector kernel stages two full blocks. Shorter standalone calls
    // use the same small-range fallback as the public partition.
    if keys.len() < 2 * BLOCK {
        return None;
    }
    Some(s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                partition::<S, V, P, BLOCK, DESC>(s, keys, pivot)
            })
        },
    ))
}

pub(in crate::sort) fn order_lanes<const FLOAT: bool, const SELECT: bool>(
    keys: &mut [i32],
    order: Order,
    rank: usize,
) -> bool {
    if keys.len() < 2 {
        return true;
    }
    // One compare-exchange. Move the original words, including the
    // sign of zero and the payload of a NaN.
    if let [left, right] = keys {
        let (a, b) = (*left, *right);
        if FLOAT {
            let x = f32::from_bits(a as u32);
            let y = f32::from_bits(b as u32);
            let swap = <f32 as crate::sort::Key>::compare(x, y, order).is_gt();
            (*left, *right) = if swap { (b, a) } else { (a, b) };
        } else {
            let (lo, hi) = (a.min(b), a.max(b));
            (*left, *right) = match order {
                Order::Ascending => (lo, hi),
                Order::Descending => (hi, lo),
            };
        }
        return true;
    }
    let level = fearless_simd::Level::new();
    if keys.len() <= 4 {
        let sorted = fairytile::select_simd!(
            s, level = level,
            avx2 => short_words::<_, FLOAT>(s, keys, order),
            portable => short_words::<_, FLOAT>(s, keys, order),
            scalar => false,
        );
        if sorted {
            return true;
        }
    } else if !FLOAT && keys.len() < 8 {
        // An incomplete second row needs only the live exchanges.
        return crate::sort::order::with_order!(order, DESC => {
            crate::sort::sorting_networks::capped::<_, DESC>(keys)
        });
    }
    fairytile::select_simd!(
        s,
        level = level,
        avx512 => {
            order_with::<_, i32x16<_>, Avx512Store, Avx512BaseCase, 64, FLOAT, SELECT, false>(s, keys, order, rank);
            true
        },
        avx2 => {
            order_with::<_, i32x8<_>, Avx2Store<false, true>, Avx2BaseCase, 32, FLOAT, SELECT, true>(s, keys, order, rank);
            true
        },
        portable => {
            order_with::<_, i32x4<_>, PackedStore, PortableBaseCase32, 16, FLOAT, SELECT, false>(s, keys, order, rank);
            true
        },
        scalar => false,
    )
}

// The original BaseCase driver passes raw floating keys. Use the production
// leaf network with the same reversible representation as the full sorter.
pub(in crate::sort) fn float_base_case(keys: &mut [i32], order: Order) -> bool {
    fairytile::select_simd!(
        s,
        avx512 => float_base_case_with::<_, i32x16<_>, Avx512BaseCase, false>(s, keys, order),
        avx2 => float_base_case_with::<_, i32x8<_>, Avx2BaseCase, true>(s, keys, order),
        portable => float_base_case_with::<_, i32x4<_>, PortableBaseCase32, false>(s, keys, order),
        scalar => false,
    )
}

fn float_base_case_with<
    S: Simd,
    V: SimdInt<S, Element = i32>,
    L: BaseCase<S, V>,
    const SHARED_LEAF: bool,
>(
    s: S,
    keys: &mut [i32],
    order: Order,
) -> bool {
    if keys.len() > L::MAX_LEN {
        return false;
    }
    s.vectorize(
        #[inline(always)]
        || {
            let (numeric, encoded) = prepare_float_words::<S, V>(s, keys);
            let live = &mut keys[..numeric];
            if numeric > 1 {
                crate::sort::order::with_order!(order, DESC => {
                    // AVX2 uses the same already-emitted leaf as the full sorter.
                    if SHARED_LEAF {
                        sort_base_case::<S, V, L, DESC>(s, live);
                    } else {
                        L::sort::<DESC>(s, live);
                    }
                });
            }
            if encoded {
                decode_floats::<S, V>(s, live);
            }
        },
    );
    true
}

// Reuse the capped sorting network without making an encode and decode
// pass over memory. NaNs take the usual path, which preserves their bits
// and puts them last in either sort order.
#[inline(always)]
fn short_words<S: Simd, const FLOAT: bool>(s: S, keys: &mut [i32], order: Order) -> bool {
    if !FLOAT {
        return crate::sort::sorting_networks::sort3_to4::<_, i32x4<_>>(s, keys, order);
    }
    s.vectorize(
        #[inline(always)]
        move || {
            let padding = match order {
                Order::Ascending => f32::INFINITY.to_bits() as i32,
                Order::Descending => f32::NEG_INFINITY.to_bits() as i32,
            };
            if let Ok(full) = <&mut [i32; 4]>::try_from(&mut *keys) {
                let Some(sorted) = short_float_row(s, full, order) else {
                    return false;
                };
                sorted.store_slice(full);
            } else if let [a, b, c] = keys {
                let Some(sorted) = short_float_row(s, &[*a, *b, *c, padding], order) else {
                    return false;
                };
                [*a, *b, *c] = [sorted[0], sorted[1], sorted[2]];
            }
            true
        },
    )
}

#[inline(always)]
fn short_float_row<S: Simd>(s: S, words: &[i32; 4], order: Order) -> Option<i32x4<S>> {
    let row = i32x4::load_array_ref(s, words);
    if (row & i32::MAX)
        .simd_gt(i32x4::splat(s, 0x7f80_0000))
        .to_bitmask()
        != 0
    {
        return None;
    }
    let ordered = ordered_vector(row);
    let sorted = crate::sort::sorting_networks::sort_four_order(ordered, order);
    Some(ordered_vector(sorted))
}

#[inline(always)]
fn ordered_bits(value: i32) -> i32 {
    value ^ ((value >> 31) & i32::MAX)
}

#[inline(always)]
fn ordered_vector<S: Simd, V: SimdInt<S, Element = i32>>(value: V) -> V {
    value ^ ((value >> 31u32) & i32::MAX)
}

// Normal blocks transform directly through one vector sign shift/XOR.
// A block containing a NaN hands the entire unread suffix to the scalar
// compactor, which retains every payload and never touches the encoded prefix.
#[inline(always)]
fn encode_floats<S: Simd, V: SimdInt<S, Element = i32>>(s: S, words: &mut [i32]) -> usize {
    let mut start = 0;
    let exponent = V::splat(s, 0x7f80_0000);
    for block in words.chunks_exact_mut(V::LEN) {
        let v = V::from_slice(s, block);
        if (v & i32::MAX).simd_gt(exponent).to_bitmask() != 0 {
            break;
        }
        ordered_vector::<S, V>(v).store_slice(block);
        start += V::LEN;
    }
    let mut write = start;
    for read in start..words.len() {
        let value = words[read];
        if (value & i32::MAX) <= 0x7f80_0000 {
            words.swap(write, read);
            words[write] = ordered_bits(value);
            write += 1;
        }
    }
    write
}

// Nonnegative, non-NaN IEEE bits already have the required signed integer
// order. Scan that prefix without rewriting it. On the first exceptional
// block fall back to the usual conversion for the suffix, including NaNs.
#[inline(always)]
fn prepare_float_words<S: Simd, V: SimdInt<S, Element = i32>>(
    s: S,
    keys: &mut [i32],
) -> (usize, bool) {
    let mut done = 0;
    let signed_limit = V::splat(s, 0x7f80_0000 ^ i32::MIN);
    for block in keys.chunks_exact(V::LEN) {
        let words = V::from_slice(s, block);
        let biased = words ^ i32::MIN;
        if biased.simd_gt(signed_limit).to_bitmask() != 0 {
            let numeric = encode_floats::<S, V>(s, &mut keys[done..]);
            return (done + numeric, true);
        }
        done += V::LEN;
    }
    if keys[done..].iter().any(|&word| (word as u32) > 0x7f80_0000) {
        let numeric = encode_floats::<S, V>(s, &mut keys[done..]);
        (done + numeric, true)
    } else {
        (keys.len(), false)
    }
}

#[inline(always)]
fn decode_floats<S: Simd, V: SimdInt<S, Element = i32>>(s: S, words: &mut [i32]) {
    let mut blocks = words.chunks_exact_mut(V::LEN);
    for block in &mut blocks {
        let value = V::from_slice(s, block);
        ordered_vector::<S, V>(value).store_slice(block);
    }
    for word in blocks.into_remainder() {
        *word = ordered_bits(*word);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct Avx2Store<const RAW_FLOAT: bool = false, const STRICT_CUT: bool = false>;

#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
struct PortableBaseCase32;

#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
impl<S: Simd> BaseCase<S, i32x4<S>> for PortableBaseCase32 {
    #[cfg(target_arch = "aarch64")]
    const MAX_LEN: usize = 128;

    #[inline(always)]
    fn sort<const DESC: bool>(s: S, keys: &mut [i32]) {
        use crate::sort::sorting_networks::base_case;
        // Eight columns span two NEON registers per row. Keep the
        // four-lane partition and use the wider shape only for the leaf.
        match keys.len() {
            #[cfg(target_arch = "aarch64")]
            0..=4 => base_case::<_, i32x4<_>, 4, 1, DESC>(s, keys),
            #[cfg(target_arch = "aarch64")]
            5..=8 => base_case::<_, i32x4<_>, 4, 2, DESC>(s, keys),
            #[cfg(target_arch = "aarch64")]
            9..=16 => base_case::<_, i32x4<_>, 4, 4, DESC>(s, keys),
            17..=32 => base_case::<_, i32x4<_>, 4, 8, DESC>(s, keys),
            33..=64 => base_case::<_, i32x4<_>, 4, 16, DESC>(s, keys),
            // The scheduler caps this leaf at MAX_LEN (128 on NEON).
            #[cfg(target_arch = "aarch64")]
            _ => wide_leaf::<S, DESC>(s, keys),
            #[cfg(target_arch = "wasm32")]
            _ => <GenericBaseCase as BaseCase<_, i32x4<_>>>::sort::<DESC>(s, keys),
        }
    }
}

// The 128-key NEON network spans 32 registers. Keep its stack frame
// out of the four-column leaves.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn wide_leaf<S: Simd, const DESC: bool>(s: S, keys: &mut [i32]) {
    crate::sort::sorting_networks::base_case::<S, fearless_simd::i32x8<S>, 8, 16, DESC>(s, keys);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct Avx2BaseCase;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl BaseCase<Avx2, i32x8<Avx2>> for Avx2BaseCase {
    #[inline(always)]
    fn sort<const DESC: bool>(s: Avx2, keys: &mut [i32]) {
        use crate::sort::sorting_networks::{base_case, sort_i32x8_avx2};
        match keys.len() {
            5..=8 => base_case::<_, i32x4<_>, 4, 2, DESC>(s, keys),
            9..=16 => sort_i32x8_avx2::<2, DESC>(s, keys),
            17..=32 => base_case::<_, i32x4<_>, 4, 8, DESC>(s, keys),
            33..=64 => base_case::<_, i32x4<_>, 4, 16, DESC>(s, keys),
            65..=128 => sort_i32x8_avx2::<16, DESC>(s, keys),
            _ => <GenericBaseCase as BaseCase<_, i32x8<_>>>::sort::<DESC>(s, keys),
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl<const RAW_FLOAT: bool, const STRICT_CUT: bool> PartitionStore<Avx2, i32x8<Avx2>>
    for Avx2Store<RAW_FLOAT, STRICT_CUT>
{
    const PREFETCH_BANKS: bool = true;
    const OPPOSITE_REFILL: bool = true;

    #[inline(always)]
    fn on_left<const DESC: bool>(
        block: i32x8<Avx2>,
        pivot: i32x8<Avx2>,
    ) -> <i32x8<Avx2> as SimdBase<Avx2>>::Mask {
        if RAW_FLOAT {
            let a = block.bitcast::<fearless_simd::f32x8<_>>();
            let b = pivot.bitcast::<fearless_simd::f32x8<_>>();
            if DESC { a.simd_ge(b) } else { a.simd_le(b) }
        } else if STRICT_CUT {
            if DESC {
                block.simd_gt(pivot)
            } else {
                block.simd_lt(pivot)
            }
        } else if DESC {
            block.simd_ge(pivot)
        } else {
            block.simd_le(pivot)
        }
    }

    #[inline(always)]
    fn pack(
        block: i32x8<Avx2>,
        mask: <i32x8<Avx2> as SimdBase<Avx2>>::Mask,
    ) -> (i32x8<Avx2>, usize) {
        block.partition(mask)
    }

    #[inline(always)]
    fn residual<const BLOCK: usize, const DESC: bool>(
        s: Avx2,
        keys: &mut [i32],
        window: &mut CompressWindow,
        pivot: i32,
    ) {
        let pivot = i32x8::splat(s, pivot);
        window.write_tail::<_, _, 8>(
            keys,
            #[inline(always)]
            |part| fairway_simd::x86::load_i32x8_zero(s, part),
            #[inline(always)]
            |block, live, dst| {
                fairway_simd::x86::partition_i32x8_ends(
                    s,
                    block,
                    Self::on_left::<DESC>(block, pivot),
                    live,
                    dst,
                )
            },
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct Avx512BaseCase;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl BaseCase<Avx512, i32x16<Avx512>> for Avx512BaseCase {
    #[inline(always)]
    fn sort<const DESC: bool>(s: Avx512, keys: &mut [i32]) {
        use crate::sort::sorting_networks::{base_case, sort_i32x8_avx512, sort_i32x16_avx512};
        match keys.len() {
            5..=8 => base_case::<_, i32x4<_>, 4, 2, DESC>(s, keys),
            17..=32 => base_case::<_, i32x4<_>, 4, 8, DESC>(s, keys),
            33..=64 => base_case::<_, i32x4<_>, 4, 16, DESC>(s, keys),
            65..=128 => sort_i32x8_avx512::<DESC>(s, keys),
            129..=256 => sort_i32x16_avx512::<DESC>(s, keys),
            _ => <GenericBaseCase as BaseCase<_, i32x16<_>>>::sort::<DESC>(s, keys),
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct Avx512Store<const RAW_FLOAT: bool = false>;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl<const RAW_FLOAT: bool> PartitionStore<Avx512, i32x16<Avx512>> for Avx512Store<RAW_FLOAT> {
    const OPPOSITE_REFILL: bool = true;

    #[inline(always)]
    fn on_left<const DESC: bool>(
        block: i32x16<Avx512>,
        pivot: i32x16<Avx512>,
    ) -> <i32x16<Avx512> as SimdBase<Avx512>>::Mask {
        if RAW_FLOAT {
            let block = block.bitcast::<fearless_simd::f32x16<_>>();
            let pivot = pivot.bitcast::<fearless_simd::f32x16<_>>();
            // Ordered comparison keeps both zeros left on equality and
            // places unordered keys (NaNs) after any numeric pivot.
            if DESC {
                block.simd_ge(pivot)
            } else {
                block.simd_le(pivot)
            }
        } else if DESC {
            block.simd_ge(pivot)
        } else {
            block.simd_le(pivot)
        }
    }

    #[inline(always)]
    fn pack(
        block: i32x16<Avx512>,
        mask: <i32x16<Avx512> as SimdBase<Avx512>>::Mask,
    ) -> (i32x16<Avx512>, usize) {
        fairway_simd::x86::partition_i32x16_compact(block.token(), block, mask)
    }

    #[inline(always)]
    fn write(
        block: i32x16<Avx512>,
        mask: <i32x16<Avx512> as SimdBase<Avx512>>::Mask,
        left: &mut [i32],
        right: &mut [i32],
    ) -> usize {
        fairway_simd::x86::partition_i32x16_store(
            block.token(),
            block,
            mask,
            left.first_chunk_mut::<16>().unwrap(),
            right.first_chunk_mut::<16>().unwrap(),
        )
    }

    #[inline(always)]
    fn residual<const BLOCK: usize, const DESC: bool>(
        s: Avx512,
        keys: &mut [i32],
        window: &mut CompressWindow,
        pivot: i32,
    ) {
        let pivot = i32x16::splat(s, pivot);
        window.write_tail::<_, _, 16>(
            keys,
            #[inline(always)]
            |part| fairway_simd::x86::load_i32x16_prefix(s, part),
            #[inline(always)]
            |block, live, dst| {
                fairway_simd::x86::partition_i32x16_ends(
                    s,
                    block,
                    Self::on_left::<DESC>(block, pivot),
                    live,
                    dst,
                )
            },
        );
    }
}

fn order_with<
    S: Simd,
    V: SimdInt<S, Element = i32>,
    P: PartitionStore<S, V>,
    L: BaseCase<S, V>,
    const BLOCK: usize,
    const FLOAT: bool,
    const SELECT: bool,
    const STRICT_CUT: bool,
>(
    s: S,
    keys: &mut [i32],
    order: Order,
    rank: usize,
) {
    s.vectorize(
        #[inline(always)]
        || {
            // Skip partitioning a monotone integer range. For a single
            // base-case tile, go straight to its sorting network.
            if !FLOAT && !SELECT && keys.len() > L::MAX_LEN {
                let descending = keys[0] > keys[keys.len() - 1];
                let ordered = if descending {
                    crate::algo::sorted_vectors::<S, V, _>(s, keys, &crate::algo::SortDescending)
                } else {
                    crate::algo::sorted_vectors::<S, V, _>(s, keys, &crate::algo::SortAscending)
                };
                if ordered {
                    if descending != (order == Order::Descending) {
                        keys.reverse();
                    }
                    return;
                }
            }
            let (numeric, encoded) = if FLOAT {
                prepare_float_words::<S, V>(s, keys)
            } else {
                (keys.len(), false)
            };
            let keys = &mut keys[..numeric];
            let rank = SELECT.then_some(rank);
            // NaNs already occupy the tail, so a rank there is done.
            if rank.map_or(numeric > 1, |k| k < numeric) {
                crate::sort::order::with_order!(order, DESC => {
                    recurse_lanes::<S, V, L, 16, 0, DESC>(
                        s,
                        keys,
                        rank,
                        #[inline(always)]
                        |xs, pivot| {
                            let cut = if STRICT_CUT {
                                // The retry loop still sees its original pivot. At the
                                // endpoint the inclusive comparison selects every key.
                                let Some(cut) = strict_cut::<DESC>(pivot) else {
                                    return xs.len();
                                };
                                cut
                            } else {
                                pivot
                            };
                            partition::<S, V, P, BLOCK, DESC>(s, xs, cut)
                        },
                    )
                })
            }
            if encoded {
                decode_floats::<S, V>(s, keys);
            }
        },
    );
}
