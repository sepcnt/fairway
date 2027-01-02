//! Safe two-ended compaction for wide keys. The reserved endpoint blocks
//! ensure a full vector can be written to each side without clobbering input.

use fairway_simd::{Native, Partition};
use fairytile::CompressWindow;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::{Avx2, Avx512, u64x8};
use fearless_simd::{i64x2, i64x4, i64x8, prelude::*, u64x2, u64x4};

use crate::sort::{
    Order,
    traits::{BaseCase, GenericBaseCase},
    vqsort::{
        partition::{PackedStore, PartitionStore, partition as partition_lanes},
        recurse_lanes, sort_base_case,
    },
};

const LANES: usize = 4;
const NAN_SPAN: i64 = i64::MAX - f64::INFINITY.to_bits() as i64;

/// Fold negative IEEE words into signed order, then rotate the signed
/// range by one NaN interval. All NaN payloads land after the numbers
/// in either order, with an exact inverse for every bit pattern.
pub(in crate::sort) fn order_f64<const SELECT: bool>(
    keys: &mut [f64],
    order: Order,
    rank: usize,
) -> bool {
    let delta = if order == Order::Ascending {
        -NAN_SPAN
    } else {
        NAN_SPAN
    };
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || {
            let words = bytemuck::cast_slice_mut(keys);
            #[cfg(target_arch = "aarch64")]
            if SELECT {
                crate::sort::order::with_order!(order, DESC => {
                    select_float::<_, DESC>(s, words, rank)
                });
                return true;
            }
            let sorted = crate::sort::order::with_order!(order, DESC => {
                mapped_tile::<_, true, DESC>(s, words)
            });
            if sorted { return true; }
            flip_f64::<_, true>(s, words, delta);
            let done = if SELECT {
                vector_order_at_level::<0, true>(words, order, rank, s.level())
            } else {
                direct_sort(words, order)
            };
            flip_f64::<_, false>(s, words, delta);
            done
        }),
        scalar => false,
    )
}

// The pivot is a rank. The two-ended stores move the original IEEE words,
// so discarded partitions need neither an encoding nor a decoding pass.
#[cfg(target_arch = "aarch64")]
struct FloatStore;

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn float_rank<const DESC: bool>(x: i64) -> i64 {
    (x ^ ((x >> 63) & i64::MAX)).wrapping_add(if DESC { NAN_SPAN } else { -NAN_SPAN })
}

#[cfg(target_arch = "aarch64")]
impl<S: Simd, V: SimdInt<S, Element = i64> + Partition<S>> PartitionStore<S, V> for FloatStore {
    const PREPACK_BANK: bool = true;

    #[inline(always)]
    fn pack(block: V, mask: V::Mask) -> (V, usize) {
        block.partition(mask)
    }

    #[inline(always)]
    fn scalar_rank<const DESC: bool>(key: i64) -> i64 {
        float_rank::<DESC>(key)
    }

    #[inline(always)]
    fn on_left<const DESC: bool>(block: V, pivot: V) -> V::Mask {
        let rank = map_key::<S, V, true, true, DESC>(block);
        if DESC {
            rank.simd_ge(pivot)
        } else {
            rank.simd_le(pivot)
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn select_float<S: Native, const DESC: bool>(s: S, words: &mut [i64], rank: usize) {
    use crate::sort::{
        sorting_networks,
        traits::KeyLane,
        vqsort::{self, partition::partition_pipelined, pivot},
    };
    vqsort::recurse(
        words,
        Some(rank),
        64,
        |xs| {
            if !mapped_tile::<_, true, DESC>(s, xs) {
                let delta = if DESC { NAN_SPAN } else { -NAN_SPAN };
                flip_f64::<_, true>(s, xs, delta);
                sort_base_case::<_, i64x4<_>, CappedBaseCase64, DESC>(s, xs);
                flip_f64::<_, false>(s, xs, delta);
            }
        },
        |xs, state, k| {
            let mut samples = [0i64; 32];
            pivot::sample::<S, i64x4<S>, 16>(
                s,
                xs,
                state,
                &mut samples,
                map_key::<S, _, true, true, DESC>,
            );
            sorting_networks::sort::<S, i64x4<S>, DESC>(s, &mut samples);
            let p = pivot::sample_cut::<_, 0>(&samples, xs.len(), k);
            let bound = vqsort::partition_at(
                xs,
                p,
                |xs, p| partition_pipelined::<S, i64x4<S>, FloatStore, 16, DESC>(s, xs, p),
                i64::predecessor::<DESC, 0>,
            )?;
            Some(vqsort::Split {
                bound,
                settled: vqsort::Settled::Neither,
            })
        },
        |a, b| {
            let a = float_rank::<DESC>(*a);
            let b = float_rank::<DESC>(*b);
            if DESC { b.cmp(&a) } else { a.cmp(&b) }
        },
    )
}

// In ascending order the subtraction moves negative NaNs below i64::MIN,
// wrapping them to the top. Descending order moves positive NaNs past
// i64::MAX, wrapping them to the bottom.
// SIMD integer arithmetic wraps, just like the scalar tail below.
#[inline(always)]
fn map_float<S: Simd, V: SimdInt<S, Element = i64>, const ENCODE: bool>(x: V, delta: i64) -> V {
    let x = if ENCODE { x } else { x - delta };
    let x = x ^ ((x >> 63u32) & i64::MAX);
    if ENCODE { x + delta } else { x }
}

#[inline(always)]
fn flip_f64<S: Simd, const ENCODE: bool>(s: S, words: &mut [i64], delta: i64) {
    let (rows, tail) = words.as_chunks_mut::<8>();
    for row in rows {
        let x = i64x8::load_array_ref(s, row);
        map_float::<S, _, ENCODE>(x, delta).store_slice(row);
    }
    for word in tail {
        let x = if ENCODE {
            *word
        } else {
            word.wrapping_sub(delta)
        };
        let x = x ^ ((x >> 63) & i64::MAX);
        *word = if ENCODE { x.wrapping_add(delta) } else { x };
    }
}

pub(in crate::sort) fn partition<const EQUAL_BAND: bool>(
    keys: &mut [i64],
    pivot: i64,
    order: Order,
) -> Option<(usize, usize)> {
    // Each split reserves two banks, each holding four packets.
    let fits = |lanes: usize| keys.len() >= 2 * 4 * lanes;
    fairytile::select_simd!(
        s,
        avx512 => fits(8).then(|| s.vectorize(
            #[inline(always)]
            || {
                crate::sort::order::with_order!(order, DESC => {
                    split_wide::<DESC, EQUAL_BAND>(s, keys, pivot)
                })
            },
        )),
        avx2 => fits(LANES).then(|| vectorize::<_, Avx2Tail, EQUAL_BAND>(s, keys, pivot, order)),
        portable => fits(LANES).then(|| vectorize::<_, PortableTail, EQUAL_BAND>(s, keys, pivot, order)),
        scalar => None,
    )
}

fn vectorize<S: Native, Tail: NarrowBackend<S>, const EQUAL_BAND: bool>(
    s: S,
    keys: &mut [i64],
    pivot: i64,
    order: Order,
) -> (usize, usize) {
    s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                split::<S, Tail, DESC, EQUAL_BAND>(s, keys, pivot)
            })
        },
    )
}

// AVX2 can compare the prebiased boundary without complementing a mask.
#[inline(always)]
fn left_mask<S: Simd, V: SimdBase<S, Element = i64>, const DESC: bool>(
    block: V,
    pivot: V,
    strict: bool,
) -> V::Mask {
    if DESC {
        if strict {
            block.simd_gt(pivot)
        } else {
            block.simd_ge(pivot)
        }
    } else {
        block.simd_le(pivot)
    }
}

#[inline(always)]
fn store_batch<
    S: Simd,
    V: SimdBase<S, Element = i64>,
    const BLOCK: usize,
    const DESC: bool,
    const EQUAL_BAND: bool,
>(
    window: &mut CompressWindow,
    keys: &mut [i64],
    batch: [V; 4],
    pivot: V,
    strict: bool,
    pack: impl Fn(V, V::Mask) -> (V, usize),
) -> usize {
    let mut equal = 0;
    window.write_block::<_, _, BLOCK>(
        keys,
        batch,
        V::LEN,
        #[inline(always)]
        |block, left, right| {
            let mask = left_mask::<S, V, DESC>(block, pivot, strict);
            let (packed, count) = pack(block, mask);
            packed.store_slice(left);
            packed.store_slice(right);
            if EQUAL_BAND {
                equal += block.simd_eq(pivot).to_bitmask().count_ones() as usize;
            }
            count
        },
    );
    equal
}

#[inline(always)]
fn store_saved<S: Native, const DESC: bool, const EQUAL_BAND: bool>(
    window: &mut CompressWindow,
    keys: &mut [i64],
    block: i64x4<S>,
    pivot: i64x4<S>,
    strict: bool,
) -> usize {
    let eq = if EQUAL_BAND {
        block.simd_eq(pivot).to_bitmask().count_ones() as usize
    } else {
        0
    };
    let left = left_mask::<_, _, DESC>(block, pivot, strict);
    let (packed, count_left) = block.partition(left);
    window.write_saved(keys, LANES, count_left, &packed, <i64x4<S>>::store_slice);
    eq
}

#[inline(always)]
fn load4<S: Simd>(s: S, block: &[i64; 4 * LANES]) -> [i64x4<S>; 4] {
    block
        .as_chunks::<LANES>()
        .0
        .first_chunk::<4>()
        .unwrap()
        .map(|chunk| i64x4::from_slice(s, &chunk))
}

#[inline(always)]
fn split<S: Native, Tail: NarrowBackend<S>, const DESC: bool, const EQUAL_BAND: bool>(
    s: S,
    keys: &mut [i64],
    pivot: i64,
) -> (usize, usize) {
    const BLOCK: usize = 4 * LANES;
    #[cfg(target_arch = "aarch64")]
    if !EQUAL_BAND {
        let n = partition_lanes::<S, i64x4<S>, PackedStore, BLOCK, DESC>(s, keys, pivot);
        return (n, n);
    }
    let strict = Tail::STRICT_PIVOT && DESC && !EQUAL_BAND;
    let threshold = if strict {
        // With the minimum descending pivot, every key goes left.
        let Some(threshold) = pivot.checked_sub(1) else {
            return (keys.len(), keys.len());
        };
        threshold
    } else {
        pivot
    };
    let vector_pivot = i64x4::splat(s, threshold);
    if strict && keys.len() >= 16_384 {
        let split = split_opposite_pairs::<S, Tail>(s, keys, vector_pivot, pivot);
        return (split, split);
    }
    let mut equal = 0;
    let (mut window, first, last) = CompressWindow::refill_banks::<_, _, BLOCK>(
        keys,
        |block| load4(s, block),
        #[inline(always)]
        |window, keys, batch| {
            equal += store_batch::<_, _, BLOCK, DESC, EQUAL_BAND>(
                window,
                keys,
                batch,
                vector_pivot,
                strict,
                |v, mask| v.partition(mask),
            );
        },
    );
    equal += Tail::drain::<DESC, EQUAL_BAND>(&mut window, keys, vector_pivot, pivot);
    for block in first.into_iter().chain(last) {
        equal += store_saved::<S, DESC, EQUAL_BAND>(&mut window, keys, block, vector_pivot, strict);
    }
    if EQUAL_BAND {
        finish(keys, window.write_left, equal, pivot)
    } else {
        (window.write_left, window.write_left)
    }
}

#[inline(always)]
fn split_opposite_pairs<S: Native, Tail: NarrowBackend<S>>(
    s: S,
    keys: &mut [i64],
    pivot: i64x4<S>,
    scalar_pivot: i64,
) -> usize {
    const BANK: usize = 4 * LANES;
    let (mut window, saved) = CompressWindow::refill_opposite_pairs::<_, _, BANK>(
        keys,
        |block| load4(s, block),
        #[inline(always)]
        |window, keys, batch| {
            store_batch::<_, _, BANK, true, false>(window, keys, batch, pivot, true, |v, mask| {
                v.partition(mask)
            });
        },
    );
    Tail::drain::<true, false>(&mut window, keys, pivot, scalar_pivot);
    for block in saved.into_iter().flatten() {
        store_saved::<S, true, false>(&mut window, keys, block, pivot, true);
    }
    window.write_left
}

trait NarrowBackend<S: Native>: Sized {
    const STRICT_PIVOT: bool = false;

    fn drain<const DESC: bool, const EQUAL_BAND: bool>(
        window: &mut CompressWindow,
        keys: &mut [i64],
        vector_pivot: i64x4<S>,
        pivot: i64,
    ) -> usize;
}

#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
struct PortableTail;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct Avx2Tail;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl NarrowBackend<Avx2> for Avx2Tail {
    const STRICT_PIVOT: bool = true;

    #[inline(always)]
    fn drain<const DESC: bool, const EQUAL_BAND: bool>(
        window: &mut CompressWindow,
        keys: &mut [i64],
        pivot: i64x4<Avx2>,
        _scalar_pivot: i64,
    ) -> usize {
        let s = pivot.token();
        let mut equal = 0;
        window.write_tail::<_, _, 4>(
            keys,
            #[inline(always)]
            |part| fairway_simd::x86::load_i64x4_prefix(s, part),
            #[inline(always)]
            |block, live, dst| {
                if EQUAL_BAND {
                    let active = 0x0fu64 >> (4 - live);
                    equal += (block.simd_eq(pivot).to_bitmask() & active).count_ones() as usize;
                }
                let on_left = left_mask::<_, _, DESC>(block, pivot, DESC && !EQUAL_BAND);
                fairway_simd::x86::partition_i64x4_ends(s, block, on_left, live, dst)
            },
        );
        equal
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
impl<S: Native> NarrowBackend<S> for PortableTail {
    #[inline(always)]
    fn drain<const DESC: bool, const EQUAL_BAND: bool>(
        window: &mut CompressWindow,
        keys: &mut [i64],
        _vector_pivot: i64x4<S>,
        pivot: i64,
    ) -> usize {
        let mut tail = [0; 4 * LANES];
        let count = window.read_right - window.read_left;
        tail[..count].copy_from_slice(&keys[window.read_left..window.read_right]);
        let mut equal = 0;
        for &x in &tail[..count] {
            if EQUAL_BAND {
                equal += usize::from(x == pivot);
            }
            // The two reserved banks still cover both copies of the tail.
            let left = if DESC { x >= pivot } else { x <= pivot };
            keys[window.write_left] = x;
            keys[window.write_right - 1] = x;
            window.write_left += usize::from(left);
            window.write_right -= usize::from(!left);
        }
        equal
    }
}

#[inline]
fn finish(keys: &mut [i64], after: usize, equal: usize, pivot: i64) -> (usize, usize) {
    // Like Highway's kernel, the raw partition places equal keys on the left.
    // The shared Fairway recursion also needs the strict-left boundary.
    let before = after - equal;
    if equal != 0 && before != 0 {
        let (strict, ties) = keys[..after].split_at_mut(before);
        let misplaced = strict.iter_mut().filter(|x| **x == pivot);
        let replacements = ties.iter_mut().filter(|x| **x != pivot);
        for (a, b) in misplaced.zip(replacements) {
            core::mem::swap(a, b);
        }
    }
    (before, after)
}

#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn load4_wide(s: Avx512, block: &[i64; 32]) -> [i64x8<Avx512>; 4] {
    block
        .as_chunks::<8>()
        .0
        .first_chunk::<4>()
        .unwrap()
        .map(|chunk| i64x8::from_slice(s, &chunk))
}

#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn split_wide<const DESC: bool, const EQUAL_BAND: bool>(
    s: Avx512,
    keys: &mut [i64],
    pivot: i64,
) -> (usize, usize) {
    const BLOCK: usize = 4 * 8;
    let p = i64x8::splat(s, pivot);
    // On large descending raw partitions, warm the selected input stream
    // while the two output banks are still being committed.
    let prefetch = DESC && !EQUAL_BAND && keys.len() >= 16_384;
    let mut equal = 0;
    let (mut window, first, last) = CompressWindow::refill_banks_with_prefetch::<_, _, BLOCK>(
        keys,
        prefetch,
        |block| load4_wide(s, block),
        #[inline(always)]
        |window, keys, batch| {
            equal += store_batch::<_, _, BLOCK, DESC, EQUAL_BAND>(
                window,
                keys,
                batch,
                p,
                false,
                |v, mask| fairway_simd::x86::partition_i64x8_permute(v.token(), v, mask),
            );
        },
    );
    equal += drain_tail_wide::<DESC, EQUAL_BAND>(&mut window, keys, p);
    macro_rules! drain {
        ($i:literal) => {
            equal += store_wide::<DESC, EQUAL_BAND>(&mut window, keys, first[$i], p)
        };
    }
    fairytile::unroll!(4, drain!);
    macro_rules! drain {
        ($i:literal) => {
            equal += store_wide::<DESC, EQUAL_BAND>(&mut window, keys, last[$i], p)
        };
    }
    fairytile::unroll!(4, drain!);
    if EQUAL_BAND {
        finish(keys, window.write_left, equal, pivot)
    } else {
        (window.write_left, window.write_left)
    }
}

#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn drain_tail_wide<const DESC: bool, const EQUAL_BAND: bool>(
    window: &mut CompressWindow,
    keys: &mut [i64],
    pivot: i64x8<Avx512>,
) -> usize {
    let s = pivot.token();
    let mut equal = 0;
    window.write_tail::<_, _, 8>(
        keys,
        #[inline(always)]
        |part| fairway_simd::x86::load_i64x8_prefix(s, part),
        #[inline(always)]
        |block, live, dst| {
            if EQUAL_BAND {
                let active = 0xffu64 >> (8 - live);
                equal += (block.simd_eq(pivot).to_bitmask() & active).count_ones() as usize;
            }
            let on_left = if DESC {
                block.simd_ge(pivot)
            } else {
                block.simd_le(pivot)
            };
            fairway_simd::x86::partition_i64x8_ends(s, block, on_left, live, dst)
        },
    );
    equal
}

#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn store_wide<const DESC: bool, const EQUAL_BAND: bool>(
    window: &mut CompressWindow,
    keys: &mut [i64],
    block: i64x8<Avx512>,
    pivot: i64x8<Avx512>,
) -> usize {
    let on_left = if DESC {
        block.simd_ge(pivot)
    } else {
        block.simd_le(pivot)
    };
    let (packed, left) = fairway_simd::x86::partition_i64x8_permute(block.token(), block, on_left);
    window.write_saved(keys, 8, left, &packed, <i64x8<Avx512>>::store_slice);
    if EQUAL_BAND {
        block.simd_eq(pivot).to_bitmask().count_ones() as usize
    } else {
        0
    }
}

pub(in crate::sort) fn network_only(keys: &mut [i64], order: Order) -> bool {
    if keys.len() < 2 {
        return true;
    }
    fairytile::select_simd!(
        s,
        avx512 => try_short_base_case(s, keys, order, |pair, desc| {
            fairway_simd::x86::compare_exchange_i64_pair_avx512(s, pair, desc)
        }) || network_for::<_, i64x8<_>, CappedBaseCase64>(s, keys, order),
        avx2 => try_short_base_case(s, keys, order, |pair, desc| {
            fairway_simd::x86::compare_exchange_i64_pair_avx2(s, pair, desc)
        }) || network_for::<_, i64x4<_>, CappedBaseCase64>(s, keys, order),
        portable => network_for::<_, i64x4<_>, CappedBaseCase64>(s, keys, order),
        scalar => false,
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn try_short_base_case<S: Simd>(
    s: S,
    keys: &mut [i64],
    order: Order,
    compare_pair: impl FnOnce(&mut [i64; 2], bool),
) -> bool {
    if let Ok(pair) = <&mut [i64; 2]>::try_from(&mut *keys) {
        compare_pair(pair, order == Order::Descending);
        return true;
    }
    if crate::sort::sorting_networks::sort3_to4::<_, i64x4<_>>(s, keys, order) {
        return true;
    }
    if !(9..=64).contains(&keys.len()) {
        return false;
    }
    s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                short_base_case::<S, DESC>(s, keys)
            })
        },
    );
    true
}

#[inline(always)]
fn short_base_case<S: Simd, const DESC: bool>(s: S, keys: &mut [i64]) {
    use crate::sort::sorting_networks::base_case;
    // Follow the original BaseCase's narrower register/row aspect.
    match keys.len() {
        ..=16 => base_case::<S, i64x2<_>, 2, 8, DESC>(s, keys),
        17..=32 if S::i64s::LEN == 2 => base_case::<S, i64x2<_>, 2, 16, DESC>(s, keys),
        17..=32 => base_case::<S, i64x4<_>, 4, 8, DESC>(s, keys),
        _ => base_case::<S, i64x4<_>, 4, 16, DESC>(s, keys),
    }
}

struct CappedBaseCase64;

impl<S: Simd, V: SimdBase<S, Element = i64>> BaseCase<S, V> for CappedBaseCase64 {
    #[inline(always)]
    fn sort<const DESC: bool>(s: S, keys: &mut [i64]) {
        match keys.len() {
            9..=64 => short_base_case::<S, DESC>(s, keys),
            65..=128 if V::LEN == 8 => {
                crate::sort::sorting_networks::base_case::<S, V, 8, 16, DESC>(s, keys)
            }
            _ => <GenericBaseCase as BaseCase<S, V>>::sort::<DESC>(s, keys),
        }
    }
}

fn network_for<S: Simd, V: SimdBase<S, Element = i64>, L: BaseCase<S, V>>(
    s: S,
    keys: &mut [i64],
    order: Order,
) -> bool {
    if keys.len() > 16 * V::LEN {
        return false;
    }
    crate::sort::order::with_order!(order, DESC => {
        sort_base_case::<S, V, L, DESC>(s, keys);
    });
    true
}

pub(in crate::sort) fn unsigned_order<const SELECT: bool>(
    keys: &mut [u64],
    order: Order,
    rank: usize,
) -> bool {
    let rank = SELECT.then_some(rank);
    fairytile::select_simd!(
        s,
        avx512 => {
            order_packed::<_, u64x8<_>, UnsignedWideStore, UnsignedBaseCase, 32, 0>(s, keys, order, rank);
            true
        },
        avx2 => {
            // AVX2 lacks unsigned qword min/max. A full sort amortizes a
            // single bias over all levels, whereas selection only follows
            // one child and benefits from skipping both bias passes.
            if SELECT {
                order_packed::<_, u64x4<_>, PackedStore, Avx2UnsignedLeaf, 16, 0>(s, keys, order, rank);
            } else {
                crate::sort::key::biased(bytemuck::cast_slice_mut(keys), i64::MIN, |words| {
                    order_avx2::<0>(s, words, order, None)
                });
            }
            true
        },
        portable => {
            order_packed::<_, u64x4<_>, PackedStore, UnsignedBaseCase, 16, 0>(s, keys, order, rank);
            true
        },
        scalar => false,
    )
}

#[inline(always)]
pub(in crate::sort) fn direct_sort(keys: &mut [i64], order: Order) -> bool {
    vector_order::<0, false>(keys, order, 0)
}

// Same Sort8Rows<2> network as short_base_case, without entering
// the general selection and partition dispatcher.
#[inline(always)]
fn direct_two_key_rows<S: Simd>(s: S, keys: &mut [i64], order: Order) {
    s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                crate::sort::sorting_networks::base_case::<S, i64x2<_>, 2, 8, DESC>(s, keys);
            })
        },
    );
}

// In a packed key/value record only the high group determines its rank.
// Choose the SIMD tier once for all child ranges and keep all bits together.
#[inline(always)]
pub(in crate::sort) fn vector_order<const GROUP: u32, const SELECT: bool>(
    keys: &mut [i64],
    order: Order,
    rank: usize,
) -> bool {
    // A complete short network also selects any rank. Within an equal
    // high word, ordering the payload is a valid arbitrary tie order.
    if keys.len() <= 8 {
        return crate::sort::order::with_order!(order, DESC => {
            crate::sort::sorting_networks::capped::<_, DESC>(keys)
        });
    }
    if GROUP == 0 && !SELECT && keys.len() <= 16 {
        return fairytile::select_simd!(
            s,
            simd => { direct_two_key_rows(s, keys, order); true },
            scalar => false,
        );
    }
    vector_order_at_level::<GROUP, SELECT>(keys, order, rank, fearless_simd::Level::new())
}

fn vector_order_at_level<const GROUP: u32, const SELECT: bool>(
    keys: &mut [i64],
    order: Order,
    rank: usize,
    level: fearless_simd::Level,
) -> bool {
    let rank = SELECT.then_some(rank);
    fairytile::select_simd!(
        s,
        level = level,
        avx512 => {
            if !try_short_base_case(s, keys, order, |pair, desc| fairway_simd::x86::compare_exchange_i64_pair_avx512(s, pair, desc)) {
                s.vectorize(
                    #[inline(always)]
                    || {
                        crate::sort::order::with_order!(order, DESC => {
                            recurse_lanes::<_, i64x8<_>, CappedBaseCase64, 8, GROUP, DESC>(
                                s,
                                keys,
                                rank,
                                #[inline(always)]
                                |xs, p| split_wide::<DESC, false>(s, xs, p).1,
                            )
                        })
                    },
                );
            }
            true
        },
        avx2 => {
            order_avx2::<GROUP>(s, keys, order, rank);
            true
        },
        portable => {
            order_packed::<_, i64x4<_>, PackedStore, CappedBaseCase64, 16, GROUP>(s, keys, order, rank);
            true
        },
        scalar => false,
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn order_avx2<const GROUP: u32>(s: Avx2, keys: &mut [i64], order: Order, rank: Option<usize>) {
    if try_short_base_case(s, keys, order, |pair, desc| {
        fairway_simd::x86::compare_exchange_i64_pair_avx2(s, pair, desc)
    }) {
        return;
    }
    s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                recurse_lanes::<_, i64x4<_>, CappedBaseCase64, 8, GROUP, DESC>(
                    s, keys, rank,
                    // Share the partition kernel with standalone pivot cuts.
                    #[inline(always)]
                    |xs,p| vectorize::<_,Avx2Tail,false>(s, xs, p, if DESC { Order::Descending } else { Order::Ascending }).1,
                )
            })
        },
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct UnsignedWideStore;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl PartitionStore<Avx512, u64x8<Avx512>> for UnsignedWideStore {
    #[inline(always)]
    fn pack(
        block: u64x8<Avx512>,
        mask: <u64x8<Avx512> as SimdBase<Avx512>>::Mask,
    ) -> (u64x8<Avx512>, usize) {
        // Signedness affects selection only; the existing permute moves bits.
        let (packed, count) = fairway_simd::x86::partition_i64x8_permute(
            block.token(),
            block.bitcast::<i64x8<_>>(),
            mask,
        );
        (packed.bitcast(), count)
    }

    #[inline(always)]
    fn residual<const BLOCK: usize, const DESC: bool>(
        s: Avx512,
        keys: &mut [u64],
        window: &mut CompressWindow,
        pivot: u64,
    ) {
        let pivot = u64x8::splat(s, pivot);
        window.write_tail::<_, _, 8>(
            keys,
            #[inline(always)]
            |part| {
                fairway_simd::x86::load_i64x8_prefix(s, bytemuck::cast_slice(part))
                    .bitcast::<u64x8<_>>()
            },
            #[inline(always)]
            |block, live, dst| {
                let selected = if DESC {
                    block.simd_ge(pivot)
                } else {
                    block.simd_le(pivot)
                };
                fairway_simd::x86::partition_i64x8_ends(
                    s,
                    block.bitcast::<i64x8<_>>(),
                    selected,
                    live,
                    bytemuck::cast_slice_mut(dst),
                )
            },
        );
    }
}

// Bias only the final selection tile. The partition passes work on the
// original unsigned keys; the network compares signed qwords throughout.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct Avx2UnsignedLeaf;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl BaseCase<Avx2, u64x4<Avx2>> for Avx2UnsignedLeaf {
    #[inline(always)]
    fn sort<const DESC: bool>(s: Avx2, keys: &mut [u64]) {
        if !mapped_tile::<_, false, DESC>(s, bytemuck::cast_slice_mut(keys)) {
            <GenericBaseCase as BaseCase<Avx2, u64x4<Avx2>>>::sort::<DESC>(s, keys);
        }
    }
}

#[inline(always)]
fn map_key<
    S: Simd,
    V: SimdInt<S, Element = i64>,
    const FLOAT: bool,
    const ENCODE: bool,
    const DESC: bool,
>(
    x: V,
) -> V {
    if !FLOAT {
        return x ^ i64::MIN;
    }
    map_float::<S, V, ENCODE>(x, if DESC { NAN_SPAN } else { -NAN_SPAN })
}

// A single network is sufficient for any rank in the leaf. Convert
// only at the register boundary, including the last partial row.
#[inline(always)]
fn mapped_tile<S: Simd, const FLOAT: bool, const DESC: bool>(s: S, words: &mut [i64]) -> bool {
    use fairytile::{
        network::{KeyLanes, NetworkLanes},
        register::{load_n, store_n},
    };
    // Decode the sentinel too: loading a partial row maps every lane.
    let last = if DESC { i64::MIN } else { i64::MAX };
    let padding = map_key::<_, i64x2<_>, FLOAT, false, DESC>(i64x2::splat(s, last))[0];
    macro_rules! memory {
        (load, $words:expr) => {
            map_key::<S, V<S>, FLOAT, true, DESC>(V::from_slice(s, $words))
        };
        (store, $row:expr, $words:expr) => {
            map_key::<S, V<S>, FLOAT, false, DESC>($row).store_slice($words)
        };
        (load_n, $words:expr) => {
            map_key::<S, V<S>, FLOAT, true, DESC>(load_n(s, $words, padding))
        };
        (store_n, $row:expr, $words:expr) => {
            store_n::<S, V<S>>(map_key::<S, V<S>, FLOAT, false, DESC>($row), $words)
        };
        (pad) => {
            V::splat(s, last)
        };
    }
    macro_rules! tile {
        ($v:ident, $width:literal, $rows:literal, $head:literal) => {{
            type V<T> = $v<T>;
            fairytile::sorting_network!(
                rows = $rows, lanes = $width, full_head = $head,
                ops = KeyLanes<S, DESC>, keys = words, memory = memory!,
            )
        }};
    }
    match words.len() {
        9..=16 => tile!(i64x2, 2, 8, 0),
        17..=32 if S::i64s::LEN == 2 => tile!(i64x2, 2, 16, 8),
        17..=32 => tile!(i64x4, 4, 8, 4),
        33..=64 => tile!(i64x4, 4, 16, 8),
        _ => return false,
    }
    true
}

struct UnsignedBaseCase;

impl<S: Simd, V: SimdBase<S, Element = u64>> BaseCase<S, V> for UnsignedBaseCase {
    #[inline(always)]
    fn sort<const DESC: bool>(s: S, keys: &mut [u64]) {
        use crate::sort::sorting_networks::base_case;
        match keys.len() {
            9..=16 => base_case::<_, u64x2<_>, 2, 8, DESC>(s, keys),
            17..=32 if S::u64s::LEN == 2 => base_case::<_, u64x2<_>, 2, 16, DESC>(s, keys),
            17..=32 => base_case::<_, u64x4<_>, 4, 8, DESC>(s, keys),
            33..=64 => base_case::<_, u64x4<_>, 4, 16, DESC>(s, keys),
            65..=128 if V::LEN == 8 => base_case::<_, V, 8, 16, DESC>(s, keys),
            _ => <GenericBaseCase as BaseCase<S, V>>::sort::<DESC>(s, keys),
        }
    }
}

fn order_packed<
    S: Simd,
    V: SimdBase<S, Element: super::KeyLane>,
    P: PartitionStore<S, V>,
    L: BaseCase<S, V>,
    const BLOCK: usize,
    const GROUP: u32,
>(
    s: S,
    keys: &mut [V::Element],
    order: Order,
    rank: Option<usize>,
) {
    s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                #[cfg(target_arch = "aarch64")]
                use crate::sort::vqsort::partition::partition_pipelined as split;
                #[cfg(not(target_arch = "aarch64"))]
                use partition_lanes as split;
                let cut = |xs: &mut [V::Element], p| split::<S, V, P, BLOCK, DESC>(s, xs, p);
                // Full sorts pay for a sample at every internal node. A
                // selection keeps one child, so prioritize rank accuracy.
                if cfg!(target_arch = "aarch64") && rank.is_none() {
                    recurse_lanes::<S, V, L, 4, GROUP, DESC>(s, keys, None, cut);

                } else {
                    recurse_lanes::<S, V, L, 8, GROUP, DESC>(s, keys, rank, cut);
                }
            })
        },
    );
}
