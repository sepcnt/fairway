//! Safe two-ended compaction for wide keys. The reserved endpoint blocks
//! ensure a full vector can be written to each side without clobbering input.

use fairway_simd::{Native, Partition};
use fairytile::CompressWindow;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
use fearless_simd::i64x2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::{Avx2, Avx512, i64x8, u64x2, u64x4, u64x8};
use fearless_simd::{i64x4, prelude::*};

use crate::sort::{
    Order,
    traits::{BaseCase, GenericBaseCase},
    vqsort::{recurse_lanes, sort_base_case},
};

const LANES: usize = 4;

pub(in crate::sort) fn partition<const EQUAL_BAND: bool>(
    keys: &mut [i64],
    pivot: i64,
    order: Order,
) -> Option<(usize, usize)> {
    if keys.len() < 128 {
        return None;
    }

    fairytile::select_simd!(
        s,
        avx512 => Some(s.vectorize(
            #[inline(always)]
            || {
                crate::sort::order::with_order!(order, DESC => {
                    split_wide::<DESC, EQUAL_BAND>(s, keys, pivot)
                })
            },
        )),
        avx2 => Some(vectorize::<_, Avx2Tail, EQUAL_BAND>(s, keys, pivot, order)),
        portable => Some(vectorize::<_, PortableTail, EQUAL_BAND>(s, keys, pivot, order)),
        scalar => { let _ = (keys, pivot, order); None },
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

    #[inline(always)]
    fn partition<const DESC: bool>(s: S, keys: &mut [i64], pivot: i64) -> usize {
        split::<S, Self, DESC, false>(s, keys, pivot).1
    }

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
    fn partition<const DESC: bool>(s: Avx2, keys: &mut [i64], pivot: i64) -> usize {
        // Share the target-feature kernel with raw partition instead of
        // generating another copy for each recursive pivot strategy.
        let order = if DESC {
            Order::Descending
        } else {
            Order::Ascending
        };
        vectorize::<_, Self, false>(s, keys, pivot, order).1
    }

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
            if if DESC { x >= pivot } else { x <= pivot } {
                keys[window.write_left] = x;
                window.write_left += 1;
            } else {
                window.write_right -= 1;
                keys[window.write_right] = x;
            }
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
        portable => network_for::<_, i64x2<_>, GenericBaseCase>(s, keys, order),
        scalar => { let _ = (keys, order); false },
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn short_base_case<S: Simd, const DESC: bool>(s: S, keys: &mut [i64]) {
    use crate::sort::sorting_networks::base_case;
    // Follow the original BaseCase's narrower register/row aspect.
    match keys.len() {
        ..=16 => base_case::<S, i64x2<_>, 2, 8, DESC>(s, keys),
        17..=32 => base_case::<S, i64x4<_>, 4, 8, DESC>(s, keys),
        _ => base_case::<S, i64x4<_>, 4, 16, DESC>(s, keys),
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct CappedBaseCase64;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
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

/// The sign-bit flip maps unsigned keys to signed ranks and is its own inverse.
pub(in crate::sort) fn unsigned_order<const SELECT: bool>(
    keys: &mut [u64],
    order: Order,
    rank: usize,
) -> bool {
    if keys.len() <= crate::sort::vqsort::INSERTION_MAX {
        return false;
    }
    let level = fearless_simd::Level::new();
    let native_unsigned = fairytile::select_simd!(
        s,
        level = level,
        avx512 => {
            order_unsigned_wide(s, keys, order, SELECT.then_some(rank));
            true
        },
        avx2 => { let _ = s; false },
        portable => { let _ = s; false },
        scalar => false,
    );
    if native_unsigned {
        return true;
    }
    let words = bytemuck::cast_slice_mut(keys);
    let flip = |words: &mut [i64]| words.iter_mut().for_each(|x| *x ^= i64::MIN);
    flip(words);
    let done = vector_order_at_level::<0, SELECT>(words, order, rank, level);
    // The scalar fallback must also see the original representation.
    flip(words);
    done
}

// Sort8Rows<1> treats inactive rows as LastValue. Every comparison
// is ordered from a lower to a higher row, so sentinel rows are identities.
#[inline(always)]
fn capped_eight_i64<const LIVE: usize, const DESC: bool>(keys: &mut [i64; LIVE]) {
    macro_rules! exchange {
        ($a:literal, $b:literal) => {
            if $b < LIVE {
                let (a, b) = (keys[$a], keys[$b]);
                if DESC {
                    (keys[$a], keys[$b]) = (a.max(b), a.min(b));
                } else {
                    (keys[$a], keys[$b]) = (a.min(b), a.max(b));
                }
            }
        };
    }
    fairytile::sort_columns!(8, exchange!);
}

// Match Highway's one-key lanes for this capped network. A last-value
// sentinel cannot affect the first three keys, so omit its exchanges.
#[inline(always)]
fn capped_i64<const DESC: bool>(keys: &mut [i64]) -> bool {
    let exchange = |a: i64, b: i64| {
        if DESC {
            (a.max(b), a.min(b))
        } else {
            (a.min(b), a.max(b))
        }
    };
    match keys {
        [a, b] => {
            (*a, *b) = exchange(*a, *b);
            true
        }
        [a, b, c] => {
            let (lo, hi) = exchange(*a, *c);
            let (a0, mid) = exchange(lo, *b);
            let (b0, c0) = exchange(mid, hi);
            (*a, *b, *c) = (a0, b0, c0);
            true
        }
        [a, b, c, d] => {
            let (lo0, hi0) = exchange(*a, *c);
            let (lo1, hi1) = exchange(*b, *d);
            let (a0, mid0) = exchange(lo0, lo1);
            let (mid1, d0) = exchange(hi0, hi1);
            let (b0, c0) = exchange(mid0, mid1);
            (*a, *b, *c, *d) = (a0, b0, c0, d0);
            true
        }
        _ => {
            match keys.len() {
                5 => capped_eight_i64::<5, DESC>(keys.try_into().unwrap()),
                6 => capped_eight_i64::<6, DESC>(keys.try_into().unwrap()),
                7 => capped_eight_i64::<7, DESC>(keys.try_into().unwrap()),
                8 => capped_eight_i64::<8, DESC>(keys.try_into().unwrap()),
                _ => return false,
            }
            true
        }
    }
}

#[inline(always)]
pub(in crate::sort) fn direct_sort(keys: &mut [i64], order: Order) -> bool {
    if (2..=8).contains(&keys.len()) {
        return crate::sort::order::with_order!(order, DESC => { capped_i64::<DESC>(keys) });
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if (9..=16).contains(&keys.len()) {
        let done = fairytile::select_simd!(
            s,
            avx512 => { direct_two_key_rows(s, keys, order); true },
            avx2 => { direct_two_key_rows(s, keys, order); true },
            portable => { let _ = s; false },
            scalar => false,
        );
        if done {
            return true;
        }
    }
    vector_order::<0, false>(keys, order, 0)
}

// Same Sort8Rows<2> network as short_base_case, without entering
// the general selection and partition dispatcher.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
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
pub(in crate::sort) fn vector_order<const GROUP: u32, const SELECT: bool>(
    keys: &mut [i64],
    order: Order,
    rank: usize,
) -> bool {
    if keys.len() < 2 {
        return true;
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
            if !try_short_base_case(s, keys, order, |pair, desc| fairway_simd::x86::compare_exchange_i64_pair_avx2(s, pair, desc)) {
                order_narrow::<_, i64x4<_>, Avx2Tail, CappedBaseCase64, GROUP>(s, keys, order, rank);
            }
            true
        },
        portable => {
            order_narrow::<_, i64x2<_>, PortableTail, GenericBaseCase, GROUP>(s, keys, order, rank);
            true
        },
        scalar => { let _ = (keys, order, rank); false },
    )
}

fn order_narrow<
    S: Native,
    V: SimdBase<S, Element = i64>,
    Tail: NarrowBackend<S>,
    L: BaseCase<S, V>,
    const GROUP: u32,
>(
    s: S,
    keys: &mut [i64],
    order: Order,
    rank: Option<usize>,
) {
    s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                recurse_lanes::<_, V, L, 8, GROUP, DESC>(
                    s,
                    keys,
                    rank,
                    #[inline(always)]
                    |xs, p| Tail::partition::<DESC>(s, xs, p),
                )
            })
        },
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct UnsignedWideStore;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl crate::sort::vqsort::partition::PartitionStore<Avx512, u64x8<Avx512>> for UnsignedWideStore {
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct UnsignedWideBaseCase;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl BaseCase<Avx512, u64x8<Avx512>> for UnsignedWideBaseCase {
    #[inline(always)]
    fn sort<const DESC: bool>(s: Avx512, keys: &mut [u64]) {
        use crate::sort::sorting_networks::base_case;
        match keys.len() {
            9..=16 => base_case::<_, u64x2<_>, 2, 8, DESC>(s, keys),
            17..=32 => base_case::<_, u64x4<_>, 4, 8, DESC>(s, keys),
            33..=64 => base_case::<_, u64x4<_>, 4, 16, DESC>(s, keys),
            65..=128 => base_case::<_, u64x8<_>, 8, 16, DESC>(s, keys),
            _ => <GenericBaseCase as BaseCase<_, u64x8<_>>>::sort::<DESC>(s, keys),
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn order_unsigned_wide(s: Avx512, keys: &mut [u64], order: Order, rank: Option<usize>) {
    s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                recurse_lanes::<_, u64x8<_>, UnsignedWideBaseCase, 8, 0, DESC>(
                    s, keys, rank,
                    #[inline(always)]
                    |xs, p| crate::sort::vqsort::partition::partition::<_, _, UnsignedWideStore, 32, DESC>(s, xs, p),
                );
            })
        },
    );
}
