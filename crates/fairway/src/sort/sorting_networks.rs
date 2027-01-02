//! Single-lane base cases from Highway's sorting_networks-inl.h. Sort each
//! column, then mirror-merge adjacent groups of columns.

use fairytile::network::{KeyLanes, NetworkLanes};
use fearless_simd::prelude::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::{Avx2, Avx512, i32x8, i32x16, mask32x16};

use super::traits::KeyLane;

#[inline(always)]
pub(super) fn sort<S: Simd, V: SimdBase<S, Element: KeyLane>, const DESC: bool>(
    s: S,
    keys: &mut [V::Element],
) {
    match keys.len().div_ceil(V::LEN).next_power_of_two() {
        1 => tile::<S, V, 1, DESC>(s, keys),
        2 => tile::<S, V, 2, DESC>(s, keys),
        4 => tile::<S, V, 4, DESC>(s, keys),
        8 => tile::<S, V, 8, DESC>(s, keys),
        _ => tile::<S, V, 16, DESC>(s, keys),
    }
}

// Sort8Rows<1> treats inactive rows as LastValue. Every comparison
// is ordered from a lower to a higher row, so sentinel rows are identities.
#[inline(always)]
fn capped_eight<T: Ord + Copy, const LIVE: usize, const DESC: bool>(keys: &mut [T; LIVE]) {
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
pub(super) fn capped<T: Ord + Copy, const DESC: bool>(keys: &mut [T]) -> bool {
    let exchange = |a: T, b: T| {
        if DESC {
            (a.max(b), a.min(b))
        } else {
            (a.min(b), a.max(b))
        }
    };
    match keys {
        [] | [_] => true,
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
                5 => capped_eight::<_, 5, DESC>(keys.try_into().unwrap()),
                6 => capped_eight::<_, 6, DESC>(keys.try_into().unwrap()),
                7 => capped_eight::<_, 7, DESC>(keys.try_into().unwrap()),
                8 => capped_eight::<_, 8, DESC>(keys.try_into().unwrap()),
                _ => return false,
            }
            true
        }
    }
}

/// Highway's capped Sort3To4: one four-key register, with exactly
/// one sentinel in the three-key case.
#[inline(always)]
pub(super) fn sort3_to4<S: Simd, V: SimdBase<S, Element: KeyLane>>(
    s: S,
    keys: &mut [V::Element],
    order: super::Order,
) -> bool {
    if let Ok(row) = <&mut [V::Element; 4]>::try_from(&mut *keys) {
        s.vectorize(
            #[inline(always)]
            || sort_four_order::<S, V>(V::from_slice(s, row), order).store_slice(row),
        );
        true
    } else if let Ok(three) = <&mut [V::Element; 3]>::try_from(keys) {
        s.vectorize(
            #[inline(always)]
            || {
                let last = match order {
                    super::Order::Ascending => V::Element::MAX,
                    super::Order::Descending => V::Element::MIN,
                };
                let row = V::from_slice(s, &[three[0], three[1], three[2], last]);
                three.copy_from_slice(&sort_four_order::<S, V>(row, order).as_slice()[..3]);
            },
        );
        true
    } else {
        false
    }
}

#[inline(always)]
pub(super) fn sort_four_order<S: Simd, V: SimdBase<S, Element: KeyLane>>(
    row: V,
    order: super::Order,
) -> V {
    crate::sort::order::with_order!(order, DESC => {
        sort_four::<S, V, DESC>(row)
    })
}

#[cfg(feature = "half")]
#[inline(always)]
pub(super) fn sort_two_order<S: Simd, V: SimdBase<S, Element: KeyLane>>(
    row: V,
    order: super::Order,
) -> V {
    crate::sort::order::with_order!(order, DESC => {
        fairytile::register::compare_exchange_xor::<S, V, 1, DESC>(row)
    })
}

#[inline(always)]
fn sort_four<S: Simd, V: SimdBase<S, Element: KeyLane>, const DESC: bool>(row: V) -> V {
    use fairytile::register::compare_exchange_xor as pair;
    // Upstream layers (0,2)(1,3), then (0,1)(2,3), then only (1,2).
    let row = pair::<S, V, 1, DESC>(pair::<S, V, 2, DESC>(row));
    let middle = V::Mask::from_bitmask(row.token(), 0b0110);
    middle.select(pair::<S, V, 3, DESC>(row), row)
}

#[inline(always)]
fn tile<S: Simd, V: SimdBase<S, Element: KeyLane>, const ROWS: usize, const DESC: bool>(
    s: S,
    keys: &mut [V::Element],
) {
    let mut rows = load_tile::<S, V, ROWS, DESC>(s, keys);
    tile_network::<S, V, ROWS, DESC>(&mut rows);
    store_tile::<S, V>(keys, &rows);
}

#[inline(always)]
pub(super) fn base_case<
    S: Simd,
    V: SimdBase<S, Element: KeyLane>,
    const WIDTH: usize,
    const ROWS: usize,
    const DESC: bool,
>(
    s: S,
    keys: &mut [V::Element],
) {
    fairytile::network::capped_base_case::<S, V, WIDTH, ROWS, DESC>(
        s,
        keys,
        if DESC {
            V::Element::MIN
        } else {
            V::Element::MAX
        },
        #[inline(always)]
        |tail, padding| fairytile::register::load_n::<S, V>(s, tail, padding),
        fairytile::register::store_n::<S, V>,
    );
}

// Retain the in-register eight-column network, including its full-row
// loads. The final partial row can use AVX2's masked prefix load.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(super) fn sort_i32x8_avx2<const ROWS: usize, const DESC: bool>(s: Avx2, keys: &mut [i32]) {
    fairytile::network::capped_base_case::<_, i32x8<_>, 8, ROWS, DESC>(
        s,
        keys,
        if DESC { i32::MIN } else { i32::MAX },
        #[inline(always)]
        |tail, padding| {
            if let Some(full) = tail.first_chunk::<8>() {
                return i32x8::load_array_ref(s, full);
            }
            let indices = i32x8::from_fn(s, |lane| lane as i32);
            let live = indices.simd_lt(i32x8::splat(s, tail.len() as i32));
            live.select(
                fairway_simd::x86::load_i32x8_zero(s, tail),
                i32x8::splat(s, padding),
            )
        },
        fairytile::register::store_n::<_, i32x8<_>>,
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(super) fn sort_i32x8_avx512<const DESC: bool>(s: Avx512, keys: &mut [i32]) {
    fairytile::network::capped_base_case::<_, i32x8<_>, 8, 16, DESC>(
        s,
        keys,
        if DESC { i32::MIN } else { i32::MAX },
        #[inline(always)]
        |tail, padding| fairway_simd::x86::load_i32x8_prefix(s, tail, padding),
        #[inline(always)]
        |row, tail| fairway_simd::x86::store_i32x8_prefix(s, row, tail),
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(super) fn sort_i32x16_avx512<const DESC: bool>(s: Avx512, keys: &mut [i32]) {
    fairytile::network::capped_base_case::<_, i32x16<_>, 16, 16, DESC>(
        s,
        keys,
        if DESC { i32::MIN } else { i32::MAX },
        #[inline(always)]
        |tail, padding| {
            let row = fairway_simd::x86::load_i32x16_prefix(s, tail);
            let active = mask32x16::from_bitmask(s, (1u64 << tail.len()) - 1);
            active.select(row, i32x16::splat(s, padding))
        },
        fairytile::register::store_n::<_, i32x16<_>>,
    );
}

#[inline(always)]
pub(super) fn tile_network<
    S: Simd,
    V: SimdBase<S, Element: KeyLane>,
    const ROWS: usize,
    const DESC: bool,
>(
    rows: &mut [V; ROWS],
) {
    fairytile::base_case_networks!(
        match (V::LEN, ROWS),
        max_lanes = 16, max_rows = 16,
        ops = KeyLanes<S, DESC>, registers = rows,
    );
}

#[inline(always)]
fn load_tile<S: Simd, V: SimdBase<S, Element: KeyLane>, const ROWS: usize, const DESC: bool>(
    s: S,
    keys: &[V::Element],
) -> [V; ROWS] {
    let padding = if DESC {
        V::Element::MIN
    } else {
        V::Element::MAX
    };
    if V::LEN >= 8 {
        // The complete rows form one rectangular prefix. Materialize the
        // partial row once; do not dispatch through an array initializer
        // that checks each candidate lane and can outline the callback.
        let mut rows = [V::splat(s, padding); ROWS];
        let blocks = keys.chunks_exact(V::LEN);
        let tail = blocks.remainder();
        let full_rows = blocks.len();
        for (row, keys) in rows.iter_mut().zip(blocks) {
            *row = V::from_slice(s, keys);
        }
        if !tail.is_empty() {
            rows[full_rows] = V::from_fn(s, |lane| tail.get(lane).copied().unwrap_or(padding));
        }
        return rows;
    }
    core::array::from_fn(|i| {
        let start = i * V::LEN;
        if let Some(full) = keys.get(start..start + V::LEN) {
            V::from_slice(s, full)
        } else {
            V::from_fn(s, |lane| keys.get(start + lane).copied().unwrap_or(padding))
        }
    })
}

#[inline(always)]
fn store_tile<S: Simd, V: SimdBase<S, Element: KeyLane>>(keys: &mut [V::Element], rows: &[V]) {
    // Fixed-width stores reduce the eight-lane BaseCase cost. Preserve the
    // narrow schedule whose original warm sort measures faster.
    if V::LEN < 8 || size_of::<V::Element>() < 8 {
        for (row, destination) in rows.iter().zip(keys.chunks_mut(V::LEN)) {
            destination.copy_from_slice(&row.as_slice()[..destination.len()]);
        }
        return;
    }
    let full_len = (keys.len() / V::LEN) * V::LEN;
    let (full, tail) = keys.split_at_mut(full_len);
    for (row, destination) in rows.iter().zip(full.chunks_exact_mut(V::LEN)) {
        row.store_slice(destination);
    }
    if !tail.is_empty() {
        let full_rows = full.len() / V::LEN;
        tail.copy_from_slice(&rows[full_rows].as_slice()[..tail.len()]);
    }
}
