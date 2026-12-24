//! Single-lane base cases from Highway's sorting_networks-inl.h. Sort each
//! column, then mirror-merge adjacent groups of columns.

use fairytile::{
    network::{KeyLanes, NetworkLanes},
    register::compare_exchange_xor as pair,
};
use fearless_simd::prelude::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::{Avx2, Avx512, i32x8, i32x16, mask32x16};

use super::traits::KeyLane;

pub(super) fn try_sort_u32(keys: &mut [u32], order: super::Order) -> bool {
    match keys.len() {
        0 | 1 => return true,
        2..=8 => (),
        _ => return false,
    }
    fairytile::select_simd!(
        s,
        avx2 => u32_base_case(s, keys, order),
        portable => u32_base_case(s, keys, order),
        scalar => keys.sort_unstable_by(|a, b| order.apply(a.cmp(b))),
    );
    true
}

fn u32_base_case<S: Simd>(s: S, keys: &mut [u32], order: super::Order) {
    s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                let mut rows = [fairytile::register::load_n::<
                    S,
                    fearless_simd::u32x8<S>,
                >(
                    s, keys, if DESC { u32::MIN } else { u32::MAX }
                )];
                tile_network::<S, _, 1, DESC>(&mut rows);
                fairytile::register::store_n::<S, _>(rows[0], keys);
            })
        },
    );
}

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

/// Highway's capped Sort3To4: one four-key register, with exactly
/// one sentinel in the three-key case.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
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

#[cfg(any(feature = "half", target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(super) fn sort_four_order<S: Simd, V: SimdBase<S, Element: KeyLane>>(
    row: V,
    order: super::Order,
) -> V {
    crate::sort::order::with_order!(order, DESC => {
        sort_four::<S, V, DESC>(row)
    })
}

#[cfg(any(feature = "half", target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(super) fn sort_two_order<S: Simd, V: SimdBase<S, Element: KeyLane>>(
    row: V,
    order: super::Order,
) -> V {
    crate::sort::order::with_order!(order, DESC => {
        pair::<S, V, 1, DESC>(row)
    })
}

#[cfg(any(feature = "half", target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn sort_four<S: Simd, V: SimdBase<S, Element: KeyLane>, const DESC: bool>(row: V) -> V {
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

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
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
pub(super) fn sort_i32x8_avx2<const DESC: bool>(s: Avx2, keys: &mut [i32]) {
    fairytile::network::capped_base_case::<_, i32x8<_>, 8, 16, DESC>(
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
pub(super) fn tile_network<S: Simd, V: SimdBase<S>, const ROWS: usize, const DESC: bool>(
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
