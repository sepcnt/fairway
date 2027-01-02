//! In-place SIMD partitioning. Compress each block into opposite ends.
use crate::sort::traits::KeyLane;
use fairway_simd::Partition;
use fairytile::CompressWindow;
use fearless_simd::prelude::*;

pub(in crate::sort) trait PartitionStore<S: Simd, V: SimdBase<S, Element: KeyLane>>:
    Sized
{
    const PREFETCH_BANKS: bool = false;
    const PREPACK_BANK: bool = false;
    const OPPOSITE_REFILL: bool = false;

    fn pack(block: V, mask: V::Mask) -> (V, usize);

    #[inline(always)]
    fn scalar_rank<const DESC: bool>(key: V::Element) -> V::Element {
        key
    }

    #[inline(always)]
    fn on_left<const DESC: bool>(block: V, pivot: V) -> V::Mask {
        if DESC {
            block.simd_ge(pivot)
        } else {
            block.simd_le(pivot)
        }
    }

    #[inline(always)]
    fn write(block: V, mask: V::Mask, left: &mut [V::Element], right: &mut [V::Element]) -> usize {
        let (packed, count) = Self::pack(block, mask);
        packed.store_slice(left);
        packed.store_slice(right);
        count
    }

    #[inline(always)]
    fn residual<const BLOCK: usize, const DESC: bool>(
        s: S,
        keys: &mut [V::Element],
        window: &mut CompressWindow,
        pivot: V::Element,
    ) {
        // read_right never crosses the saved high bank. We can snapshot
        // one full block and consume just its unread prefix.
        let count = window.read_right - window.read_left;
        let tail = *keys[window.read_left..].first_chunk::<BLOCK>().unwrap();
        let mut rows = tail[..count].chunks_exact(V::LEN);
        let vector_pivot = V::splat(s, pivot);
        for row in &mut rows {
            store_saved::<S, V, Self, DESC>(window, keys, V::from_slice(s, row), vector_pivot);
        }
        // The two saved banks still leave space at both ends. Commit only
        // the matching frontier; the other copy will be overwritten.
        for &key in rows.remainder() {
            let rank = Self::scalar_rank::<DESC>(key);
            let left = if DESC { rank >= pivot } else { rank <= pivot };
            keys[window.write_left] = key;
            keys[window.write_right - 1] = key;
            window.write_left += usize::from(left);
            window.write_right -= usize::from(!left);
        }
    }
}

pub(in crate::sort) struct NarrowStore;
impl<S: Simd, V: SimdInt<S, Element: KeyLane>> PartitionStore<S, V> for NarrowStore {
    #[inline(always)]
    fn pack(block: V, mask: V::Mask) -> (V, usize) {
        // Compress zero-fills unused lanes. Reversing the rejected group
        // puts it flush right; neither group needs to be stable.
        let packed = block.compress(mask) | block.compress(!mask).reverse();
        (packed, mask.to_bitmask().count_ones() as usize)
    }
}

pub(in crate::sort) struct PackedStore;
impl<S: Simd, V: Partition<S, Element: KeyLane>> PartitionStore<S, V> for PackedStore {
    // Overlap independent NEON table lookups before the first store
    // advances either frontier. A qword packet spans two registers.
    const PREPACK_BANK: bool = cfg!(target_arch = "aarch64") && size_of::<V::Element>() == 8;

    #[inline(always)]
    fn pack(block: V, mask: V::Mask) -> (V, usize) {
        block.partition(mask)
    }
}

#[inline(always)]
fn load4<S: Simd, V: SimdBase<S>, const BLOCK: usize>(
    s: S,
    source: &[V::Element; BLOCK],
) -> [V; 4] {
    core::array::from_fn(|i| {
        let start = i * V::LEN;
        V::from_slice(s, &source[start..start + V::LEN])
    })
}

#[inline(always)]
fn store4<
    S: Simd,
    V: SimdBase<S, Element: KeyLane>,
    P: PartitionStore<S, V>,
    const BLOCK: usize,
    const DESC: bool,
>(
    window: &mut CompressWindow,
    keys: &mut [V::Element],
    batch: [V; 4],
    pivot: V,
) {
    if P::PREPACK_BANK {
        let packets = batch.map(
            #[inline(always)]
            |v| P::pack(v, P::on_left::<DESC>(v, pivot)),
        );
        window.write_block::<_, _, BLOCK>(
            keys,
            packets,
            V::LEN,
            #[inline(always)]
            |(packed, count), left, right| {
                packed.store_slice(left);
                packed.store_slice(right);
                count
            },
        );
        return;
    }
    window.write_block::<_, _, BLOCK>(
        keys,
        batch,
        V::LEN,
        #[inline(always)]
        |block, left, right| P::write(block, P::on_left::<DESC>(block, pivot), left, right),
    );
}

#[inline(always)]
fn store_saved<
    S: Simd,
    V: SimdBase<S, Element: KeyLane>,
    P: PartitionStore<S, V>,
    const DESC: bool,
>(
    window: &mut CompressWindow,
    keys: &mut [V::Element],
    block: V,
    pivot: V,
) {
    let (packed, count) = P::pack(block, P::on_left::<DESC>(block, pivot));
    window.write_saved(keys, V::LEN, count, &packed, V::store_slice);
}

/// `BLOCK` is four vectors; the caller supplies at least two such banks.
#[inline(always)]
pub(in crate::sort) fn partition<
    S: Simd,
    V: SimdBase<S, Element: KeyLane>,
    P: PartitionStore<S, V>,
    const BLOCK: usize,
    const DESC: bool,
>(
    s: S,
    keys: &mut [V::Element],
    pivot: V::Element,
) -> usize {
    let vector_pivot = V::splat(s, pivot);
    if P::OPPOSITE_REFILL && DESC && keys.len() >= 16_384 {
        let (mut window, saved) = CompressWindow::refill_opposite_pairs::<_, _, BLOCK>(
            keys,
            |block| load4::<S, V, BLOCK>(s, block),
            #[inline(always)]
            |window, keys, batch| store4::<S, V, P, BLOCK, DESC>(window, keys, batch, vector_pivot),
        );
        P::residual::<BLOCK, DESC>(s, keys, &mut window, pivot);
        for block in saved.into_iter().flatten() {
            store_saved::<S, V, P, DESC>(&mut window, keys, block, vector_pivot);
        }
        return window.write_left;
    }
    let (mut window, first, last) = CompressWindow::refill_banks_with_prefetch::<_, _, BLOCK>(
        keys,
        P::PREFETCH_BANKS,
        |block| load4::<S, V, BLOCK>(s, block),
        #[inline(always)]
        |window, keys, batch| store4::<S, V, P, BLOCK, DESC>(window, keys, batch, vector_pivot),
    );
    P::residual::<BLOCK, DESC>(s, keys, &mut window, pivot);
    macro_rules! drain {
        ($i:literal) => {
            store_saved::<S, V, P, DESC>(&mut window, keys, first[$i], vector_pivot)
        };
    }
    // The residual is committed. Exactly two saved banks remain, so the
    // first can use the same disjoint store windows as an interior bank.
    if P::PREPACK_BANK {
        store4::<S, V, P, BLOCK, DESC>(&mut window, keys, first, vector_pivot);
    } else {
        fairytile::unroll!(4, drain!);
    }
    macro_rules! drain {
        ($i:literal) => {
            store_saved::<S, V, P, DESC>(&mut window, keys, last[$i], vector_pivot)
        };
    }
    fairytile::unroll!(4, drain!);
    window.write_left
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(in crate::sort) fn partition_pipelined<
    S: Simd,
    V: SimdBase<S, Element: KeyLane>,
    P: PartitionStore<S, V>,
    const BLOCK: usize,
    const DESC: bool,
>(
    s: S,
    keys: &mut [V::Element],
    pivot: V::Element,
) -> usize {
    let v = V::splat(s, pivot);
    // A wide split starts beyond a 64-key leaf. Freeze three banks,
    // process the fourth while loading its successor.
    let bank = |xs: &[V::Element], i| load4::<S, V, BLOCK>(s, xs[i..].first_chunk().unwrap());
    let n = keys.len();
    let mut w = CompressWindow {
        read_left: 2 * BLOCK,
        read_right: n - 2 * BLOCK,
        write_left: 0,
        write_right: n,
    };
    let a = bank(keys, 0);
    let b = bank(keys, n - BLOCK);
    let c = bank(keys, n - 2 * BLOCK);
    let mut pending = bank(keys, BLOCK);
    while w.read_right - w.read_left >= BLOCK {
        // Total space is four banks, each end has at least one bank.
        // Reading from the smaller gap leaves two or more at both ends
        // before we commit the pending bank.
        let pos = if w.read_left - w.write_left <= 2 * BLOCK {
            let at = w.read_left;
            w.read_left += BLOCK;
            at
        } else {
            w.read_right -= BLOCK;
            w.read_right
        };
        let next = bank(keys, pos);
        store4::<S, V, P, BLOCK, DESC>(&mut w, keys, pending, v);
        pending = next;
    }
    store4::<S, V, P, BLOCK, DESC>(&mut w, keys, pending, v);
    P::residual::<BLOCK, DESC>(s, keys, &mut w, pivot);
    store4::<S, V, P, BLOCK, DESC>(&mut w, keys, a, v);
    store4::<S, V, P, BLOCK, DESC>(&mut w, keys, b, v);
    for row in c {
        store_saved::<S, V, P, DESC>(&mut w, keys, row, v);
    }
    w.write_left
}
