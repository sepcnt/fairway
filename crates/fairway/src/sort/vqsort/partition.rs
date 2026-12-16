//! In-place SIMD partitioning. The u32 path pairs misplaced lanes from disjoint
//! slices; the typed path compresses matching lanes into opposite ends.

use crate::sort::Order;
use crate::sort::traits::KeyLane;
use fairytile::CompressWindow;
use fearless_simd::{prelude::*, u32x8};

#[inline]
pub(in crate::sort) fn partition_u32(
    xs: &mut [u32],
    pivot: u32,
    order: Order,
) -> Option<(usize, usize)> {
    if xs.len() < 128 {
        return None;
    }
    fairytile::select_simd!(
        s,
        avx2 => Some(partition_blocks(s, xs, pivot, order)),
        portable => Some(partition_blocks(s, xs, pivot, order)),
        scalar => { let _ = (pivot, order); None },
    )
}

fn partition_blocks<S: Simd>(s: S, keys: &mut [u32], pivot: u32, order: Order) -> (usize, usize) {
    s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                streaming::<S, DESC>(s, keys, pivot)
            })
        },
    )
}

#[inline(always)]
fn qualifies<const EQ: bool, const DESC: bool>(x: u32, pivot: u32) -> bool {
    if EQ {
        x == pivot
    } else if DESC {
        x > pivot
    } else {
        x < pivot
    }
}

#[inline(always)]
fn lanes<S: Simd, const EQ: bool, const DESC: bool>(x: u32x8<S>, p: u32x8<S>) -> u8 {
    let mask = if EQ {
        x.simd_eq(p)
    } else if DESC {
        x.simd_gt(p)
    } else {
        x.simd_lt(p)
    };
    mask.to_bitmask() as u8
}

#[inline(always)]
fn inner<S: Simd, const DESC: bool>(s: S, keys: &mut [u32], pivot: u32) -> (usize, usize) {
    let p = u32x8::<S>::splat(s, pivot);
    let mut before = 0;
    let mut equal = 0;
    let (blocks, tail) = keys.as_chunks::<8>();
    for slice in blocks {
        let x = u32x8::<S>::from_slice(s, slice);
        before += lanes::<S, false, DESC>(x, p).count_ones() as usize;
        equal += lanes::<S, true, DESC>(x, p).count_ones() as usize;
    }
    for &x in tail {
        before += usize::from(qualifies::<false, DESC>(x, pivot));
        equal += usize::from(x == pivot);
    }
    place::<S, false, DESC>(s, keys, pivot, p, before);
    place::<S, true, DESC>(s, &mut keys[before..], pivot, p, equal);
    (before, before + equal)
}

#[derive(Default)]
struct Misplaced {
    start: usize,
    next: usize,
    remaining: u8,
}

impl Misplaced {
    #[inline(always)]
    fn take<S: Simd, const EQ: bool, const DESC: bool, const WANT: bool>(
        &mut self,
        s: S,
        xs: &[u32],
        pivot: u32,
        p: u32x8<S>,
    ) -> Option<usize> {
        while self.remaining == 0 {
            self.start = self.next;
            let rest = &xs[self.start..];
            if rest.is_empty() {
                return None;
            }
            if rest.len() >= 8 {
                let mask = lanes::<S, EQ, DESC>(u32x8::<S>::from_slice(s, &rest[..8]), p);
                self.remaining = if WANT { mask } else { !mask };
                self.next += 8;
            } else {
                for (i, &v) in rest.iter().enumerate() {
                    self.remaining |= u8::from(qualifies::<EQ, DESC>(v, pivot) == WANT) << i;
                }
                self.next = xs.len();
            }
        }
        let lane = self.remaining.trailing_zeros() as usize;
        self.remaining &= self.remaining - 1;
        Some(self.start + lane)
    }
}

#[inline(always)]
fn place<S: Simd, const EQ: bool, const DESC: bool>(
    s: S,
    xs: &mut [u32],
    pivot: u32,
    p: u32x8<S>,
    count: usize,
) {
    if count == 0 || count == xs.len() {
        return;
    }
    let (left, right) = xs.split_at_mut(count);
    let (mut a, mut b) = (Misplaced::default(), Misplaced::default());
    while let Some(i) = a.take::<S, EQ, DESC, false>(s, left, pivot, p) {
        // The preceding count makes the two misplaced populations equal.
        let j = b
            .take::<S, EQ, DESC, true>(s, right, pivot, p)
            .expect("partition cursor imbalance");
        core::mem::swap(&mut left[i], &mut right[j]);
    }
    debug_assert!(b.take::<S, EQ, DESC, true>(s, right, pivot, p).is_none());
}

// Window invariant: [out_lo..in_lo] and [in_hi..out_hi] are
// vacant. Initially each is eight lanes wide. Their widths always sum to 16
// while a body block remains. Refilling the smaller hole leaves at least
// eight free slots on both sides, enough for any split of the next vector.
struct Window {
    out_lo: usize,
    in_lo: usize,
    in_hi: usize,
    out_hi: usize,
}

impl Window {
    #[inline(always)]
    fn read<S: Simd>(&mut self, s: S, keys: &[u32]) -> u32x8<S> {
        let start = if self.in_lo - self.out_lo <= self.out_hi - self.in_hi {
            let start = self.in_lo;
            self.in_lo += 8;
            start
        } else {
            self.in_hi -= 8;
            self.in_hi
        };
        u32x8::<S>::from_slice(s, &keys[start..start + 8])
    }

    #[inline(always)]
    fn emit<S: Simd, const DESC: bool>(
        &mut self,
        keys: &mut [u32],
        x: u32x8<S>,
        pivot: u32x8<S>,
    ) -> usize {
        let eq = x.simd_eq(pivot).to_bitmask().count_ones() as usize;
        let mask = if DESC {
            x.simd_gt(pivot)
        } else {
            x.simd_lt(pivot)
        };
        let (v, n) = x.partition(mask);
        let left = self.out_lo;
        let right = self.out_hi - 8;
        // A refill leaves an eight-lane hole on each side. In the final
        // drain all inputs are staged, and the two stores coincide when
        // only one vector remains. Both would write the same vector.
        v.store_slice(&mut keys[left..left + 8]);
        if left != right {
            v.store_slice(&mut keys[right..right + 8]);
        }
        self.out_lo += n;
        self.out_hi -= 8 - n;
        eq
    }

    #[inline(always)]
    fn emit_scalar<const DESC: bool>(&mut self, keys: &mut [u32], x: u32, p: u32) {
        if qualifies::<false, DESC>(x, p) {
            keys[self.out_lo] = x;
            self.out_lo += 1;
        } else {
            self.out_hi -= 1;
            keys[self.out_hi] = x;
        }
    }
}

#[inline(always)]
fn streaming<S: Simd, const DESC: bool>(s: S, keys: &mut [u32], pivot: u32) -> (usize, usize) {
    if keys.len() < 16 {
        return inner::<S, DESC>(s, keys, pivot);
    }
    let (before, equal) = split::<S, DESC>(s, keys, pivot);
    let p = u32x8::<S>::splat(s, pivot);
    place::<S, true, DESC>(s, &mut keys[before..], pivot, p, equal);
    (before, before + equal)
}

// Splits the strict prefix and counts equals while scanning original keys.
#[inline(always)]
fn split<S: Simd, const DESC: bool>(s: S, keys: &mut [u32], pivot: u32) -> (usize, usize) {
    assert!(keys.len() >= 16);
    let n = keys.len();
    let first = u32x8::<S>::from_slice(s, &keys[..8]);
    let last = u32x8::<S>::from_slice(s, &keys[n - 8..]);
    let p = u32x8::<S>::splat(s, pivot);
    let mut w = Window {
        out_lo: 0,
        in_lo: 8,
        in_hi: n - 8,
        out_hi: n,
    };
    let mut equal = 0;
    while w.in_hi - w.in_lo >= 8 {
        let block = w.read(s, keys);
        equal += w.emit::<S, DESC>(keys, block, p);
    }
    // The at-most-seven unread items are captured before draining the holes.
    let mut tail = [0; 8];
    let count = w.in_hi - w.in_lo;
    tail[..count].copy_from_slice(&keys[w.in_lo..w.in_hi]);
    for &x in &tail[..count] {
        equal += usize::from(x == pivot);
        w.emit_scalar::<DESC>(keys, x, pivot);
    }
    equal += w.emit::<S, DESC>(keys, first, p);
    equal += w.emit::<S, DESC>(keys, last, p);
    let before = w.out_lo;
    debug_assert_eq!(before, w.out_hi);
    (before, equal)
}

pub(in crate::sort) trait PartitionStore<S: Simd, V: SimdBase<S, Element: KeyLane>>:
    Sized
{
    const PREFETCH_BANKS: bool = false;
    const OPPOSITE_REFILL: bool = false;

    fn pack(block: V, mask: V::Mask) -> (V, usize);

    #[inline(always)]
    fn on_left<const DESC: bool>(block: V, pivot: V) -> V::Mask {
        if DESC {
            block.simd_ge(pivot)
        } else {
            block.simd_le(pivot)
        }
    }

    #[inline(always)]
    fn on_left_scalar<const DESC: bool>(key: V::Element, pivot: V::Element) -> bool {
        if DESC { key >= pivot } else { key <= pivot }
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
        let mut tail = [V::Element::MIN; BLOCK];
        let rest = &keys[window.read_left..window.read_right];
        let count = rest.len();
        tail[..count].copy_from_slice(rest);
        let mut rows = tail[..count].chunks_exact(V::LEN);
        let vector_pivot = V::splat(s, pivot);
        for row in &mut rows {
            store_saved::<S, V, Self, DESC>(window, keys, V::from_slice(s, row), vector_pivot);
        }
        // The two saved banks still leave space at both ends. Commit only
        // the matching frontier; the other copy will be overwritten.
        for &key in rows.remainder() {
            let left = Self::on_left_scalar::<DESC>(key, pivot);
            keys[window.write_left] = key;
            keys[window.write_right - 1] = key;
            window.write_left += usize::from(left);
            window.write_right -= usize::from(!left);
        }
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
    fairytile::unroll!(4, drain!);
    macro_rules! drain {
        ($i:literal) => {
            store_saved::<S, V, P, DESC>(&mut window, keys, last[$i], vector_pivot)
        };
    }
    fairytile::unroll!(4, drain!);
    window.write_left
}
