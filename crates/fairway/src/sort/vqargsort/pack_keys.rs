//! Store 32-bit key/index pairs in the caller's index buffer.
//! Stable order compares whole words; the arbitrary order partitions by
//! just the high key bits so repeated ranks can finish as one group.

use super::wide::float_rank;
use crate::sort::{IndexOp, Order, Ties, select_nth_unstable_in, sort_unstable_in, traits::lane64};
#[cfg(target_arch = "x86_64")]
use fearless_simd::{i32x8, i32x16, prelude::*};

pub(in crate::sort) fn i32(
    keys: &[i32],
    indices: &mut [usize],
    order: Order,
    ties: Ties,
    op: IndexOp,
) -> bool {
    if compact_stable(keys, indices, order, ties, op, Some) {
        return true;
    }
    match order {
        Order::Ascending => pack_order(keys, indices, ties, op, |key| key),
        Order::Descending => pack_order(keys, indices, ties, op, |key| !key),
    }
}

// Use one signed lane per stable key/index pair when the key prefix is
// common. The unsigned index occupies the low bits in either direction.
fn compact_stable<Key: Copy>(
    keys: &[Key],
    indices: &mut [usize],
    order: Order,
    ties: Ties,
    op: IndexOp,
    rank: impl Fn(Key) -> Option<i32>,
) -> bool {
    let n = keys.len();
    // On two-qword tiers even short sorts benefit from the extra lanes.
    // Wider backends only amortize packing for large stable sorts.
    let large_stable = n >= 128 && ties == Ties::OriginalOrder;
    let compact = fairytile::select_simd!(
        s,
        avx2 => { let _ = s; large_stable },
        portable => { let _ = s; n > 16 },
        scalar => large_stable,
    );
    if !compact {
        return false;
    }
    let index_bits = usize::BITS - (n - 1).leading_zeros();
    if index_bits >= 32 {
        return false;
    }

    let key_bits = 32 - index_bits;
    let index_mask = u32::MAX >> key_bits;
    let Some(first) = rank(keys[0]) else {
        return false;
    };
    let prefix = (first as u32) >> key_bits;
    let reverse = if order == Order::Descending {
        !index_mask
    } else {
        0
    };
    let bias = reverse ^ (i32::MIN as u32);
    let words: &mut [i32] = bytemuck::cast_slice_mut(indices);
    let packed = &mut words[..n];
    for (i, (&key, slot)) in keys.iter().zip(packed.iter_mut()).enumerate() {
        let Some(key) = rank(key).map(|key| key as u32) else {
            return false;
        };
        if key >> key_bits != prefix {
            // The ordinary 64-bit path overwrites any speculative prefix.
            return false;
        }
        *slot = (((key << index_bits) ^ bias) | i as u32) as i32;
    }

    finish_compact(words, n, index_mask, op);
    true
}

#[inline(never)]
fn finish_compact(words: &mut [i32], n: usize, index_mask: u32, op: IndexOp) {
    op.apply(&mut words[..n], |keys, rank| {
        if let Some(k) = rank {
            select_nth_unstable_in(keys, k, Order::Ascending);
        } else {
            sort_unstable_in(keys, Order::Ascending);
        }
    });

    // Expand backwards so neither half of an index clobbers an unread rank.
    let low = usize::from(cfg!(target_endian = "big"));
    for i in (0..n).rev() {
        let index = words[i] as u32 & index_mask;
        words[2 * i + low] = index as i32;
        words[2 * i + (low ^ 1)] = 0;
    }
}

pub(in crate::sort) fn f32(
    keys: &[f32],
    indices: &mut [usize],
    order: Order,
    ties: Ties,
    op: IndexOp,
) -> bool {
    // Accept only exactly represented integers; retain the IEEE rank
    // for fractions, nonfinite values and values outside the signed window.
    if compact_stable(keys, indices, order, ties, op, |value| {
        let rank = value as i32;
        (f64::from(rank) == f64::from(value)).then_some(rank)
    }) {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    if keys.len() >= 16 && keys.len() <= (u32::MAX as usize) + 1 {
        let packed = bytemuck::cast_slice_mut(indices);
        if fairytile::select_simd!(
            s,
            avx512 => { pack_f32::<_, i32x16<_>>(s, keys, packed, order); true },
            avx2 => { pack_f32::<_, i32x8<_>>(s, keys, packed, order); true },
            portable => false,
            scalar => false,
        ) {
            order_and_keep(packed, ties, op);
            return true;
        }
    }
    crate::sort::order::with_order!(order, DESC => {
        pack_order(keys, indices, ties, op, float_rank::<DESC>)
    })
}

#[cfg(target_arch = "x86_64")]
fn pack_f32<S, V>(s: S, keys: &[f32], output: &mut [i64], order: Order)
where
    S: Simd,
    V: SimdInt<S, Element = i32> + SimdWiden<S>,
    V::Mask: Select<V>,
    V::Widened: SimdInt<S, Element = i64>,
{
    s.vectorize(
        #[inline(always)]
        || {
            crate::sort::order::with_order!(order, DESC => {
                pack_f32_words::<S, V, DESC>(s, keys, output)
            })
        },
    );
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn pack_f32_words<S, V, const DESC: bool>(s: S, keys: &[f32], output: &mut [i64])
where
    S: Simd,
    V: SimdInt<S, Element = i32> + SimdWiden<S>,
    V::Mask: Select<V>,
    V::Widened: SimdInt<S, Element = i64>,
{
    let words: &[i32] = bytemuck::cast_slice(keys);
    let mut source = words.chunks_exact(V::LEN);
    let mut target = output.chunks_exact_mut(V::LEN);
    let zero = V::splat(s, 0);
    let max = V::splat(s, i32::MAX);
    let exponent = V::splat(s, 0x7f80_0000);
    let offsets = V::Widened::from_fn(s, |lane| lane as i64);
    let half = V::Widened::LEN;
    let mut index = offsets;
    for (input, output) in (&mut source).zip(&mut target) {
        let raw = V::from_slice(s, input);
        let abs = raw & max;
        let bits = abs.simd_eq(zero).select(zero, raw);
        let ordered = bits ^ ((bits >> 31u32) & max);
        let ordered = if DESC { !ordered } else { ordered };
        let (lower, upper) = abs.simd_gt(exponent).select(max, ordered).widen();
        let (first, second) = output.split_at_mut(half);
        ((lower << 32u32) | index).store_slice(first);
        ((upper << 32u32) | (index + half as i64)).store_slice(second);
        index += V::LEN as i64;
    }
    let full = words.len() - source.remainder().len();
    for (i, (&raw, output)) in source
        .remainder()
        .iter()
        .zip(target.into_remainder())
        .enumerate()
    {
        let rank = float_rank::<DESC>(f32::from_bits(raw as u32));
        *output = (i64::from(rank) << 32) | (full + i) as i64;
    }
}

// One word per key, with a 32-bit source index in the low half.
fn pack<'a, T: Copy>(
    keys: &[T],
    indices: &'a mut [usize],
    rank: impl Fn(T) -> i32,
) -> Option<&'a mut [i64]> {
    if keys.len() > (u32::MAX as usize) + 1 {
        return None;
    }
    let packed: &mut [i64] = bytemuck::cast_slice_mut(indices);
    for (index, (&key, word)) in keys.iter().zip(packed.iter_mut()).enumerate() {
        *word = (i64::from(rank(key)) << 32) | index as i64;
    }
    Some(packed)
}

pub(in crate::sort) fn pack_order<Key: Copy>(
    keys: &[Key],
    indices: &mut [usize],
    ties: Ties,
    op: IndexOp,
    rank: impl Fn(Key) -> i32,
) -> bool {
    let Some(packed) = pack(keys, indices, rank) else {
        return false;
    };
    order_and_keep(packed, ties, op);
    true
}

// The high rank word and original index share one machine word. Only
// equal leading words need the low half of the rank. The low index
// always breaks exact ties in input order, even for descending keys.
pub(in crate::sort) fn wide<T: Copy>(
    keys: &[T],
    indices: &mut [usize],
    rank: impl Fn(T) -> u64,
) -> bool {
    let Some(packed) = pack(keys, indices, |key| (rank(key) >> 32) as i32 ^ i32::MIN) else {
        return false;
    };
    order_records(packed, Ties::Arbitrary, IndexOp::Sort);
    for run in packed.chunk_by_mut(|a, b| (*a >> 32) == (*b >> 32)) {
        if run.len() > 1 {
            for slot in run.iter_mut() {
                let i = *slot as u32;
                let low = rank(keys[i as usize]) as u32 ^ (1 << 31);
                *slot = (i64::from(low) << 32) | i64::from(i);
            }
            sort_unstable_in(run, Order::Ascending);
        }
    }
    keep_indices(packed);
    true
}

pub(super) fn order_and_keep(packed: &mut [i64], ties: Ties, op: IndexOp) {
    order_records(packed, ties, op);
    keep_indices(packed);
}

fn order_records(packed: &mut [i64], ties: Ties, op: IndexOp) {
    let stable = ties == Ties::OriginalOrder;
    op.apply(
        packed,
        #[inline(always)]
        |keys, rank| {
            if let Some(k) = rank {
                if stable || !lane64::vector_order::<32, true>(keys, Order::Ascending, k) {
                    select_nth_unstable_in(keys, k, Order::Ascending);
                }
            } else if stable || !lane64::vector_order::<32, false>(keys, Order::Ascending, 0) {
                sort_unstable_in(keys, Order::Ascending);
            }
        },
    );
}

fn keep_indices(packed: &mut [i64]) {
    for record in packed {
        *record &= i64::from(u32::MAX);
    }
}
