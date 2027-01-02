//! Fairway extension to VQArgSort: caller-owned 128-bit index scratch for f64.
//! Rank occupies the high lane and the original index the low lane.
use core::mem::MaybeUninit;

use crate::sort::{IndexOp, Order, Ties, traits128, vqsort::heap};

pub(in crate::sort) fn f64_order(
    keys: &[f64],
    indices: &mut [usize],
    scratch: &mut [u128],
    order: Order,
    ties: Ties,
    op: IndexOp,
) {
    crate::sort::order::with_order!(order, DESC => {
        pack::<DESC>(keys, |index, value| scratch[index] = value)
    });
    finish_f64_index_scratch(indices, scratch, ties, op);
}

#[inline]
fn pack<const DESC: bool>(keys: &[f64], mut write: impl FnMut(usize, u128)) {
    #[cfg(target_pointer_width = "64")]
    if keys.len() > 16 && u32::try_from(keys.len() - 1).is_ok() {
        let center = if keys[0] < 0.0 { 0.0 } else { 2_147_483_648.0 };
        let mut complete = true;
        for (index, &key) in keys.iter().enumerate() {
            let word = (key - center) as i32;
            // Round-trip every key. Fractional, out-of-range or nonfinite
            // input uses the original exact IEEE ranking for the entire slice.
            if f64::from(word) + center != key {
                complete = false;
                break;
            }
            let rank = if DESC { !word } else { word } as u32 ^ (1 << 31);
            write(index, (u128::from(rank) << 64) | index as u128);
        }
        if complete {
            return;
        }
    }
    for (index, &key) in keys.iter().enumerate() {
        write(index, (u128::from(rank::<DESC>(key)) << 64) | index as u128);
    }
}

/// Pack each key with its original index into caller-owned scratch.
/// This stage initializes all of the first `keys.len()` entries.
pub fn prepare_f64_index_scratch(keys: &[f64], scratch: &mut [MaybeUninit<u128>], order: Order) {
    let scratch = &mut scratch[..keys.len()];
    crate::sort::order::with_order!(order, DESC => {
        pack::<DESC>(keys, |index, value| {
            scratch[index].write(value);
        })
    })
}

/// Order initialized packed f64 records and extract their original indices.
pub fn finish_f64_index_scratch(
    indices: &mut [usize],
    scratch: &mut [u128],
    ties: Ties,
    op: IndexOp,
) {
    let indices = &mut indices[..scratch.len()];
    #[cfg(target_pointer_width = "64")]
    if scratch
        .first()
        .is_some_and(|word| *word >> 64 <= u32::MAX as u128)
    {
        // A full IEEE rank is at least the rank of an infinity (over 2^32).
        // A narrow rank is lossless and fits next to its index in one word.
        let packed: &mut [i64] = bytemuck::cast_slice_mut(indices);
        for (dst, &record) in packed.iter_mut().zip(scratch.iter()) {
            let rank = ((record >> 64) as u32 ^ (1 << 31)) as i32;
            *dst = (i64::from(rank) << 32) | i64::from(record as u32);
        }
        super::pack_keys::order_and_keep(packed, ties, op);
        return;
    }
    fairytile::const_bool!(KEY_ONLY, ties == Ties::Arbitrary, {
        op.apply(
            scratch,
            #[inline(always)]
            |keys, rank| {
                if let Some(k) = rank {
                    if !traits128::order_key128::<_, KEY_ONLY, true>(keys, Order::Ascending, k) {
                        heap::select_by(keys, k, u128::cmp);
                    }
                } else if !traits128::order_key128::<_, KEY_ONLY, false>(keys, Order::Ascending, 0)
                {
                    heap::sort_by(keys, u128::cmp);
                }
            },
        );
    });
    for (index, &record) in indices.iter_mut().zip(scratch.iter()) {
        *index = (record as u64) as usize;
    }
}

#[inline(always)]
pub(in crate::sort) fn rank<const DESC: bool>(value: f64) -> u64 {
    const SIGN: u64 = 1 << 63;
    let raw = value.to_bits();
    let abs = raw & !SIGN;
    if abs > 0x7ff0_0000_0000_0000 {
        return u64::MAX;
    }
    let raw = if abs == 0 { 0 } else { raw };
    let ordered = raw ^ if raw & SIGN == 0 { SIGN } else { u64::MAX };
    if DESC { !ordered } else { ordered }
}

#[inline(always)]
pub(in crate::sort) fn float_rank<const DESC: bool>(value: f32) -> i32 {
    let raw = value.to_bits() as i32;
    let abs = raw & i32::MAX;
    if abs > 0x7f80_0000 {
        return i32::MAX;
    }
    let bits = if abs == 0 { 0 } else { raw };
    let rank = bits ^ ((bits >> 31) & i32::MAX);
    if DESC { !rank } else { rank }
}
