//! Stable record sorting. Decorate the keys, never the records.
use super::{Order, Ties, sort_unstable_in, sorted_indices, vqargsort::wide};
use core::cmp::Reverse;

/// Keys for [`SimdSlice::simd_sort_by_cached_key`](crate::SimdSlice::simd_sort_by_cached_key).
///
/// Supports integers up to 64 bits, `usize`, `isize`, `bool`, `char`, `f32`,
/// `f64` and [`Reverse`] of any of these.
pub trait CachedKey: Rank {}
impl<K: Rank> CachedKey for K {}

// Ranks must fit the low 32 bits for narrow keys.
pub trait Rank: Copy {
    const NARROW: bool;
    fn rank(self, order: Order) -> u64;
}

macro_rules! integer {
    ($($ty:ty => $unsigned:ty),+ $(,)?) => {$(
        impl Rank for $ty {
            const NARROW: bool = size_of::<Self>() <= 4;
            #[inline]
            fn rank(self, order: Order) -> u64 {
                let bits = (self as $unsigned) ^ (<$ty>::MIN as $unsigned);
                match order {
                    Order::Ascending => bits as u64,
                    Order::Descending => (!bits) as u64,
                }
            }
        }
    )+};
}
integer!(
    u8 => u8, i8 => u8, u16 => u16, i16 => u16, u32 => u32, i32 => u32,
    u64 => u64, i64 => u64, usize => usize, isize => usize,
);

impl Rank for char {
    const NARROW: bool = true;
    fn rank(self, order: Order) -> u64 {
        u32::from(self).rank(order)
    }
}

impl Rank for bool {
    const NARROW: bool = true;
    fn rank(self, order: Order) -> u64 {
        u32::from(self).rank(order)
    }
}

impl Rank for f32 {
    const NARROW: bool = true;
    #[inline]
    fn rank(self, order: Order) -> u64 {
        let signed = match order {
            Order::Ascending => wide::float_rank::<false>(self),
            Order::Descending => wide::float_rank::<true>(self),
        };
        u64::from((signed ^ i32::MIN) as u32)
    }
}

impl Rank for f64 {
    const NARROW: bool = false;
    #[inline]
    fn rank(self, order: Order) -> u64 {
        match order {
            Order::Ascending => wide::rank::<false>(self),
            Order::Descending => wide::rank::<true>(self),
        }
    }
}

impl<K: Rank> Rank for Reverse<K> {
    const NARROW: bool = K::NARROW;
    #[inline]
    fn rank(self, order: Order) -> u64 {
        self.0.rank(match order {
            Order::Ascending => Order::Descending,
            Order::Descending => Order::Ascending,
        })
    }
}

pub(crate) fn sort_by_cached_key<T, K: CachedKey>(
    items: &mut [T],
    mut key: impl FnMut(&T) -> K,
    order: Order,
) {
    if items.len() < 2 {
        return;
    }
    // The source index breaks ties in input order, even when the key
    // order is reversed. Only the rank needs the signed-lane bias.
    let ranks = items.iter().map(|item| key(item).rank(order));
    if K::NARROW && u32::try_from(items.len() - 1).is_ok() {
        let mut words: Vec<_> = ranks
            .enumerate()
            .map(|(i, rank)| (((rank << 32) as i64) ^ i64::MIN) | i as i64)
            .collect();
        sort_unstable_in(&mut words, Order::Ascending);
        permute(items, &mut words, |w| w as u32 as usize, |i| i as i64);
    } else {
        // VQArgSort orders the high words first, touching the low words
        // only within ties. Cache ranks to avoid calling the key function twice.
        let keys: Vec<_> = ranks.collect();
        let mut indices = sorted_indices(&keys, Order::Ascending, Ties::OriginalOrder);
        permute(items, &mut indices, |i| i, |i| i);
    }
}

// Earlier destinations now contain their final records. Their words
// forward requests for the displaced originals to the positions they
// moved to. Reuse the index buffer instead of allocating an inverse map.
fn permute<T, W: Copy>(
    items: &mut [T],
    words: &mut [W],
    source: impl Fn(W) -> usize,
    forward: impl Fn(usize) -> W,
) {
    for i in 0..items.len() {
        let mut j = source(words[i]);
        while j < i {
            j = source(words[j]);
        }
        words[i] = forward(j);
        items.swap(i, j);
    }
}
