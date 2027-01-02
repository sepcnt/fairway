//! Physical key encodings and capacity of a packed Highway leaf.
use super::{MAX_LEAF, TreeKey, TreeValue};
use core::mem;
use zerocopy::{Immutable, IntoBytes};
const PAYLOAD_64: usize = 488;
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, IntoBytes, Immutable)]
pub(in crate::btree) enum Mode {
    Offset8,
    Offset16,
    Offset32,
    Raw32,
    Raw64,
}

impl Mode {
    pub(in crate::btree) const fn choose<K: TreeKey>(first: u64, last: u64) -> Self {
        let span = last - first;
        if span <= u8::MAX as u64 {
            Self::Offset8
        } else if span <= u16::MAX as u64 {
            Self::Offset16
        } else if K::WIDTH == 4 {
            Self::Raw32
        } else if span <= u32::MAX as u64 {
            Self::Offset32
        } else {
            Self::Raw64
        }
    }

    pub(super) const fn width(self) -> usize {
        match self {
            Self::Offset8 => 1,
            Self::Offset16 => 2,
            Self::Offset32 | Self::Raw32 => 4,
            Self::Raw64 => 8,
        }
    }

    pub(in crate::btree) const fn is_raw_mode(self) -> bool {
        matches!(self, Self::Raw32 | Self::Raw64)
    }

    pub(in crate::btree) fn rebalance_headroom<K: TreeKey, V: TreeValue>(self) -> usize {
        Self::capacity::<K, V>(self).min(256).div_ceil(64)
    }

    const fn values_offset<V: TreeValue>(self, entries: usize) -> usize {
        (entries * self.width()).next_multiple_of(mem::align_of::<V>())
    }

    pub(in crate::btree) const fn capacity<K: TreeKey, V: TreeValue>(self) -> usize {
        self.layout::<K, V>().0
    }

    pub(super) const fn value_start<K: TreeKey, V: TreeValue>(self) -> usize {
        self.layout::<K, V>().1
    }

    // Capacity and the aligned value offset depend only on the selected
    // key width and the type pair. Compute each layout at compile time.
    const fn layout<K: TreeKey, V: TreeValue>(self) -> (usize, usize) {
        match self {
            Self::Offset8 => const { Self::Offset8.fit::<K, V>() },
            Self::Offset16 => const { Self::Offset16.fit::<K, V>() },
            Self::Offset32 | Self::Raw32 => const { Self::Offset32.fit::<K, V>() },
            Self::Raw64 => const { Self::Raw64.fit::<K, V>() },
        }
    }

    const fn fit<K: TreeKey, V: TreeValue>(self) -> (usize, usize) {
        let bytes = if K::WIDTH == 4 { MAX_LEAF } else { PAYLOAD_64 };
        let mut count = bytes / (self.width() + mem::size_of::<V>());
        while self.values_offset::<V>(count) + count * mem::size_of::<V>() > bytes {
            count -= 1;
        }
        (count, self.values_offset::<V>(count))
    }
}
