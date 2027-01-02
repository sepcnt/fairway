//! Ordered keys and bit-preserving values for packed B-tree nodes.
use core::{cmp::Reverse, mem};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};
mod sealed {
    pub trait Key {}
    pub trait Value {}
}

/// Native-width order-preserving word used in a branch separator column.
#[doc(hidden)]
pub trait BranchWord: Copy + Ord {
    const MAX: Self;
    fn narrow(storage: u64) -> Self;
    fn expand(self) -> u64;

    fn lanes32(_: &[Self]) -> Option<&[u32]> {
        None
    }
    fn lanes64(_: &[Self]) -> Option<&[i64]> {
        None
    }
}

impl BranchWord for u32 {
    const MAX: Self = u32::MAX;
    fn narrow(storage: u64) -> Self {
        storage as Self
    }
    fn expand(self) -> u64 {
        u64::from(self)
    }
    fn lanes32(words: &[Self]) -> Option<&[u32]> {
        Some(words)
    }
}

// A branch fence can use signed comparisons after biasing once at
// insertion. Leaves continue to use their original unsigned encoding.
impl BranchWord for i64 {
    const MAX: Self = i64::MAX;
    fn narrow(storage: u64) -> Self {
        (storage as i64) ^ i64::MIN
    }
    fn expand(self) -> u64 {
        (self ^ i64::MIN) as u64
    }
    fn lanes64(words: &[Self]) -> Option<&[i64]> {
        Some(words)
    }
}

#[cfg(target_pointer_width = "32")]
type PointerWord = u32;
#[cfg(target_pointer_width = "64")]
type PointerWord = i64;

/// Keys supported by the compact tree.
pub trait TreeKey: sealed::Key + Copy + Ord {
    #[doc(hidden)]
    type Word: BranchWord;
    #[doc(hidden)]
    const WIDTH: usize;
    #[doc(hidden)]
    fn storage(self) -> u64;
    #[doc(hidden)]
    fn from_storage(bits: u64) -> Self;
}

macro_rules! key {
    ($($key:ty => ($unsigned:ty, $word:ty, $sign:expr)),+ $(,)?) => {$(
        impl sealed::Key for $key {}
        impl TreeKey for $key {
            type Word = $word;
            const WIDTH: usize = mem::size_of::<$key>();
            #[inline]
            fn storage(self) -> u64 {
                ((self as $unsigned) ^ $sign) as u64
            }
            #[inline]
            fn from_storage(bits: u64) -> Self {
                ((bits as $unsigned) ^ $sign) as $key
            }
        }
    )+};
}
key!(u32 => (u32, u32, 0), i32 => (u32, u32, 1 << 31),
     u64 => (u64, i64, 0), i64 => (u64, i64, 1 << 63),
     usize => (usize, PointerWord, 0), isize => (usize, PointerWord, 1 << (usize::BITS - 1)));

// Reverse the order-preserving word, not the original signed key.
// Complementing only the live bits keeps 32-bit routes in their domain.
impl<K: TreeKey> sealed::Key for Reverse<K> {}
impl<K: TreeKey> TreeKey for Reverse<K> {
    type Word = K::Word;
    const WIDTH: usize = K::WIDTH;

    #[inline]
    fn storage(self) -> u64 {
        self.0.storage() ^ K::Word::MAX.expand()
    }

    #[inline]
    fn from_storage(bits: u64) -> Self {
        Reverse(K::from_storage(bits ^ K::Word::MAX.expand()))
    }
}

/// Storage for an enum's underlying key. Every underlying value remains
/// representable, including values with no Rust enum discriminant.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct EnumKey<K: TreeKey>(pub K);

impl<K: TreeKey> sealed::Key for EnumKey<K> {}

impl<K: TreeKey> TreeKey for EnumKey<K> {
    type Word = K::Word;
    const WIDTH: usize = K::WIDTH;

    fn storage(self) -> u64 {
        self.0.storage()
    }

    fn from_storage(bits: u64) -> Self {
        Self(K::from_storage(bits))
    }
}

impl<T> sealed::Key for *const T {}
impl<T> TreeKey for *const T {
    type Word = PointerWord;
    const WIDTH: usize = mem::size_of::<usize>();
    fn storage(self) -> u64 {
        self.expose_provenance() as u64
    }
    fn from_storage(bits: u64) -> Self {
        core::ptr::with_exposed_provenance(bits as usize)
    }
}

impl<T> sealed::Key for *mut T {}
impl<T> TreeKey for *mut T {
    type Word = PointerWord;
    const WIDTH: usize = mem::size_of::<usize>();
    fn storage(self) -> u64 {
        self.expose_provenance() as u64
    }
    fn from_storage(bits: u64) -> Self {
        core::ptr::with_exposed_provenance_mut(bits as usize)
    }
}

/// Fixed-width, bit-preserving values accepted by packed map leaves.
pub trait TreeValue:
    sealed::Value + Copy + Default + FromBytes + IntoBytes + Immutable + KnownLayout
{
    #[doc(hidden)]
    fn read(bytes: &[u8]) -> Self;
    #[doc(hidden)]
    fn write(self, bytes: &mut [u8]);
}

macro_rules! value {
    ($($v:ty),+ $(,)?) => {$(
        impl sealed::Value for $v {}
        impl TreeValue for $v {
            #[inline]
            fn read(bytes: &[u8]) -> Self {
                <$v>::from_ne_bytes(bytes.try_into().unwrap())
            }
            #[inline]
            fn write(self, bytes: &mut [u8]) {
                bytes.copy_from_slice(&self.to_ne_bytes());
            }
        }
    )+};
}
value!(u32, i32, u64, i64, usize, isize, f32, f64);
impl sealed::Value for () {}
impl TreeValue for () {
    fn read(_: &[u8]) -> Self {}
    fn write(self, _: &mut [u8]) {}
}
