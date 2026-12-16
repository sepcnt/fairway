use core::ffi::c_void;
use fairway::btree::{EnumKey, TreeKey};

pub(super) trait AbiKey: TreeKey {
    fn raw(self) -> u64;
    fn decode(key: u64) -> Self;
}

macro_rules! native_key {
    ($($ty:ty),+) => {$(
        impl AbiKey for $ty {
            fn raw(self) -> u64 { self as u64 }
            fn decode(key: u64) -> Self { key as Self }
        }
    )+};
}
native_key!(i32, u32, i64, u64);

impl<K: AbiKey> AbiKey for EnumKey<K> {
    fn raw(self) -> u64 {
        self.0.raw()
    }
    fn decode(key: u64) -> Self {
        Self(K::decode(key))
    }
}

impl AbiKey for *const c_void {
    fn raw(self) -> u64 {
        self.addr() as u64
    }
    fn decode(key: u64) -> Self {
        core::ptr::with_exposed_provenance(key as usize)
    }
}
