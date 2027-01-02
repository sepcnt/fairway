use core::{ffi::c_void, slice};

use fairway::hash::integer::{MaskedMoremur, MaskedTriple32, MaskedWeakTwoMul, MaskedWeakXmx};

/// The initialized buffer is writable for `len` words of the indicated kind.
#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_original_int_hash(
    kind: u32,
    bits: u32,
    key: u64,
    data: *mut c_void,
    len: usize,
) {
    macro_rules! apply {
        ($mixer:ident, $ty:ty, $($width:literal),+ $(,)?) => {{
            let data = unsafe { slice::from_raw_parts_mut(data.cast::<$ty>(), len) };
            match bits {
                $($width => $mixer::<$width>::new(key as $ty).hash_slice(data),)+
                _ => unreachable!("width not used by the pinned integer hash suite"),
            }
        }};
    }
    match kind {
        0 => apply!(MaskedTriple32, u32, 1, 7, 13, 31, 32),
        1 => apply!(MaskedWeakTwoMul, u32, 1, 7, 13, 15, 31, 32),
        2 => apply!(MaskedMoremur, u64, 1, 7, 31, 63, 64),
        3 => apply!(MaskedWeakXmx, u64, 1, 7, 31, 63, 64),
        _ => unreachable!(),
    }
}
