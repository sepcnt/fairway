//! Original PHast correctness boundary.

use core::{ffi::c_void, slice};
use fairway::hash::phast::{Key, Phast, Placement};

#[repr(C)]
struct Metadata {
    slots: usize,
    bytes: usize,
    config: usize,
    attempt: usize,
}

#[unsafe(no_mangle)]
extern "C" fn fairway_phast_placement(slots: usize, length: usize, hash: u32, seed: u32) -> u32 {
    Placement::new(slots, length)
        .expect("original PHast geometry")
        .position(hash, seed as u8)
}

unsafe fn build<K: Key>(
    keys: *const K,
    len: usize,
    payload: usize,
    workers: usize,
    meta: *mut Metadata,
) -> *mut c_void {
    if len == 0 {
        return core::ptr::null_mut();
    }
    let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(workers).build() else {
        return core::ptr::null_mut();
    };
    let Some(table) = Phast::build(unsafe { slice::from_raw_parts(keys, len) }, payload, &pool)
    else {
        return core::ptr::null_mut();
    };
    let (config, attempt) = table.build_indices();
    unsafe {
        *meta = Metadata {
            slots: table.slots(),
            bytes: table.allocated_bytes(0),
            config,
            attempt,
        };
    }
    Box::into_raw(Box::new(table)).cast()
}

macro_rules! wrapper {
    ($key:ty, $make:ident, $drop:ident, $query:ident, $batch:ident) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $make(
            keys: *const $key,
            len: usize,
            payload: usize,
            workers: usize,
            meta: *mut Metadata,
        ) -> *mut c_void {
            unsafe { build(keys, len, payload, workers, meta) }
        }
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $drop(table: *mut c_void) {
            if !table.is_null() {
                drop(unsafe { Box::from_raw(table.cast::<Phast<$key>>()) });
            }
        }
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $query(table: *const c_void, key: $key) -> u32 {
            unsafe { &*table.cast::<Phast<$key>>() }.position(key)
        }
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $batch(
            table: *const c_void,
            keys: *const $key,
            out: *mut u32,
            len: usize,
        ) {
            unsafe { &*table.cast::<Phast<$key>>() }
                .positions(unsafe { slice::from_raw_parts(keys, len) }, unsafe {
                    slice::from_raw_parts_mut(out, len)
                });
        }
    };
}

wrapper!(
    u32,
    fairway_phast32_make,
    fairway_phast32_drop,
    fairway_phast32_query,
    fairway_phast32_batch
);
wrapper!(
    u64,
    fairway_phast64_make,
    fairway_phast64_drop,
    fairway_phast64_query,
    fairway_phast64_batch
);
