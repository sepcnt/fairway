//! Test boundary for the pinned Cuckoo2x2 operations.

use core::{ffi::c_void, slice};
use fairway::hash::cuckoo2x2::Cuckoo2x2;

#[repr(C)]
pub struct Metadata {
    buckets: usize,
    config_index: usize,
    attempt_index: usize,
}

/// # Safety
/// `keys` holds `count` readable keys and `meta` is writable. The returned
/// handle, if non-null, uniquely owns a table and must be freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_cuckoo2x2_make(
    keys: *const u32,
    count: usize,
    workers: usize,
    meta: *mut Metadata,
) -> *mut c_void {
    // SAFETY: the original driver's aligned span remains live for this call.
    let keys = if count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(keys, count) }
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .expect("original thread count");
    let Ok(set) = Cuckoo2x2::build(keys, &pool) else {
        return core::ptr::null_mut();
    };
    let stats = set.stats();
    unsafe {
        *meta = Metadata {
            buckets: set.entries().len(),
            config_index: stats.config_index,
            attempt_index: stats.attempt_index,
        };
    }
    Box::into_raw(Box::new(set)).cast()
}

/// # Safety
/// `set` was returned by the matching constructor and is not shared.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_cuckoo2x2_drop(set: *mut c_void) {
    drop(unsafe { Box::from_raw(set.cast::<Cuckoo2x2>()) });
}

/// # Safety
/// `set` points to a live table.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_cuckoo2x2_contains(set: *const c_void, key: u32) -> bool {
    unsafe { &*set.cast::<Cuckoo2x2>() }.contains(&key)
}

/// # Safety
/// `set` points to a live table, and `keys` holds `count` readable lanes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_cuckoo2x2_missing(
    set: *const c_void,
    keys: *const u32,
    count: usize,
) -> u64 {
    unsafe { &*set.cast::<Cuckoo2x2>() }.missing_mask(unsafe { slice::from_raw_parts(keys, count) })
}

/// # Safety
/// The worker count is the stock fixture's validated pool size. Free the
/// returned pool with the matching drop after all builds complete.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_cuckoo2x2_pool_new(workers: usize) -> *mut c_void {
    match rayon::ThreadPoolBuilder::new().num_threads(workers).build() {
        Ok(pool) => Box::into_raw(Box::new(pool)).cast(),
        Err(_) => core::ptr::null_mut(),
    }
}

/// # Safety
/// This handle exclusively owns a pool constructed above.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_cuckoo2x2_pool_drop(pool: *mut c_void) {
    drop(unsafe { Box::from_raw(pool.cast::<rayon::ThreadPool>()) });
}

/// # Safety
/// `pool` is live and `keys` covers `count` valid initialized keys. Free
/// the returned table with the existing table destructor when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_cuckoo2x2_build_in_pool(
    pool: *const c_void,
    keys: *const u32,
    count: usize,
) -> *mut c_void {
    let keys = unsafe { slice::from_raw_parts(keys, count) };
    let pool = unsafe { &*pool.cast::<rayon::ThreadPool>() };
    match Cuckoo2x2::build(keys, pool) {
        Ok(table) => Box::into_raw(Box::new(table)).cast(),
        Err(_) => core::ptr::null_mut(),
    }
}
