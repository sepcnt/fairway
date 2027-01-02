//! Boundary for the pinned ShardMul correctness driver.

use core::{ffi::c_void, slice};
use fairway::hash::shardmul::ShardMul;

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_shardmul_build(
    keys: *const u64,
    len: usize,
    reserved: *const u32,
    reserved_len: usize,
    workers: usize,
    attempts: *mut u32,
) -> *mut c_void {
    let keys = unsafe { slice::from_raw_parts(keys, len) };
    let reserved = if reserved_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(reserved, reserved_len) }
    };
    let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(workers).build() else {
        return core::ptr::null_mut();
    };
    let Some(table) = ShardMul::build(keys, reserved, &pool) else {
        return core::ptr::null_mut();
    };
    unsafe { slice::from_raw_parts_mut(attempts, 16) }.copy_from_slice(table.attempts());
    Box::into_raw(Box::new(table)).cast()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_shardmul_drop(handle: *mut c_void) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle.cast::<ShardMul>()) });
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_shardmul_reduce(handle: *const c_void, key: u64) -> u32 {
    unsafe { &*handle.cast::<ShardMul>() }.reduce(key)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_shardmul_reduce_into(
    handle: *const c_void,
    keys: *const u64,
    out: *mut u32,
    len: usize,
) {
    let table = unsafe { &*handle.cast::<ShardMul>() };
    table.reduce_into(unsafe { slice::from_raw_parts(keys, len) }, unsafe {
        slice::from_raw_parts_mut(out, len)
    });
}
