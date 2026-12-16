//! Pinned Cuckoo scalar test boundary.

use core::{ffi::c_void, slice};
use fairway::hash::cuckoo::{BuildOptions, Config, FingerprintTable, Placement, Table};

enum Tables {
    Full(Table),
    Fingerprints(FingerprintTable),
    Empty,
}

#[repr(C)]
pub struct Report {
    buckets: usize,
    slots: usize,
    primary: u32,
    attempts: u32,
    greedy_remaining: u32,
}

/// # Safety
/// data contains count valid initialized keys, report is writable, and the
/// non-null returned pointer must be freed by the paired drop operation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_cuckoo_build(
    data: *const u32,
    count: usize,
    epsilon: f64,
    width: usize,
    minimum: usize,
    pow2: bool,
    policy: u32,
    attempts: u32,
    primary_only: bool,
    report: *mut Report,
) -> *mut c_void {
    let Some(config) = Config::new(count, epsilon, width, minimum, pow2) else {
        return core::ptr::null_mut();
    };
    let keys = if count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(data, count) }
    };
    let placement = match policy {
        0 => Placement::HopcroftKarp,
        1 => Placement::MinCost,
        2 => Placement::LocalSearch,
        _ => unreachable!("original placement policy"),
    };
    let Some(table) = Table::build(
        config,
        keys,
        BuildOptions {
            placement,
            attempts,
            primary_only,
        },
    ) else {
        return core::ptr::null_mut();
    };
    unsafe {
        *report = Report {
            buckets: config.buckets(),
            slots: table.slots().len(),
            primary: table.info().primary as u32,
            attempts: table.info().attempts,
            greedy_remaining: table.info().greedy_remaining as u32,
        };
    }
    Box::into_raw(Box::new(Tables::Full(table))).cast()
}

/// # Safety
/// handle is owned by the original C++ fixture.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_cuckoo_drop(handle: *mut c_void) {
    drop(unsafe { Box::from_raw(handle.cast::<Tables>()) });
}

/// # Safety
/// handle is a live exclusive table.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_cuckoo_pack(handle: *mut c_void) -> bool {
    let table = unsafe { &mut *handle.cast::<Tables>() };
    match core::mem::replace(table, Tables::Empty) {
        Tables::Full(full) => match full.into_fingerprints() {
            Some(fp) => {
                *table = Tables::Fingerprints(fp);
                true
            }
            None => false,
        },
        other => {
            *table = other;
            false
        }
    }
}

/// # Safety
/// handle is a live table.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_cuckoo_contains(handle: *const c_void, key: u32) -> bool {
    match unsafe { &*handle.cast::<Tables>() } {
        Tables::Full(x) => x.contains(key),
        Tables::Fingerprints(x) => x.contains(key),
        Tables::Empty => false,
    }
}

/// # Safety
/// handle is a live table and keys contains count readable lanes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_cuckoo_miss(
    handle: *const c_void,
    keys: *const u32,
    count: usize,
) -> u64 {
    let keys = unsafe { slice::from_raw_parts(keys, count) };
    match unsafe { &*handle.cast::<Tables>() } {
        Tables::Full(x) => x.missing_mask_native(keys),
        Tables::Fingerprints(x) => x.missing_mask_native(keys),
        Tables::Empty => u64::MAX,
    }
}

/// # Safety
/// The table is live, keys covers count input keys, and the stock workload
/// supplies nonzero lane width with starting offset and count divisible by it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_cuckoo_worker(
    handle: *const c_void,
    keys: *const u32,
    count: usize,
    start: usize,
    lanes: usize,
    native: bool,
) -> bool {
    let keys = unsafe { slice::from_raw_parts(keys, count) };
    fn verify(
        keys: &[u32],
        count: usize,
        start: usize,
        lanes: usize,
        not_found: impl Fn(&[u32]) -> u64,
    ) -> bool {
        let mut all_found = true;
        for i in (0..count).step_by(lanes) {
            let wrapped = (start + i) % count;
            all_found &= not_found(&keys[wrapped..wrapped + lanes]) == 0;
        }
        all_found
    }
    if native {
        return match unsafe { &*handle.cast::<Tables>() } {
            Tables::Full(table) => table.verify_rotated(keys, start),
            Tables::Fingerprints(table) => table.verify_rotated(keys, start),
            Tables::Empty => false,
        };
    }
    match unsafe { &*handle.cast::<Tables>() } {
        Tables::Full(table) => verify(keys, count, start, lanes, |batch| {
            table.missing_mask_staged(batch)
        }),
        Tables::Fingerprints(table) => verify(keys, count, start, lanes, |batch| {
            table.missing_mask_precomputed(batch)
        }),
        Tables::Empty => false,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn fairway_cuckoo_native_target() -> i64 {
    match fairytile::dispatch::Tier::best() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        fairytile::dispatch::Tier::Avx2(_) => 1 << 9,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        fairytile::dispatch::Tier::Avx512(_) => 1 << 6,
        _ => 0,
    }
}
