//! ABI forwarding only. Test inputs and assertions live in unchanged Highway sources.
use core::{ffi::c_void, slice};
use fairway::sort::{
    K32V32, K64V64, Key, Order, f16, partial_sort_unstable_in, select_nth_unstable_in,
    sort_unstable_in,
};

thread_local! {
    static IPS4O_POOL: std::cell::RefCell<Option<fairway::sort::Ips4o>> =
        const { std::cell::RefCell::new(None) };
}
static IPS4O_ACCEPTANCE_POOL: std::sync::OnceLock<fairway::sort::Ips4o> =
    std::sync::OnceLock::new();
fn create_ips4o_pool() -> fairway::sort::Ips4o {
    let base = std::env::var("FAIRWAY_IPS4O_BASE")
        .ok()
        .map_or(8192, |s| s.parse().expect("IPS4o base size in keys"));
    fairway::sort::Ips4o::with_leaf_size(4, base).expect("four fixed workers")
}
pub fn with_ips4o_bench_pool<T>(run: impl FnOnce() -> T) -> T {
    IPS4O_POOL.set(Some(create_ips4o_pool()));
    let result = run();
    IPS4O_POOL.set(None);
    result
}

fn direct<T: Key + Send + Sync + 'static, const HYBRID: bool>(
    ptr: *mut c_void,
    n: usize,
    k: usize,
    op: u32,
    order: Order,
) {
    if n == 0 {
        return;
    }
    // SAFETY: the C++ dispatcher supplies n initialized entries, exclusive
    // borrowing, and matching guard-checked alignment and native layout.
    let keys = unsafe { slice::from_raw_parts_mut(ptr.cast::<T>(), n) };
    match op {
        0 if HYBRID => IPS4O_POOL.with_borrow(|pool| {
            if let Some(pool) = pool {
                pool.sort_unstable_in(keys, order);
            } else {
                IPS4O_ACCEPTANCE_POOL
                    .get_or_init(create_ips4o_pool)
                    .sort_unstable_in(keys, order);
            }
        }),
        0 => sort_unstable_in(keys, order),
        1 => {
            select_nth_unstable_in(keys, k, order);
        }
        2 => {
            partial_sort_unstable_in(keys, k, order);
        }
        _ => unreachable!("adapter op"),
    }
}
/// # Safety
/// Pointer must own target-native ABI storage for the indicated key type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_scalar_for_upstream_test(
    kind: u32,
    op: u32,
    desc: bool,
    ptr: *mut c_void,
    n: usize,
    k: usize,
) {
    dispatch_direct::<false>(kind, op, desc, ptr, n, k);
}

/// # Safety
/// Pointer must own target-native ABI storage for the indicated key type.
pub unsafe extern "C" fn fairway_ips4o_for_upstream_test(
    kind: u32,
    op: u32,
    desc: bool,
    ptr: *mut c_void,
    n: usize,
    k: usize,
) {
    dispatch_direct::<true>(kind, op, desc, ptr, n, k);
}

fn dispatch_direct<const HYBRID: bool>(
    kind: u32,
    op: u32,
    desc: bool,
    ptr: *mut c_void,
    n: usize,
    k: usize,
) {
    let order = if desc {
        Order::Descending
    } else {
        Order::Ascending
    };
    match kind {
        0 => direct::<u16, HYBRID>(ptr, n, k, op, order),
        1 => direct::<i16, HYBRID>(ptr, n, k, op, order),
        2 => direct::<u32, HYBRID>(ptr, n, k, op, order),
        3 => direct::<i32, HYBRID>(ptr, n, k, op, order),
        4 => direct::<u64, HYBRID>(ptr, n, k, op, order),
        5 => direct::<i64, HYBRID>(ptr, n, k, op, order),
        6 => direct::<f16, HYBRID>(ptr, n, k, op, order),
        7 => direct::<f32, HYBRID>(ptr, n, k, op, order),
        8 => direct::<f64, HYBRID>(ptr, n, k, op, order),
        9 => direct::<u128, HYBRID>(ptr, n, k, op, order),
        10 => direct::<K32V32, HYBRID>(ptr, n, k, op, order),
        11 => direct::<K64V64, HYBRID>(ptr, n, k, op, order),
        _ => unreachable!("adapter type"),
    }
}
const _: () = {
    assert!(cfg!(target_endian = "little"));
    assert!(core::mem::align_of::<u128>() == 16);
    assert!(core::mem::size_of::<K32V32>() == 8);
    assert!(core::mem::size_of::<K64V64>() == 16);
};

fn indexed<T: fairway::sort::IndexKey>(
    keys: *const c_void,
    n: usize,
    out: *mut u64,
    k: usize,
    op: u32,
    order: Order,
    ties: fairway::sort::Ties,
) {
    use fairway::sort::{arg_partial_sort, arg_select, arg_sort};
    if n == 0 {
        return;
    }
    // SAFETY: pinned C++ test bridge guarantees read-only initialized keys,
    // an exclusive output buffer of n entries and a native 64-bit usize.
    let keys = unsafe { slice::from_raw_parts(keys.cast::<T>(), n) };
    let indices = unsafe { slice::from_raw_parts_mut(out.cast::<usize>(), n) };
    match op {
        0 => {
            arg_sort(keys, indices, order, ties);
        }
        1 => {
            let _ = arg_select(keys, indices, k, order, ties);
        }
        2 => {
            arg_partial_sort(keys, indices, k, order, ties);
        }
        _ => unreachable!("adapter operation"),
    }
}

/// # Safety
/// Inputs and indices must match the indicated native type and length;
/// the output is initialized and must not overlap the keys array. The
/// optional f64 scratch is n correctly aligned, distinct 128-bit slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_scalar_index_for_upstream_test(
    kind: u32,
    op: u32,
    desc: bool,
    stable: bool,
    keys: *const c_void,
    n: usize,
    k: usize,
    out: *mut u64,
    scratch: *mut c_void,
) {
    use fairway::sort::Ties;
    let order = if desc {
        Order::Descending
    } else {
        Order::Ascending
    };
    let ties = if stable {
        Ties::OriginalOrder
    } else {
        Ties::Arbitrary
    };

    if kind == 8 && n != 0 && !scratch.is_null() {
        use core::mem::MaybeUninit;
        use fairway::sort::{
            IndexOp,
            internal::{finish_f64_index_scratch, prepare_f64_index_scratch},
        };
        // SAFETY: the original ABI provides distinct arrays, n input/output
        // entries, and n 16-byte aligned scratch words for f64. Scratch need
        // not be initialized when it is first borrowed.
        let keys = unsafe { slice::from_raw_parts(keys.cast::<f64>(), n) };
        let indices = unsafe { slice::from_raw_parts_mut(out.cast::<usize>(), n) };
        let raw_scratch =
            unsafe { slice::from_raw_parts_mut(scratch.cast::<MaybeUninit<u128>>(), n) };
        prepare_f64_index_scratch(keys, raw_scratch, order);
        // SAFETY: the pack initialized all of the scratch slice before any
        // initialized reference is created; the prior borrow has ended.
        let packed = unsafe { slice::from_raw_parts_mut(scratch.cast::<u128>(), n) };
        let op = match op {
            0 => IndexOp::Sort,
            1 => IndexOp::Select(k),
            2 => IndexOp::Partial(k),
            _ => unreachable!("adapter operation"),
        };
        finish_f64_index_scratch(indices, packed, ties, op);
        return;
    }
    match kind {
        0 => indexed::<u16>(keys, n, out, k, op, order, ties),
        1 => indexed::<i16>(keys, n, out, k, op, order, ties),
        2 => indexed::<u32>(keys, n, out, k, op, order, ties),
        3 => indexed::<i32>(keys, n, out, k, op, order, ties),
        4 => indexed::<u64>(keys, n, out, k, op, order, ties),
        5 => indexed::<i64>(keys, n, out, k, op, order, ties),
        6 => indexed::<f16>(keys, n, out, k, op, order, ties),
        7 => indexed::<f32>(keys, n, out, k, op, order, ties),
        8 => indexed::<f64>(keys, n, out, k, op, order, ties),
        _ => unreachable!("adapter index kind"),
    }
}
const _: () = {
    assert!(core::mem::size_of::<usize>() == core::mem::size_of::<u64>());
    assert!(core::mem::align_of::<usize>() == core::mem::align_of::<u64>());
};

/// # Safety
/// Pointers must own initialized, matching native ABI storage. The key
/// allocation is exclusive for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_scalar_base_case(
    kind: u32,
    _op: u32,
    desc: bool,
    keys: *mut c_void,
    n: usize,
    _k: usize,
) {
    let order = if desc {
        Order::Descending
    } else {
        Order::Ascending
    };
    macro_rules! base {
        ($ty:ty) => {{
            // SAFETY: the original workload initializes n native entries.
            let keys = unsafe { slice::from_raw_parts_mut(keys.cast::<$ty>(), n) };
            fairway::sort::internal::sort_base_case(keys, order);
        }};
    }
    match kind {
        5 => base!(i64),
        7 => base!(f32),
        9 => base!(u128),
        _ => unreachable!("adapter base kind"),
    }
}

/// # Safety
/// Pointers must own initialized, matching native ABI storage. The key
/// allocation is exclusive and the pivot is a separately owned key.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_scalar_partition(
    kind: u32,
    desc: bool,
    keys: *mut c_void,
    n: usize,
    pivot: *const c_void,
) {
    let order = if desc {
        Order::Descending
    } else {
        Order::Ascending
    };
    macro_rules! partition {
        ($ty:ty) => {{
            // SAFETY: the original workload initializes n entries and copies
            // its chosen pivot into a separate, target-aligned stack buffer.
            let (keys, pivot) = unsafe {
                (
                    slice::from_raw_parts_mut(keys.cast::<$ty>(), n),
                    *pivot.cast::<$ty>(),
                )
            };
            let _ = fairway::sort::partition_by_pivot(keys, pivot, order);
        }};
    }
    match kind {
        3 => partition!(i32),
        5 => partition!(i64),
        7 => partition!(f32),
        // Packed source rows use an odd lane boundary, not a key slice.
        _ => unreachable!("adapter non-packed partition kind"),
    }
}
