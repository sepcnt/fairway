use core::{ffi::c_void, ptr};

use fairway::thread_pool::{ThreadPool, Wait};

use super::Task;

#[unsafe(no_mangle)]
extern "C" fn fairway_thread_pool_new(helpers: usize) -> *mut ThreadPool {
    match ThreadPool::new(helpers) {
        Ok(pool) => Box::into_raw(Box::new(pool)),
        Err(_) => ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
extern "C" fn fairway_thread_pool_max_helpers() -> usize {
    ThreadPool::max_helpers()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_thread_pool_workers(pool: *const ThreadPool) -> usize {
    // SAFETY: the fixture retains ownership and does not mutate the pool concurrently.
    unsafe { &*pool }.workers()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_thread_pool_set_wait(pool: *mut ThreadPool, spin: bool) {
    // SAFETY: only the C++ owner changes a pool's wait mode between runs.
    unsafe { &mut *pool }.set_wait(if spin { Wait::SharedSpin } else { Wait::Block });
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_thread_pool_run(
    pool: *mut ThreadPool,
    begin: u64,
    end: u64,
    context: *const c_void,
    task: Task,
) {
    // SAFETY: the fixture retains the callback and its capture until this
    // synchronous call returns. Parallel C++ callbacks may be called from
    // different helpers and already must permit that under Highway's contract.
    let context = context.expose_provenance();
    unsafe { &mut *pool }.run(begin..end, move |item, worker| {
        task(ptr::with_exposed_provenance(context), item, worker as usize);
    });
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_thread_pool_drop(pool: *mut ThreadPool) {
    // SAFETY: the C++ owner drops this pool once, after all synchronous runs.
    drop(unsafe { Box::from_raw(pool) });
}
