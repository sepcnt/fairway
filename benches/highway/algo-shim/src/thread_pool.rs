//! FFI for the pinned ThreadPool correctness driver.
use core::num::NonZeroU32;

use fairway::thread_pool::{ShuffledIota, coprime_nonzero};

#[unsafe(no_mangle)]
extern "C" fn fairway_thread_pool_coprime(a: u32, b: u32) -> bool {
    coprime_nonzero(NonZeroU32::new(a).unwrap(), NonZeroU32::new(b).unwrap())
}

#[unsafe(no_mangle)]
extern "C" fn fairway_thread_pool_stride(size: u32, seed: u32) -> u32 {
    ShuffledIota::find_stride(NonZeroU32::new(size).unwrap(), seed).get()
}

#[unsafe(no_mangle)]
extern "C" fn fairway_thread_pool_next(size: u32, stride: u32, current: u32) -> u32 {
    ShuffledIota::advance(
        NonZeroU32::new(size).unwrap(),
        NonZeroU32::new(stride).unwrap(),
        current,
    )
}

use core::ffi::c_void;
use fairway::thread_pool::Assignments;

type Task = extern "C" fn(*const c_void, u64, usize);

#[unsafe(no_mangle)]
extern "C" fn fairway_thread_pool_assignments(workers: u32) -> *mut Assignments {
    Box::into_raw(Box::new(Assignments::new(
        NonZeroU32::new(workers).unwrap(),
    )))
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_thread_pool_reset(
    assignments: *mut Assignments,
    begin: u64,
    end: u64,
) {
    // SAFETY: the fixture owns the schedule and resets before simulating workers.
    unsafe { &mut *assignments }.reset(begin..end);
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_thread_pool_run_worker(
    assignments: *const Assignments,
    index: u32,
    ctx: *const c_void,
    task: Task,
) {
    // SAFETY: the fixture keeps the schedule and callback capture live through this call.
    unsafe { &*assignments }.run_worker(index, |item, worker| task(ctx, item, worker as usize));
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_thread_pool_free_assignments(assignments: *mut Assignments) {
    // SAFETY: the simulated worker storage releases each owned schedule once.
    drop(unsafe { Box::from_raw(assignments) });
}

use fairway::thread_pool::{EpochGate, Wait};

struct OriginalWaiter {
    gate: EpochGate,
    main: std::thread::Thread,
}

fn mode(value: u8) -> Wait {
    match value {
        0 => Wait::Block,
        1 => Wait::SharedSpin,
        _ => Wait::SeparateSpin,
    }
}

#[unsafe(no_mangle)]
extern "C" fn fairway_thread_pool_waiter(helpers: usize) -> *mut OriginalWaiter {
    Box::into_raw(Box::new(OriginalWaiter {
        gate: EpochGate::new(helpers),
        main: std::thread::current(),
    }))
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_thread_pool_wake(waiter: *const OriginalWaiter, epoch: u32, wait: u8) {
    // SAFETY: the fixture joins the publisher before destroying the waiter.
    let waiter = unsafe { &*waiter };
    waiter
        .gate
        .wake(epoch, mode(wait), core::slice::from_ref(&waiter.main));
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_thread_pool_wait(
    waiter: *const OriginalWaiter,
    helper: usize,
    epoch: u32,
    wait: u8,
) {
    // SAFETY: the waiter is owned by the fixture's shared simulated worker team.
    unsafe { &*waiter }.gate.wait(helper, epoch, mode(wait));
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_thread_pool_free_waiter(waiter: *mut OriginalWaiter) {
    // SAFETY: the last use is finished and the owned Box is reclaimed exactly once.
    drop(unsafe { Box::from_raw(waiter) });
}

mod runtime;
