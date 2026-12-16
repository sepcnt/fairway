//! Persistent helpers with a synchronous, caller-participating batch API.

use core::{
    hint::spin_loop,
    num::NonZeroU32,
    ops::Range,
    sync::atomic::{AtomicU32, Ordering},
};
use std::{
    any::Any,
    io,
    panic::{self, AssertUnwindSafe},
    sync::{Arc, Barrier, Mutex, RwLock},
    thread::{self, JoinHandle, Thread},
};

use super::{Assignments, EpochGate, Wait};

type Task = Box<dyn Fn(u64, u32) + Send + Sync>;
type Panic = Box<dyn Any + Send>;

#[repr(align(64))]
struct Completion(AtomicU32);

struct Command {
    work: Option<Task>,
    assignments: Assignments,
    next_wait: Wait,
    stop: bool,
}

struct Team {
    wake: EpochGate,
    command: RwLock<Command>,
    barrier: Barrier,
    complete: Box<[Completion]>,
    failure: Mutex<Option<Panic>>,
}

impl Team {
    fn run_worker(&self, command: &Command, index: u32) {
        if let Some(task) = &command.work
            && let Err(error) = panic::catch_unwind(AssertUnwindSafe(|| {
                command.assignments.run_worker(index, task);
            }))
        {
            let mut failure = self.failure.lock().unwrap();
            if failure.is_none() {
                *failure = Some(error);
            }
        }
    }

    fn helper(&self, index: usize) {
        let mut epoch = 1u32;
        let mut mode = Wait::Block;
        loop {
            self.wake.wait(index, epoch, mode);
            {
                let command = self.command.read().unwrap();
                if command.stop {
                    break;
                }
                self.run_worker(&command, (index + 1) as u32);
                mode = command.next_wait;
            }
            if mode == Wait::Block {
                self.barrier.wait();
            } else {
                self.complete[index].0.store(epoch, Ordering::Release);
            }
            epoch = epoch.wrapping_add(1);
        }
    }

    fn join_batch(&self, epoch: u32, mode: Wait) {
        if mode == Wait::Block {
            self.barrier.wait();
        } else {
            for worker in &self.complete {
                while worker.0.load(Ordering::Acquire) != epoch {
                    spin_loop();
                }
            }
        }
    }
}

/// A reusable range executor. Worker zero is the calling thread.
///
/// The caller runs inline for zero or one task, and when there are no helpers.
/// Parallel callbacks own their captures; this lets persistent helpers execute
/// safe Rust without extending the lifetime of stack references. Parallel
/// callbacks must not start a command on, or wait for, this same pool.
pub struct ThreadPool(Option<Parallel>);

struct Parallel {
    team: Arc<Team>,
    handles: Vec<JoinHandle<()>>,
    helpers: Vec<Thread>,
    epoch: u32,
    waiting: Wait,
    requested: Wait,
}

impl ThreadPool {
    /// Create up to the requested number of helper threads, preserving at
    /// most eight total participants, including the caller.
    pub fn new(helpers: usize) -> io::Result<Self> {
        if helpers == 0 {
            return Ok(Self(None));
        }
        match helpers.min(Self::max_helpers()) {
            0 => Ok(Self(None)),
            helpers => Parallel::new(helpers).map(|parallel| Self(Some(parallel))),
        }
    }

    /// Number of extra helpers currently permitted by the worker cap.
    pub fn max_helpers() -> usize {
        thread::available_parallelism().map_or(0, |n| n.get().min(8) - 1)
    }

    /// Number of worker IDs, including the caller.
    pub fn workers(&self) -> usize {
        self.0
            .as_ref()
            .map_or(1, |parallel| parallel.helpers.len() + 1)
    }

    /// Select the helper waiting policy. The next command wakes workers
    /// according to the old policy and publishes the new one with the job.
    pub fn set_wait(&mut self, mode: Wait) {
        if let Some(parallel) = &mut self.0 {
            parallel.requested = mode;
        }
    }

    /// Execute each element of the range and wait for all participants.
    pub fn run(&mut self, range: Range<u64>, task: impl Fn(u64, u32) + Send + Sync + 'static) {
        match &mut self.0 {
            Some(parallel) if range.end.saturating_sub(range.start) > 1 => {
                parallel.run(range, task)
            }
            _ => Self::run_inline(range, task),
        }
    }

    /// Execute a borrowed closure serially with worker ID zero.
    pub fn run_inline(range: Range<u64>, mut task: impl FnMut(u64, u32)) {
        for element in range {
            task(element, 0);
        }
    }
}

impl Parallel {
    fn new(helpers: usize) -> io::Result<Self> {
        let mut pool = Self {
            team: Arc::new(Team {
                wake: EpochGate::new(helpers),
                command: RwLock::new(Command {
                    work: None,
                    assignments: Assignments::new(NonZeroU32::new(helpers as u32 + 1).unwrap()),
                    next_wait: Wait::Block,
                    stop: false,
                }),
                barrier: Barrier::new(helpers + 1),
                complete: (0..helpers)
                    .map(|_| Completion(AtomicU32::new(0)))
                    .collect(),
                failure: Mutex::new(None),
            }),
            handles: Vec::with_capacity(helpers),
            helpers: Vec::with_capacity(helpers),
            epoch: 0,
            waiting: Wait::Block,
            requested: Wait::Block,
        };
        for index in 0..helpers {
            let team = Arc::clone(&pool.team);
            let handle = thread::Builder::new().spawn(move || team.helper(index))?;
            pool.helpers.push(handle.thread().clone());
            pool.handles.push(handle);
        }
        Ok(pool)
    }

    fn run(&mut self, range: Range<u64>, task: impl Fn(u64, u32) + Send + Sync + 'static) {
        // A layout that has been idle for a full epoch cycle must not
        // appear to have already received this command's successor.
        if (self.requested == Wait::SeparateSpin) != (self.waiting == Wait::SeparateSpin) {
            self.team.wake.prepare(self.epoch, self.requested);
        }

        // A prior blocking batch might not have used completion tokens. Clear
        // the slots before a spin-completion batch to disambiguate wraparound.
        if self.requested != Wait::Block && self.waiting == Wait::Block {
            for slot in &self.team.complete {
                slot.0.store(self.epoch, Ordering::Relaxed);
            }
        }

        {
            let mut command = self.team.command.write().unwrap();
            command.assignments.reset(range);
            command.work = Some(Box::new(task));
            command.next_wait = self.requested;
        }

        self.epoch = self.epoch.wrapping_add(1);
        self.team.wake.wake(self.epoch, self.waiting, &self.helpers);
        self.waiting = self.requested;
        {
            let command = self.team.command.read().unwrap();
            self.team.run_worker(&command, 0);
        }
        self.team.join_batch(self.epoch, self.waiting);

        // Never run user code (including the callback's destructor) while
        // holding the command lock.
        let work = self.team.command.write().unwrap().work.take();
        drop(work);
        let failure = self.team.failure.lock().unwrap().take();
        if let Some(failure) = failure {
            panic::resume_unwind(failure);
        }
    }
}

impl Drop for Parallel {
    fn drop(&mut self) {
        self.team.command.write().unwrap().stop = true;
        self.team
            .wake
            .wake(self.epoch.wrapping_add(1), self.waiting, &self.helpers);
        for helper in self.handles.drain(..) {
            let _ = helper.join();
        }
    }
}
