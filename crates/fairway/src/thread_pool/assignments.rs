//! Balanced initial ranges with a bounded list of stealing victims per worker.

use core::{
    num::NonZeroU32,
    ops::Range,
    sync::atomic::{AtomicU64, Ordering::Relaxed},
};

use super::ShuffledIota;

const MAX_VICTIMS: usize = 4;

#[repr(align(64))]
struct Queue {
    start: u64,
    len: u64,
    reserved: AtomicU64,
    victims: [u32; MAX_VICTIMS],
}

impl Queue {
    fn new(workers: NonZeroU32, index: u32) -> Self {
        let seed = index.wrapping_mul(270).wrapping_add(257);
        let order = ShuffledIota::new(workers, seed);
        let mut victim = index;
        let victims = core::array::from_fn(|_| {
            let next = victim;
            victim = order.next_index(victim);
            next
        });
        Self {
            start: 0,
            len: 0,
            reserved: AtomicU64::new(0),
            victims,
        }
    }

    #[inline]
    fn drain(&self, mut run: impl FnMut(u64)) {
        loop {
            // As in Highway, one unsuccessful claim per visiting worker is
            // allowed. These are offsets, not absolute u64 task indices.
            let offset = self.reserved.fetch_add(1, Relaxed);
            if offset >= self.len {
                break;
            }
            run(self.start + offset);
        }
    }
}

/// The reusable, single-batch assignment of tasks to worker IDs.
///
/// This does not spawn threads or manage wait modes. The scheduler resets it
/// under exclusive access, then invokes every worker exactly once per batch.
pub struct Assignments {
    workers: Box<[Queue]>,
    begin: u64,
    tasks: u64,
}

impl Assignments {
    /// Create assignment state for the specified number of worker IDs.
    pub fn new(workers: NonZeroU32) -> Self {
        let queues = (0..workers.get())
            .map(|index| Queue::new(workers, index))
            .collect();
        Self {
            workers: queues,
            begin: 0,
            tasks: 0,
        }
    }

    /// Reset claims and divide the interval, assigning early workers the
    /// remainder in order. A reversed range is empty.
    pub fn reset(&mut self, range: Range<u64>) {
        self.begin = range.start;
        self.tasks = range.end.saturating_sub(range.start);

        let workers = self.workers.len() as u64;
        if self.tasks <= workers || workers == 1 {
            return;
        }
        let quotient = self.tasks / workers;
        let remainder = self.tasks % workers;
        let mut begin = self.begin;
        for (index, worker) in self.workers.iter_mut().enumerate() {
            worker.start = begin;
            worker.len = quotient + u64::from((index as u64) < remainder);
            *worker.reserved.get_mut() = 0;
            begin += worker.len;
        }
    }

    /// Run this worker's tasks, then try its bounded victim list. The
    /// callback is always given the executing worker's index.
    ///
    /// `index` must be a valid worker ID and be run once for each batch.
    pub fn run_worker(&self, index: u32, mut task: impl FnMut(u64, u32)) {
        let worker = &self.workers[index as usize];
        if self.workers.len() == 1 {
            for offset in 0..self.tasks {
                task(self.begin + offset, index);
            }
        } else if self.tasks <= self.workers.len() as u64 {
            if u64::from(index) < self.tasks {
                task(self.begin + u64::from(index), index);
            }
        } else {
            // Relative reservations cannot overflow: with at least two
            // workers a range is at most ceil(u64::MAX / 2), and each
            // worker can make at most one unsuccessful claim per victim.
            let count = self.workers.len().min(MAX_VICTIMS);
            for &victim in &worker.victims[..count] {
                self.workers[victim as usize].drain(|item| task(item, index));
            }
        }
    }
}
