//! Staged in-place IPS4o with parallel bucket repair and VQSort leaves.

use core::cmp::Ordering;
use std::alloc::{Allocator, Global};

use super::{permutation::partition, stripe::Classifier};
use crate::{
    random::Xoshiro,
    sort::{Key, Order, sort_unstable_in as vqsort},
};

const BLOCK: usize = 256;
const LEAF: usize = 8192;
const MAX_DEPTH: u32 = 8;

fn degree(len: usize, leaf_size: usize) -> usize {
    let depth = (len / leaf_size).ilog2();
    let balanced = if len > leaf_size << (2 * MAX_DEPTH) {
        MAX_DEPTH
    } else if len > leaf_size << MAX_DEPTH {
        depth.div_ceil(2)
    } else {
        depth.max(1)
    };
    1 << balanced
}

pub(super) struct Team {
    pub(super) workers: usize,
    #[cfg(not(target_os = "macos"))]
    pool: rayon::ThreadPool,
}

impl Team {
    fn new(workers: usize) -> Result<Self, rayon::ThreadPoolBuildError> {
        Ok(Self {
            workers,
            #[cfg(not(target_os = "macos"))]
            pool: rayon::ThreadPoolBuilder::new()
                .num_threads(workers - 1)
                .build()?,
        })
    }

    // One independent job per participant. No worker waits for child tasks.
    pub(super) fn run<J: Send>(&self, mut jobs: impl Iterator<Item = J>, f: impl Fn(J) + Sync) {
        let f = &f;
        // Scoped threads shortened the latency tail on oversubscribed
        // macOS runners, even with creation and joins charged to the sort.
        #[cfg(target_os = "macos")]
        std::thread::scope(|scope| {
            for job in jobs.by_ref() {
                scope.spawn(move || f(job));
            }
        });
        #[cfg(not(target_os = "macos"))]
        self.pool.in_place_scope(|scope| {
            let local = jobs.next().unwrap();
            for job in jobs {
                scope.spawn(move |_| f(job));
            }
            f(local);
        });
    }
}

/// Reusable sorting configuration. On macOS each phase uses scoped threads.
/// Elsewhere the caller takes one share of the work and the pool takes the rest.
pub struct Sorter<A: Allocator = Global> {
    alloc: A,
    team: Option<Team>,
    leaf_size: usize,
}

impl Sorter {
    pub fn new(workers: usize) -> Result<Self, rayon::ThreadPoolBuildError> {
        Self::with_leaf_size(workers, LEAF)
    }

    pub fn with_leaf_size(
        workers: usize,
        leaf_size: usize,
    ) -> Result<Self, rayon::ThreadPoolBuildError> {
        Self::with_leaf_size_in(workers, leaf_size, Global)
    }
}

impl<A: Allocator + Clone + Send + Sync> Sorter<A> {
    /// Use the supplied allocator for splitters, stripes and permutation buffers.
    pub fn new_in(workers: usize, alloc: A) -> Result<Self, rayon::ThreadPoolBuildError> {
        Self::with_leaf_size_in(workers, LEAF, alloc)
    }

    /// Return the allocator shared by the sorting phases.
    pub fn allocator(&self) -> &A {
        &self.alloc
    }

    /// Configure a leaf size and an allocator for IPS4o scratch.
    pub fn with_leaf_size_in(
        workers: usize,
        leaf_size: usize,
        alloc: A,
    ) -> Result<Self, rayon::ThreadPoolBuildError> {
        let workers = workers.clamp(1, 8);
        let leaf_size = leaf_size.clamp(4096, 16384);
        let team = (workers > 1).then(|| Team::new(workers)).transpose()?;
        Ok(Self {
            team,
            leaf_size,
            alloc,
        })
    }

    /// Sort in ascending order. Equal keys may be reordered.
    #[inline]
    pub fn sort_unstable<T: Key + Send + Sync + 'static>(&self, keys: &mut [T]) {
        self.sort_unstable_in(keys, Order::Ascending);
    }

    /// Sort in the requested order using the configured worker count.
    #[inline]
    pub fn sort_unstable_in<T: Key + Send + Sync + 'static>(&self, keys: &mut [T], order: Order) {
        T::sort_with(self, keys, order);
    }

    pub(super) fn sort_keys<T: Key + Send + Sync + 'static>(&self, keys: &mut [T], order: Order) {
        if keys.len() <= 2 * self.leaf_size {
            vqsort(keys, order);
            return;
        }
        if T::sort_counted(keys, order) {
            return;
        }
        let team = self.team.as_ref();
        if !T::sort_compact(keys, |ranks| {
            sort_root(ranks, team, order, self);
            true
        }) {
            sort_root(keys, team, order, self);
        }
    }
}

fn sort_root<T: Key + Send + Sync + 'static>(
    keys: &mut [T],
    team: Option<&Team>,
    order: Order,
    sorter: &Sorter<impl Allocator + Clone + Send + Sync>,
) {
    sort_recursive(
        keys,
        team,
        &|a, b| T::compare(a, b, order),
        &|bucket| vqsort(bucket, order),
        keys.len() as u64,
        order,
        sorter,
    );
}

fn sort_recursive<T: Key + Send + Sync + 'static, F: Fn(T, T) -> Ordering + Sync>(
    keys: &mut [T],
    team: Option<&Team>,
    compare: &F,
    leaf: &(impl Fn(&mut [T]) + Sync),
    seed: u64,
    order: Order,
    sorter: &Sorter<impl Allocator + Clone + Send + Sync>,
) {
    let leaf_size = sorter.leaf_size;
    let leaf_limit = 2 * leaf_size;
    if keys.len() <= leaf_limit {
        leaf(keys);
        return;
    }
    let len = keys.len();
    let last_level = len <= leaf_size << MAX_DEPTH;
    let buckets = degree(len, leaf_size);
    let step = (len.ilog2() as usize / 5).max(1);
    let count = step * buckets - 1;
    let mut rng = Xoshiro::new(seed);
    // Sample without replacement by swapping into a bounded prefix.
    for i in 0..count {
        let rank = ((u128::from(rng.next_u64()) * (len - i) as u128) >> 64) as usize;
        keys.swap(i, i + rank);
    }
    leaf(&mut keys[..count]);
    let mut splitters = crate::collect_in(
        (1..buckets).map(|i| keys[i * step - 1]),
        sorter.alloc.clone(),
    );
    splitters.dedup_by(|a, b| compare(*a, *b).is_eq());
    let equal = buckets - 1 - splitters.len() >= 5;
    let padded = (splitters.len() + 1).next_power_of_two() - 1;
    let highest = *splitters.last().expect("two or more sample buckets");
    splitters.resize(padded, highest);
    let classifier = Classifier::from_splitters(splitters, order);
    let seed = rng.next_u64();
    let finish = |index: usize, bucket: &mut [T]| {
        if last_level || bucket.len() <= leaf_limit || bucket.len() > len - len / 16 {
            leaf(bucket);
        } else {
            // Children run on the worker that repaired their margins.
            sort_recursive(
                bucket,
                None,
                compare,
                leaf,
                seed.wrapping_add(index as u64),
                order,
                sorter,
            );
        }
    };
    if equal {
        partition::<T, F, BLOCK, true, _>(keys, &classifier, compare, team, finish);
    } else {
        partition::<T, F, BLOCK, false, _>(keys, &classifier, compare, team, finish);
    }
}
