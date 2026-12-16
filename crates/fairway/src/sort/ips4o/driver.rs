//! Staged in-place IPS4o with reusable workers and the existing VQSort leaf.

use core::cmp::Ordering;
use rayon::prelude::*;

use super::{
    permutation::{partition_serial, partition_stripes},
    stripe::Classifier,
};
use crate::{
    random::Xoshiro,
    sort::{Key, Order, sort as vqsort},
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

/// Holds a bounded pool across full-sort calls. Creating a pool is not part
/// of sorting, and every parallel phase uses the same threads.
pub struct Sorter {
    pool: Option<rayon::ThreadPool>,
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
        let workers = workers.clamp(1, 8);
        let leaf_size = leaf_size.clamp(4096, 16384);
        let pool = (workers > 1)
            .then(|| rayon::ThreadPoolBuilder::new().num_threads(workers).build())
            .transpose()?;
        Ok(Self { pool, leaf_size })
    }

    pub fn sort<T: Key + Send + Sync + 'static>(&self, keys: &mut [T], order: Order) {
        if keys.len() <= 2 * self.leaf_size {
            vqsort(keys, order);
            return;
        }
        if T::sort_counted(keys, order) {
            return;
        }
        let sort = |keys: &mut [T], workers| {
            if !T::sort_compact(keys, |ranks| {
                sort_root(ranks, workers, order, self.leaf_size);
                true
            }) {
                sort_root(keys, workers, order, self.leaf_size);
            }
        };
        if let Some(pool) = &self.pool {
            pool.install(|| sort(keys, pool.current_num_threads()));
        } else {
            sort(keys, 1);
        }
    }
}

fn sort_root<T: Key + Send + Sync + 'static>(
    keys: &mut [T],
    workers: usize,
    order: Order,
    leaf_size: usize,
) {
    sort_recursive(
        keys,
        workers,
        &|a, b| T::compare(a, b, order),
        &|bucket| vqsort(bucket, order),
        keys.len() as u64,
        order,
        leaf_size,
    );
}

fn sort_recursive<T: Key + Send + Sync + 'static, F: Fn(T, T) -> Ordering + Sync>(
    keys: &mut [T],
    workers: usize,
    compare: &F,
    leaf: &(impl Fn(&mut [T]) + Sync),
    seed: u64,
    order: Order,
    leaf_size: usize,
) {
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
    let mut splitters: Vec<_> = (1..buckets).map(|i| keys[i * step - 1]).collect();
    splitters.dedup_by(|a, b| compare(*a, *b).is_eq());
    let equal = buckets - 1 - splitters.len() >= 5;
    let padded = (splitters.len() + 1).next_power_of_two() - 1;
    let highest = *splitters.last().expect("two or more sample buckets");
    splitters.resize(padded, highest);
    let classifier = Classifier::from_splitters(splitters, order);
    let finish_leaf = |bucket: &mut [T]| {
        if bucket.len() > 1 && (last_level || bucket.len() <= leaf_limit) {
            leaf(bucket);
        }
    };
    let ends = match (workers > 1, equal) {
        (true, true) => partition_stripes::<T, F, BLOCK, true>(keys, &classifier, compare, workers),
        (true, false) => {
            partition_stripes::<T, F, BLOCK, false>(keys, &classifier, compare, workers)
        }
        (false, true) => {
            partition_serial::<T, F, BLOCK, true>(keys, &classifier, compare, finish_leaf)
        }
        (false, false) => {
            partition_serial::<T, F, BLOCK, false>(keys, &classifier, compare, finish_leaf)
        }
    };
    // At the planned last level, serial margin repair already completed the
    // non-equality buckets, including those larger than the leaf heuristic.
    if workers == 1 && last_level {
        return;
    }
    let seed = rng.next_u64();
    let mut tail = keys;
    let mut start = 0;
    let last = ends.len() - 1;
    let mut jobs = Vec::with_capacity(ends.len());
    for (index, end) in ends.into_iter().enumerate() {
        let (bucket, rest) = tail.split_at_mut(end - start);
        tail = rest;
        start = end;
        if bucket.len() > 1
            && (workers > 1 || bucket.len() > leaf_limit)
            && if equal {
                index == last || (index % 2 == 0 && !classifier.singleton_bucket::<true>(index / 2))
            } else {
                !classifier.singleton_bucket::<false>(index)
            }
        {
            jobs.push((bucket, seed.wrapping_add(index as u64)));
        }
    }
    let finish = |(bucket, child_seed): (&mut [T], u64)| {
        if last_level || bucket.len() > len - len / 16 {
            leaf(bucket);
        } else {
            // Do not start nested pools. The parent distributes completed
            // buckets; each worker finishes its assigned subtree.
            sort_recursive(bucket, 1, compare, leaf, child_seed, order, leaf_size);
        }
    };
    if workers > 1 && jobs.len() > 1 {
        jobs.into_par_iter().for_each(finish);
    } else {
        jobs.into_iter().for_each(finish);
    }
}
