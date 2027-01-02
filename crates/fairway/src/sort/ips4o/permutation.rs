//! In-place block permutation and per-bucket margin repair.

use super::driver::Team;
use core::cmp::Ordering;
use std::alloc::Allocator;
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering as AtomicOrder},
};

use super::stripe::{Classifier, Stripe, classify_stripe};
use crate::sort::Key;

struct Bucket {
    start: usize,
    end: usize,
    first_block: usize,
    block_end: usize,
    head: usize,
    live_end: usize,
}

struct Blocks<'a, T, const BLOCK: usize, A: Allocator> {
    keys: &'a mut [T],
    // Rounded bucket ranges can use the final logical block even
    // when the physical array ends inside it.
    last: Option<Vec<T, A>>,
    last_written: bool,
}

impl<T: Copy, const BLOCK: usize, A: Allocator> Blocks<'_, T, BLOCK, A> {
    fn block_mut(&mut self, index: usize) -> &mut [T] {
        let start = index * BLOCK;
        if start + BLOCK <= self.keys.len() {
            &mut self.keys[start..start + BLOCK]
        } else {
            self.last_written = true;
            self.last.as_deref_mut().expect("partial final block")
        }
    }

    fn materialize_last_prefix(&mut self) {
        if self.last_written {
            let len = self.keys.len() % BLOCK;
            let start = self.keys.len() - len;
            self.keys[start..]
                .copy_from_slice(&self.last.as_deref().expect("partial final block")[..len]);
        }
    }
}

impl Bucket {
    fn repair<T: Copy, const BLOCK: usize, A: Allocator + Clone>(
        &self,
        keys: &mut [T],
        stripes: &[Stripe<T, BLOCK, A>],
        index: usize,
    ) {
        // Only the previous bucket's spill crosses the left boundary.
        // Spills were rescued before we handed out disjoint bucket slices.
        let (mut front, mut back) = if self.head == self.first_block {
            keys.split_at_mut(keys.len())
        } else {
            let full_end = self.head * BLOCK;
            let spill = full_end.saturating_sub(self.end);
            let (prefix, suffix) = keys.split_at_mut(full_end.min(self.end) - self.start);
            (
                &mut prefix[spill..self.first_block * BLOCK - self.start],
                suffix,
            )
        };
        for stripe in stripes {
            let tail = stripe.tail(index);
            let (lo, hi) = tail.split_at(tail.len().min(front.len()));
            front[..lo.len()].copy_from_slice(lo);
            front = &mut front[lo.len()..];
            back[..hi.len()].copy_from_slice(hi);
            back = &mut back[hi.len()..];
        }
    }
}

pub(super) fn partition<
    T: Key + Send + Sync + 'static,
    F: Fn(T, T) -> Ordering + Sync,
    const BLOCK: usize,
    const EQUAL: bool,
    A: Allocator + Clone + Send + Sync,
>(
    keys: &mut [T],
    classifier: &Classifier<T, A>,
    compare: &F,
    team: Option<&Team>,
    finish: impl Fn(usize, &mut [T]) + Sync,
) {
    let classify = |xs: &mut [T]| {
        classify_stripe::<T, F, BLOCK, EQUAL, A>(xs, classifier, compare).expect("nonempty stripe")
    };
    let workers = team.map_or(1, |p| p.workers);
    let width = keys.len().div_ceil(BLOCK).div_ceil(workers);
    let mut parallel;
    let single;
    let stripes = if let Some(team) = team {
        let chunks = keys.chunks_mut(width * BLOCK);
        parallel = Vec::with_capacity_in(chunks.len(), classifier.alloc());
        parallel.resize_with(chunks.len(), || Stripe::empty(classifier.alloc()));
        team.run(chunks.zip(&mut parallel), |(xs, slot)| *slot = classify(xs));
        &parallel[..]
    } else {
        single = [classify(keys)];
        &single[..]
    };
    let mut cursor = 0;
    let live_blocks = stripes[0].flushed / BLOCK;
    let mut buckets = crate::collect_in(
        (0..classifier.buckets::<EQUAL>()).map(|bucket| {
            let count: usize = stripes.iter().map(|s| s.counts[bucket]).sum();
            let start = cursor;
            cursor += count;
            let first_block = start.div_ceil(BLOCK);
            let block_end = cursor.div_ceil(BLOCK);
            Bucket {
                start,
                end: cursor,
                first_block,
                block_end,
                head: first_block,
                live_end: live_blocks.min(block_end).max(first_block),
            }
        }),
        classifier.alloc(),
    );

    let seed = keys[0];
    let last = (!keys.len().is_multiple_of(BLOCK))
        .then(|| crate::filled_in(seed, BLOCK, classifier.alloc()));
    let mut arena = Blocks::<T, BLOCK, A> {
        keys,
        last,
        last_written: false,
    };
    if let Some(team) = team {
        exchange_parallel::<T, F, BLOCK, EQUAL, A>(
            &mut arena,
            &mut buckets,
            classifier,
            compare,
            team,
            seed,
            |index| {
                let stripe = index / width;
                index < stripe * width + stripes[stripe].flushed / BLOCK
            },
        );
    } else {
        let mut block = [seed; BLOCK];
        for source in 0..buckets.len() {
            while buckets[source].head < buckets[source].live_end {
                buckets[source].live_end -= 1;
                let origin = buckets[source].live_end;
                block.copy_from_slice(arena.block_mut(origin));
                loop {
                    let bucket = classifier.bucket::<EQUAL, F>(block[0], compare);
                    let dst = &mut buckets[bucket];
                    let slot = dst.head;
                    dst.head += 1;
                    if slot < dst.live_end {
                        arena.block_mut(slot).swap_with_slice(&mut block);
                    } else {
                        arena.block_mut(slot).copy_from_slice(&block);
                        break;
                    }
                }
            }
        }
    }
    arena.materialize_last_prefix();
    let last = buckets.len() - 1;
    let complete = |(i, bucket, keys): (usize, Bucket, &mut [T])| {
        bucket.repair(keys, stripes, i);
        if keys.len() > 1
            && if EQUAL {
                i == last || (i % 2 == 0 && !classifier.singleton_bucket::<true>(i / 2))
            } else {
                !classifier.singleton_bucket::<false>(i)
            }
        {
            finish(i, keys);
        }
    };
    let mut rest = arena.keys;
    let mut jobs = Vec::with_capacity_in(team.map_or(0, |_| buckets.len()), classifier.alloc());
    for (i, bucket) in buckets.into_iter().enumerate() {
        let n = bucket.end - bucket.start;
        if n == 0 {
            continue;
        }
        // Rescue bytes from the next bucket before either worker can sort.
        if bucket.head != bucket.first_block && bucket.head * BLOCK > bucket.end {
            let spill = bucket.head * BLOCK - bucket.end;
            let physical = spill.min(rest.len() - n);
            rest.copy_within(n..n + physical, 0);
            if physical < spill {
                let last = arena.last.as_deref().expect("partial final block");
                rest[physical..spill].copy_from_slice(&last[BLOCK - (spill - physical)..]);
            }
        }
        let (keys, tail) = rest.split_at_mut(n);
        rest = tail;
        if team.is_none() {
            complete((i, bucket, keys));
        } else {
            jobs.push((i, bucket, keys));
        }
    }
    if let Some(team) = team {
        jobs.sort_unstable_by_key(|(_, _, xs)| xs.len());
        let queue = Mutex::new(jobs);
        team.run(0..team.workers, |_| {
            loop {
                let job = queue.lock().expect("bucket jobs").pop();
                let Some(job) = job else { break };
                complete(job);
            }
        });
    }
}

// A source is read from the back under its lock. Each destination
// is detached exactly once from the front. A displaced block can then
// be read and replaced outside the lock, even across worker preemption.
#[repr(align(128))]
struct Region<'a, T, const BLOCK: usize> {
    blocks: &'a mut [[T; BLOCK]],
    last: Option<&'a mut [T; BLOCK]>,
    head: usize,
    live_end: usize,
    last_written: bool,
}

impl<'a, T, const BLOCK: usize> Region<'a, T, BLOCK> {
    fn claim(&mut self) -> (&'a mut [T; BLOCK], bool) {
        let live = self.head < self.live_end;
        self.head += 1;
        let slot = if let Some(block) = self.blocks.split_off_first_mut() {
            block
        } else {
            self.last_written = true;
            self.last.take().expect("virtual final block")
        };
        (slot, live)
    }
}

fn exchange_parallel<
    T: Key + Send + Sync,
    F: Fn(T, T) -> Ordering + Sync,
    const BLOCK: usize,
    const EQUAL: bool,
    A: Allocator + Clone + Send + Sync,
>(
    arena: &mut Blocks<'_, T, BLOCK, A>,
    buckets: &mut [Bucket],
    classifier: &Classifier<T, A>,
    compare: &F,
    team: &Team,
    seed: T,
    live: impl Fn(usize) -> bool + Sync,
) {
    let (mut remainder, _) = arena.keys.as_chunks_mut::<BLOCK>();
    let physical = remainder.len();
    let mut last = arena
        .last
        .as_deref_mut()
        .map(|block| <&mut [T; BLOCK]>::try_from(block).expect("full virtual block"));
    let mut regions = Vec::with_capacity_in(buckets.len(), classifier.alloc());
    for b in buckets.iter() {
        let count = b.block_end.min(physical) - b.first_block.min(physical);
        let (blocks, tail) = remainder.split_at_mut(count);
        remainder = tail;
        let last = if b.first_block <= physical && physical < b.block_end {
            last.take()
        } else {
            None
        };
        regions.push(Mutex::new(Region {
            blocks,
            last,
            head: b.head,
            live_end: b.block_end,
            last_written: false,
        }));
    }
    let rank_window = classifier.select_rank_window::<EQUAL>();
    let source = AtomicUsize::new(0);
    let advance = || {
        let mut buffers = [[seed; BLOCK]; 2];
        let [mut block, mut other] = buffers.each_mut();
        while let Some(region) = regions.get(source.fetch_add(1, AtomicOrder::Relaxed)) {
            loop {
                {
                    let mut src = region.lock().expect("block exchange");
                    while src.head < src.live_end && !live(src.live_end - 1) {
                        src.live_end -= 1;
                    }
                    if src.head >= src.live_end {
                        break;
                    }
                    src.live_end -= 1;
                    block.copy_from_slice(&src.blocks[src.live_end - src.head]);
                }
                let mut bucket =
                    classifier.exchange_bucket::<EQUAL, F>(block[0], compare, rank_window.as_ref());
                loop {
                    let mut dst = regions[bucket].lock().expect("block exchange");
                    let index = dst.head;
                    let (slot, carries_live) = dst.claim();
                    drop(dst);
                    if !carries_live || !live(index) {
                        slot.copy_from_slice(block);
                        break;
                    }
                    let displaced = classifier.exchange_bucket::<EQUAL, F>(
                        slot[0],
                        compare,
                        rank_window.as_ref(),
                    );
                    if displaced == bucket {
                        // Commit the slot in place and try the next sink.
                        continue;
                    }
                    other.copy_from_slice(slot);
                    slot.copy_from_slice(block);
                    bucket = displaced;
                    core::mem::swap(&mut block, &mut other);
                }
            }
        }
    };
    team.run(0..team.workers, |_| advance());
    for (b, region) in buckets.iter_mut().zip(regions) {
        let region = region.into_inner().expect("block exchange");
        b.head = region.head;
        arena.last_written |= region.last_written;
    }
}
