//! Exclusive, sequential block permutation and boundary cleanup.

use core::cmp::Ordering;
use rayon::prelude::*;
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

struct Blocks<'a, T, const BLOCK: usize> {
    keys: &'a mut [T],
    // Rounded bucket ranges can use the final logical block even
    // when the physical array ends inside it.
    last: Option<Vec<T>>,
    last_written: bool,
}

impl<T: Copy, const BLOCK: usize> Blocks<'_, T, BLOCK> {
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

    fn clean(&mut self, bucket: Bucket, tail: &[T]) {
        if bucket.head == bucket.first_block {
            self.keys[bucket.start..bucket.end].copy_from_slice(tail);
            return;
        }
        let aligned = bucket.first_block * BLOCK;
        let full_end = bucket.head * BLOCK;
        let spill = full_end.saturating_sub(bucket.end);
        if spill != 0 {
            let physical_end = full_end.min(self.keys.len());
            self.keys
                .copy_within(bucket.end..physical_end, bucket.start);
            if physical_end < full_end {
                let from = physical_end.max(full_end - BLOCK) - (full_end - BLOCK);
                let dest = bucket.start + physical_end - bucket.end;
                self.keys[dest..dest + full_end - physical_end]
                    .copy_from_slice(&self.last.as_deref().expect("partial final block")[from..]);
            }
        }
        // An ascending cleanup never writes into another bucket's range;
        // the only full-block contents outside it lie to the right.
        let head_fill = &mut self.keys[bucket.start + spill..aligned];
        let (head, rest) = tail.split_at(head_fill.len());
        head_fill.copy_from_slice(head);
        self.keys[full_end.min(bucket.end)..bucket.end].copy_from_slice(rest);
    }
}

/// Returns exact exclusive bucket endpoints. Uses one repair block, one
/// optional partial-final block and O(buckets) pointers, never a tag per block.
pub fn partition_serial<
    T: Key + Send + Sync + 'static,
    F: Fn(T, T) -> Ordering + Sync,
    const BLOCK: usize,
    const EQUAL: bool,
>(
    keys: &mut [T],
    classifier: &Classifier<T>,
    compare: &F,
    finish_leaf: impl Fn(&mut [T]),
) -> Vec<usize> {
    let Some(stripe) = classify_stripe::<T, F, BLOCK, EQUAL>(keys, classifier, compare) else {
        return vec![0; classifier.buckets::<EQUAL>()];
    };
    let live = stripe.flushed;
    arrange::<T, F, BLOCK, EQUAL>(keys, classifier, compare, &[stripe], live, 1, finish_leaf)
}

fn arrange<
    T: Key + Send + Sync,
    F: Fn(T, T) -> Ordering + Sync,
    const BLOCK: usize,
    const EQUAL: bool,
>(
    keys: &mut [T],
    classifier: &Classifier<T>,
    compare: &F,
    stripes: &[Stripe<T, BLOCK>],
    live: usize,
    workers: usize,
    finish_leaf: impl Fn(&mut [T]),
) -> Vec<usize> {
    let mut cursor = 0;
    let live_blocks = live / BLOCK;
    let mut buckets: Vec<_> = (0..classifier.buckets::<EQUAL>())
        .map(|bucket| {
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
        })
        .collect();

    let seed = keys[0];
    let last = (!keys.len().is_multiple_of(BLOCK)).then(|| vec![seed; BLOCK]);
    let mut arena = Blocks::<T, BLOCK> {
        keys,
        last,
        last_written: false,
    };
    if workers > 1 {
        exchange_parallel::<T, F, BLOCK, EQUAL>(
            &mut arena,
            &mut buckets,
            classifier,
            compare,
            workers,
            seed,
        );
    } else {
        let mut block = vec![seed; BLOCK];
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
    let mut ends = Vec::with_capacity(buckets.len());
    let mut tail = Vec::with_capacity(stripes.len() * BLOCK);
    let last = buckets.len() - 1;
    for (i, bucket) in buckets.into_iter().enumerate() {
        ends.push(bucket.end);
        tail.clear();
        for stripe in stripes {
            tail.extend_from_slice(stripe.tail(i));
        }
        let (start, end) = (bucket.start, bucket.end);
        arena.clean(bucket, &tail);
        // Later cleanups touch only their own keys and spilled blocks to the right.
        if !EQUAL || i % 2 == 0 || i == last {
            finish_leaf(&mut arena.keys[start..end]);
        }
    }
    ends
}

/// Classify disjoint block-aligned stripes concurrently. Move only blocks
/// filling holes in the global live prefix, then exchange blocks on the same pool.
pub fn partition_stripes<
    T: Key + Send + Sync + 'static,
    F: Fn(T, T) -> Ordering + Sync,
    const BLOCK: usize,
    const EQUAL: bool,
>(
    keys: &mut [T],
    classifier: &Classifier<T>,
    compare: &F,
    workers: usize,
) -> Vec<usize> {
    if workers < 2 || keys.len() < 2 * BLOCK {
        return partition_serial::<T, F, BLOCK, EQUAL>(keys, classifier, compare, |_| {});
    }
    let width = keys.len().div_ceil(BLOCK).div_ceil(workers) * BLOCK;
    let stripes: Vec<_> = keys
        .par_chunks_mut(width)
        .map(|chunk| {
            classify_stripe::<T, F, BLOCK, EQUAL>(chunk, classifier, compare)
                .expect("nonempty stripe")
        })
        .collect();
    let live: usize = stripes.iter().map(|s| s.flushed).sum();
    normalize_prefix(keys, width, &stripes, live);
    arrange::<T, F, BLOCK, EQUAL>(keys, classifier, compare, &stripes, live, workers, |_| {})
}

fn normalize_prefix<T: Copy, const BLOCK: usize>(
    keys: &mut [T],
    width: usize,
    stripes: &[Stripe<T, BLOCK>],
    live: usize,
) {
    // Donors lie entirely beyond the desired prefix; destinations are
    // disjoint holes inside it. Runs are block-aligned and counted once.
    let mut donors = stripes.iter().enumerate().rev().filter_map(|(i, s)| {
        let start = i * width;
        let end = start + s.flushed;
        (start.max(live) < end).then(|| start.max(live)..end)
    });
    let mut donor = 0..0;
    for (i, stripe) in stripes.iter().enumerate() {
        let start = i * width;
        let mut hole = start + stripe.flushed;
        let end = (start + width).min(live);
        while hole < end {
            if donor.is_empty() {
                donor = donors.next().expect("prefix holes equal live donors");
            }
            let count = (end - hole).min(donor.len());
            let from = donor.end - count;
            keys.copy_within(from..donor.end, hole);
            hole += count;
            donor.end = from;
        }
    }
}

// Each region owns nonoverlapping blocks. Both cursors and the block
// whose ownership they transfer stay under the same region lock.
struct Region<'a, T, const BLOCK: usize> {
    blocks: &'a mut [[T; BLOCK]],
    last: Option<&'a mut [T; BLOCK]>,
    origin: usize,
    head: usize,
    live_end: usize,
    last_written: bool,
}

impl<T, const BLOCK: usize> Region<'_, T, BLOCK> {
    fn block_mut(&mut self, index: usize) -> &mut [T; BLOCK] {
        if let Some(block) = self.blocks.get_mut(index - self.origin) {
            block
        } else {
            self.last_written = true;
            self.last.as_deref_mut().expect("virtual final block")
        }
    }
}

fn exchange_parallel<
    T: Key + Send + Sync,
    F: Fn(T, T) -> Ordering + Sync,
    const BLOCK: usize,
    const EQUAL: bool,
>(
    arena: &mut Blocks<'_, T, BLOCK>,
    buckets: &mut [Bucket],
    classifier: &Classifier<T>,
    compare: &F,
    workers: usize,
    seed: T,
) {
    let (mut remainder, _) = arena.keys.as_chunks_mut::<BLOCK>();
    let physical = remainder.len();
    let mut last = arena
        .last
        .as_deref_mut()
        .map(|block| <&mut [T; BLOCK]>::try_from(block).expect("full virtual block"));
    let mut regions = Vec::with_capacity(buckets.len());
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
            origin: b.first_block,
            head: b.head,
            live_end: b.live_end,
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
                    if src.head >= src.live_end {
                        break;
                    }
                    src.live_end -= 1;
                    let index = src.live_end;
                    block.copy_from_slice(src.block_mut(index));
                }
                let mut bucket =
                    classifier.exchange_bucket::<EQUAL, F>(block[0], compare, rank_window.as_ref());
                loop {
                    let mut dst = regions[bucket].lock().expect("block exchange");
                    let index = dst.head;
                    dst.head += 1;
                    let carries_live = index < dst.live_end;
                    let slot = dst.block_mut(index);
                    if !carries_live {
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
                    drop(dst);
                    bucket = displaced;
                    core::mem::swap(&mut block, &mut other);
                }
            }
        }
    };
    (0..workers.min(regions.len()))
        .into_par_iter()
        .for_each(|_| advance());
    for (b, region) in buckets.iter_mut().zip(regions) {
        let region = region.into_inner().expect("block exchange");
        b.head = region.head;
        arena.last_written |= region.last_written;
    }
}
