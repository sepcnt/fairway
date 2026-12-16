//! Stock largest-bucket-first placement with bounded one-bucket swaps.

use rayon::prelude::*;

use super::{
    Config, Key, Phast, Placement,
    seed_rows::{self, Row, SEEDS},
};
use crate::random::AesCtrEngine;

const ATTEMPTS: usize = 512;
const MAX_KEYS_PER_BUCKET: usize = 32;
const SCAN_WINDOW: usize = 50_000;
const MAX_SWAPS: usize = 20;

fn configs(keys: usize, payload: usize, workers: usize) -> Option<(Vec<(Config, usize)>, usize)> {
    let prior = 1 << keys.ilog2();
    let ratio = keys as f64 / prior as f64;
    let per_bucket: &[usize] = if ratio < 1.3 {
        &[3]
    } else if ratio > 1.7 {
        &[2]
    } else {
        &[3, 2]
    };
    let minimum = match keys {
        1..=63 => (prior / 2).max(1),
        64..=1299 => 64,
        1300..=9499 => 128,
        9500..=11999 => 256,
        12000..=139999 => 512,
        _ => 2048,
    };
    let mut result = Vec::new();
    let replicas = (workers / (14 * per_bucket.len()))
        .next_power_of_two()
        .min(ATTEMPTS);
    let mut base = 0;
    for &density in per_bucket {
        let buckets = (keys / density).next_power_of_two();
        for headroom in [101, 102, 103, 104, 110, 115, 120] {
            for length in [minimum, minimum * 2] {
                let slots = (keys.checked_mul(headroom)? / 100 + 1).max(length);
                let placement = Placement::new(slots, length)?;
                let config = Config {
                    slots,
                    buckets,
                    placement,
                };
                result.extend((0..replicas).map(|rep| (config, base + rep)));
                base += ATTEMPTS;
            }
        }
    }
    result.sort_by_key(|(config, _)| config.bytes(payload));
    Some((result, replicas))
}

pub(super) fn build<K: Key>(
    keys: &[K],
    payload: usize,
    pool: &rayon::ThreadPool,
) -> Option<Phast<K>> {
    if keys.is_empty() {
        return None;
    }
    let workers = pool.current_num_threads();
    let (configs, replicas) = configs(keys.len(), payload, workers)?;
    let rng = AesCtrEngine::deterministic();
    let validation_key = rng.word(0, 0);
    let mut uniqueness: Vec<_> = keys.iter().map(|&key| key.hash(validation_key)).collect();
    uniqueness.sort_unstable();
    if uniqueness.windows(2).any(|pair| pair[0] == pair[1]) {
        return None;
    }
    drop(uniqueness);

    let mut builders: Vec<_> = (0..workers).map(|_| Builder::default()).collect();
    for (batch, group) in configs.chunks(workers).enumerate() {
        for attempt in (0..ATTEMPTS).step_by(replicas) {
            let active = &mut builders[..group.len()];
            pool.install(|| {
                active.par_iter_mut().zip(group.par_iter()).for_each(
                    |(builder, &(config, seed))| {
                        let hash_key = rng.word((seed + attempt) as u64, 0);
                        let ok = fairytile::select_simd!(
                            s,
                            simd => builder.attempt(config, keys, hash_key, |p, hashes, rows| {
                                seed_rows::vector(s, p, hashes, rows);
                            }),
                            scalar => builder.attempt(config, keys, hash_key, seed_rows::scalar),
                        );
                        builder.result = ok.then_some(hash_key);
                    },
                );
            });
            if let Some((winner, hash_key)) = active
                .iter()
                .enumerate()
                .find_map(|(i, worker)| worker.result.map(|hash_key| (i, hash_key)))
            {
                let (config, _) = group[winner];
                return Some(Phast {
                    config,
                    hash_key,
                    seeds: pack_seeds(&builders[winner].seeds),
                    build_indices: (
                        batch * workers + winner / replicas,
                        attempt + winner % replicas,
                    ),
                    key: core::marker::PhantomData,
                });
            }
        }
    }
    None
}

#[derive(Default)]
struct Builder {
    result: Option<u64>,
    counts: Vec<usize>,
    offsets: Vec<usize>,
    order: Vec<usize>,
    hash_for_key: Vec<u32>,
    bucket_hashes: Vec<u32>,
    seeds: Vec<u8>,
    bits: Vec<u32>,
    positions: Vec<Row>,
    overlaps: Vec<[u8; 2]>,
}

impl Builder {
    fn attempt<K: Key>(
        &mut self,
        config: Config,
        keys: &[K],
        seed: u64,
        fill: impl Fn(Placement, &[u32], &mut [Row]) + Copy,
    ) -> bool {
        self.counts.clear();
        self.counts.resize(config.buckets, 0);
        self.hash_for_key.clear();
        for &key in keys {
            let hash = key.hash(seed) as u32;
            let count = &mut self.counts[config.bucket(hash)];
            *count += 1;
            if *count >= MAX_KEYS_PER_BUCKET {
                return false;
            }
            self.hash_for_key.push(hash);
        }

        self.offsets.clear();
        self.offsets.push(0);
        let mut size_hist = [0_usize; MAX_KEYS_PER_BUCKET];
        let mut end = 0;
        for cursor in &mut self.counts {
            let count = *cursor;
            *cursor = end;
            end += count;
            self.offsets.push(end);
            size_hist[count] += 1;
        }
        self.bucket_hashes.resize(keys.len(), 0);
        for &hash in &self.hash_for_key {
            let index = &mut self.counts[config.bucket(hash)];
            self.bucket_hashes[*index] = hash;
            *index += 1;
        }

        let nonempty = config.buckets - size_hist[0];
        let mut ranks = [0; MAX_KEYS_PER_BUCKET];
        for size in (1..MAX_KEYS_PER_BUCKET).rev() {
            ranks[size - 1] = ranks[size] + size_hist[size];
        }
        self.order.resize(nonempty, 0);
        for (bucket, pair) in self.offsets.windows(2).enumerate() {
            let count = pair[1] - pair[0];
            if count != 0 {
                self.order[ranks[count]] = bucket;
                ranks[count] += 1;
            }
        }

        self.seeds.clear();
        self.seeds.resize(config.buckets, 0);
        self.construction_bits(config.slots);
        for rank in 0..nonempty {
            if self
                .place(config.placement, self.order[rank], None, fill)
                .is_none()
                && !self.swap(config.placement, rank, fill)
            {
                return false;
            }
        }
        true
    }

    fn construction_bits(&mut self, slots: usize) {
        self.bits.resize(slots.div_ceil(32), 0);
        self.bits.fill(0);
    }

    fn hash_range(&self, bucket: usize) -> core::ops::Range<usize> {
        self.offsets[bucket]..self.offsets[bucket + 1]
    }

    fn place(
        &mut self,
        placement: Placement,
        bucket: usize,
        exclude: Option<u8>,
        fill: impl Fn(Placement, &[u32], &mut [Row]) + Copy,
    ) -> Option<u8> {
        let range = self.hash_range(bucket);
        self.positions.resize(range.len(), [0; SEEDS]);
        fill(placement, &self.bucket_hashes[range], &mut self.positions);
        let n = self.positions.len();
        let range = self.hash_range(bucket);
        let mut starts = [0; MAX_KEYS_PER_BUCKET];
        for (&hash, start) in self.bucket_hashes[range].iter().zip(&mut starts) {
            *start = placement.slice_start(hash);
        }
        // Only overlapping slices can collide. Reuse the initialized prefix
        // between buckets; each row index is bounded by MAX_KEYS_PER_BUCKET.
        self.overlaps.clear();
        for (i, &a) in starts[..n].iter().enumerate() {
            for (j, &b) in starts[..n].iter().enumerate().skip(i + 1) {
                if a.abs_diff(b) <= placement.mask {
                    self.overlaps.push([i as u8, j as u8]);
                }
            }
        }

        let mut best = None;
        let mut cost = u32::MAX;
        for seed in 0..SEEDS {
            if exclude == Some(seed as u8)
                || self
                    .positions
                    .iter()
                    .any(|row| occupied(&self.bits, row[seed]))
                || self.overlaps.iter().any(|&[i, j]| {
                    self.positions[usize::from(i)][seed] == self.positions[usize::from(j)][seed]
                })
            {
                continue;
            }
            let density = if n <= 1 {
                0
            } else {
                self.positions
                    .iter()
                    .map(|row| self.bits[row[seed] as usize >> 5].count_ones())
                    .sum()
            };
            if density < cost {
                best = Some(seed as u8);
                cost = density;
                if n <= 2 && cost == 0 {
                    break;
                }
            }
        }
        let seed = best?;
        for row in &self.positions {
            mark(&mut self.bits, row[seed as usize], true);
        }
        self.seeds[bucket] = seed;
        Some(seed)
    }

    fn replay(&mut self, placement: Placement, bucket: usize, seed: u8, set: bool) {
        let range = self.hash_range(bucket);
        for &hash in &self.bucket_hashes[range] {
            mark(&mut self.bits, placement.position(hash, seed), set);
        }
        self.seeds[bucket] = if set { seed } else { 0 };
    }

    fn swap(
        &mut self,
        placement: Placement,
        rank: usize,
        fill: impl Fn(Placement, &[u32], &mut [Row]) + Copy,
    ) -> bool {
        let bucket = self.order[rank];
        // The rejected call to place() left this bucket's positions in scratch.
        let mut blockers = [(0, 0); MAX_SWAPS];
        let mut len = 0;
        let range = self.hash_range(bucket);
        let hashes = &self.bucket_hashes[range];
        let mut starts = [0; MAX_KEYS_PER_BUCKET];
        for (&hash, start) in hashes.iter().zip(&mut starts) {
            *start = placement.slice_start(hash);
        }
        let start = rank.saturating_sub(SCAN_WINDOW);
        for &blocker in self.order[start..rank].iter().rev() {
            let seed = self.seeds[blocker];
            if self.bucket_hashes[self.hash_range(blocker)]
                .iter()
                .any(|&hash| {
                    let pos = placement.position(hash, seed);
                    starts[..hashes.len()]
                        .iter()
                        .any(|&start| pos.wrapping_sub(start) <= placement.mask)
                        && self.positions.iter().any(|row| row.contains(&pos))
                })
            {
                blockers[len] = (blocker, seed);
                len += 1;
                if len == MAX_SWAPS {
                    break;
                }
            }
        }
        for &(blocker, old) in &blockers[..len] {
            self.replay(placement, blocker, old, false);
            if let Some(seed) = self.place(placement, bucket, None, fill) {
                if self.place(placement, blocker, Some(old), fill).is_some() {
                    return true;
                }
                self.replay(placement, bucket, seed, false);
            }
            self.replay(placement, blocker, old, true);
        }
        false
    }
}

#[inline]
fn occupied(bits: &[u32], pos: u32) -> bool {
    bits[pos as usize >> 5] & (1 << (pos & 31)) != 0
}

#[inline]
fn mark(bits: &mut [u32], pos: u32, set: bool) {
    let word = &mut bits[pos as usize >> 5];
    let mask = 1 << (pos & 31);
    if set {
        *word |= mask;
    } else {
        *word &= !mask;
    }
}

fn pack_seeds(seeds: &[u8]) -> Vec<u32> {
    let (words, tail) = seeds.as_chunks::<4>();
    let mut packed = Vec::with_capacity(seeds.len().div_ceil(4));
    packed.extend(words.iter().copied().map(u32::from_le_bytes));
    if !tail.is_empty() {
        let mut last = [0; 4];
        last[..tail.len()].copy_from_slice(tail);
        packed.push(u32::from_le_bytes(last));
    }
    packed
}
