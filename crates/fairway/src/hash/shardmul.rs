//! Collision-free reduction for a fixed set of distinct 64-bit keys.

mod vector;

use core::sync::atomic::{AtomicU32, Ordering::Relaxed};
use fearless_simd::Simd;
use rayon::prelude::*;

use super::integer::WeakTwoMul;
use crate::random::AesCtrEngine;

const SHARDS: usize = 16;
const SEEDS: u64 = 9;
const ATTEMPTS: usize = 150_000;
const PER_TASK: usize = 16;

type Rounds = [WeakTwoMul; 4];

/// Feistel keys and independent per-shard multiplier pairs.
pub struct ShardMul {
    rounds: Rounds,
    multipliers: [u32; SHARDS],
    attempts: [u32; SHARDS],
}

impl ShardMul {
    /// Reserve the supplied outputs and find an injective mapping for the keys.
    /// Returns `None` if any shard exhausts its bounded multiplier search.
    pub fn build(keys: &[u64], reserved: &[u32], pool: &rayon::ThreadPool) -> Option<Self> {
        let rng = AesCtrEngine::deterministic();
        let seed = choose_seed(keys, reserved, &rng);
        let rounds = rounds(&rng, seed);
        let mut shards: [Shard; SHARDS] = core::array::from_fn(|_| Shard::default());
        for &key in keys {
            let pair = feistel(&rounds, key);
            shards[shard(pair[0])].keys.push(pair);
        }
        for &value in reserved {
            shards[shard(value)].reserved.push(value);
        }

        let tasks = SHARDS.max((4 * pool.current_num_threads()).next_power_of_two());
        let attempts_per_run = (tasks / SHARDS) * PER_TASK;
        let longest = shards
            .iter()
            .map(|s| s.keys.len() + s.reserved.len())
            .max()?;
        let mut scratch: Vec<_> = (0..tasks).map(|_| Vec::with_capacity(longest)).collect();

        pool.install(|| {
            for first in (0..ATTEMPTS).step_by(attempts_per_run) {
                if shards.iter().all(|s| s.multiplier.load(Relaxed) != 0) {
                    break;
                }
                scratch.par_iter_mut().enumerate().for_each(|(task, out)| {
                    let index = task % SHARDS;
                    let entry = &shards[index];
                    let offset = first + (task / SHARDS) * PER_TASK;
                    for attempt in offset..(offset + PER_TASK).min(ATTEMPTS) {
                        if entry.multiplier.load(Relaxed) != 0 {
                            break;
                        }
                        let mul = multiplier(&rng, seed, index, attempt);
                        out.clear();
                        out.extend(entry.keys.iter().map(|&pair| mul_and_xor(pair, mul)));
                        out.extend_from_slice(&entry.reserved);
                        out.sort_unstable();
                        if out.windows(2).all(|pair| pair[0] != pair[1]) {
                            // Multiple attempts can succeed concurrently. Publish a
                            // coherent multiplier/attempt pair from only one task.
                            if entry
                                .multiplier
                                .compare_exchange(0, mul, Relaxed, Relaxed)
                                .is_ok()
                            {
                                entry.attempt.store(attempt as u32 + 1, Relaxed);
                            }
                            break;
                        }
                    }
                });
            }
        });

        let multipliers = core::array::from_fn(|i| shards[i].multiplier.load(Relaxed));
        let attempts = core::array::from_fn(|i| shards[i].attempt.load(Relaxed));
        (!multipliers.contains(&0)).then_some(Self {
            rounds,
            multipliers,
            attempts,
        })
    }

    /// Map one key to its 32-bit output.
    pub fn reduce(&self, key: u64) -> u32 {
        let pair = feistel(&self.rounds, key);
        mul_and_xor(pair, self.multipliers[shard(pair[0])])
    }

    /// Reduce a batch. Input and output lengths must match.
    pub fn reduce_into(&self, keys: &[u64], out: &mut [u32]) {
        assert_eq!(keys.len(), out.len());
        fairytile::select_simd!(
            s,
            simd => s.vectorize(#[inline(always)] || vector::reduce(s, self, keys, out)),
            scalar => self.reduce_scalar(keys, out),
        );
    }

    fn reduce_scalar(&self, keys: &[u64], out: &mut [u32]) {
        for (&key, value) in keys.iter().zip(out) {
            *value = self.reduce(key);
        }
    }

    /// One-based successful attempt for each shard.
    pub const fn attempts(&self) -> &[u32; SHARDS] {
        &self.attempts
    }
}

#[repr(align(64))]
#[derive(Default)]
struct Shard {
    keys: Vec<[u32; 2]>,
    reserved: Vec<u32>,
    multiplier: AtomicU32,
    attempt: AtomicU32,
}

fn rounds(rng: &AesCtrEngine, seed: u64) -> Rounds {
    core::array::from_fn(|i| WeakTwoMul::new(rng.word(seed * 4 + i as u64, 0) as u32))
}

fn choose_seed(keys: &[u64], reserved: &[u32], rng: &AesCtrEngine) -> u64 {
    let mut fixed = [0_usize; SHARDS];
    for &value in reserved {
        fixed[shard(value)] += 1;
    }
    let mut best = (f32::INFINITY, SEEDS);
    for seed in 0..SEEDS {
        let round = rounds(rng, seed);
        let mut counts = fixed;
        for &key in keys {
            counts[shard(feistel(&round, key)[0])] += 1;
        }
        let lo = *counts.iter().min().unwrap_or(&0);
        let hi = *counts.iter().max().unwrap_or(&0);
        if lo != 0 {
            let ratio = hi as f32 / lo as f32;
            if ratio < best.0 {
                best = (ratio, seed);
            }
        }
    }
    best.1
}

#[inline]
fn feistel(rounds: &Rounds, key: u64) -> [u32; 2] {
    let [f0, f1, f2, f3] = *rounds;
    let (mut left, mut right) = (key as u32, (key >> 32) as u32);
    left ^= f0.hash(right);
    right ^= f1.hash(left);
    left ^= f2.hash(right);
    right ^= f3.hash(left);
    [left, right]
}

#[inline]
fn shard(value: u32) -> usize {
    (value >> 28) as usize
}

#[inline]
fn mul_and_xor([left, right]: [u32; 2], mul: u32) -> u32 {
    let low = ((right & 0xffff) * (mul & 0xffff)) >> 16;
    let high = (right >> 16) * (mul >> 16);
    left ^ (low | (high & 0x0fff_0000))
}

fn multiplier(rng: &AesCtrEngine, seed: u64, shard: usize, attempt: usize) -> u32 {
    let stream =
        0x9e37_79b9 + (seed * SHARDS as u64 + shard as u64) * ATTEMPTS as u64 + attempt as u64;
    let mut words = rng.stream(stream);
    let pair = words.next_u64() as u32;
    let low = (pair & 0xffff) | 0x8001;
    let mut high = (pair >> 16) | 0x8001;
    while low == high {
        high = (words.next_u64() as u32 & 0xffff) | 0x8001;
    }
    (high << 16) | low
}
