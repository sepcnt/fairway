//! Exact u32 membership with two candidate buckets and two slots per bucket.

use fairway_simd::{Native, WordTable};
use fearless_simd::prelude::*;
use rayon::prelude::*;
use std::alloc::{Allocator, Global};

use super::integer::WeakTwoMul;
use crate::random::AesCtrEngine;

const MIN_BUCKETS: usize = 1 << 18;
const MAX_ATTEMPTS: usize = 512;
const MAX_DISPLACEMENTS: usize = 500;
const PRIMARY: u32 = 0x4000;
const SECONDARY: u32 = 0x8000;

/// Failure to build an exact membership table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BuildError {
    /// The construction requires distinct input keys.
    DuplicateKey,
    /// The requested table cannot use 32-bit bucket and resident indices.
    TooLarge,
    /// No configuration succeeded within the bounded displacement search.
    AttemptsExhausted,
}

impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::DuplicateKey => "Cuckoo keys must be distinct",
            Self::TooLarge => "Cuckoo table exceeds the 32-bit index limit",
            Self::AttemptsExhausted => "could not place all keys in the available buckets",
        })
    }
}

impl std::error::Error for BuildError {}

/// Immutable table of packed two-slot buckets.
#[derive(Clone)]
pub struct Cuckoo2x2<A: Allocator = Global> {
    hash: WeakTwoMul,
    mask: u32,
    entries: Vec<u32, A>,
    stats: BuildStats,
}

/// Construction outcome for the selected configuration.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuildStats {
    /// Position of the selected configuration.
    pub config_index: usize,
    /// Retry index within that configuration.
    pub attempt_index: usize,
    /// Keys placed in their first bucket.
    pub primary: u32,
    /// Keys placed in their second bucket.
    pub secondary: u32,
}

impl Cuckoo2x2 {
    /// Build with independent attempts executed on a caller-owned pool.
    pub fn build(keys: &[u32], pool: &rayon::ThreadPool) -> Result<Self, BuildError> {
        Self::build_in(keys, pool, Global)
    }
}

impl<A: Allocator> Cuckoo2x2<A> {
    /// Allocator for the packed entries.
    pub fn allocator(&self) -> &A {
        self.entries.allocator()
    }

    /// Build the final table in `alloc` on the caller thread. Workers use their own scratch.
    pub fn build_in(keys: &[u32], pool: &rayon::ThreadPool, alloc: A) -> Result<Self, BuildError> {
        if keys.len() >= u32::MAX as usize {
            return Err(BuildError::TooLarge);
        }
        let workers = pool.current_num_threads();
        let reps = (workers / 3).next_power_of_two().clamp(1, MAX_ATTEMPTS);
        let base = (keys.len() / 4).next_power_of_two();
        let sizes = [1, 2, 4].map(|multiple| base.saturating_mul(multiple).max(MIN_BUCKETS));
        if sizes[2] > (u32::MAX as usize) || sizes[2].checked_mul(2).is_none() {
            return Err(BuildError::TooLarge);
        }

        let mut builders = vec![Builder::new(keys.len())];
        let rng = AesCtrEngine::deterministic();
        let validate = WeakTwoMul::new(rng.word(0, 0) as u32);
        hash_for_build(validate, keys, &mut builders[0].hashes);
        builders[0].hashes.sort_unstable();
        if builders[0].hashes.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(BuildError::DuplicateKey);
        }

        let configs: Vec<_> = sizes
            .into_iter()
            .flat_map(|size| core::iter::repeat_n(size, reps))
            .collect();
        // No worker beyond the largest configuration batch can own an
        // attempt. The first builder already holds validation scratch.
        builders.resize_with(workers.min(configs.len()), || Builder::new(keys.len()));
        for (group, configs) in configs.chunks(workers).enumerate() {
            for outer in 0..MAX_ATTEMPTS / reps {
                let first = outer * reps;
                let success: Vec<_> = pool.install(|| {
                    builders[..configs.len()]
                        .par_iter_mut()
                        .zip(configs.par_iter())
                        .enumerate()
                        .map(|(task, (builder, &size))| {
                            let hash = WeakTwoMul::new(rng.word((first + task) as u64, 0) as u32);
                            builder.attempt(keys, size, hash)
                        })
                        .collect()
                });
                if let Some(task) = success.iter().position(Option::is_some) {
                    let (hash, mask) = success[task].expect("successful attempt");
                    let builder = &mut builders[task];
                    let primary = builder.choice.iter().filter(|&&slot| !slot).count() as u32;
                    return Ok(Self {
                        hash,
                        mask,
                        entries: builder.pack(mask, alloc),
                        stats: BuildStats {
                            config_index: group * workers + task / reps,
                            attempt_index: first + task % reps,
                            primary,
                            secondary: keys.len() as u32 - primary,
                        },
                    });
                }
            }
        }
        Err(BuildError::AttemptsExhausted)
    }

    /// Number of stored keys.
    pub const fn len(&self) -> usize {
        (self.stats.primary + self.stats.secondary) as usize
    }

    /// Whether the set contains no keys.
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Packed buckets, each containing two tagged 16-bit fingerprints.
    pub fn entries(&self) -> &[u32] {
        &self.entries
    }

    /// Result metadata for the successful attempt.
    pub fn stats(&self) -> BuildStats {
        self.stats
    }

    /// Exact membership. The bucket and fingerprint encode all 32 hash bits.
    #[inline]
    pub fn contains(&self, &key: &u32) -> bool {
        let h = self.hash.hash(key);
        let [b1, b2] = buckets(h, self.mask);
        let fp = h >> 18;
        let e1 = self.entries[b1];
        let e2 = self.entries[b2];
        let p = fp | PRIMARY;
        let q = fp | SECONDARY;
        (p == (e1 & 0xffff)) | (p == (e1 >> 16)) | (q == (e2 & 0xffff)) | (q == (e2 >> 16))
    }

    /// Return whether every key is present. Empty slices match.
    pub fn contains_all(&self, keys: &[u32]) -> bool {
        keys.chunks(64).all(|batch| self.missing_mask(batch) == 0)
    }

    /// Write one for present keys and zero for absent keys. Return the
    /// written prefix, limited by the shorter slice.
    pub fn query_into<'a>(&self, keys: &[u32], found: &'a mut [u8]) -> &'a mut [u8] {
        let len = keys.len().min(found.len());
        let keys = &keys[..len];
        let found = &mut found[..len];
        for (keys, out) in keys.chunks(64).zip(found.chunks_mut(64)) {
            let missing = self.missing_mask(keys);
            for (lane, value) in out.iter_mut().enumerate() {
                *value = ((missing >> lane) as u8 & 1) ^ 1;
            }
        }
        found
    }

    /// Query up to 64 keys and return bits set for missing keys.
    pub fn missing_mask(&self, keys: &[u32]) -> u64 {
        let keys = &keys[..keys.len().min(64)];
        fairytile::select_simd!(
            s,
            simd => s.vectorize(#[inline(always)] || self.missing_vector(s, keys)),
            scalar => self.missing_scalar(keys),
        )
    }

    fn missing_scalar(&self, keys: &[u32]) -> u64 {
        keys.iter().enumerate().fold(0, |mask, (i, key)| {
            mask | (u64::from(!self.contains(key)) << i)
        })
    }

    #[inline(always)]
    fn missing_vector<S: Native>(&self, simd: S, keys: &[u32]) -> u64 {
        let Some(entries) = WordTable::new(&self.entries) else {
            return self.missing_scalar(keys);
        };
        let lanes = S::u32s::LEN;
        let mut batches = keys.chunks_exact(lanes);
        let mut missing = 0;
        let mut offset = 0;
        for batch in &mut batches {
            let [h] = self
                .hash
                .hash_vectors::<S, 1>([S::u32s::from_slice(simd, batch)]);
            let fp = h >> 18;
            // The delta fits in the bucket mask (at least 18 bits).
            // Let the gather mask both indices, including after the XOR.
            let a = simd.gather_word_table(entries, h);
            let b = simd.gather_word_table(entries, h ^ (fp + 1));
            let p = fp | PRIMARY;
            let q = fp | SECONDARY;
            let found = (a & 0xffff).simd_eq(p)
                | (a >> 16).simd_eq(p)
                | (b & 0xffff).simd_eq(q)
                | (b >> 16).simd_eq(q);
            missing |= (!found).to_bitmask() << offset;
            offset += lanes;
        }
        if offset == 64 {
            missing
        } else {
            missing | (self.missing_scalar(batches.remainder()) << offset)
        }
    }
}

#[inline]
fn buckets(hash: u32, mask: u32) -> [usize; 2] {
    let primary = hash & mask;
    let secondary = primary ^ ((hash >> 18) + 1);
    [primary as usize, secondary as usize]
}

fn hash_for_build(hash: WeakTwoMul, keys: &[u32], out: &mut [u32]) {
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || hash_build_packets(s, hash, keys, out)),
        scalar => hash.hash_into(keys, out),
    );
}

#[inline(always)]
fn hash_build_packets<S: Simd>(s: S, hash: WeakTwoMul, keys: &[u32], out: &mut [u32]) {
    let lanes = S::u32s::LEN;
    let mut src = keys.chunks_exact(lanes);
    let mut dst = out.chunks_exact_mut(lanes);
    for (keys, out) in src.by_ref().zip(dst.by_ref()) {
        let [hashed] = hash.hash_vectors::<S, 1>([S::u32s::from_slice(s, keys)]);
        hashed.store_slice(out);
    }
    hash.hash_into(src.remainder(), dst.into_remainder());
}

struct Builder {
    hashes: Vec<u32>,
    choice: Vec<bool>,
    counts: Vec<u8>,
    residents: Vec<[u32; 2]>,
}

impl Builder {
    fn new(num_keys: usize) -> Self {
        Self {
            hashes: vec![0; num_keys],
            choice: vec![false; num_keys],
            counts: Vec::new(),
            residents: Vec::new(),
        }
    }

    fn attempt(
        &mut self,
        keys: &[u32],
        size: usize,
        hash: WeakTwoMul,
    ) -> Option<(WeakTwoMul, u32)> {
        let mask = (size - 1) as u32;
        self.counts.resize(size, 0);
        self.counts.fill(0);
        self.residents.resize(size, [u32::MAX; 2]);
        hash_for_build(hash, keys, &mut self.hashes);
        for i in 0..keys.len() {
            if !self.place(i, mask) {
                return None;
            }
        }

        Some((hash, mask))
    }

    // Materialize the public table only for the selected attempt. Packing is
    // independent of placement and does not affect which attempt wins.
    fn pack<A: Allocator>(&self, mask: u32, alloc: A) -> Vec<u32, A> {
        let mut entries = crate::filled_in(0, self.counts.len(), alloc);
        for (&h, &alternate) in self.hashes.iter().zip(&self.choice) {
            let b = buckets(h, mask)[usize::from(alternate)];
            let fp = (h >> 18) | if alternate { SECONDARY } else { PRIMARY };
            let entry = &mut entries[b];
            // Mirror the first fingerprint immediately. A second resident
            // replaces the high half; the low half keeps its original order.
            let low = u32::from(*entry as u16);
            let low = if low == 0 { fp } else { low };
            *entry = low | (fp << 16);
        }
        entries
    }

    fn place(&mut self, mut key: usize, mask: u32) -> bool {
        let [first, other] = buckets(self.hashes[key], mask);
        if self.counts[first] < 2 || self.counts[other] < 2 {
            let alternate = self.counts[other] < self.counts[first];
            let bucket = if alternate { other } else { first };
            self.insert(key, alternate, bucket);
            return true;
        }

        let mut alternate = false;
        for _ in 0..MAX_DISPLACEMENTS {
            let bucket = buckets(self.hashes[key], mask)[usize::from(alternate)];
            if self.counts[bucket] < 2 {
                self.insert(key, alternate, bucket);
                return true;
            }
            let [evicted, remaining] = self.residents[bucket];
            self.residents[bucket] = [remaining, key as u32];
            self.choice[key] = alternate;
            key = evicted as usize;
            alternate = !self.choice[key];
        }
        false
    }

    #[inline]
    fn insert(&mut self, key: usize, alternate: bool, bucket: usize) {
        let count = &mut self.counts[bucket];
        self.residents[bucket][usize::from(*count)] = key as u32;
        self.choice[key] = alternate;
        *count += 1;
    }
}
