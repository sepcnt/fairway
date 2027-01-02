//! Cuckoo table geometry and the Hopcroft–Karp placement core.

mod iter;
mod matching;
mod min_cost;
mod native;
mod slots;
pub use iter::Iter;

use slots::AlignedSlots;
use std::alloc::{Allocator, Global};

use super::integer::WeakTwoMul;

/// Geometry for the original 32-bit key table.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    buckets: usize,
    slots_per_bucket: usize,
}

impl Config {
    /// Choose a power-of-two table or an odd multiply-high table.
    pub fn new(
        keys: usize,
        epsilon: f64,
        slots_per_bucket: usize,
        min_buckets: usize,
        pow2: bool,
    ) -> Option<Self> {
        if !epsilon.is_finite() || epsilon < 0.0 || !slots_per_bucket.is_power_of_two() {
            return None;
        }
        let slots = ((keys as f64 * (1.0 + epsilon)) as usize).checked_add(1)?;
        let minimum = slots.div_ceil(slots_per_bucket).max(min_buckets).max(1);
        let buckets = if pow2 {
            minimum.checked_next_power_of_two()?
        } else {
            minimum | 1
        };
        if buckets.checked_mul(slots_per_bucket)? >= u32::MAX as usize {
            return None;
        }
        Some(Self {
            buckets,
            slots_per_bucket,
        })
    }

    /// Number of buckets.
    pub const fn buckets(self) -> usize {
        self.buckets
    }

    /// Compute a bucket for one 32-bit hash.
    #[inline]
    pub fn bucket(self, hash: u32) -> u32 {
        if self.buckets.is_power_of_two() {
            hash & (self.buckets as u32 - 1)
        } else {
            ((u64::from(hash) * self.buckets as u64) >> 32) as u32
        }
    }
}

/// Placement policy for the Rust builder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Placement {
    /// Greedy assignment followed by layered augmenting paths.
    #[default]
    HopcroftKarp,
    /// Greedy assignment followed by bounded, bucket-labelled displacement.
    LocalSearch,
    /// Cost-layered matching that prefers primary placements.
    MinCost,
}

/// Seed retries and primary-only requirement.
#[derive(Clone, Copy, Debug)]
pub struct BuildOptions {
    /// Placement policy.
    pub placement: Placement,
    /// Maximum number of deterministic hash-seed pairs to try.
    pub attempts: u32,
    /// Reject assignments that use secondary buckets.
    pub primary_only: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            placement: Placement::HopcroftKarp,
            attempts: 100,
            primary_only: false,
        }
    }
}

/// Result of the successful build attempt.
#[derive(Clone, Copy, Debug)]
pub struct BuildInfo {
    /// One-based number of attempts.
    pub attempts: u32,
    /// Number of keys placed in their primary bucket.
    pub primary: usize,
    /// Keys not placed until after greedy primary/secondary assignment.
    pub greedy_remaining: usize,
}

/// Full-key table with original sentinel and two-bucket geometry.
pub struct Table<A: Allocator = Global> {
    config: Config,
    hashes: [WeakTwoMul; 2],
    slots: AlignedSlots<u32, A>,
    info: BuildInfo,
    len: usize,
}

impl Table {
    /// Build from distinct keys, reserving `u32::MAX` as the empty sentinel.
    pub fn build(config: Config, keys: &[u32], options: BuildOptions) -> Option<Self> {
        Self::build_in(config, keys, options, Global)
    }
}

impl<A: Allocator> Table<A> {
    /// Build a table whose slot storage uses `alloc`. Temporary matching buffers
    /// use the global allocator. A borrowed allocator can be shared across attempts.
    pub fn build_in(config: Config, keys: &[u32], options: BuildOptions, alloc: A) -> Option<Self>
    where
        A: Clone,
    {
        if keys.contains(&u32::MAX) {
            return None;
        }
        let rng = crate::random::AesCtrEngine::deterministic();
        let mut candidates = Vec::with_capacity(keys.len());
        for attempt in 0..options.attempts {
            let hashes = core::array::from_fn(|i| {
                WeakTwoMul::new(rng.word(u64::from(attempt) * 2 + i as u64, 0) as u32)
            });
            candidates.resize(keys.len(), [0; 2]);
            native::fill_candidates(config, hashes, keys, &mut candidates);
            let placement = matching::match_keys(
                &candidates,
                config.buckets,
                config.slots_per_bucket,
                options.placement,
                alloc.clone(),
            );
            let Some((mut slots, greedy_remaining)) = placement else {
                continue;
            };
            let mut primary = 0;
            // The matching owners already have the table's alignment.
            // Replace each owner index with its key in the same storage.
            // Bucket widths are powers of two. Stream the slots once and
            // recover the bucket only for a resident key.
            let shift = config.slots_per_bucket.trailing_zeros();
            for (pos, slot) in slots.iter_mut().enumerate() {
                if *slot != u32::MAX {
                    let i = *slot as usize;
                    *slot = keys[i];
                    primary += usize::from(candidates[i][0] as usize == pos >> shift);
                }
            }
            if options.primary_only && primary != keys.len() {
                continue;
            }
            return Some(Self {
                config,
                hashes,
                slots,
                len: keys.len(),
                info: BuildInfo {
                    attempts: attempt + 1,
                    primary,
                    greedy_remaining,
                },
            });
        }
        None
    }

    /// Allocator for the aligned slots.
    pub fn allocator(&self) -> &A {
        self.slots.allocator()
    }

    /// Return the placement result.
    pub const fn info(&self) -> BuildInfo {
        self.info
    }

    /// Number of stored entries, excluding empty slots.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the table holds no entries.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// View the table geometry.
    pub const fn config(&self) -> Config {
        self.config
    }

    /// View the stored keys, including empty sentinels.
    pub fn slots(&self) -> &[u32] {
        &self.slots
    }

    /// Exact full-key membership.
    #[inline]
    pub fn contains(&self, &key: &u32) -> bool {
        if key == u32::MAX {
            return false;
        }
        let [a, b] = self.hashes;
        let span = |hash: WeakTwoMul| self.config.span(self.config.bucket(hash.hash(key)));
        self.slots[span(a)].contains(&key) || self.slots[span(b)].contains(&key)
    }

    /// Consume the full-key storage and pack 14-bit fingerprints with tags.
    pub fn into_fingerprints(self) -> Option<FingerprintTable<A>>
    where
        A: Clone,
    {
        if self.config.buckets < (1 << 18) {
            return None;
        }
        let [a, b] = self.hashes;
        let mut slots = AlignedSlots::new_in(self.slots.len(), 0, self.allocator().clone());
        for (i, (&key, slot)) in self.slots.iter().zip(slots.iter_mut()).enumerate() {
            if key == u32::MAX {
                continue;
            }
            let hash = a.hash(key);
            *slot = if self.config.bucket(hash) as usize == i / self.config.slots_per_bucket {
                self.config.fingerprint(hash, 0x4000)
            } else {
                self.config.fingerprint(b.hash(key), 0x8000)
            };
        }
        Some(FingerprintTable {
            config: self.config,
            hashes: self.hashes,
            slots,
            info: self.info,
            len: self.len,
        })
    }

    /// Match the original scalarized batch order: prefetch all primary
    /// buckets, scan them, then visit only secondary misses.
    pub fn missing_mask_staged(&self, keys: &[u32]) -> u64 {
        let keys = &keys[..keys.len().min(64)];
        let probe = |hash: WeakTwoMul, key| (self.config.bucket(hash.hash(key)), key);
        let mut primary = [(0, 0); 64];
        for (&key, dest) in keys.iter().zip(&mut primary) {
            *dest = probe(self.hashes[0], key);
        }
        scan_probes(
            keys,
            &self.slots,
            self.config,
            &primary,
            |_, key| probe(self.hashes[1], key),
            |needle| needle != u32::MAX,
        )
    }

    fn missing_scalar(&self, keys: &[u32]) -> u64 {
        missing_mask(keys, |key| self.contains(key))
    }
}

impl Config {
    #[inline]
    fn span(self, bucket: u32) -> core::ops::Range<usize> {
        let start = bucket as usize * self.slots_per_bucket;
        start..start + self.slots_per_bucket
    }

    #[inline]
    fn packed_probe(self, hash: u32, tag: u16) -> (u32, u16) {
        if self.buckets.is_power_of_two() {
            (self.bucket(hash), (hash >> 18) as u16 | tag)
        } else {
            let product = u64::from(hash) * self.buckets as u64;
            (
                (product >> 32) as u32,
                (((product >> 18) & 0x3fff) as u16) | tag,
            )
        }
    }

    #[inline]
    fn fingerprint(self, hash: u32, tag: u16) -> u16 {
        let bits = if self.buckets.is_power_of_two() {
            (hash >> 18) as u16
        } else {
            (((u64::from(hash) * self.buckets as u64) >> 18) & 0x3fff) as u16
        };
        bits | tag
    }
}

/// Table using the stock tagged 16-bit fingerprint representation.
pub struct FingerprintTable<A: Allocator = Global> {
    config: Config,
    hashes: [WeakTwoMul; 2],
    slots: AlignedSlots<u16, A>,
    info: BuildInfo,
    len: usize,
}

impl<A: Allocator> FingerprintTable<A> {
    /// Allocator for the aligned slots.
    pub fn allocator(&self) -> &A {
        self.slots.allocator()
    }

    /// Return the placement result before compression.
    pub const fn info(&self) -> BuildInfo {
        self.info
    }

    /// Number of stored entries, excluding empty slots.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the table holds no entries.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// View the table geometry.
    pub const fn config(&self) -> Config {
        self.config
    }

    /// View packed fingerprints, including zero for an empty entry.
    pub fn slots(&self) -> &[u16] {
        &self.slots
    }

    /// Membership via tagged fingerprints. The stock contract allows false positives.
    #[inline]
    pub fn contains(&self, &key: &u32) -> bool {
        let [a, b] = self.hashes;
        let query = |hash: WeakTwoMul, tag: u16| {
            let hash = hash.hash(key);
            self.slots[self.config.span(self.config.bucket(hash))]
                .contains(&self.config.fingerprint(hash, tag))
        };
        query(a, 0x4000) || query(b, 0x8000)
    }

    /// Precompute both bucket/tag pairs, then scan primary buckets first.
    pub fn missing_mask_precomputed(&self, keys: &[u32]) -> u64 {
        let keys = &keys[..keys.len().min(64)];
        let mut primary = [(0, 0); 64];
        let mut secondary = [(0, 0); 64];
        for (i, &key) in keys.iter().enumerate() {
            let [a, b] = self.hashes.map(|hash| hash.hash(key));
            primary[i] = self.config.packed_probe(a, 0x4000);
            secondary[i] = self.config.packed_probe(b, 0x8000);
        }
        scan_probes(
            keys,
            &self.slots,
            self.config,
            &primary,
            |i, _| secondary[i],
            |_| true,
        )
    }

    fn missing_scalar(&self, keys: &[u32]) -> u64 {
        missing_mask(keys, |key| self.contains(key))
    }
}

fn missing_mask(keys: &[u32], contains: impl Fn(&u32) -> bool) -> u64 {
    keys.iter()
        .take(64)
        .enumerate()
        .fold(0, |mask, (i, key)| mask | (u64::from(!contains(key)) << i))
}

#[inline]
fn scan_probes<T: Copy + PartialEq>(
    keys: &[u32],
    slots: &[T],
    config: Config,
    primary: &[(u32, T); 64],
    secondary: impl Fn(usize, u32) -> (u32, T),
    valid: impl Fn(T) -> bool,
) -> u64 {
    let primary = &primary[..keys.len()];
    for &(bucket, _) in primary {
        fairway_simd::prefetch_read(&slots[config.span(bucket).start]);
    }
    let mut missing = 0_u64;
    for (i, &(bucket, key)) in primary.iter().enumerate() {
        missing |= u64::from(!(valid(key) & slots[config.span(bucket)].contains(&key))) << i;
    }
    let mut candidates = missing;
    while candidates != 0 {
        let i = candidates.trailing_zeros() as usize;
        candidates &= candidates - 1;
        let (bucket, key) = secondary(i, keys[i]);
        if valid(key) & slots[config.span(bucket)].contains(&key) {
            missing &= !(1 << i);
        }
    }
    missing
}
