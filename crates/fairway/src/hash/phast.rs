//! PHast: overlapping-slice, bucket-seeded perfect hashing.

mod build;
mod query;
mod seed_rows;

use super::integer::{Triple32, WeakXmx};

/// The immutable geometry of overlapping candidate slices.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    offsets: u32,
    mask: u32,
}

impl Placement {
    /// Construct power-of-two slices contained in a 32-bit slot space.
    pub fn new(slots: usize, slice_length: usize) -> Option<Self> {
        if !slice_length.is_power_of_two() || slice_length > slots {
            return None;
        }
        u32::try_from(slots).ok()?;
        Some(Self {
            offsets: (slots - slice_length + 1) as u32,
            mask: (slice_length - 1) as u32,
        })
    }

    /// First slot in the slice for this hash.
    #[inline]
    pub const fn slice_start(self, hash: u32) -> u32 {
        ((hash as u64 * self.offsets as u64) >> 32) as u32
    }

    /// Compute the position for this hash and bucket seed.
    #[inline]
    pub const fn position(self, hash: u32, seed: u8) -> u32 {
        self.slice_start(hash) + self.within(hash, seed)
    }

    #[inline]
    const fn within(self, hash: u32, seed: u8) -> u32 {
        let mut x = ((hash >> 16) as u16).wrapping_add(seed as u16);
        x ^= x >> 8;
        x = x.wrapping_add(0xca32_u16.wrapping_mul(x.wrapping_mul(x)));
        x ^= x >> 12;
        x = x.wrapping_mul(0x3929);
        x as u32 & self.mask
    }
}

/// Hash keys accepted by the pinned PHast interface.
pub trait Key: private::Sealed + Copy + Ord + Send + Sync {
    #[doc(hidden)]
    fn hash(self, seed: u64) -> u64;

    #[doc(hidden)]
    fn batch(table: &Phast<Self>, keys: &[Self], out: &mut [u32]);
}

mod private {
    pub trait Sealed {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
}

impl Key for u32 {
    #[inline]
    fn hash(self, seed: u64) -> u64 {
        u64::from(Triple32::new(seed as u32).hash(self))
    }

    fn batch(table: &Phast<Self>, keys: &[Self], out: &mut [u32]) {
        query::words(table, keys, out);
    }
}

impl Key for u64 {
    #[inline]
    fn hash(self, seed: u64) -> u64 {
        WeakXmx::new(seed).hash(self)
    }

    fn batch(table: &Phast<Self>, keys: &[Self], out: &mut [u32]) {
        query::wide_words(table, keys, out);
    }
}

#[derive(Clone, Copy)]
struct Config {
    slots: usize,
    buckets: usize,
    placement: Placement,
}

impl Config {
    fn bytes(self, payload: usize) -> usize {
        self.slots
            .saturating_mul(payload)
            .saturating_add(self.buckets.next_multiple_of(4))
    }

    #[inline]
    fn bucket(self, hash: u32) -> usize {
        hash as usize & (self.buckets - 1)
    }
}

/// Perfect hash for the keys supplied to the builder, not a membership test.
pub struct Phast<K> {
    config: Config,
    hash_key: u64,
    seeds: Vec<u32>,
    build_indices: (usize, usize),
    key: core::marker::PhantomData<K>,
}

impl<K: Key> Phast<K> {
    /// Search the original size-ranked configurations with a caller-owned pool.
    /// Returns `None` for an empty or non-distinct input or exhausted search.
    pub fn build(keys: &[K], payload_bytes: usize, pool: &rayon::ThreadPool) -> Option<Self> {
        build::build(keys, payload_bytes, pool)
    }

    /// Query one key. The result is always in range, but collisions are only
    /// excluded among the original build keys.
    #[inline]
    pub fn position(&self, key: K) -> u32 {
        let hash = key.hash(self.hash_key) as u32;
        let bucket = self.config.bucket(hash);
        let word = self.seeds[bucket >> 2];
        let seed = (word >> (8 * (bucket & 3))) as u8;
        self.config.placement.position(hash, seed)
    }

    /// Query equal-sized input and output batches.
    pub fn positions(&self, keys: &[K], out: &mut [u32]) {
        assert_eq!(keys.len(), out.len());
        K::batch(self, keys, out);
    }

    #[inline(always)]
    fn positions_scalar(&self, keys: &[K], out: &mut [u32]) {
        for (&key, slot) in keys.iter().zip(out) {
            *slot = self.position(key);
        }
    }

    /// Number of available slots.
    pub const fn slots(&self) -> usize {
        self.config.slots
    }

    /// Padded seed bytes and space for the given payload size per slot.
    pub fn allocated_bytes(&self, payload_bytes: usize) -> usize {
        self.config.bytes(payload_bytes)
    }

    /// Zero-based configuration and attempt indices for a successful build.
    pub const fn build_indices(&self) -> (usize, usize) {
        self.build_indices
    }
}
