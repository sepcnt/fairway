//! SIMD batch queries over packed bucket seed words.

use fairway_simd::{Native, WordTable};
use fearless_simd::prelude::*;

use super::{Key, Phast, Triple32, WeakXmx};

#[inline(always)]
fn positions<S: Native>(
    s: S,
    placement: super::Placement,
    table: WordTable<'_>,
    byte_mask: u32,
    hash: S::u32s,
) -> S::u32s {
    let words = s.gather_word_table(table, hash >> 2);
    let seed = (words >> ((hash & byte_mask) << 3)) & 0xff;
    let (lo, hi) = hash.widening_mul(S::u32s::splat(s, placement.offsets));
    let start = (lo >> 32).narrow(hi >> 32);
    // The original placement hash wraps at 16 bits before each
    // right shift. Carry its values in 32-bit lanes for the batch.
    let mut h = ((hash >> 16) + seed) & 0xffff;
    h ^= h >> 8;
    h = (h + (h * h) * 0xca32) & 0xffff;
    h ^= h >> 12;
    start + ((h * 0x3929) & (placement.mask & 0xffff))
}

#[inline(always)]
fn packets<S: Native, K: Key>(
    s: S,
    table: &Phast<K>,
    keys: &[K],
    out: &mut [u32],
    hash: impl Fn(&[K]) -> S::u32s,
) {
    let Some(seeds) = WordTable::new(&table.seeds) else {
        return table.positions_scalar(keys, out);
    };
    let byte_mask = (table.config.buckets - 1) as u32 & 3;
    let width = S::u32s::LEN;
    let mut keys = keys.chunks_exact(width);
    let mut slots = out.chunks_exact_mut(width);
    for (keys, slots) in keys.by_ref().zip(&mut slots) {
        positions(s, table.config.placement, seeds, byte_mask, hash(keys)).store_slice(slots);
    }
    table.positions_scalar(keys.remainder(), slots.into_remainder());
}

pub(super) fn words(table: &Phast<u32>, keys: &[u32], out: &mut [u32]) {
    let mixer = Triple32::new(table.hash_key as u32);
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || {
            packets(s, table, keys, out, #[inline(always)] |keys| hash_words(s, mixer, keys))
        }),
        scalar => table.positions_scalar(keys, out),
    );
}

#[inline(always)]
fn hash_words<S: Simd>(s: S, mixer: Triple32, keys: &[u32]) -> S::u32s {
    let [hash] = mixer.hash_vectors::<S, 1>([S::u32s::from_slice(s, keys)]);
    hash
}

pub(super) fn wide_words(table: &Phast<u64>, keys: &[u64], out: &mut [u32]) {
    let mixer = WeakXmx::new(table.hash_key);
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || {
            packets(s, table, keys, out, #[inline(always)] |keys| wide_hash(s, mixer, keys))
        }),
        scalar => table.positions_scalar(keys, out),
    );
}

#[inline(always)]
fn wide_hash<S: Simd>(s: S, mixer: WeakXmx, keys: &[u64]) -> S::u32s {
    let (lo, hi) = keys.split_at(S::u64s::LEN);
    let [lo, hi] =
        mixer.hash_vectors::<S, 2>([S::u64s::from_slice(s, lo), S::u64s::from_slice(s, hi)]);
    let low_word = u64::from(u32::MAX);
    (lo & low_word).narrow(hi & low_word)
}
