//! Typed two-pass queries shared by all vector tiers.

use fearless_simd::{prelude::*, u16x16};

use super::{Config, FingerprintTable, Table};
use crate::hash::integer::WeakTwoMul;

#[inline(always)]
fn hash<S: Simd>(mixer: WeakTwoMul, keys: S::u32s) -> S::u32s {
    let [hashed] = mixer.hash_vectors::<S, 1>([keys]);
    hashed
}

#[inline(always)]
fn bucket<S: Simd>(s: S, hashes: S::u32s, config: Config) -> S::u32s {
    if config.buckets.is_power_of_two() {
        hashes & (config.buckets as u32 - 1)
    } else {
        let (a, b) = hashes.widening_mul(S::u32s::splat(s, config.buckets as u32));
        (a >> 32).narrow(b >> 32)
    }
}

#[inline]
pub(super) fn fill_candidates(
    config: Config,
    hashes: [WeakTwoMul; 2],
    keys: &[u32],
    out: &mut [[u32; 2]],
) {
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || fill_candidate_packets(s, config, hashes, keys, out)),
        scalar => fill_candidate_scalar(config, hashes, keys, out),
    );
}

#[inline(always)]
fn fill_candidate_packets<S: Simd>(
    s: S,
    config: Config,
    [primary, secondary]: [WeakTwoMul; 2],
    keys: &[u32],
    out: &mut [[u32; 2]],
) {
    let lanes = S::u32s::LEN;
    let mut src = keys.chunks_exact(lanes);
    let mut dst = out.chunks_exact_mut(lanes);
    for (keys, pairs) in src.by_ref().zip(dst.by_ref()) {
        let keys = S::u32s::from_slice(s, keys);
        let a = bucket::<S>(s, hash::<S>(primary, keys), config);
        let b = bucket::<S>(s, hash::<S>(secondary, keys), config);
        let (lo, hi) = a.interleave(b);
        let (lo_out, hi_out) = bytemuck::cast_slice_mut(pairs).split_at_mut(lanes);
        lo.store_slice(lo_out);
        hi.store_slice(hi_out);
    }
    fill_candidate_scalar(
        config,
        [primary, secondary],
        src.remainder(),
        dst.into_remainder(),
    );
}

#[inline(always)]
fn fill_candidate_scalar(
    config: Config,
    hashes: [WeakTwoMul; 2],
    keys: &[u32],
    out: &mut [[u32; 2]],
) {
    for (&key, pair) in keys.iter().zip(out) {
        *pair = hashes.map(|hash| config.bucket(hash.hash(key)));
    }
}

#[inline(always)]
fn packed<S: Simd>(s: S, hashes: S::u32s, config: Config, tag: u32) -> (S::u32s, S::u32s) {
    if config.buckets.is_power_of_two() {
        (hashes & (config.buckets as u32 - 1), (hashes >> 18) | tag)
    } else {
        let (a, b) = hashes.widening_mul(S::u32s::splat(s, config.buckets as u32));
        let buckets = (a >> 32).narrow(b >> 32);
        let fps = ((a >> 18) & 0x3fff).narrow((b >> 18) & 0x3fff);
        (buckets, fps | tag)
    }
}

#[inline(always)]
fn found<S: Simd, V: SimdBase<S>>(simd: S, slots: &[V::Element], needle: V::Element) -> bool
where
    V::Element: PartialEq,
{
    let mut rows = slots.chunks_exact(V::LEN);
    let needle_vec = V::splat(simd, needle);
    let mut matched = false;
    for row in &mut rows {
        matched |= V::from_slice(simd, row).simd_eq(needle_vec).any_true();
    }
    matched | rows.remainder().contains(&needle)
}

#[inline(always)]
fn bucket_at<T, const FIXED: bool>(slots: &[T], config: Config, index: u32) -> &[T] {
    if FIXED {
        &slots.as_chunks::<16>().0[index as usize]
    } else {
        &slots[config.span(index)]
    }
}

#[inline(always)]
fn probe<'a, T: 'a>(
    lanes: usize,
    bucket: impl Fn(u32) -> &'a [T],
    primary: impl Fn(usize) -> (u32, T),
    secondary: impl Fn(usize) -> (u32, T),
    contains: impl Fn(&[T], T) -> bool,
) -> u64 {
    for lane in 0..lanes {
        fearless_simd::prefetch_read(&bucket(primary(lane).0)[0]);
    }
    let mut missing = 0_u64;
    for lane in 0..lanes {
        let (index, needle) = primary(lane);
        missing |= u64::from(!contains(bucket(index), needle)) << lane;
    }
    let mut pending = missing;
    while pending != 0 {
        let lane = pending.trailing_zeros() as usize;
        pending &= pending - 1;
        let (index, needle) = secondary(lane);
        if contains(bucket(index), needle) {
            missing &= !(1 << lane);
        }
    }
    missing
}

#[inline(always)]
fn full<S: Simd, const FIXED: bool>(s: S, table: &Table, keys: &[u32]) -> u64 {
    let config = table.config;
    let slots = &*table.slots;
    let key = S::u32s::from_slice(s, keys);
    let primary = bucket::<S>(s, hash::<S>(table.hashes[0], key), config);
    probe(
        keys.len(),
        |index| bucket_at::<_, FIXED>(slots, config, index),
        |lane| (primary[lane], keys[lane]),
        |lane| (config.bucket(table.hashes[1].hash(keys[lane])), keys[lane]),
        |slots, needle| (needle != u32::MAX) & found::<S, S::u32s>(s, slots, needle),
    )
}

#[inline(always)]
fn fingerprints<S: Simd, const FIXED: bool>(s: S, table: &FingerprintTable, keys: &[u32]) -> u64 {
    let config = table.config;
    let slots = &*table.slots;
    let key = S::u32s::from_slice(s, keys);
    let (a, fp) = packed::<S>(s, hash::<S>(table.hashes[0], key), config, 0x4000);
    let (b, fq) = packed::<S>(s, hash::<S>(table.hashes[1], key), config, 0x8000);
    probe(
        keys.len(),
        |index| bucket_at::<_, FIXED>(slots, config, index),
        |lane| (a[lane], fp[lane] as u16),
        |lane| (b[lane], fq[lane] as u16),
        |slots, needle| found::<S, u16x16<S>>(s, slots, needle),
    )
}

#[inline(always)]
fn masks(
    keys: &[u32],
    lanes: usize,
    batch: impl Fn(&[u32]) -> u64,
    tail: impl Fn(&[u32]) -> u64,
) -> u64 {
    let keys = &keys[..keys.len().min(64)];
    let mut rows = keys.chunks_exact(lanes);
    let mut result = 0;
    for (row, keys) in (&mut rows).enumerate() {
        result |= batch(keys) << (row * lanes);
    }
    let rest = rows.remainder();
    if !rest.is_empty() {
        result |= tail(rest) << (keys.len() - rest.len());
    }
    result
}

#[inline(always)]
fn verify(
    keys: &[u32],
    start: usize,
    lanes: usize,
    batch: impl Fn(&[u32]) -> u64,
    tail: impl Fn(&[u32]) -> u64,
) -> bool {
    let (before, after) = keys.split_at(start);
    let mut result = 0_u64;
    for segment in [after, before] {
        let mut rows = segment.chunks_exact(lanes);
        for row in &mut rows {
            result |= batch(row);
        }
        if !rows.remainder().is_empty() {
            result |= tail(rows.remainder());
        }
    }
    result == 0
}

macro_rules! dispatch {
    ($t:ty, $vector:ident, $scalar:ident) => {
        impl $t {
            /// Return not-found bits using the selected vector tier.
            pub fn missing_mask_native(&self, keys: &[u32]) -> u64 {
                fairytile::select_simd!(
                    s,
                    simd => s.vectorize(#[inline(always)] || {
                        fn run<S: Simd, const FIXED: bool>(s: S, table: &$t, keys: &[u32]) -> u64 {
                            masks(keys, S::u32s::LEN, |row| $vector::<S, FIXED>(s, table, row),
                                |row| table.$scalar(row))
                        }
                        if self.config.slots_per_bucket == 16 {
                            run::<_, true>(s, self, keys)
                        } else {
                            run::<_, false>(s, self, keys)
                        }
                    }),
                    scalar => self.$scalar(keys),
                )
            }

            /// Scan a circular pass from the given offset without short-circuiting.
            pub fn verify_rotated(&self, keys: &[u32], start: usize) -> bool {
                if start > keys.len() { return false; }
                fairytile::select_simd!(
                    s,
                    simd => s.vectorize(#[inline(always)] || {
                        fn run<S: Simd, const FIXED: bool>(s: S, table: &$t, keys: &[u32], start: usize) -> bool {
                            verify(keys, start, S::u32s::LEN, |row| $vector::<S, FIXED>(s, table, row),
                                |row| table.$scalar(row))
                        }
                        if self.config.slots_per_bucket == 16 {
                            run::<_, true>(s, self, keys, start)
                        } else {
                            run::<_, false>(s, self, keys, start)
                        }
                    }),
                    scalar => verify(keys, start, 16, |row| self.$scalar(row), |row| self.$scalar(row)),
                )
            }
        }
    };
}

dispatch!(Table, full, missing_mask_staged);
dispatch!(FingerprintTable, fingerprints, missing_mask_precomputed);
