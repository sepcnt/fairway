//! Evaluate the pinned 16-bit placement hash for all 256 seeds of a key.

use fearless_simd::prelude::*;

use super::Placement;

pub(super) const SEEDS: usize = 256;
pub(super) type Row = [u32; SEEDS];

#[inline]
pub(super) fn scalar(placement: Placement, hashes: &[u32], rows: &mut [Row]) {
    for (&hash, row) in hashes.iter().zip(rows) {
        let start = placement.slice_start(hash);
        for (seed, value) in row.iter_mut().enumerate() {
            *value = start + placement.within(hash, seed as u8);
        }
    }
}

#[inline(always)]
pub(super) fn vector<S: Simd>(s: S, placement: Placement, hashes: &[u32], rows: &mut [Row]) {
    s.vectorize(
        #[inline(always)]
        || fill(s, placement, hashes, rows),
    );
}

#[inline(always)]
fn fill<S: Simd>(s: S, placement: Placement, hashes: &[u32], rows: &mut [Row]) {
    let lanes = S::u16s::LEN;
    let lane = S::u16s::from_fn(s, |i| i as u16);
    for (&hash, row) in hashes.iter().zip(rows) {
        let lower = placement.slice_start(hash);
        let midpoint = lanes / 2;
        let start = (hash >> 16) as u16;
        for (chunk, slots) in row.chunks_exact_mut(lanes).enumerate() {
            let mut h = lane + start.wrapping_add((chunk * lanes) as u16);
            h ^= h >> 8;
            h += (h * h) * 0xca32;
            h ^= h >> 12;
            let (a, b) = ((h * 0x3929) & placement.mask as u16).widen();
            let (lo, hi) = slots.split_at_mut(midpoint);
            (a + lower).store_slice(lo);
            (b + lower).store_slice(hi);
        }
    }
}
