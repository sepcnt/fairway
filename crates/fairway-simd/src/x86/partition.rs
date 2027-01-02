// Copyright 2026 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use super::arch::*;
use crate::Partition;
use fearless_simd::{
    Avx2, Avx512, i32x8, i32x16, i64x4, i64x8, mask32x8, mask32x16, mask64x4, mask64x8, prelude::*,
};

// Qword indices encode both stable groups in one permutation. No VBMI
// is needed for the permute, so it remains within the AVX-512F ISA.
// One nibble per destination lane. The permute uses only the low three
// bits of each decoded selector, so higher nibbles need no explicit mask.
const CONTROLS: [i64; 256] = controls();

const fn controls() -> [i64; 256] {
    let mut table = [0; 256];
    let mut bits = 0usize;
    while bits < table.len() {
        let mut left = 0;
        let mut right = bits.count_ones() as usize;
        let mut lane = 0;
        while lane < 8 {
            if bits & (1 << lane) != 0 {
                table[bits] |= (lane as i64) << (4 * left);
                left += 1;
            } else {
                table[bits] |= (lane as i64) << (4 * right);
                right += 1;
            }
            lane += 1;
        }
        bits += 1;
    }
    table
}

// Index directly by a sparse mask: bit 2 * record + 1 selects that
// record. Each byte encodes the two adjacent qword selectors.
const RECORD_CONTROLS: [i64; 256] = record_controls();

const fn record_controls() -> [i64; 256] {
    let mut table = [0; 256];
    let mut bits = 0usize;
    while bits < table.len() {
        if bits & !0xAA == 0 {
            let mut left = 0;
            let mut right = bits.count_ones() as usize;
            let mut record = 0;
            while record < 4 {
                let destination = if bits & (2 << (2 * record)) != 0 {
                    let index = left;
                    left += 1;
                    index
                } else {
                    let index = right;
                    right += 1;
                    index
                };
                let first = 2 * record;
                let pair = first | ((first + 1) << 4);
                table[bits] |= (pair as i64) << (8 * destination);
                record += 1;
            }
        }
        bits += 1;
    }
    table
}

/// Partition four complete two-qword records. Only odd mask lanes
/// decide the groups. Returns the vector and selected record count.
#[inline(always)]
pub fn partition_u128x4_by_odd_lanes(
    s: Avx512,
    values: i64x8<Avx512>,
    selected: mask64x8<Avx512>,
) -> (i64x8<Avx512>, usize) {
    fearless_simd::kernel!(
        #[inline(always)]
        fn partition(token: Avx512, values: i64x8<Avx512>, bits: u8) -> (i64x8<Avx512>, usize) {
            let bits = bits & 0xAA;
            let selector = _mm512_set1_epi64(RECORD_CONTROLS[usize::from(bits)]);
            let shifts = _mm512_setr_epi64(0, 4, 8, 12, 16, 20, 24, 28);
            let lanes = _mm512_srlv_epi64(selector, shifts);
            let reordered = _mm512_permutexvar_epi64(lanes, values.into());
            (reordered.simd_into(token), bits.count_ones() as usize)
        }
    );
    partition(s, values, selected.to_bitmask() as u8)
}

/// Stably reorder the selected lanes to the front and all remaining
/// lanes to the back. Returns the packed vector and selected count.
#[inline(always)]
pub fn partition_i64x8_permute(
    s: Avx512,
    values: i64x8<Avx512>,
    selected: mask64x8<Avx512>,
) -> (i64x8<Avx512>, usize) {
    fearless_simd::kernel!(
        #[inline(always)]
        fn partition(token: Avx512, values: i64x8<Avx512>, bits: u8) -> (i64x8<Avx512>, usize) {
            let selector = _mm512_set1_epi64(CONTROLS[usize::from(bits)]);
            let shifts = _mm512_setr_epi64(0, 4, 8, 12, 16, 20, 24, 28);
            let lanes = _mm512_srlv_epi64(selector, shifts);
            let reordered = _mm512_permutexvar_epi64(lanes, values.into());
            (reordered.simd_into(token), bits.count_ones() as usize)
        }
    );
    partition(s, values, selected.to_bitmask() as u8)
}

/// Pack the two stable groups of 32-bit lanes in one register.
#[inline(always)]
pub fn partition_i32x16_compact(
    s: Avx512,
    values: i32x16<Avx512>,
    selected: mask32x16<Avx512>,
) -> (i32x16<Avx512>, usize) {
    fearless_simd::kernel!(
        #[inline(always)]
        fn partition(token: Avx512, values: i32x16<Avx512>, bits: u16) -> (i32x16<Avx512>, usize) {
            let count = bits.count_ones();
            let selected = _mm512_maskz_compress_epi32(bits, values.into());
            let remaining = _mm512_maskz_compress_epi32(!bits, values.into());
            let lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            let shifted = _mm512_sub_epi32(lanes, _mm512_set1_epi32(count as i32));
            let upper = (u32::from(u16::MAX) << count) as u16;
            let packed = _mm512_mask_permutexvar_epi32(selected, upper, shifted, remaining);
            (packed.simd_into(token), count as usize)
        }
    );
    partition(s, values, selected.to_bitmask() as u16)
}

/// Store the selected prefix and unselected suffix in disjoint banks.
/// Live lanes preserve order. The unused suffix of the left bank is staging space.
#[inline(always)]
pub fn partition_i32x16_store(
    s: Avx512,
    values: i32x16<Avx512>,
    selected: mask32x16<Avx512>,
    left: &mut [i32; 16],
    right: &mut [i32; 16],
) -> usize {
    fearless_simd::kernel!(
        #[inline(always)]
        fn store(
            _token: Avx512,
            values: i32x16<Avx512>,
            bits: u16,
            left: &mut [i32; 16],
            right: &mut [i32; 16],
        ) -> usize {
            let count = bits.count_ones() as usize;
            // Keep compression in registers on Zen 4. The left bank is
            // staging storage, so its unused suffix may be overwritten.
            let selected = _mm512_maskz_compress_epi32(bits, values.into());
            let unselected = _mm512_maskz_compress_epi32(!bits, values.into());
            let right_mask = (u32::from(u16::MAX) >> count) as u16;
            // SAFETY: left contains a full writable vector. Right is a
            // disjoint full vector, with at most 16-count words written
            // starting at count. Empty masks do not access the pointer.
            unsafe {
                _mm512_mask_storeu_epi32(left.as_mut_ptr(), u16::MAX, selected);
                _mm512_mask_storeu_epi32(right.as_mut_ptr().add(count), right_mask, unselected);
            }
            count
        }
    );
    store(s, values, selected.to_bitmask() as u16, left, right)
}

/// Load a prefix of at most 16 words, zeroing the inactive lanes.
#[inline(always)]
pub fn load_i32x16_prefix(s: Avx512, source: &[i32]) -> i32x16<Avx512> {
    fearless_simd::kernel!(
        #[inline(always)]
        fn load(token: Avx512, source: &[i32]) -> i32x16<Avx512> {
            let mask = (u32::from(u16::MAX) >> (16 - source.len().min(16))) as u16;
            // SAFETY: only words inside the shared slice are enabled.
            unsafe { _mm512_maskz_loadu_epi32(mask, source.as_ptr()) }.simd_into(token)
        }
    );
    load(s, source)
}

/// Split the live prefix between the two ends of the destination.
/// The two returned counts describe the words written, not the bank sizes.
#[inline(always)]
pub fn partition_i32x16_ends(
    s: Avx512,
    values: i32x16<Avx512>,
    selected: mask32x16<Avx512>,
    live: usize,
    destination: &mut [i32],
) -> (usize, usize) {
    let live = live.min(16);
    assert!(destination.len() >= live);
    fearless_simd::kernel!(
        #[inline(always)]
        fn store(
            _token: Avx512,
            values: i32x16<Avx512>,
            selected: u16,
            live: usize,
            destination: &mut [i32],
        ) -> (usize, usize) {
            let active = (u32::from(u16::MAX) >> (16 - live)) as u16;
            let left = active & selected;
            let right = active & !selected;
            let count = left.count_ones() as usize;
            let rest = live - count;
            let left_mask = (u32::from(u16::MAX) >> (16 - count)) as u16;
            let right_mask = (u32::from(u16::MAX) >> (16 - rest)) as u16;
            let head = _mm512_maskz_compress_epi32(left, values.into());
            let tail = _mm512_maskz_compress_epi32(right, values.into());
            // SAFETY: live is bounded by the slice, and count + rest is
            // live. Each store enables exactly its own disjoint prefix/suffix.
            unsafe {
                let base = destination.as_mut_ptr();
                _mm512_mask_storeu_epi32(base, left_mask, head);
                _mm512_mask_storeu_epi32(base.add(destination.len() - rest), right_mask, tail);
            }
            (count, rest)
        }
    );
    store(s, values, selected.to_bitmask() as u16, live, destination)
}

/// Load the live prefix of at most eight words and zero the inactive lanes.
#[inline(always)]
pub fn load_i32x8_zero(s: Avx2, source: &[i32]) -> i32x8<Avx2> {
    if let Some(full) = source.first_chunk::<8>() {
        return i32x8::load_array_ref(s, full);
    }
    fearless_simd::kernel!(
        #[inline(always)]
        fn load(token: Avx2, source: &[i32]) -> i32x8<Avx2> {
            let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let active = _mm256_cmpgt_epi32(_mm256_set1_epi32(source.len().min(8) as i32), lanes);
            // SAFETY: only words inside the shared slice are enabled.
            unsafe { _mm256_maskload_epi32(source.as_ptr(), active) }.simd_into(token)
        }
    );
    load(s, source)
}

/// Partition only the live prefix and write its two runs at opposite ends.
#[inline(always)]
pub fn partition_i32x8_ends(
    s: Avx2,
    values: i32x8<Avx2>,
    selected: mask32x8<Avx2>,
    live: usize,
    destination: &mut [i32],
) -> (usize, usize) {
    let live = live.min(8);
    assert!(destination.len() >= live);
    fearless_simd::kernel!(
        #[inline(always)]
        fn store(
            token: Avx2,
            values: i32x8<Avx2>,
            selected: mask32x8<Avx2>,
            live: usize,
            destination: &mut [i32],
        ) -> (usize, usize) {
            let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let active = _mm256_cmpgt_epi32(_mm256_set1_epi32(live as i32), lanes);
            let active = mask32x8::from_vector(active.simd_into(token));
            let (packed, left) = values.partition(selected & active);
            // Stable partition preserves the unselected active prefix
            // ahead of inactive lanes. Keep its offset in the register.
            let prefix = _mm256_cmpgt_epi32(_mm256_set1_epi32(left as i32), lanes);
            let suffix = _mm256_andnot_si256(prefix, active.to_vector().into());
            // SAFETY: live <= destination.len(). Left writes [0, left),
            // right writes [len - live + left, len) using the same lanes.
            unsafe {
                let base = destination.as_mut_ptr();
                _mm256_maskstore_epi32(base, prefix, packed.into());
                _mm256_maskstore_epi32(base.add(destination.len() - live), suffix, packed.into());
            }
            (left, live - left)
        }
    );
    store(s, values, selected, live, destination)
}

/// Compare-exchange both signed qwords in one record-sized borrow.
#[inline(always)]
pub fn compare_exchange_i64_pair_avx2(s: Avx2, pair: &mut [i64; 2], descending: bool) {
    fearless_simd::kernel!(
        #[inline(always)]
        fn compare_exchange(_token: Avx2, pair: &mut [i64; 2], descending: bool) {
            let ptr = pair.as_mut_ptr().cast();
            // SAFETY: this single exclusive borrow covers the entire unaligned vector.
            let keys = unsafe { _mm_loadu_si128(ptr) };
            let flipped = _mm_shuffle_epi32::<0x4e>(keys);
            let swap = if descending {
                _mm_cmpgt_epi64(flipped, keys)
            } else {
                _mm_cmpgt_epi64(keys, flipped)
            };
            let swap = _mm_unpacklo_epi64(swap, swap);
            let sorted = _mm_blendv_epi8(keys, flipped, swap);
            // SAFETY: the full vector writes exactly the same exclusive borrow.
            unsafe { _mm_storeu_si128(ptr, sorted) }
        }
    );
    compare_exchange(s, pair, descending)
}

/// Compare-exchange both signed qwords using native qword min/max.
#[inline(always)]
pub fn compare_exchange_i64_pair_avx512(s: Avx512, pair: &mut [i64; 2], descending: bool) {
    fearless_simd::kernel!(
        #[inline(always)]
        fn compare_exchange(_token: Avx512, pair: &mut [i64; 2], descending: bool) {
            let ptr = pair.as_mut_ptr().cast();
            // SAFETY: this single exclusive borrow covers the entire unaligned vector.
            let keys = unsafe { _mm_loadu_si128(ptr) };
            let flipped = _mm_shuffle_epi32::<0x4e>(keys);
            let lo = _mm_min_epi64(keys, flipped);
            let hi = _mm_max_epi64(keys, flipped);
            let sorted = if descending {
                _mm_unpacklo_epi64(hi, lo)
            } else {
                _mm_unpacklo_epi64(lo, hi)
            };
            // SAFETY: the full vector writes exactly the same exclusive borrow.
            unsafe { _mm_storeu_si128(ptr, sorted) }
        }
    );
    compare_exchange(s, pair, descending)
}

/// Load a prefix of at most eight qwords; inactive lanes are zero.
#[inline(always)]
pub fn load_i64x8_prefix(s: Avx512, source: &[i64]) -> i64x8<Avx512> {
    fearless_simd::kernel!(
        #[inline(always)]
        fn load(token: Avx512, source: &[i64]) -> i64x8<Avx512> {
            let active = (0xffu16 >> (8 - source.len().min(8))) as u8;
            // SAFETY: the mask enables only words in the shared slice.
            unsafe { _mm512_maskz_loadu_epi64(active, source.as_ptr().cast()) }.simd_into(token)
        }
    );
    load(s, source)
}

/// Stably partition the active prefix and write to the two ends.
#[inline(always)]
pub fn partition_i64x8_ends(
    s: Avx512,
    values: i64x8<Avx512>,
    selected: mask64x8<Avx512>,
    live: usize,
    destination: &mut [i64],
) -> (usize, usize) {
    let live = live.min(8);
    assert!(destination.len() >= live);
    fearless_simd::kernel!(
        #[inline(always)]
        fn store(
            token: Avx512,
            values: i64x8<Avx512>,
            selected: mask64x8<Avx512>,
            live: usize,
            destination: &mut [i64],
        ) -> (usize, usize) {
            let active = (0xffu16 >> (8 - live)) as u8;
            let selected = selected & mask64x8::from_bitmask(token, u64::from(active));
            let (partitioned, left_count) = partition_i64x8_permute(token, values, selected);
            let prefix = (0xffu16 >> (8 - left_count)) as u8;
            // The stable permutation leaves inactive lanes after all the live lanes.
            // SAFETY: live <= len. The enabled intervals are [0,left_count)
            // and [len-live+left_count,len); they are disjoint and in bounds.
            unsafe {
                let base = destination.as_mut_ptr();
                _mm512_mask_storeu_epi64(base.cast(), prefix, partitioned.into());
                _mm512_mask_storeu_epi64(
                    base.add(destination.len() - live).cast(),
                    active ^ prefix,
                    partitioned.into(),
                );
            }
            (left_count, live - left_count)
        }
    );
    store(s, values, selected, live, destination)
}

/// Partition two complete two-qword records. Only mask lanes 1 and 3
/// are significant. Returns both records and the selected record count.
#[inline(always)]
pub fn partition_u128x2_by_odd_lanes(
    s: Avx2,
    values: i64x4<Avx2>,
    selected: mask64x4<Avx2>,
) -> (i64x4<Avx2>, usize) {
    fearless_simd::kernel!(
        #[inline(always)]
        fn partition(
            token: Avx2,
            values: i64x4<Avx2>,
            selected: mask64x4<Avx2>,
        ) -> (i64x4<Avx2>, usize) {
            // Decision 0b1000 is the only stable partition that swaps.
            const CONTROLS: [[i32; 8]; 16] = {
                let mut rows = [[0, 1, 2, 3, 4, 5, 6, 7]; 16];
                rows[8] = [4, 5, 6, 7, 0, 1, 2, 3];
                rows
            };
            let bits = token.to_bitmask_mask64x4(selected) as usize & 0b1010;
            let control = i32x8::load_array_ref(token, &CONTROLS[bits]).into();
            let packed = _mm256_permutevar8x32_epi32(values.into(), control);
            (packed.simd_into(token), bits.count_ones() as usize)
        }
    );
    partition(s, values, selected)
}

/// Load up to four live qwords, zeroing the inactive suffix.
#[inline(always)]
pub fn load_i64x4_prefix(s: Avx2, source: &[i64]) -> i64x4<Avx2> {
    if let Some(full) = source.first_chunk::<4>() {
        return i64x4::load_array_ref(s, full);
    }
    fearless_simd::kernel!(
        #[inline(always)]
        fn load(token: Avx2, source: &[i64]) -> i64x4<Avx2> {
            let positions = _mm256_setr_epi64x(0, 1, 2, 3);
            let active =
                _mm256_cmpgt_epi64(_mm256_set1_epi64x(source.len().min(4) as i64), positions);
            // SAFETY: the mask only enables addresses in the shared borrow.
            unsafe { _mm256_maskload_epi64(source.as_ptr(), active) }.simd_into(token)
        }
    );
    load(s, source)
}

/// Write the two stable groups from the live prefix to opposite ends.
#[inline(always)]
pub fn partition_i64x4_ends(
    s: Avx2,
    values: i64x4<Avx2>,
    selected: mask64x4<Avx2>,
    live: usize,
    destination: &mut [i64],
) -> (usize, usize) {
    let live = live.min(4);
    assert!(destination.len() >= live);
    fearless_simd::kernel!(
        #[inline(always)]
        fn store(
            token: Avx2,
            values: i64x4<Avx2>,
            selected: mask64x4<Avx2>,
            live: usize,
            destination: &mut [i64],
        ) -> (usize, usize) {
            let positions = _mm256_setr_epi64x(0, 1, 2, 3);
            let active = _mm256_cmpgt_epi64(_mm256_set1_epi64x(live as i64), positions);
            let selected = selected & mask64x4::from_vector(active.simd_into(token));
            let (packed, left) = values.partition(selected);
            let prefix = _mm256_cmpgt_epi64(_mm256_set1_epi64x(left as i64), positions);
            let suffix = _mm256_andnot_si256(prefix, active);
            // SAFETY: stable partition leaves inactive lanes at the end.
            // The two enabled runs are disjoint and entirely in the borrow.
            unsafe {
                let ptr = destination.as_mut_ptr();
                _mm256_maskstore_epi64(ptr, prefix, packed.into());
                _mm256_maskstore_epi64(ptr.add(destination.len() - live), suffix, packed.into());
            }
            (left, live - left)
        }
    );
    store(s, values, selected, live, destination)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fearless_simd::{Level, SimdFrom, SimdMask};

    // Exercise partially live vectors, both empty sides and unselected lanes.
    // Reserve a hole between the output runs and sentinels outside the slice.
    macro_rules! check_ends {
        ($s:expr, $vector:ident, $mask:ident, $store:ident, $n:literal) => {{
            let lanes = core::array::from_fn::<_, $n, _>(|i| (i + 1) as _);
            let values = $vector::simd_from($s, lanes);
            for bits in [0, u64::MAX, 0x5555, 0xaaaa, 0x8b39] {
                let mask = $mask::from_bitmask($s, bits);
                for live in 0..=$n {
                    let mut dst = [-1; $n + 5];
                    let mut expected = dst;
                    let mut left = 0;
                    let mut right = 0;
                    for i in 0..live {
                        if bits & (1 << i) != 0 {
                            expected[1 + left] = lanes[i];
                            left += 1;
                        }
                        let j = live - 1 - i;
                        if bits & (1 << j) == 0 {
                            expected[live + 3 - right] = lanes[j];
                            right += 1;
                        }
                    }
                    let counts = $store($s, values, mask, live, &mut dst[1..live + 4]);
                    assert_eq!(counts, (left, right));
                    assert_eq!(dst, expected);
                }
            }
        }};
    }

    #[test]
    fn masked_stores_only_touch_live_ends() {
        let level = Level::new();
        if let Some(s) = level.as_avx2() {
            check_ends!(s, i32x8, mask32x8, partition_i32x8_ends, 8);
            check_ends!(s, i64x4, mask64x4, partition_i64x4_ends, 4);
        }
        if let Some(s) = level.as_avx512() {
            check_ends!(s, i32x16, mask32x16, partition_i32x16_ends, 16);
            check_ends!(s, i64x8, mask64x8, partition_i64x8_ends, 8);
        }
    }
}
