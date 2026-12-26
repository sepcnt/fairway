use super::{
    ALPHABET, DECODE, decode_wide,
    tables::{ENCODE_OFFSETS, HIGH, LOW, OFFSETS, PACK, unpadded},
};
use fairway_simd::Native;
use fairway_simd::x86::{
    byte_windows, load_u8x64_prefix, maddubs_32, maddubs_64, store_u8x64_prefix,
};
use fearless_simd::{
    i8x32, i8x64, i16x16, i16x32, i32x8, i32x16, prelude::*, u8x16, u8x32, u8x64, u16x16, u32x8,
    u64x8,
};

fearless_simd::kernel!(
    #[inline(always)]
    pub(super) fn encode_avx2(s: Avx2, input: &[u8], output: &mut [u8]) -> usize {
        // The two 16-byte loads overlap by eight. The high half selects
        // bytes 4..16, so even the very last 24-byte tile fits exactly.
        let (tiles, _) = input.as_chunks::<24>();

        let lo = u8x16::load_array(s, super::tables::EXPAND);
        let expand = lo.combine(lo + 4u8);
        let high = i32x8::splat(s, 0x0400_0040).bitcast::<i16x16<_>>();
        let low = i32x8::splat(s, 0x0100_0010).bitcast::<i16x16<_>>();
        let offsets = ENCODE_OFFSETS.map(|x| x as u8);
        let offsets = u8x32::block_splat(u8x16::load_array(s, offsets));
        let (destinations, _) = output.as_chunks_mut::<32>();
        for (src, dst) in tiles.iter().zip(destinations) {
            let lo = u8x16::from_slice(s, &src[..16]);
            let hi = u8x16::from_slice(s, &src[8..]);
            let triples = lo
                .combine(hi)
                .swizzle_dyn_within_blocks(expand)
                .bitcast::<i16x16<_>>();
            // [b, a, c, b] makes two little-endian words. Select the
            // six bits at shifts (10, 4) and (6, 0) using the high and
            // low halves of products by powers of two.
            let even = s.mul_high_i16s(triples, high) & 0x003f;
            let odd = (triples * low) & 0x3f00;
            let sextets = (even | odd).bitcast::<u8x32<_>>();
            let class = sextets.saturating_sub(51u8);
            let class = sextets.simd_lt(26u8).select(u8x32::splat(s, 13), class);
            (sextets + offsets.swizzle_dyn_within_blocks(class)).store_slice(dst);
        }
        tiles.len() * 24
    }
);

fearless_simd::kernel!(
    #[inline(always)]
    pub(super) fn encode_avx512(s: Avx512, input: &[u8], output: &mut [u8]) -> usize {
        const EXPAND: [u8; 64] = {
            let mut indices = [0; 64];
            let positions = [1, 0, 2, 1];
            let mut i = 0;
            while i < 64 {
                indices[i] = (i / 4 * 3 + positions[i % 4]) as u8;
                i += 1;
            }
            indices
        };
        // Each 64-bit lane holds two rearranged triples. Extract their
        // eight sextets in output order, then translate with one shuffle.
        let (groups, rest) = input.as_chunks::<192>();
        let (head, tail) = output.split_at_mut(groups.len() * 256);
        let layout = u8x64::load_array(s, EXPAND);
        let shifts = u64x8::splat(s, 0x3036_242a_1016_040a).bitcast::<u8x64<_>>();
        let alphabet = u8x64::load_array_ref(s, ALPHABET);
        let encode = |grouped: u8x64<_>| {
            alphabet.swizzle_dyn(byte_windows(s, grouped.bitcast(), shifts) & 63u8)
        };

        // Load three tiles at their start and the fourth at the last
        // possible address. All four loads stay within the 192-byte group.
        for (src, dst) in groups.iter().zip(head.as_chunks_mut::<256>().0) {
            for (j, out) in dst.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                let offset = (j * 48).min(128);
                let bytes = u8x64::from_slice(s, &src[offset..offset + 64]);
                let positions = if j == 3 { layout + 16u8 } else { layout };
                encode(bytes.swizzle_dyn(positions)).store_slice(out);
            }
        }
        for (src, dst) in rest
            .as_chunks::<48>()
            .0
            .iter()
            .zip(tail.as_chunks_mut::<64>().0)
        {
            let bytes = load_u8x64_prefix(s, src);
            encode(bytes.swizzle_dyn(layout)).store_slice(dst);
        }
        input.len() / 48 * 48
    }
);

fearless_simd::kernel!(
    #[inline(always)]
    pub(super) fn decode_avx2(s: Avx2, input: &[u8], output: &mut [u8]) -> Option<usize> {
        let size = unpadded(input) / 32 * 32;

        let (encoded, _) = input[..size].as_chunks::<32>();
        let (decoded, _) = output[..size / 4 * 3].as_chunks_mut::<24>();
        // Each block shuffle emits 12 bytes. Slide the second group
        // of three words over the gap before the single 24-byte copy.
        let layout = u32x8::load_array(s, [0, 1, 2, 4, 5, 6, 0, 0]);
        let pack = u8x32::block_splat(u8x16::load_array(s, PACK));
        let table = |bytes| u8x32::block_splat(u8x16::load_array(s, bytes));
        let high_classes = table(HIGH);
        let low_classes = table(LOW);
        let offsets = table(OFFSETS);
        let merge = i16x16::splat(s, 0x0140).bitcast::<i8x32<_>>();
        let weights = i32x8::splat(s, 0x0001_1000).bitcast::<i16x16<_>>();
        for (src, dst) in encoded.iter().zip(decoded) {
            let bytes = u8x32::load_array_ref(s, src);
            let hi = (bytes.bitcast::<u16x16<_>>() >> 4u32).bitcast::<u8x32<_>>() & 15;
            let lo = bytes & 15;
            let bad = high_classes.swizzle_dyn_within_blocks(hi)
                & low_classes.swizzle_dyn_within_blocks(lo);
            if !bad.simd_eq(0).all_true() {
                return None;
            }
            let slash = bytes
                .simd_eq(b'/')
                .select(u8x32::splat(s, 1), u8x32::splat(s, 0));
            let sextets = bytes + offsets.swizzle_dyn_within_blocks(hi - slash);
            let pairs = maddubs_32(s, sextets, merge);
            let words = pairs.pairwise_dot_product(weights);
            let out = words.bitcast::<u8x32<_>>().swizzle_dyn_within_blocks(pack);
            let packed = s.permute_words(out.bitcast(), layout).bitcast::<u8x32<_>>();
            dst.copy_from_slice(&packed.as_slice()[..24]);
        }
        Some(size)
    }
);

fearless_simd::kernel!(
    #[inline(always)]
    pub(super) fn decode_avx512(s: Avx512, input: &[u8], output: &mut [u8]) -> Option<usize> {
        const PACK: [u8; 64] = {
            let mut indices = [0; 64];
            let mut i = 0;
            while i < 48 {
                indices[i] = (i / 3 * 4 + 2 - i % 3) as u8;
                i += 1;
            }
            indices
        };

        let low = u8x64::from_slice(s, &DECODE[..64]);
        let high = u8x64::from_slice(s, &DECODE[64..128]);
        let pack = u8x64::load_array(s, PACK);
        // Multiply-add adjacent digits by [64, 1], then pairs by [4096, 1].
        let merge = i16x32::splat(s, 0x0140).bitcast::<i8x64<_>>();
        let weights = i32x16::splat(s, 0x0001_1000).bitcast::<i16x32<_>>();
        decode_wide(
            s,
            input,
            output,
            #[inline(always)]
            |src, dst| {
                let ascii = u8x64::load_array_ref(s, src);
                let sextets = low.concat_swizzle_dyn(high, ascii);
                let pairs = maddubs_64(s, sextets, merge);
                let word = pairs.pairwise_dot_product(weights);
                let bytes = word.bitcast::<u8x64<_>>().swizzle_dyn(pack);
                store_u8x64_prefix(s, bytes, dst);
                // Reject bytes with bit 7 set regardless of how the backend
                // handles out-of-range table indices.
                ascii | sextets
            },
        )
    }
);
