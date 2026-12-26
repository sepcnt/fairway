//! 128-bit tiles for WebAssembly and short Arm inputs.
use super::tables::{ENCODE_OFFSETS, HIGH, LOW, OFFSETS, PACK, unpadded};
use fearless_simd::{prelude::*, u8x16, u16x8, u32x4};

// The shifts below treat each four consecutive bytes as a little-endian word.
#[inline(always)]
fn le<S: Simd>(word: u32x4<S>) -> u32x4<S> {
    if cfg!(target_endian = "big") {
        word.swap_bytes()
    } else {
        word
    }
}

// Permute each triple [a, b, c] into the two words (a:b, b:c).
// The four sextets then start at bit positions 10, 4, 6 and 0.
#[inline(always)]
fn sextets<S: Simd>(x: u32x4<S>) -> u32x4<S> {
    ((x >> 10) & 0x0000_003fu32)
        | ((x << 4) & 0x0000_3f00u32)
        | ((x >> 6) & 0x003f_0000u32)
        | ((x << 8) & 0x3f00_0000u32)
}

#[inline(always)]
pub(super) fn encode<S: Simd>(s: S, input: &[u8], output: &mut [u8]) -> usize {
    let (tiles, _) = input.as_chunks::<12>();
    let (dst, _) = output.as_chunks_mut::<16>();
    s.vectorize(
        #[inline(always)]
        || {
            let expand = u8x16::load_array(s, super::tables::EXPAND);
            let offsets = u8x16::load_array(s, ENCODE_OFFSETS.map(|delta| delta as u8));
            let letters = u8x16::splat(s, 13);
            for (src, dst) in tiles.iter().zip(dst) {
                let mut tile = [0; 16];
                tile[..12].copy_from_slice(src);
                let pairs = u8x16::load_array(s, tile).swizzle_dyn(expand);
                let packed = le(sextets(le(pairs.bitcast()))).bitcast::<u8x16<_>>();
                let class = packed
                    .simd_lt(26u8)
                    .select(letters, packed.saturating_sub(51u8));
                (packed + offsets.swizzle_dyn(class)).store_slice(dst);
            }
        },
    );
    tiles.len() * 12
}

#[inline(always)]
pub(super) fn decode<S: Simd>(s: S, input: &[u8], output: &mut [u8]) -> Option<usize> {
    let size = unpadded(input) / 16 * 16;
    s.vectorize(
        #[inline(always)]
        || {
            let (encoded, _) = input[..size].as_chunks::<16>();
            let (decoded, _) = output[..size / 4 * 3].as_chunks_mut::<12>();
            let high_classes = u8x16::load_array(s, HIGH);
            let low_classes = u8x16::load_array(s, LOW);
            let offsets = u8x16::load_array(s, OFFSETS);
            let pack = u8x16::load_array(s, PACK);
            let one = u8x16::splat(s, 1);
            let zero = u8x16::splat(s, 0);
            for (src, dst) in encoded.iter().zip(decoded) {
                let ascii = u8x16::load_array_ref(s, src);
                let hi = ascii >> 4u32;
                let bad = high_classes.swizzle_dyn(hi) & low_classes.swizzle_dyn(ascii & 15);
                if !bad.simd_eq(0).all_true() {
                    return None;
                }
                let slash = ascii.simd_eq(b'/').select(one, zero);
                let sextets = ascii + offsets.swizzle_dyn(hi - slash);
                let halves = le(sextets.bitcast()).bitcast::<u16x8<_>>();
                // Two 12-bit pairs in each word. Shift the high pair
                // down and the low pair up; PACK takes only the low 24 bits.
                let pairs = (((halves & 63) << 6) | (halves >> 8)).bitcast::<u32x4<_>>();
                let words = (pairs << 12) | (pairs >> 16);
                let bytes = le(words).bitcast::<u8x16<_>>().swizzle_dyn(pack);
                dst.copy_from_slice(&bytes.as_slice()[..12]);
            }
            Some(size)
        },
    )
}
