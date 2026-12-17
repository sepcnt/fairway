//! RFC 4648 Base64, with strict decoding of the standard alphabet.

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const PORTABLE_PACKETS: bool = cfg!(any(
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
));

/// Number of bytes required for padded encoding, or None on overflow.
pub const fn encoded_size(input_size: usize) -> Option<usize> {
    input_size.div_ceil(3).checked_mul(4)
}

/// Encode into the destination prefix. Return the number of bytes written,
/// or None if the destination is too short.
#[inline]
pub fn encode(input: &[u8], output: &mut [u8]) -> Option<usize> {
    if input.len() < 3 {
        if input.is_empty() {
            return Some(0);
        }
        *output.first_chunk_mut::<4>()? = encode_remainder(input);
        return Some(4);
    }
    // Keep this expression shared with callers that provision an exact
    // encoded-size destination, so inlining can reuse their size proof.
    let size = encoded_size(input.len())?;
    let output = output.get_mut(..size)?;
    // The 128-bit path needs less lookahead than the wide x86 tiles.
    const BULK_MIN: usize = if PORTABLE_PACKETS { 24 } else { 64 };
    if input.len() < BULK_MIN {
        let (triples, tail) = input.as_chunks::<3>();
        encode_quartets(triples, tail, output);
    } else {
        encode_bulk(input, output);
    }
    Some(size)
}

// Keep target selection and bulk state out of the short-message entry.
#[inline(never)]
fn encode_bulk(input: &[u8], output: &mut [u8]) {
    let prefix = fairytile::select_simd!(
        s,
        avx512 => encode_avx512(s, input, output),
        avx2 => encode_avx2(s, input, output),
        neon => {
            #[cfg(target_endian = "little")]
            { encode_packets::neon(s, input, output) }
            #[cfg(target_endian = "big")]
            { let _ = s; 0 }
        },
        wasm => {
            #[cfg(target_endian = "little")]
            { encode_packets::portable(s, input, output) }
            #[cfg(target_endian = "big")]
            { let _ = s; 0 }
        },
        scalar => 0,
    );
    let (triples, tail) = input[prefix..].as_chunks::<3>();
    encode_quartets(triples, tail, &mut output[prefix / 3 * 4..]);
}

#[inline(always)]
fn encode_quartets(triples: &[[u8; 3]], tail: &[u8], output: &mut [u8]) {
    let (quartets, _) = output.as_chunks_mut::<4>();
    let (body, last) = quartets.split_at_mut(triples.len());
    // The padded tail is disjoint from the body. Finish it first so the
    // full-quartet loop does not keep tail addresses or lengths live.
    if let Some(out) = last.first_mut() {
        *out = encode_remainder(tail);
    }
    for (&[a, b, c], out) in triples.iter().zip(body) {
        *out = encode_group(a, b, c).to_le_bytes();
    }
}

#[inline(always)]
fn encode_remainder(tail: &[u8]) -> [u8; 4] {
    let packed = match *tail {
        [a] => (encode_group(a, 0, 0) & 0x0000_ffff) | 0x3d3d_0000,
        [a, b] => (encode_group(a, b, 0) & 0x00ff_ffff) | 0x3d00_0000,
        _ => unreachable!("only a partial triple remains"),
    };
    packed.to_le_bytes()
}

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod encode_packets {
    use fearless_simd::prelude::*;

    pub(super) const EXPAND: [u8; 16] = [0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 11, 12];
    // Offset for sextets 26..51, then 52..63, then 0..25.
    pub(super) const OFFSETS: [i8; 16] = [
        71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -19, -16, 65, 0, 0,
    ];

    #[inline(always)]
    pub(super) fn sextets<S: Simd, V: SimdInt<S, Element = u32>>(triples: V) -> V {
        let splat = |value| V::splat(triples.token(), value);
        let a = (triples >> 2) & splat(0x0000_003f);
        let b = ((triples << 12) & splat(0x0000_3000)) | ((triples >> 4) & splat(0x0000_0f00));
        let c = ((triples << 10) & splat(0x003c_0000)) | ((triples >> 6) & splat(0x0003_0000));
        let d = (triples << 8) & splat(0x3f00_0000);
        a | b | c | d
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    pub(super) fn neon(s: fearless_simd::Neon, input: &[u8], output: &mut [u8]) -> usize {
        use fearless_simd::{u8x16, u8x64};

        // Deinterleave sixteen triples into three 16-byte groups. Fill the
        // spare group with valid selectors; its output is not used.
        const LANES: [u8; 64] = {
            let mut selectors = [0; 64];
            let mut i = 0;
            while i < 48 {
                selectors[i] = (3 * (i % 16) + i / 16) as u8;
                i += 1;
            }
            selectors
        };
        let (blocks, tail) = input.as_chunks::<48>();
        let consumed = blocks.len() * 48;
        if !blocks.is_empty() {
            s.vectorize(
                #[inline(always)]
                || {
                    let layout = u8x64::load_array(s, LANES);
                    let alphabet = u8x64::load_array_ref(s, super::ALPHABET);
                    let (destinations, _) = output.as_chunks_mut::<64>();
                    for (src, dst) in blocks.iter().zip(destinations) {
                        let ([first, second, third], _) = src.as_chunks::<16>() else {
                            unreachable!("a 48-byte tile has three 16-byte registers");
                        };
                        let a = u8x16::load_array_ref(s, first);
                        let b = u8x16::load_array_ref(s, second);
                        let c = u8x16::load_array_ref(s, third);
                        let (ab, cd) = a
                            .combine(b)
                            .combine(c.combine(c))
                            .swizzle_dyn(layout)
                            .split();
                        let (a, b) = ab.split();
                        let (c, _) = cd.split();
                        let x = a >> 2;
                        let y = ((a << 4) | (b >> 4)) & 63u8;
                        let z = ((b << 2) | (c >> 6)) & 63u8;
                        let w = c & 63u8;
                        let (xy, zw) = alphabet
                            .swizzle_dyn(x.combine(y).combine(z.combine(w)))
                            .split();
                        let (x, y) = xy.split();
                        let (z, w) = zw.split();
                        s.store_four_interleaved_u8x16([x, y, z, w], dst);
                    }
                },
            );
        }
        consumed
            + if tail.len() >= 16 {
                portable(s, tail, &mut output[consumed / 3 * 4..])
            } else {
                0
            }
    }

    #[cfg(any(
        all(target_arch = "aarch64", target_endian = "little"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    pub(super) fn portable<S: Simd>(s: S, input: &[u8], output: &mut [u8]) -> usize {
        use fearless_simd::{u8x16, u32x4};

        s.vectorize(
            #[inline(always)]
            || {
                let expand = u8x16::load_array(s, EXPAND);
                let offsets = u8x16::load_array(s, OFFSETS.map(|delta| delta as u8));
                let letters = u8x16::splat(s, 13);
                let (destinations, _) = output.as_chunks_mut::<16>();
                // Consume four triples per tile. The scalar suffix handles
                // a last tile without a full-width load and any padding.
                for (src, dst) in input.windows(16).step_by(12).zip(destinations) {
                    let packed = u8x16::from_slice(s, src)
                        .swizzle_dyn(expand)
                        .bitcast::<u32x4<_>>();
                    let packed = sextets(packed).bitcast::<u8x16<_>>();
                    let class = packed
                        .simd_lt(26u8)
                        .select(letters, packed.saturating_sub(51u8));
                    (packed + offsets.swizzle_dyn(class)).store_slice(dst);
                }
            },
        );
        ((input.len() - 16) / 12 + 1) * 12
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn encode_avx2(s: fearless_simd::Avx2, input: &[u8], output: &mut [u8]) -> usize {
    use fearless_simd::{prelude::*, u8x16, u8x32, u32x8};

    // Each 128-bit half expands its own four triples. The two loads
    // consume 24 bytes, with four readable lookahead bytes between tiles.
    let blocks = (input.len() - 28) / 24 + 1;
    s.vectorize(
        #[inline(always)]
        || {
            let expand = u8x32::block_splat(u8x16::load_array(s, encode_packets::EXPAND));
            let offsets = encode_packets::OFFSETS.map(|x| x as u8);
            let offsets = u8x32::block_splat(u8x16::load_array(s, offsets));
            let (destinations, _) = output.as_chunks_mut::<32>();
            for (src, dst) in input.windows(28).step_by(24).zip(destinations) {
                let lo = u8x16::from_slice(s, &src[..16]);
                let hi = u8x16::from_slice(s, &src[12..]);
                let triples = lo
                    .combine(hi)
                    .swizzle_dyn_within_blocks(expand)
                    .bitcast::<u32x8<_>>();
                let sextets = encode_packets::sextets(triples).bitcast::<u8x32<_>>();
                let class = sextets.saturating_sub(51u8);
                let class = sextets.simd_lt(26u8).select(u8x32::splat(s, 13), class);
                (sextets + offsets.swizzle_dyn_within_blocks(class)).store_slice(dst);
            }
        },
    );
    blocks * 24
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn encode_avx512(s: fearless_simd::Avx512, input: &[u8], output: &mut [u8]) -> usize {
    use fearless_simd::{prelude::*, u8x64, u64x8};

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
    let Some(last_window) = input.last_chunk::<64>() else {
        return 0;
    };
    let blocks = input.len() / 48;
    let ordinary = (input.len() - 64) / 48 + 1;
    s.vectorize(
        #[inline(always)]
        || {
            let (destinations, _) = output.as_chunks_mut::<64>();
            let layout = u8x64::load_array(s, EXPAND);
            // Each pair of reordered triples supplies one 64-bit lane.
            // Read the four six-bit fields of each triple in output order.
            let shifts = u64x8::splat(s, 0x3036_242a_1016_040a).bitcast::<u8x64<_>>();
            let alphabet = u8x64::load_array_ref(s, ALPHABET);
            // Load within the input, advancing only the 48 bytes consumed.
            // This uses Highway's 48-to-64 byte tile without an overread.
            for (src, dst) in input.windows(64).step_by(48).zip(destinations.iter_mut()) {
                let bytes = u8x64::from_slice(s, src);
                encode_tile(bytes, layout, shifts, alphabet).store_slice(dst);
            }
            if ordinary != blocks {
                // The last complete 48-byte tile has fewer than 16 bytes
                // after it. Rebase its selectors onto the last safe load.
                let offset = 16 - (input.len() - blocks * 48) as u8;
                let bytes = u8x64::load_array_ref(s, last_window);
                encode_tile(bytes, layout + offset, shifts, alphabet)
                    .store_slice(&mut destinations[ordinary]);
            }
        },
    );
    blocks * 48
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn encode_tile(
    bytes: fearless_simd::u8x64<fearless_simd::Avx512>,
    layout: fearless_simd::u8x64<fearless_simd::Avx512>,
    shifts: fearless_simd::u8x64<fearless_simd::Avx512>,
    alphabet: fearless_simd::u8x64<fearless_simd::Avx512>,
) -> fearless_simd::u8x64<fearless_simd::Avx512> {
    use fearless_simd::{Avx512ByteWindows, prelude::*, u64x8};
    let triples: u64x8<_> = bytes.swizzle_dyn(layout).bitcast();
    alphabet.swizzle_dyn(triples.byte_windows(shifts) & 63u8)
}

// One lookup translates a 12-bit group into its two output bytes.
const ENCODE_PAIRS: [u16; 4096] = {
    let mut pairs = [0; 4096];
    let mut i = 0;
    while i < pairs.len() {
        pairs[i] = u16::from_le_bytes([ALPHABET[i >> 6], ALPHABET[i & 63]]);
        i += 1;
    }
    pairs
};

#[inline]
fn encode_group(a: u8, b: u8, c: u8) -> u32 {
    let left = (usize::from(a) << 4) | (usize::from(b) >> 4);
    let right = (usize::from(b & 15) << 8) | usize::from(c);
    u32::from(ENCODE_PAIRS[left]) | (u32::from(ENCODE_PAIRS[right]) << 16)
}

/// Strictly decode standard Base64. Reject whitespace and noncanonical
/// padding bits. The output must have room for three bytes per input
/// quartet. On malformed input, a prefix of the output may have changed.
#[inline]
pub fn decode(input: &[u8], output: &mut [u8]) -> Option<usize> {
    if !input.len().is_multiple_of(4) {
        return None;
    }
    let output = output.get_mut(..input.len() / 4 * 3)?;
    const BULK_MIN: usize = if PORTABLE_PACKETS { 32 } else { 64 };
    if input.len() < BULK_MIN {
        return decode_tail(input, output);
    }
    decode_bulk(input, output)
}

// Keep SIMD dispatch and wide loop state out of the short entry.
#[inline(never)]
fn decode_bulk(input: &[u8], output: &mut [u8]) -> Option<usize> {
    let prefix = fairytile::select_simd!(
        s,
        avx512 => decode_avx512(s, input, output),
        avx2 => decode_avx2(s, input, output),
        portable => {
            #[cfg(target_endian = "little")]
            { decode_packets::portable(s, input, output) }
            #[cfg(target_endian = "big")]
            { let _ = s; Some(0) }
        },
        scalar => Some(0),
    )?;
    let written = prefix / 4 * 3;
    decode_tail(&input[prefix..], &mut output[written..]).map(|tail| written + tail)
}

#[inline]
fn decode_tail(input: &[u8], output: &mut [u8]) -> Option<usize> {
    let (quartets, _) = input.as_chunks::<4>();
    let Some((&[a, b, c, d], body)) = quartets.split_last() else {
        return Some(0);
    };
    let capacity = output.len();
    let (triples, _) = output.as_chunks_mut::<3>();
    let (last, out) = triples.split_last_mut()?;
    for (&[a, b, c, d], dst) in body.iter().zip(out) {
        let [a, b, c, d] = [a, b, c, d].map(|c| DECODE[c as usize]);
        if (a | b | c | d) & INVALID != 0 {
            return None;
        }
        *dst = decode_group(a, b, c, d);
    }

    let (a, b) = (value(a)?, value(b)?);
    if c == b'=' {
        if d != b'=' || b & 15 != 0 {
            return None;
        }
        last[0] = a << 2 | b >> 4;
        return Some(capacity - 2);
    }
    let c = value(c)?;
    if d == b'=' {
        if c & 3 != 0 {
            return None;
        }
        [last[0], last[1], _] = decode_group(a, b, c, 0);
        return Some(capacity - 1);
    }
    *last = decode_group(a, b, c, value(d)?);
    Some(capacity)
}

const INVALID: u8 = 0x80;
const DECODE: [u8; 256] = {
    let mut map = [INVALID; 256];
    let mut i = 0;
    while i < ALPHABET.len() {
        map[ALPHABET[i] as usize] = i as u8;
        i += 1;
    }
    map
};

#[inline]
fn value(byte: u8) -> Option<u8> {
    let value = DECODE[byte as usize];
    (value != INVALID).then_some(value)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn decode_avx512(s: fearless_simd::Avx512, input: &[u8], output: &mut [u8]) -> Option<usize> {
    use fearless_simd::{i16x32, prelude::*, u8x64, u16x32};
    const LOW: [u8; 64] = lookup_part(0);
    const HIGH: [u8; 64] = lookup_part(64);
    const PACK: [u8; 64] = {
        let mut indices = [0; 64];
        let mut i = 0;
        while i < 48 {
            indices[i] = (i / 3 * 4 + 2 - i % 3) as u8;
            i += 1;
        }
        indices
    };
    let mut size = input.len() / 64 * 64;
    if size == input.len() && input.last() == Some(&b'=') {
        size -= 64;
    }
    s.vectorize(
        #[inline(always)]
        || {
            let (encoded, _) = input[..size].as_chunks::<64>();
            let (decoded, _) = output[..size / 4 * 3].as_chunks_mut::<48>();
            let low = u8x64::load_array(s, LOW);
            let high = u8x64::load_array(s, HIGH);
            let pack = u8x64::load_array(s, PACK);
            let index_mask = u8x64::splat(s, 0x7F);
            let invalid = u8x64::splat(s, INVALID);
            let lo_sextet = u16x32::splat(s, 63);
            let weights = fearless_simd::i32x16::splat(s, 0x0001_1000).bitcast::<i16x32<_>>();
            for (src, dst) in encoded.iter().zip(decoded) {
                let ascii = u8x64::load_array_ref(s, src);
                let sextets = low.concat_swizzle_dyn(high, ascii & index_mask);
                if !(ascii | sextets).simd_ge(invalid).all_false() {
                    return None;
                }
                let lanes: u16x32<_> = sextets.bitcast();
                let pairs = ((lanes & lo_sextet) << 6) | (lanes >> 8);
                let word = pairs.bitcast::<i16x32<_>>().pairwise_dot_product(weights);
                let bytes = word.bitcast::<u8x64<_>>().swizzle_dyn(pack);
                dst.copy_from_slice(&bytes.as_slice()[..48]);
            }
            Some(size)
        },
    )
}

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod decode_packets {
    use super::ALPHABET;

    // Upper/lowercase letters share validation classes, but have
    // different decoding offsets. The two punctuation bytes share
    // their high nibble; slash uses offset entry one instead of two.
    pub(super) const HIGH: [u8; 16] = [0, 0, 1, 2, 4, 8, 4, 8, 0, 0, 0, 0, 0, 0, 0, 0];
    pub(super) const LOW: [u8; 16] = {
        let mut masks = [0; 16];
        let mut i = 0;
        while i < ALPHABET.len() {
            let ch = ALPHABET[i] as usize;
            masks[ch & 15] |= HIGH[ch >> 4];
            i += 1;
        }
        masks
    };
    pub(super) const OFFSETS: [u8; 16] = [
        0,
        63 - b'/',
        62 - b'+',
        52 - b'0',
        0u8.wrapping_sub(b'A'),
        0u8.wrapping_sub(b'A'),
        26u8.wrapping_sub(b'a'),
        26u8.wrapping_sub(b'a'),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];

    #[cfg(any(
        all(target_arch = "aarch64", target_endian = "little"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    pub(super) fn portable<S: fearless_simd::Simd>(
        s: S,
        input: &[u8],
        output: &mut [u8],
    ) -> Option<usize> {
        use fearless_simd::{prelude::*, u8x16, u16x8, u32x4};

        const PACK: [u8; 16] = [2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 0, 0, 0, 0];
        // Leave a padded final quartet for the canonical scalar tail.
        let unpadded = input.len() - 4 * usize::from(input.last() == Some(&b'='));
        let size = unpadded / 16 * 16;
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
                    let valid = high_classes.swizzle_dyn(hi) & low_classes.swizzle_dyn(ascii & 15);
                    if !valid.simd_eq(0).all_false() {
                        return None;
                    }
                    let slash = ascii.simd_eq(b'/').select(one, zero);
                    let sextets = ascii + offsets.swizzle_dyn(hi - slash);
                    let halves = sextets.bitcast::<u16x8<_>>();
                    // Two 12-bit pairs in each word. Shift the high pair
                    // down and the low pair up; PACK takes only the low 24 bits.
                    let pairs = (((halves & 63) << 6) | (halves >> 8)).bitcast::<u32x4<_>>();
                    let words = (pairs << 12) | (pairs >> 16);
                    let bytes = words.bitcast::<u8x16<_>>().swizzle_dyn(pack);
                    dst.copy_from_slice(&bytes.as_slice()[..12]);
                }
                Some(size)
            },
        )
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn decode_avx2(s: fearless_simd::Avx2, input: &[u8], output: &mut [u8]) -> Option<usize> {
    use decode_packets::{HIGH, LOW, OFFSETS};
    use fearless_simd::{i16x16, prelude::*, u8x16, u8x32, u16x16};
    const PACK: [u8; 32] = {
        let mut indices = [0; 32];
        let mut i = 0;
        while i < 24 {
            indices[i + (i / 12) * 4] = (i / 3 * 4 + 2 - i % 3) as u8;
            i += 1;
        }
        indices
    };
    let mut size = input.len() / 32 * 32;
    if size == input.len() && input.last() == Some(&b'=') {
        size -= 32;
    }
    s.vectorize(
        #[inline(always)]
        || {
            let (encoded, _) = input[..size].as_chunks::<32>();
            let (decoded, _) = output[..size / 4 * 3].as_chunks_mut::<24>();
            let pack = u8x32::load_array(s, PACK);
            let table = |bytes| u8x32::block_splat(u8x16::load_array(s, bytes));
            let high_classes = table(HIGH);
            let low_classes = table(LOW);
            let offsets = table(OFFSETS);
            let weights = fearless_simd::i32x8::splat(s, 0x0001_1000).bitcast::<i16x16<_>>();
            for (src, dst) in encoded.iter().zip(decoded) {
                let bytes = u8x32::load_array_ref(s, src);
                let hi = (bytes.bitcast::<u16x16<_>>() >> 4u32).bitcast::<u8x32<_>>() & 15;
                let lo = bytes & 15;
                let admitted = high_classes.swizzle_dyn_within_blocks(hi)
                    & low_classes.swizzle_dyn_within_blocks(lo);
                if !admitted.simd_eq(0).all_false() {
                    return None;
                }
                let slash = bytes
                    .simd_eq(b'/')
                    .select(u8x32::splat(s, 1), u8x32::splat(s, 0));
                let sextets = bytes + offsets.swizzle_dyn_within_blocks(hi - slash);
                let lanes: u16x16<_> = sextets.bitcast();
                let pairs = ((lanes & 63) << 6) | (lanes >> 8);
                let words = pairs.bitcast::<i16x16<_>>().pairwise_dot_product(weights);
                let out = words.bitcast::<u8x32<_>>().swizzle_dyn(pack);
                let (front, back) = dst.split_at_mut(12);
                front.copy_from_slice(&out.as_slice()[..12]);
                back.copy_from_slice(&out.as_slice()[16..28]);
            }
            Some(size)
        },
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const fn lookup_part(start: usize) -> [u8; 64] {
    let mut table = [0; 64];
    let mut i = 0;
    while i < 64 {
        table[i] = DECODE[start + i];
        i += 1;
    }
    table
}

#[inline]
fn decode_group(a: u8, b: u8, c: u8, d: u8) -> [u8; 3] {
    [a << 2 | b >> 4, b << 4 | c >> 2, c << 6 | d]
}
