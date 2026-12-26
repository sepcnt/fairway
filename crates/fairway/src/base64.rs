//! RFC 4648 Base64, with strict decoding of the standard alphabet.

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod portable;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const PORTABLE_PACKETS: bool = cfg!(any(
    target_arch = "aarch64",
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
    // The 128-bit path also handles partial tiles below 48 bytes.
    const BULK_MIN: usize = if PORTABLE_PACKETS { 24 } else { 48 };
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
        avx512 => x86::encode_avx512(s, input, output),
        avx2 => x86::encode_avx2(s, input, output),
        neon => neon::encode(s, input, output),
        wasm => portable::encode(s, input, output),
        scalar => 0,
    );
    if prefix == input.len() {
        return;
    }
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
        avx512 => x86::decode_avx512(s, input, output),
        avx2 => x86::decode_avx2(s, input, output),
        neon => neon::decode(s, input, output),
        wasm => portable::decode(s, input, output),
        scalar => Some(0),
    )?;
    let written = prefix / 4 * 3;
    if prefix == input.len() {
        return Some(written);
    }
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

#[inline]
fn decode_group(a: u8, b: u8, c: u8, d: u8) -> [u8; 3] {
    [a << 2 | b >> 4, b << 4 | c >> 2, c << 6 | d]
}

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod tables {
    use super::ALPHABET;

    // Upper/lowercase letters share validation classes, but have
    // different decoding offsets. The two punctuation bytes share
    // their high nibble; slash uses offset entry one instead of two.
    // LOW clears a class bit for each valid byte. Bit 4 is never
    // cleared, so high nibbles outside 2..=7 always fail.
    pub(super) const HIGH: [u8; 16] = [16, 16, 1, 2, 4, 8, 4, 8, 16, 16, 16, 16, 16, 16, 16, 16];
    pub(super) const LOW: [u8; 16] = {
        let mut masks = [0xff; 16];
        let mut i = 0;
        while i < ALPHABET.len() {
            let ch = ALPHABET[i] as usize;
            masks[ch & 15] &= !HIGH[ch >> 4];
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

    // Offset for sextets 26..51, then 52..63, then 0..25.
    pub(super) const ENCODE_OFFSETS: [i8; 16] = [
        71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -19, -16, 65, 0, 0,
    ];

    pub(super) const EXPAND: [u8; 16] = [1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10];
    pub(super) const PACK: [u8; 16] = [2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 0, 0, 0, 0];

    #[inline]
    pub(super) fn unpadded(input: &[u8]) -> usize {
        // Leave any padded quartet for canonical tail validation.
        input.len() - 4 * usize::from(input.last() == Some(&b'='))
    }
}

// Four independent tiles share one validity test. All stores stay within
// the output prefix that may change even when the input is malformed.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn decode_wide<S, V>(
    s: S,
    input: &[u8],
    output: &mut [u8],
    decode: impl Fn(&[u8; 64], &mut [u8; 48]) -> V,
) -> Option<usize>
where
    S: fearless_simd::Simd,
    V: fearless_simd::SimdInt<S, Element = u8>,
{
    use fearless_simd::prelude::*;
    let size = tables::unpadded(input) / 64 * 64;
    let (encoded, _) = input[..size].as_chunks::<64>();
    let (decoded, _) = output[..size / 4 * 3].as_chunks_mut::<48>();
    let (groups, rest) = encoded.as_chunks::<4>();
    let (out, tail) = decoded.as_chunks_mut::<4>();
    let invalid = V::splat(s, INVALID);
    for (src, dst) in groups.iter().zip(out) {
        let mut flags = V::splat(s, 0);
        for i in 0..4 {
            flags |= decode(&src[i], &mut dst[i]);
        }
        if !flags.simd_ge(invalid).all_false() {
            return None;
        }
    }
    for (src, dst) in rest.iter().zip(tail) {
        if !decode(src, dst).simd_ge(invalid).all_false() {
            return None;
        }
    }
    Some(size)
}
