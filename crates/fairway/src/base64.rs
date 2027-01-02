//! RFC 4648 Base64, with strict decoding of the standard alphabet.

use std::alloc::{Allocator, Global};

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

/// Failure to decode Base64 or write to a caller-provided buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The input length is not a multiple of four.
    InvalidLength,
    /// An invalid alphabet byte, misplaced padding or nonzero padding bits.
    InvalidEncoding,
    /// The destination cannot hold the result.
    OutputTooSmall {
        /// Exact number of bytes needed.
        required: usize,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidLength => f.write_str("Base64 length is not a multiple of four"),
            Self::InvalidEncoding => f.write_str("invalid Base64 data or padding"),
            Self::OutputTooSmall { required } => write!(f, "output buffer needs {required} bytes"),
        }
    }
}

impl std::error::Error for Error {}

/// Number of bytes required for padded encoding, or None on overflow.
pub const fn encoded_size(input_size: usize) -> Option<usize> {
    input_size.div_ceil(3).checked_mul(4)
}

// A byte slice is at most isize::MAX bytes, so the padded length fits in usize.
#[inline]
fn encoded_len(input: &[u8]) -> usize {
    input.len().div_ceil(3) * 4
}

/// Encode bytes using the standard alphabet and '=' padding.
///
/// ```
/// use fairway::base64;
/// assert_eq!(base64::encode("Rust"), "UnVzdA==");
/// assert_eq!(base64::decode("UnVzdA==")?, b"Rust");
/// # Ok::<(), base64::Error>(())
/// ```
#[inline]
pub fn encode(input: impl AsRef<[u8]>) -> String {
    String::from_utf8(encode_bytes_in(input, Global)).expect("the Base64 alphabet is ASCII")
}

/// Encode to ASCII bytes in `alloc`. Use [`encode`] for an owned `String`.
#[inline]
pub fn encode_bytes_in<A: Allocator>(input: impl AsRef<[u8]>, alloc: A) -> Vec<u8, A> {
    match input.as_ref() {
        [] => Vec::new_in(alloc),
        tail @ ([_] | [_, _]) => {
            let mut out = Vec::with_capacity_in(4, alloc);
            out.extend_from_slice(&encode_remainder(tail));
            out
        }
        input => {
            let mut bytes = crate::filled_in(0, encoded_len(input), alloc);
            encode_exact(input, &mut bytes);
            bytes
        }
    }
}

/// Encode without allocating. Return the written prefix, leaving the suffix alone.
#[inline]
pub fn encode_into(input: impl AsRef<[u8]>, output: &mut [u8]) -> Result<&mut [u8], Error> {
    let input = input.as_ref();
    if input.len() < 3 {
        if input.is_empty() {
            return Ok(&mut output[..0]);
        }
        let last = output
            .first_chunk_mut::<4>()
            .ok_or(Error::OutputTooSmall { required: 4 })?;
        *last = encode_remainder(input);
        return Ok(last);
    }
    let required = encoded_len(input);
    let output = output
        .get_mut(..required)
        .ok_or(Error::OutputTooSmall { required })?;
    encode_exact(input, output);
    Ok(output)
}

#[inline(always)]
fn encode_exact(input: &[u8], output: &mut [u8]) {
    // The 128-bit path also handles partial tiles below 48 bytes.
    const BULK_MIN: usize = if PORTABLE_PACKETS { 24 } else { 48 };
    if input.len() < BULK_MIN {
        let (triples, tail) = input.as_chunks::<3>();
        encode_quartets(triples, tail, output);
    } else {
        encode_bulk(input, output);
    }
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

/// Decode standard Base64. Whitespace and noncanonical padding are errors.
#[inline]
pub fn decode(input: impl AsRef<[u8]>) -> Result<Vec<u8>, Error> {
    decode_in(input, Global)
}

/// Like [`decode`], allocating the decoded bytes in `alloc`.
#[inline]
pub fn decode_in<A: Allocator>(input: impl AsRef<[u8]>, alloc: A) -> Result<Vec<u8, A>, Error> {
    let input = input.as_ref();
    let mut output = crate::filled_in(0, decoded_size(input)?, alloc);
    decode_exact(input, &mut output).ok_or(Error::InvalidEncoding)?;
    Ok(output)
}

/// Decode without allocating. Only the unpadded byte count is needed.
/// On malformed input, a prefix of the destination may have changed.
///
/// ```
/// use fairway::base64;
/// let mut buf = [0; 1];
/// assert_eq!(base64::decode_into("Zg==", &mut buf)?, b"f");
/// # Ok::<(), base64::Error>(())
/// ```
#[inline]
pub fn decode_into(input: impl AsRef<[u8]>, output: &mut [u8]) -> Result<&mut [u8], Error> {
    let input = input.as_ref();
    let required = decoded_size(input)?;
    let output = output
        .get_mut(..required)
        .ok_or(Error::OutputTooSmall { required })?;
    decode_exact(input, output).ok_or(Error::InvalidEncoding)?;
    Ok(output)
}

#[inline]
fn decoded_size(input: &[u8]) -> Result<usize, Error> {
    if !input.len().is_multiple_of(4) {
        return Err(Error::InvalidLength);
    }
    let padding = match input.last_chunk::<4>() {
        Some([_, _, c, b'=']) => 1 + usize::from(*c == b'='),
        _ => 0,
    };
    Ok(input.len() / 4 * 3 - padding)
}

// The exact output length limits each SIMD loop to complete, unpadded
// packets. Only the scalar tail ever sees a padded quartet.
#[inline]
fn decode_exact(input: &[u8], output: &mut [u8]) -> Option<()> {
    const BULK_MIN: usize = if PORTABLE_PACKETS { 32 } else { 64 };
    if input.len() < BULK_MIN {
        return decode_tail(input, output);
    }
    let prefix = fairytile::select_simd!(
        s,
        avx512 => x86::decode_avx512(s, input, output),
        avx2 => x86::decode_avx2(s, input, output),
        neon => neon::decode(s, input, output),
        wasm => portable::decode(s, input, output),
        scalar => Some(0),
    )?;
    if prefix == input.len() {
        return Some(());
    }
    finish_decode(input, output, prefix)
}

#[inline(never)]
fn finish_decode(input: &[u8], output: &mut [u8], prefix: usize) -> Option<()> {
    let written = prefix / 4 * 3;
    decode_tail(&input[prefix..], &mut output[written..])
}

#[inline(always)]
fn decode_tail(input: &[u8], output: &mut [u8]) -> Option<()> {
    let (quartets, _) = input.as_chunks::<4>();
    let (triples, last) = output.as_chunks_mut::<3>();
    let (body, tail) = quartets.split_at(triples.len());
    for (&[a, b, c, d], dst) in body.iter().zip(triples) {
        let [a, b, c, d] = [a, b, c, d].map(|c| DECODE[c as usize]);
        if (a | b | c | d) & INVALID != 0 {
            return None;
        }
        *dst = decode_group(a, b, c, d);
    }

    let Some(&[a, b, c, _]) = tail.first() else {
        return Some(());
    };
    let [a, b] = [a, b].map(|ch| DECODE[ch as usize]);
    if (a | b) & INVALID != 0 {
        return None;
    }
    if last.len() == 1 {
        if b & 15 != 0 {
            return None;
        }
        last[0] = a << 2 | b >> 4;
        return Some(());
    }
    let c = DECODE[c as usize];
    if c & (INVALID | 3) != 0 {
        return None;
    }
    [last[0], last[1], _] = decode_group(a, b, c, 0);
    Some(())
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
    let (decoded, _) = output.as_chunks_mut::<48>();
    let size = decoded.len() * 64;
    let (encoded, _) = input[..size].as_chunks::<64>();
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
