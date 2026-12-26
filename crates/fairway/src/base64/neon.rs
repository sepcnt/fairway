use super::{ALPHABET, DECODE, decode_wide, portable};
use fairway_simd::neon::{insert_left, load_three, store_three};
use fearless_simd::{Neon, prelude::*, u8x16, u8x64};

#[inline(always)]
pub(super) fn encode(s: Neon, input: &[u8], output: &mut [u8]) -> usize {
    if input.len() < 48 {
        return portable::encode(s, input, output);
    }
    s.vectorize(
        #[inline(always)]
        || {
            let (src, rest) = input.as_chunks::<48>();
            let (head, tail) = output.split_at_mut(src.len() * 64);
            let alphabet = u8x64::load_array_ref(s, ALPHABET);
            for (src, dst) in src.iter().zip(head.as_chunks_mut::<64>().0) {
                let [a, b, c] = load_three(s, src);
                let ab = (a >> 2).combine(((a << 4) | (b >> 4)) & 63);
                let cd = (((b << 2) | (c >> 6)) & 63).combine(c & 63);
                let (ab, cd) = alphabet.swizzle_dyn(ab.combine(cd)).split();
                let (a, b) = ab.split();
                let (c, d) = cd.split();
                s.store_four_interleaved_u8x16([a, b, c, d], dst);
            }
            let done = src.len() * 48;
            if rest.len() < 12 {
                return done;
            }
            done + portable::encode(s, rest, tail)
        },
    )
}

#[inline(always)]
pub(super) fn decode(s: Neon, input: &[u8], output: &mut [u8]) -> Option<usize> {
    if super::tables::unpadded(input) < 64 {
        return portable::decode(s, input, output);
    }
    s.vectorize(
        #[inline(always)]
        || {
            // Digits and punctuation fit in 16 bytes starting at '*'.
            // The letters use a separate 64-byte table. Bias valid entries
            // by one: both lookups return zero outside their range, so
            // subtracting one turns a double miss into an invalid byte.
            let low = u8x16::from_slice(s, &DECODE[42..58]) + 1;
            let high = u8x64::from_slice(s, &DECODE[64..128]) + 1;
            let size = decode_wide(
                s,
                input,
                output,
                #[inline(always)]
                |src, dst| {
                    let [a, b, c, d] = s.load_four_interleaved_u8x16(src);
                    let bytes = a.combine(b).combine(c.combine(d));
                    let [x, y, z, w] =
                        [a, b, c, d].map(|ascii| low.swizzle_dyn_precise(ascii - 42));
                    let digits = (high.swizzle_dyn_precise(bytes - 64)
                        | x.combine(y).combine(z.combine(w)))
                        - 1;
                    let (ab, cd) = digits.split();
                    let (a, b) = ab.split();
                    let (c, d) = cd.split();
                    store_three(
                        s,
                        [
                            insert_left::<2>(s, b >> 4, a),
                            insert_left::<4>(s, c >> 2, b),
                            insert_left::<6>(s, d, c),
                        ],
                        dst,
                    );
                    a | b | c | d
                },
            )?;
            if input.len() - size < 16 {
                return Some(size);
            }
            let tail = portable::decode(s, &input[size..], &mut output[size / 4 * 3..])?;
            Some(size + tail)
        },
    )
}
