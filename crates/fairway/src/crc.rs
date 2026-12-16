//! Streaming reflected CRC-64/XZ.

const POLYNOMIAL: u64 = 0xC96C_5795_D787_0F42;

const fn advance_bits(mut state: u64, mut bits: usize) -> u64 {
    while bits != 0 {
        state = (state >> 1) ^ (POLYNOMIAL & 0u64.wrapping_sub(state & 1));
        bits -= 1;
    }
    state
}

// Contribution of one byte followed by k zero bytes, 0 <= k < 4.
const BYTE: [[u64; 256]; 4] = {
    let mut table = [[0; 256]; 4];
    let mut byte = 0;
    while byte < 256 {
        let mut state = byte as u64;
        let mut k = 0;
        while k < table.len() {
            state = advance_bits(state, 8);
            table[k][byte] = state;
            k += 1;
        }
        byte += 1;
    }
    table
};

/// Compute CRC-64/XZ, or continue from a previous result.
/// Pass zero for the first chunk.
pub fn crc64_xz(input: &[u8], previous: u64) -> u64 {
    let state = !previous;
    #[cfg(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little"),
    ))]
    {
        let (blocks, tail) = input.as_chunks::<16>();
        // With only one block there is nothing to fold into it.
        if let [first, _, ..] = blocks
            && let Some(clmul) = fearless_simd::ClMul::detect()
        {
            // The low lane is the more significant half in reflected order.
            // CLMUL contributes an extra x on reflected inputs, as in Highway.
            const KEY: [u64; 2] = [advance_bits(1, 128), advance_bits(1, 64)];
            let mut initial = *first;
            let (lo, _) = initial.split_at_mut(8);
            for (byte, state_byte) in lo.iter_mut().zip(state.to_le_bytes()) {
                *byte ^= state_byte;
            }
            let folded = clmul.fold(initial, KEY, &blocks[1..]);
            return !bytes(bytes(0, &folded), tail);
        }
    }
    !bytes(state, input)
}

#[inline]
fn bytes(mut state: u64, input: &[u8]) -> u64 {
    let (words, tail) = input.as_chunks::<4>();
    for &word in words {
        let [a, b, c, d] = (state as u32 ^ u32::from_le_bytes(word)).to_le_bytes();
        state = (state >> 32)
            ^ BYTE[3][usize::from(a)]
            ^ BYTE[2][usize::from(b)]
            ^ BYTE[1][usize::from(c)]
            ^ BYTE[0][usize::from(d)];
    }
    for &byte in tail {
        state = (state >> 8) ^ BYTE[0][(state as u8 ^ byte) as usize];
    }
    state
}
