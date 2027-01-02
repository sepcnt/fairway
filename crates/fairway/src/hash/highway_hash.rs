//! HighwayHash's frozen one-shot 64-, 128- and 256-bit formats.

use fearless_simd::Simd;

mod vector;

const INIT0: [u64; 4] = [
    0xdbe6_d5d5_fe4c_ce2f,
    0xa409_3822_299f_31d0,
    0x1319_8a2e_0370_7344,
    0x243f_6a88_85a3_08d3,
];
const INIT1: [u64; 4] = [
    0x3bd3_9e10_cb0e_f593,
    0xc0ac_f169_b5f1_8a8c,
    0xbe54_66cf_34e9_0c6c,
    0x4528_21e6_38d0_1377,
];
const ZIPPER: [usize; 16] = [3, 12, 2, 5, 14, 1, 15, 0, 11, 4, 10, 13, 9, 6, 8, 7];

struct State {
    v0: [u64; 4],
    v1: [u64; 4],
    mul0: [u64; 4],
    mul1: [u64; 4],
}

impl State {
    fn new(key: [u64; 4]) -> Self {
        Self {
            v0: std::array::from_fn(|i| key[i] ^ INIT0[i]),
            v1: std::array::from_fn(|i| key[i].rotate_left(32) ^ INIT1[i]),
            mul0: INIT0,
            mul1: INIT1,
        }
    }

    #[inline]
    fn update(&mut self, packet: [u64; 4]) {
        for (i, word) in packet.into_iter().enumerate() {
            self.v1[i] = self.v1[i].wrapping_add(word).wrapping_add(self.mul0[i]);
            self.mul0[i] ^= mul_lo_hi(self.v1[i], self.v0[i]);
            self.v0[i] = self.v0[i].wrapping_add(self.mul1[i]);
            self.mul1[i] ^= mul_lo_hi(self.v0[i], self.v1[i]);
        }
        zipper_add(&mut self.v0, &self.v1);
        zipper_add(&mut self.v1, &self.v0);
    }

    fn absorb(&mut self, input: &[u8]) {
        let (blocks, tail) = input.as_chunks::<32>();
        for block in blocks {
            self.update(packet_words(block));
        }
        if tail.is_empty() {
            return;
        }

        let n = tail.len() as u32;
        let length = u64::from(n) | (u64::from(n) << 32);
        for (v0, v1) in self.v0.iter_mut().zip(&mut self.v1) {
            *v0 = v0.wrapping_add(length);
            let lo = (*v1 as u32).rotate_left(n);
            let hi = ((*v1 >> 32) as u32).rotate_left(n);
            *v1 = u64::from(lo) | (u64::from(hi) << 32);
        }
        self.update(packet_words(&tail_packet(tail)));
    }

    fn finalize<const ROUNDS: usize>(mut self) -> ([u64; 4], [u64; 4]) {
        for _ in 0..ROUNDS {
            let [a, b, c, d] = self.v0.map(|v| v.rotate_left(32));
            self.update([c, d, a, b]);
        }
        (
            std::array::from_fn(|i| self.v0[i].wrapping_add(self.mul0[i])),
            std::array::from_fn(|i| self.v1[i].wrapping_add(self.mul1[i])),
        )
    }
}

#[inline]
fn mul_lo_hi(lo: u64, hi: u64) -> u64 {
    u64::from(lo as u32) * (hi >> 32)
}

#[inline]
fn zipper_add(dst: &mut [u64; 4], src: &[u64; 4]) {
    let (pairs, _) = src.as_chunks::<2>();
    let (out, _) = dst.as_chunks_mut::<2>();
    for (&[a, b], dst) in pairs.iter().zip(out) {
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&a.to_le_bytes());
        bytes[8..].copy_from_slice(&b.to_le_bytes());
        let zipped: [u8; 16] = ZIPPER.map(|i| bytes[i]);
        for (value, &word) in dst.iter_mut().zip(zipped.as_chunks::<8>().0) {
            *value = value.wrapping_add(u64::from_le_bytes(word));
        }
    }
}

#[inline]
fn packet_words(bytes: &[u8; 32]) -> [u64; 4] {
    let chunks = bytes.as_chunks::<8>().0;
    std::array::from_fn(|i| u64::from_le_bytes(chunks[i]))
}

// The residual input fits in 15 bytes, so only an eight-byte and
// a four-byte chunk can contribute to the aligned prefix.
#[inline]
fn copy_tail_words(input: &[u8], packet: &mut [u8; 16]) {
    if let Some((eight, rest)) = input.split_first_chunk::<8>() {
        packet[..8].copy_from_slice(eight);
        if let Some(four) = rest.first_chunk::<4>() {
            packet[8..12].copy_from_slice(four);
        }
    } else if let Some(four) = input.first_chunk::<4>() {
        packet[..4].copy_from_slice(four);
    }
}

fn tail_packet(tail: &[u8]) -> [u8; 32] {
    let mut words = [[0; 16]; 2];
    let [lo, hi] = &mut words;
    if let Some((prefix, rest)) = tail.split_first_chunk::<16>() {
        *lo = *prefix;
        copy_tail_words(rest, hi);
        hi[12..].copy_from_slice(&tail[tail.len() - 4..]);
    } else {
        copy_tail_words(tail, lo);
        let aligned = tail.len() & !3;
        if tail.len() != aligned {
            let rem = &tail[aligned..];
            hi[..3].copy_from_slice(&[rem[0], rem[rem.len() >> 1], rem[rem.len() - 1]]);
        }
    }
    *words.as_flattened().first_chunk::<32>().unwrap()
}

fn scalar_sums<const N: usize>(key: [u64; 4], input: &[u8]) -> ([u64; 4], [u64; 4]) {
    let mut state = State::new(key);
    state.absorb(input);
    state.finalize::<N>()
}

fn sums<const N: usize>(key: [u64; 4], input: &[u8]) -> ([u64; 4], [u64; 4]) {
    if cfg!(target_endian = "big") {
        return scalar_sums::<N>(key, input);
    }
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || vector::sums::<_, N>(s, key, input)),
        scalar => scalar_sums::<N>(key, input),
    )
}

/// Compute the frozen 64-bit result.
pub fn hash64(key: [u64; 4], input: &[u8]) -> u64 {
    let (lo, hi) = sums::<4>(key, input);
    lo[0].wrapping_add(hi[0])
}

/// Compute the frozen 128-bit result in two 64-bit words.
pub fn hash128(key: [u64; 4], input: &[u8]) -> [u64; 2] {
    let (lo, hi) = sums::<6>(key, input);
    [lo[0].wrapping_add(hi[2]), lo[1].wrapping_add(hi[3])]
}

/// Compute the frozen 256-bit result in four 64-bit words.
pub fn hash256(key: [u64; 4], input: &[u8]) -> [u64; 4] {
    let (lo, hi) = sums::<10>(key, input);
    std::array::from_fn(|i| {
        let word = hi[i];
        let spread = (word << 1) ^ (word << 2);
        let carry = if i % 2 == 0 {
            0
        } else {
            (hi[i - 1] >> 62) ^ (hi[i - 1] >> 63) ^ ((word << 1) & (1_u64 << 63))
        };
        lo[i] ^ spread ^ carry
    })
}
