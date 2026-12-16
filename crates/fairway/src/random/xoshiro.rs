use fearless_simd::prelude::*;

use super::vector;

const JUMP: [u64; 4] = [
    0x180e_c6d3_3cfd_0aba,
    0xd5a6_1266_f0c9_392c,
    0xa958_2618_e03f_c9aa,
    0x39ab_dc45_29b1_661c,
];
const LONG_JUMP: [u64; 4] = [
    0x76e1_5d3e_fefd_cbbf,
    0xc500_4e44_1c52_2fb3,
    0x7771_0069_854e_e241,
    0x3910_9bb0_2acb_e635,
];
const UNIT_53: f64 = 1.0 / ((1_u64 << 53) as f64);

#[inline]
fn uniform(word: u64) -> f64 {
    (word >> 11) as f64 * UNIT_53
}

#[inline]
fn step([a, b, c, d]: [u64; 4]) -> ([u64; 4], u64) {
    let value = a.wrapping_add(d).rotate_left(23).wrapping_add(a);
    let c = c ^ a;
    let d = d ^ b;
    ([a ^ d, b ^ c, c ^ (b << 17), d.rotate_left(45)], value)
}

/// One non-cryptographic Xoshiro256++ stream.
#[derive(Clone, Copy)]
pub struct Xoshiro([u64; 4]);

impl Xoshiro {
    /// Seed all four state words with SplitMix64.
    pub fn new(mut seed: u64) -> Self {
        Self(std::array::from_fn(|_| {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }))
    }

    /// Seed a scalar stream, applying one ordinary jump per thread index.
    pub fn for_thread(seed: u64, index: u64) -> Self {
        let mut stream = Self::new(seed);
        for _ in 0..index {
            stream.jump();
        }
        stream
    }

    /// Return the current state words.
    pub fn state(&self) -> [u64; 4] {
        self.0
    }

    /// Restore a previously saved state. The all-zero state is not a stream.
    pub fn from_state(state: [u64; 4]) -> Option<Self> {
        (state != [0; 4]).then_some(Self(state))
    }

    /// Produce the next u64.
    pub fn next_u64(&mut self) -> u64 {
        let (state, value) = step(self.0);
        self.0 = state;
        value
    }

    /// Generate a uniform value in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        uniform(self.next_u64())
    }

    /// Advance by 2^128 draws.
    pub fn jump(&mut self) {
        self.apply_jump(JUMP);
    }

    /// Advance by 2^192 draws.
    pub fn long_jump(&mut self) {
        self.apply_jump(LONG_JUMP);
    }

    fn apply_jump(&mut self, polynomial: [u64; 4]) {
        let mut next_state = [0; 4];
        for mut word in polynomial {
            for _ in 0..64 {
                if word & 1 != 0 {
                    for (acc, state) in next_state.iter_mut().zip(self.0) {
                        *acc ^= state;
                    }
                }
                word >>= 1;
                self.next_u64();
            }
        }
        self.0 = next_state;
    }
}

// Select the physical vector that exactly fits the persistent logical lanes.
// The logical width, and thus the draw sequence, does not depend on the ISA.
macro_rules! fill_vectors {
    ($self:ident, $out:ident, $token:ident, $convert:ident) => {{
        match N {
            2 => vector::fill($token, &mut $self.state, $out, $convert!(u64x2, f64x2)),
            4 => vector::fill($token, &mut $self.state, $out, $convert!(u64x4, f64x4)),
            8 => vector::fill($token, &mut $self.state, $out, $convert!(u64x8, f64x8)),
            _ => unreachable!("dispatch requires a supported logical width"),
        }
    }};
}

/// N independent Xoshiro streams, interleaved in lane order.
pub struct VectorXoshiro<const N: usize> {
    state: [[u64; N]; 4],
}

impl<const N: usize> VectorXoshiro<N> {
    /// Apply a long jump for each thread index, then one ordinary jump
    /// between adjacent lanes. N is fixed to preserve the draw sequence.
    pub fn new(seed: u64, thread: u64) -> Self {
        const { assert!(N != 0) };
        let mut stream = Xoshiro::new(seed);
        for _ in 0..thread {
            stream.long_jump();
        }
        let mut state = [[0; N]; 4];
        for lane in 0..N {
            if lane != 0 {
                stream.jump();
            }
            for (row, word) in state.iter_mut().zip(stream.state()) {
                row[lane] = word;
            }
        }
        Self { state }
    }

    /// Four rows of N lane states.
    pub fn state(&self) -> &[[u64; N]; 4] {
        &self.state
    }

    /// Fill the destination in lane order. A partial output block still
    /// advances every lane once, discarding the unused outputs.
    pub fn fill_u64(&mut self, output: &mut [u64]) {
        macro_rules! identity {
            ($word:ident, $float:ident) => {
                |x: fearless_simd::$word<_>| x
            };
        }
        if matches!(N, 2 | 4 | 8) && !output.is_empty() {
            fairytile::select_simd!(
                s,
                simd => s.vectorize(#[inline(always)] || fill_vectors!(self, output, s, identity)),
                scalar => self.fill(output, |x| x),
            );
        } else {
            self.fill(output, |x| x);
        }
    }

    /// Fill the destination with uniform values in `[0, 1)`.
    pub fn fill_f64(&mut self, output: &mut [f64]) {
        macro_rules! floats {
            ($word:ident, $float:ident) => {
                |x: fearless_simd::$word<_>| fearless_simd::$float::float_from(x >> 11) * UNIT_53
            };
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        macro_rules! exact_unit_avx2 {
            ($word:ident, $float:ident) => {
                #[inline(always)]
                |word: fearless_simd::$word<_>| {
                    // The top 52 bits form the fraction of a value in
                    // [1, 2). Select -1 or its next representable value
                    // toward zero using the remaining bit of the draw.
                    let high = fearless_simd::$float::from_bits((word >> 12) | 1.0_f64.to_bits());
                    let low = fearless_simd::$float::from_bits(
                        fearless_simd::$word::splat(word.token(), (-1.0_f64).to_bits())
                            - ((word >> 11) & 1),
                    );
                    high + low
                }
            };
        }
        if matches!(N, 2 | 4 | 8) && !output.is_empty() {
            fairytile::select_simd!(
                s,
                avx512 => s.vectorize(#[inline(always)] || fill_vectors!(self, output, s, floats)),
                avx2 => s.vectorize(#[inline(always)] || fill_vectors!(self, output, s, exact_unit_avx2)),
                portable => s.vectorize(#[inline(always)] || fill_vectors!(self, output, s, floats)),
                scalar => self.fill(output, uniform),
            );
        } else {
            self.fill(output, uniform);
        }
    }

    fn fill<T>(&mut self, output: &mut [T], convert: impl Fn(u64) -> T) {
        for block in output.chunks_mut(N) {
            let [a, b, c, d] = &mut self.state;
            for lane in 0..N {
                let (words, draw) = step([a[lane], b[lane], c[lane], d[lane]]);
                [a[lane], b[lane], c[lane], d[lane]] = words;
                if let Some(dst) = block.get_mut(lane) {
                    *dst = convert(draw);
                }
            }
        }
    }
}

/// Buffered single-value interface to the interleaved stream.
pub struct CachedXoshiro<const N: usize, const CACHE: usize = 1024> {
    generator: VectorXoshiro<N>,
    cache: [u64; CACHE],
    index: usize,
}

impl<const N: usize, const CACHE: usize> CachedXoshiro<N, CACHE> {
    /// Seed and fill the first cache. The cache length is a power of two.
    pub fn new(seed: u64, thread: u64) -> Self {
        const { assert!(CACHE.is_power_of_two()) };
        let mut generator = VectorXoshiro::new(seed, thread);
        let mut cache = [0; CACHE];
        generator.fill_u64(&mut cache);
        Self {
            generator,
            cache,
            index: 0,
        }
    }

    /// Produce one word, refilling the cache when exhausted.
    pub fn next_u64(&mut self) -> u64 {
        if self.index == CACHE {
            self.generator.fill_u64(&mut self.cache);
            self.index = 0;
        }
        let value = self.cache[self.index];
        self.index += 1;
        value
    }
}
