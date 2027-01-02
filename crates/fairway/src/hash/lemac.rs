//! LeMac and its non-cryptographic fingerprint variant.

mod aes;
#[cfg(target_arch = "x86_64")]
mod pair;

use aes::{Mix, Rounds, Scalar};
#[cfg(target_arch = "x86_64")]
use fairway_simd::AesPair;

type Block = [u8; 16];
// Keep matching words adjacent so paired AES can load and save a
// complete register when an incremental call crosses a step boundary.
type Words<const S: usize> = [[Block; S]; WORDS];
type Delay<const S: usize> = [[Block; S]; 4];

const ZERO: Block = [0; 16];
const WORDS: usize = 9;
const MAX_ROUNDS: usize = 10;
// An incremental unit holds two complete steps per stripe.
const UNIT_PER_STRIPE: usize = 2 * Accumulator::<1>::STEP_BYTES;
// Tune only the cache footprint, not the available implementations.
const TILE: usize = if cfg!(target_arch = "aarch64") {
    16 * 1024
} else {
    4 * 1024
};
// Split long, strided inputs before the second pass stops fitting in cache.
const TILE_THRESHOLD: usize = 16 * TILE;
const STREAM: usize = 1 << 20;
const PI: Block = [
    0x24, 0x3f, 0x6a, 0x88, 0x85, 0xa3, 0x08, 0xd3, 0x13, 0x19, 0x8a, 0x2e, 0x03, 0x70, 0x73, 0x44,
];

/// Derived key material shared by independent incremental states.
/// `STRIPES` is 1 or 2. `FINGERPRINT` enables the reduced-round,
/// non-cryptographic variant.
#[derive(Clone)]
pub struct LeMacKey<const STRIPES: usize = 2, const FINGERPRINT: bool = false> {
    init: Words<STRIPES>,
    fin: [[Block; WORDS + MAX_ROUNDS - 1]; STRIPES],
    nonce: aes::Schedule,
    outer: aes::Schedule,
}

/// Non-cryptographic corruption-detection key.
pub type FingerprintKey<const STRIPES: usize = 2> = LeMacKey<STRIPES, true>;

impl<const S: usize, const F: bool> LeMacKey<S, F> {
    const ROUNDS: usize = if F { 4 } else { MAX_ROUNDS };

    /// Derive independent key material for this stripe count and variant.
    pub fn new(raw: Block) -> Self {
        const { assert!(S == 1 || S == 2) }
        let derive = aes::expand(raw, MAX_ROUNDS);
        let counter = |i: usize| {
            let mut block = ZERO;
            block[0] = i as u8;
            block[1] = (S - 1) as u8 + if F { 16 } else { 0 };
            aes::encrypt(block, &derive, MAX_ROUNDS)
        };
        let init = core::array::from_fn(|j| core::array::from_fn(|s| counter(s * WORDS + j)));
        let fin = core::array::from_fn(|s| {
            let mut stripe = [ZERO; WORDS + MAX_ROUNDS - 1];
            for (j, block) in stripe[..WORDS + Self::ROUNDS - 1].iter_mut().enumerate() {
                *block = counter(WORDS * S + s * WORDS + j);
            }
            stripe
        });
        let k2 = 2 * WORDS * S + Self::ROUNDS - 1;
        let nonce = aes::expand(counter(k2), Self::ROUNDS);
        let outer = if F {
            [ZERO; MAX_ROUNDS + 1]
        } else {
            aes::expand(counter(k2 + 1), Self::ROUNDS)
        };
        Self {
            init,
            fin,
            nonce,
            outer,
        }
    }

    /// Hash one message without retaining incremental state.
    pub fn hash(&self, nonce: Block, input: &[u8]) -> Block {
        self.hash_from(None, nonce, input)
    }

    #[inline]
    fn hash_from(&self, prefix: Option<&Accumulator<S>>, nonce: Block, input: &[u8]) -> Block {
        #[cfg(target_arch = "x86_64")]
        if let fairytile::dispatch::Tier::Avx512(s) = fairytile::dispatch::Tier::best() {
            return pair::hash_wide(s, self, prefix, nonce, input);
        }
        let words = prefix.map_or(&self.init, |p| &p.words);
        let delay = prefix.map(|p| &p.delay);
        #[cfg(any(
            target_arch = "x86",
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_endian = "little")
        ))]
        if let Some(aes) = fairway_simd::Aes::detect() {
            #[cfg(target_arch = "x86_64")]
            if S == 2
                && let Some(pair) = AesPair::detect()
            {
                return pair.vectorize(
                    #[inline(always)]
                    |pair| self.hash_pair::<false>(aes, pair, prefix, nonce, input, pair::pad),
                );
            }
            return aes.vectorize(
                #[inline(always)]
                |aes| Accumulator::finish::<_, F, false>(aes, self, words, delay, nonce, input),
            );
        }
        Accumulator::finish_scalar(self, words, delay, nonce, input)
    }

    #[inline(always)]
    fn finish_tag<A: Rounds>(&self, aes: A, total: A::Word, nonce: Block) -> Block {
        let nonce = aes.load(&nonce);
        let mut total = aes.xor(total, aes.encrypt(nonce, &self.nonce, Self::ROUNDS));
        if !F {
            total = aes.encrypt(aes.xor(total, nonce), &self.outer, Self::ROUNDS);
        }
        aes.bytes(total)
    }

    /// Hash one message with the portable arithmetic path.
    pub fn hash_scalar(&self, nonce: Block, input: &[u8]) -> Block {
        Accumulator::finish_scalar(self, &self.init, None, nonce, input)
    }

    #[inline(always)]
    fn initial(&self) -> Accumulator<S> {
        Accumulator {
            words: self.init,
            delay: [[ZERO; S]; 4],
        }
    }

    /// Begin a new incremental hash with this key.
    pub fn state(&self) -> LeMacState<S> {
        LeMacState {
            accum: self.initial(),
            buffer: [[0; UNIT_PER_STRIPE]; S],
            filled: 0,
        }
    }
}

impl<const S: usize> LeMacKey<S, true> {
    /// Build the fingerprint key from the fixed public digits of pi.
    pub fn public() -> Self {
        Self::new(PI)
    }
}

// Align the state for full paired loads and stores across update calls.
#[derive(Clone, Copy)]
#[repr(align(32))]
struct Accumulator<const S: usize> {
    words: Words<S>,
    delay: Delay<S>,
}

impl<const S: usize> Accumulator<S> {
    const STEP_BYTES: usize = 4 * S * 16;

    #[inline(always)]
    fn stripe<A: Rounds>(
        aes: A,
        s: usize,
        words: &Words<S>,
        delay: Option<&Delay<S>>,
    ) -> Stripe<A::Word> {
        let load = |row: &[Block; S]| aes.load(&row[s]);
        Stripe {
            words: words.each_ref().map(load),
            delay: delay.map_or([aes.load(&ZERO); 4], |d| d.each_ref().map(load)),
        }
    }

    #[inline(always)]
    fn absorb_with<A: Rounds>(&mut self, aes: A, input: &[u8]) {
        // Without paired AES both stripes read every cache line. Process
        // each tile twice while it is still hot, including for large updates.
        if S == 2 && input.len() > TILE_THRESHOLD {
            let tail = self.absorb_tiles(aes, input);
            if !tail.is_empty() {
                self.absorb_tile(aes, tail);
            }
        } else {
            self.absorb_tile(aes, input);
        }
    }

    #[inline(always)]
    fn absorb_tiles<'a, A: Rounds>(&mut self, aes: A, input: &'a [u8]) -> &'a [u8] {
        let (bulk, tail) = input.as_chunks::<TILE>();
        for tile in bulk {
            self.absorb_tile(aes, tile);
        }
        tail
    }

    #[inline(always)]
    fn absorb_tile<A: Rounds>(&mut self, aes: A, input: &[u8]) {
        for s in 0..S {
            self.absorb_stripe(aes, s, input);
        }
    }

    #[inline(always)]
    fn absorb_stripe<A: Rounds>(&mut self, aes: A, s: usize, input: &[u8]) {
        let data = input.as_chunks::<16>().0;
        let mut stripe = Self::stripe(aes, s, &self.words, Some(&self.delay));
        stripe.absorb::<A, S, false>(aes, s, data);
        for (row, word) in self.words.iter_mut().zip(stripe.words) {
            row[s] = aes.bytes(word);
        }
        for (row, word) in self.delay.iter_mut().zip(stripe.delay) {
            row[s] = aes.bytes(word);
        }
    }

    fn absorb(&mut self, input: &[u8]) {
        #[cfg(target_arch = "x86_64")]
        if S == 2 {
            if let fairytile::dispatch::Tier::Avx512(s) = fairytile::dispatch::Tier::best() {
                return pair::absorb_wide(s, self, input);
            }
            if let Some(pair) = AesPair::detect() {
                return pair.vectorize(
                    #[inline(always)]
                    |pair| self.absorb_pair::<false>(pair, input),
                );
            }
        }
        #[cfg(any(
            target_arch = "x86",
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_endian = "little")
        ))]
        if let Some(aes) = fairway_simd::Aes::detect() {
            // Four steps of both stripes together spill NEON registers.
            // Elsewhere keep one feature dispatch for both stripes.
            const SPLIT_PAIR: bool = cfg!(target_arch = "aarch64");

            // Give each short update a fixed input size and keep the long
            // tile loop's register saves out of its stack frame.
            #[inline(never)]
            fn fixed<const S: usize, const N: usize>(
                accum: &mut Accumulator<S>,
                aes: fairway_simd::Aes,
                input: &[[u8; UNIT_PER_STRIPE]; N],
                s: usize,
            ) {
                aes.vectorize(
                    #[inline(always)]
                    |aes| {
                        if N == 4 && SPLIT_PAIR {
                            accum.absorb_stripe(aes, s, input.as_flattened());
                        } else {
                            accum.absorb_tile(aes, input.as_flattened());
                        }
                    },
                );
            }

            let stripes = input.as_chunks::<UNIT_PER_STRIPE>().0;
            if let ([unit], []) = stripes.as_chunks::<S>() {
                return fixed(self, aes, unit, 0);
            }
            if S == 2
                && let ([pair], []) = stripes.as_chunks::<4>()
            {
                fixed(self, aes, pair, 0);
                if SPLIT_PAIR {
                    fixed(self, aes, pair, 1);
                }
                return;
            }
            return aes.vectorize(
                #[inline(always)]
                |aes| self.absorb_with(aes, input),
            );
        }
        self.absorb_scalar(input);
    }

    // Keep the portable round schedule and its stack frame off the hardware path.
    #[inline(never)]
    fn absorb_scalar(&mut self, input: &[u8]) {
        self.absorb_with(Scalar, input);
    }

    // Share the portable finish between one-shot hashing and the different
    // incremental tails, without outlining the rounds inside this kernel.
    #[inline(never)]
    fn finish_scalar<const F: bool>(
        key: &LeMacKey<S, F>,
        words: &Words<S>,
        delay: Option<&Delay<S>>,
        nonce: Block,
        suffix: &[u8],
    ) -> Block {
        Self::finish::<_, F, false>(Scalar, key, words, delay, nonce, suffix)
    }

    #[inline(always)]
    fn finish<A: Rounds, const F: bool, const WIDE: bool>(
        aes: A,
        key: &LeMacKey<S, F>,
        words: &Words<S>,
        delay: Option<&Delay<S>>,
        nonce: Block,
        suffix: &[u8],
    ) -> Block {
        let mut accum;
        let (words, delay, suffix) = if S == 2 && suffix.len() > TILE_THRESHOLD {
            accum = Self {
                words: *words,
                delay: delay.copied().unwrap_or([[ZERO; S]; 4]),
            };
            let tail = accum.absorb_tiles(aes, suffix);
            (&accum.words, Some(&accum.delay), tail)
        } else {
            (words, delay, suffix)
        };
        let whole = suffix.len() / Self::STEP_BYTES * Self::STEP_BYTES;
        let (data, tail) = suffix.split_at(whole);
        let data = data.as_chunks::<16>().0;
        let mut pad = [0; Accumulator::<2>::STEP_BYTES];
        if !tail.is_empty() {
            pad[..tail.len()].copy_from_slice(tail);
        }
        pad[tail.len()] = 1;
        let zero = aes.load(&ZERO);
        let rounds = LeMacKey::<S, F>::ROUNDS;
        let mut total = zero;
        for (s, keys) in key.fin.iter().enumerate() {
            let mut stripe = Self::stripe(aes, s, words, delay);
            stripe.absorb::<A, S, WIDE>(aes, s, data);
            stripe.step(aes, Self::load_step(aes, s, pad.as_chunks::<16>().0));
            total = stripe.seal(aes, total, zero, rounds, |i| aes.load(&keys[i]));
        }
        key.finish_tag(aes, total, nonce)
    }

    #[inline(always)]
    fn load_step<A: Rounds>(aes: A, stripe: usize, data: &[Block]) -> [A::Word; 4] {
        core::array::from_fn(|i| aes.load(&data[i * S + stripe]))
    }
}

struct Stripe<W> {
    words: [W; WORDS],
    delay: [W; 4],
}

impl<W: Copy> Stripe<W> {
    #[inline(always)]
    fn step(&mut self, aes: impl Mix<Word = W>, [m0, m1, m2, m3]: [W; 4]) {
        let [s0, s1, s2, s3, s4, s5, s6, s7, s8] = self.words;
        let [rr, r0, r1, r2] = self.delay;
        self.words = [
            aes.xor(aes.xor(s0, s8), m2),
            aes.round(s0, m3),
            aes.round(s1, m3),
            aes.round(s2, aes.xor(r1, r2)),
            aes.round(s3, m0),
            aes.round(s4, m0),
            aes.round(s5, m1),
            aes.round(s6, m1),
            aes.round(s7, m3),
        ];
        self.delay = [m2, aes.xor(rr, m1), r0, r1];
    }

    // Identical drain and key schedule for one lane or two lanes.
    #[inline(always)]
    fn seal(
        mut self,
        aes: impl Mix<Word = W>,
        mut total: W,
        zero: W,
        rounds: usize,
        key: impl Fn(usize) -> W,
    ) -> W {
        for _ in 0..4 {
            self.step(aes, [zero; 4]);
        }
        macro_rules! xor_key {
            ($i:literal) => {
                self.words[$i] = aes.xor(self.words[$i], key($i));
            };
        }
        fairytile::unroll!(9, xor_key!);
        for base in 1..rounds {
            macro_rules! mix_key {
                ($i:literal) => {
                    self.words[$i] = aes.round(self.words[$i], key(base + $i));
                };
            }
            fairytile::unroll!(9, mix_key!);
        }
        for x in self.words {
            total = aes.xor(total, aes.round(x, zero));
        }
        total
    }

    #[inline(always)]
    fn absorb_groups<'a, A: Rounds<Word = W>, const S: usize, const N: usize>(
        &mut self,
        aes: A,
        stripe: usize,
        mut data: &'a [Block],
    ) -> &'a [Block] {
        let step = 4 * S;
        while let Some((bulk, rest)) = data.split_at_checked(N * step) {
            for i in 0..N {
                self.step(
                    aes,
                    Accumulator::<S>::load_step(aes, stripe, &bulk[i * step..]),
                );
            }
            data = rest;
        }
        data
    }

    #[inline(always)]
    fn absorb<A: Rounds<Word = W>, const S: usize, const WIDE: bool>(
        &mut self,
        aes: A,
        stripe: usize,
        mut data: &[Block],
    ) {
        let step = 4 * S;
        // A contiguous stripe already keeps thirteen words live. Avoid
        // unrolling it on backends with a smaller register file.
        if S == 2 || cfg!(target_arch = "aarch64") || (WIDE && data.len() > STREAM / 16) {
            data = self.absorb_groups::<A, S, 6>(aes, stripe, data);
        } else if !WIDE {
            self.absorb_groups::<A, S, 1>(aes, stripe, data);
            return;
        }
        data = self.absorb_groups::<A, S, 2>(aes, stripe, data);
        if data.len() >= step {
            self.step(aes, Accumulator::<S>::load_step(aes, stripe, data));
        }
    }
}

/// Incremental state. Finalization borrows the state, so a shared prefix can
/// be combined with more than one suffix or nonce.
#[derive(Clone)]
pub struct LeMacState<const STRIPES: usize = 2> {
    accum: Accumulator<STRIPES>,
    buffer: [[u8; UNIT_PER_STRIPE]; STRIPES],
    filled: usize,
}

impl<const S: usize> LeMacState<S> {
    /// Append another part of the message.
    #[inline(always)]
    pub fn update(&mut self, mut input: &[u8]) {
        let buffer = self.buffer.as_flattened_mut();
        // One complete unit can wait for the next update. With no pending
        // bytes, consume larger, whole-unit updates directly from the caller.
        #[cfg(target_arch = "x86_64")]
        if S == 2
            && !input.is_empty()
            && input.len().is_multiple_of(buffer.len())
            && let fairytile::dispatch::Tier::Avx512(s) = fairytile::dispatch::Tier::best()
        {
            if self.filled == 0 {
                if input.len() > buffer.len() {
                    return pair::absorb_wide(s, &mut self.accum, input);
                }
                buffer.copy_from_slice(input);
                self.filled = buffer.len();
                return;
            }
            if self.filled == buffer.len() && input.len() == buffer.len() {
                pair::absorb_two(
                    s,
                    &mut self.accum,
                    buffer.first_chunk().unwrap(),
                    input.first_chunk().unwrap(),
                );
                self.filled = 0;
                return;
            }
        }
        if self.filled != 0 {
            let take = input.len().min(buffer.len() - self.filled);
            buffer[self.filled..self.filled + take].copy_from_slice(&input[..take]);
            self.filled += take;
            if self.filled < buffer.len() {
                return;
            }
            self.accum.absorb(buffer);
            input = &input[take..];
        }
        let (whole, tail) = input.split_at(input.len() / buffer.len() * buffer.len());
        self.filled = tail.len();
        if !tail.is_empty() {
            buffer[..tail.len()].copy_from_slice(tail);
        }
        if !whole.is_empty() {
            self.accum.absorb(whole);
        }
    }

    /// Reset the incremental state to an empty message with the given key.
    pub fn reset<const F: bool>(&mut self, key: &LeMacKey<S, F>) {
        *self = key.state();
    }

    /// Return the hash of the accumulated prefix and the supplied suffix.
    /// Pass the same key material used to initialize or reset this state.
    #[inline]
    pub fn finalize<const F: bool>(
        &self,
        key: &LeMacKey<S, F>,
        nonce: Block,
        suffix: &[u8],
    ) -> Block {
        // Reuse the one-shot kernel for the suffix, including paired AES.
        if self.filled == 0 {
            return key.hash_from(Some(&self.accum), nonce, suffix);
        }
        let mut buffer = self.buffer;
        let buffer = buffer.as_flattened_mut();
        let take = suffix.len().min(buffer.len() - self.filled);
        let end = self.filled + take;
        buffer[self.filled..end].copy_from_slice(&suffix[..take]);
        // Even an exactly full unit can be finalized without writing an
        // intermediate accumulator and loading it again.
        if take == suffix.len() {
            key.hash_from(Some(&self.accum), nonce, &buffer[..end])
        } else {
            let mut accum = self.accum;
            accum.absorb(&buffer[..end]);
            key.hash_from(Some(&accum), nonce, &suffix[take..])
        }
    }
}
