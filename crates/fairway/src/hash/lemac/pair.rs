//! Two 128-bit stripes share a VAES register. Full steps follow the same
//! schedule for updates and one-shot hashing; only finalization adds padding.

use super::{Accumulator, Block, Delay, LeMacKey, Stripe, Words, ZERO};
use fairway_simd::{AesPair, AesPairBlock};

const STEP: usize = Accumulator::<2>::STEP_BYTES;

fearless_simd::kernel!(
    #[inline(always)]
    pub(super) fn absorb_two<const S: usize>(
        s: Avx512,
        state: &mut Accumulator<S>,
        first: &[u8; 2 * STEP],
        second: &[u8; 2 * STEP],
    ) {
        let pair: AesPair = s.into();
        let mut stripe = Stripe::paired(&state.words, Some(&state.delay));
        for unit in [first, second] {
            for step in unit.as_chunks::<STEP>().0 {
                stripe.step(pair, Stripe::load_pair(step));
            }
        }
        state.store_pair(stripe);
    }
);

fearless_simd::kernel!(
    #[inline(always)]
    pub(super) fn absorb_wide<const S: usize>(s: Avx512, state: &mut Accumulator<S>, input: &[u8]) {
        state.absorb_pair::<true>(s.into(), input);
    }
);

fearless_simd::kernel!(
    #[inline(always)]
    pub(super) fn hash_wide<const S: usize, const F: bool>(
        s: Avx512,
        key: &LeMacKey<S, F>,
        prefix: Option<&Accumulator<S>>,
        nonce: Block,
        input: &[u8],
    ) -> Block {
        let aes = fairway_simd::Aes::from(s);
        if S == 2 {
            key.hash_pair::<true>(aes, s.into(), prefix, nonce, input)
        } else {
            let words = prefix.map_or(&key.init, |p| &p.words);
            let delay = prefix.map(|p| &p.delay);
            Accumulator::finish::<_, F, true>(aes, key, words, delay, nonce, input)
        }
    }
);

impl<const S: usize, const F: bool> LeMacKey<S, F> {
    #[inline(always)]
    pub(super) fn hash_pair<const WIDE: bool>(
        &self,
        aes: fairway_simd::Aes,
        pair: AesPair,
        prefix: Option<&Accumulator<S>>,
        nonce: Block,
        input: &[u8],
    ) -> Block {
        let zero = AesPairBlock::from_halves(&ZERO, &ZERO);
        let mut stripe = Stripe::paired(
            prefix.map_or(&self.init, |p| &p.words),
            prefix.map(|p| &p.delay),
        );
        let tail = stripe.absorb_pair::<WIDE>(pair, input);
        // Match the paired register width. A 16-byte-aligned frame can
        // leave a spilled 32-byte word straddling a page on every step.
        #[repr(align(32))]
        struct Pad([u8; STEP]);
        let mut storage = Pad([0; STEP]);
        let pad = &mut storage.0;
        pad[..tail.len()].copy_from_slice(tail);
        pad[tail.len()] = 1;
        stripe.step(pair, Stripe::load_pair(pad));
        let total = stripe.seal(pair, zero, zero, Self::ROUNDS, |i| {
            AesPairBlock::from_halves(&self.fin[0][i], &self.fin[1][i])
        });
        self.finish_tag(aes, pair.collapse(total), nonce)
    }
}

impl<const S: usize> Accumulator<S> {
    #[inline(always)]
    pub(super) fn absorb_pair<const WIDE: bool>(&mut self, pair: AesPair, input: &[u8]) {
        let mut stripe = Stripe::paired(&self.words, Some(&self.delay));
        // The wider register file can also keep two flushes unrolled
        // without slowing the more common single-buffer update.
        match input.as_chunks::<STEP>().0 {
            [a, b] => {
                stripe.step(pair, Stripe::load_pair(a));
                stripe.step(pair, Stripe::load_pair(b));
            }
            steps @ [_, _, _, _] if WIDE => {
                for step in steps {
                    stripe.step(pair, Stripe::load_pair(step));
                }
            }
            _ => {
                stripe.absorb_pair::<WIDE>(pair, input);
            }
        }
        self.store_pair(stripe);
    }

    #[inline(always)]
    fn store_pair(&mut self, stripe: Stripe<AesPairBlock>) {
        for (row, word) in self.words.iter_mut().zip(stripe.words) {
            row.copy_from_slice(&word.halves());
        }
        for (row, word) in self.delay.iter_mut().zip(stripe.delay) {
            row.copy_from_slice(&word.halves());
        }
    }
}

impl Stripe<AesPairBlock> {
    #[inline(always)]
    fn paired<const S: usize>(words: &Words<S>, delay: Option<&Delay<S>>) -> Self {
        let pack = |row: &[Block; S]| AesPairBlock::from_halves(&row[0], &row[1]);
        let zero = AesPairBlock::from_halves(&ZERO, &ZERO);
        Self {
            words: words.each_ref().map(pack),
            delay: delay.map_or([zero; 4], |d| d.each_ref().map(pack)),
        }
    }

    #[inline(always)]
    fn load_pair(step: &[u8; STEP]) -> [AesPairBlock; 4] {
        let words = step.as_chunks::<32>().0;
        core::array::from_fn(|i| AesPairBlock::load(&words[i]))
    }

    #[inline(always)]
    fn absorb_pair<'a, const WIDE: bool>(&mut self, pair: AesPair, input: &'a [u8]) -> &'a [u8] {
        let (steps, tail) = input.as_chunks::<STEP>();
        // Unroll cache-sized inputs. For wide streaming loads leave
        // room for the prefetch loop below instead of unrolling twice.
        let (groups, last) = if !WIDE || input.len() <= 2 << 20 {
            steps.as_chunks::<8>()
        } else {
            (&[][..], steps)
        };
        for group in groups {
            for step in group {
                self.step(pair, Self::load_pair(step));
            }
        }
        // Hint once per page, not once per cache line. Walking every line
        // competes with the contiguous VAES loads on streaming inputs.
        const PAGE_STEPS: usize = 4096 / STEP;
        let (tiles, last) = if WIDE && input.len() > 4 << 20 {
            last.as_chunks::<{ 4 * PAGE_STEPS }>()
        } else {
            (&[][..], last)
        };
        for (i, tile) in tiles.iter().enumerate() {
            if let Some(ahead) = tiles.get(i + 2) {
                for page in ahead.as_chunks::<PAGE_STEPS>().0 {
                    fearless_simd::prefetch_read(&page[0][0]);
                }
            }
            for step in tile {
                self.step(pair, Self::load_pair(step));
            }
        }
        for final_step in last {
            self.step(pair, Self::load_pair(final_step));
        }
        tail
    }
}
