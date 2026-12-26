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
            // A short update followed by finalize is faster with the existing
            // buffered path. Use masked padding only for one-shot messages.
            if prefix.is_some() {
                return key.hash_pair::<true>(aes, s.into(), prefix, nonce, input, pad);
            }
            key.hash_pair::<true>(
                aes,
                s.into(),
                None,
                nonce,
                input,
                #[inline(always)]
                |tail| pad_wide(s, tail),
            )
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
        pad: impl FnOnce(&[u8]) -> [AesPairBlock; 4],
    ) -> Block {
        let zero = AesPairBlock::from_halves(&ZERO, &ZERO);
        let mut stripe = Stripe::paired(
            prefix.map_or(&self.init, |p| &p.words),
            prefix.map(|p| &p.delay),
        );
        let tail = stripe.absorb_pair::<WIDE>(pair, input);
        stripe.step(pair, pad(tail));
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

#[inline(always)]
pub(super) fn pad(tail: &[u8]) -> [AesPairBlock; 4] {
    // Keep the temporary on a paired block boundary.
    #[repr(align(32))]
    struct Pad([u8; STEP]);
    let mut pad = Pad([0; STEP]);
    pad.0[..tail.len()].copy_from_slice(tail);
    pad.0[tail.len()] = 1;
    Stripe::load_pair(&pad.0)
}

#[inline(always)]
fn pad_wide(s: fearless_simd::Avx512, tail: &[u8]) -> [AesPairBlock; 4] {
    use fearless_simd::{prelude::*, u8x64};
    if tail.is_empty() {
        return pad(&[]);
    }
    // Only the final 64-byte half needs a masked load and a padding byte.
    let (full, rest) = tail.as_chunks::<64>();
    let indices = u8x64::from_fn(s, |i| i as u8);
    let one = u8x64::splat(s, 1);
    let last = u8x64::splat(s, rest.len() as u8);
    let part = fairway_simd::x86::load_u8x64_prefix(s, rest);
    let end = indices.simd_eq(last).select(one, part);
    let halves = if let Some(first) = full.first() {
        [u8x64::from_slice(s, first), end]
    } else {
        [end, u8x64::splat(s, 0)]
    };
    let [[a, b], [c, d]] = halves.map(|v| {
        let words = v.as_slice().as_chunks::<32>().0;
        [AesPairBlock::load(&words[0]), AesPairBlock::load(&words[1])]
    });
    [a, b, c, d]
}
