//! SIMD ANS32. Decode all lanes before renormalizing so independent
//! table reads can overlap, rather than waiting on the two word cursors.

use fearless_simd::prelude::*;

use super::{
    ALPHABET, LANES, MIN_STATE, Model, RENORM_BITS, SCALE, TOTAL, decode_payload, decode_remaining,
    initial_states, parse_model,
};

struct SymbolTable {
    slots: [u8; TOTAL as usize],
    freq_cum: [u32; ALPHABET],
}

impl SymbolTable {
    fn new(model: &Model) -> Self {
        let mut table = Self {
            slots: [0; TOTAL as usize],
            freq_cum: [0; ALPHABET],
        };
        let mut start = 0;
        for (symbol, &frequency) in model.frequency.iter().enumerate() {
            if frequency != 0 {
                let end = start + frequency as usize;
                table.slots[start..end].fill(symbol as u8);
                table.freq_cum[symbol] = (start as u32) << 16 | frequency;
                start = end;
            }
        }
        table
    }

    #[inline]
    fn entry(&self, slot: u32) -> u32 {
        let symbol = self.slots[slot as usize];
        let code = self.freq_cum[symbol as usize];
        let bias = slot - (code >> 16);
        (u32::from(symbol) << 24) | bias << SCALE | (code & (TOTAL - 1))
    }
}

enum Lookup<'a> {
    Dense(fairway_simd::WordTable<'a>),
    Split(&'a SymbolTable),
}

impl Lookup<'_> {
    #[inline(always)]
    fn decode<S: fairway_simd::Native, const W: usize>(
        &self,
        s: S,
        state: S::u32s,
        index: S::u32s,
        dst: &mut [u8; W],
    ) -> S::u32s {
        let mask = S::u32s::splat(s, TOTAL - 1);
        let (codes, bias) = match self {
            Self::Dense(entries) => {
                let codes = s.gather_word_table(*entries, index);
                let mut symbols = [0u32; W];
                (codes >> 24).store_slice(&mut symbols);
                *dst = symbols.map(|x| x as u8);
                (codes, (codes >> SCALE) & mask)
            }
            Self::Split(table) => {
                let slots = state & mask;
                let mut indices = [0u32; W];
                slots.store_slice(&mut indices);
                let symbol = |slot: u32| table.slots[(slot & (TOTAL - 1)) as usize];
                let codes = if W == 4 {
                    // Issue all four independent byte lookups before following
                    // their dependent frequency-table loads.
                    *dst = indices.map(symbol);
                    S::u32s::from_fn(s, |i| table.freq_cum[dst[i] as usize])
                } else {
                    S::u32s::from_fn(s, |i| {
                        dst[i] = symbol(indices[i]);
                        table.freq_cum[dst[i] as usize]
                    })
                };
                (codes, slots - (codes >> 16))
            }
        };
        (codes & mask) * (state >> SCALE) + bias
    }
}

// Four lanes fit a two-vector byte shuffle. Unchanged lanes read
// their own state; others combine its low half and the next LE word.
type Controls = [[[u8; 4]; 4]; 16];

const fn renorm_controls(reverse: bool) -> Controls {
    let mut table = [[[0; 4]; 4]; 16];
    let mut mask = 0;
    while mask < 16 {
        let mut used = 0;
        let mut lane = 0;
        while lane < 4 {
            let i = 4 * lane as u8;
            table[mask][lane] = if mask & (1 << lane) == 0 {
                [i, i + 1, i + 2, i + 3]
            } else {
                let word = 16 + if reverse { 6 - used } else { used };
                used += 2;
                if cfg!(target_endian = "little") {
                    [word, word + 1, i, i + 1]
                } else {
                    [i + 2, i + 3, word + 1, word]
                }
            };
            lane += 1;
        }
        mask += 1;
    }
    table
}

#[inline(always)]
fn renorm<S: Simd>(
    s: S,
    next: S::u32s,
    index: &mut S::u32s,
    words: &mut &[u8],
    reverse: bool,
) -> S::u32s {
    let width = S::u32s::LEN;
    let mask = next.simd_lt(S::u32s::splat(s, MIN_STATE));
    let bytes = if reverse {
        &words[words.len() - width * 2..]
    } else {
        &words[..width * 2]
    };
    let bits = mask.to_bitmask();
    let advance = if width == 4 {
        // Twice the population count of a four-lane mask, in bytes.
        const BYTES: [u8; 16] = [0, 2, 2, 4, 2, 4, 4, 6, 2, 4, 4, 6, 4, 6, 6, 8];
        BYTES[bits as usize & 15] as usize
    } else {
        bits.count_ones() as usize * 2
    };
    *words = if reverse {
        &words[..words.len() - advance]
    } else {
        &words[advance..]
    };
    if width == 4 {
        const MERGE: [Controls; 2] = [renorm_controls(false), renorm_controls(true)];
        let indices = &MERGE[reverse as usize][bits as usize & 15];
        let mut window = [0; 16];
        window[..8].copy_from_slice(bytes);
        let data = S::u8s::from_slice(s, &window);
        let control = S::u8s::from_slice(s, indices.as_flattened());
        return next
            .bitcast::<S::u8s>()
            .concat_swizzle_dyn(data, control)
            .bitcast();
    }
    let pairs = bytes.as_chunks::<2>().0;
    let values = S::u32s::from_fn(s, |i| {
        let i = if reverse { width - 1 - i } else { i };
        u32::from(u16::from_le_bytes(pairs[i]))
    });
    if width == 16 {
        // The gather needs only the low SCALE bits. Expanded words already
        // contain those bits, so the next gather need not wait for the
        // shift and merge that reconstruct the full state.
        *index = values.expand_merge(mask, next);
        mask.select((next << RENORM_BITS) | *index, next)
    } else {
        mask.select(next << RENORM_BITS, next) | values.expand(mask)
    }
}

pub(super) fn decode<S: fairway_simd::Native, const N: usize, const W: usize>(
    s: S,
    input: &[u8],
    output: &mut [u8],
) -> Option<()> {
    const {
        assert!(N * W == LANES && W == S::u32s::LEN);
    }
    // Keep table selection inside the target-feature boundary so the
    // packet loop specializes to one lookup strategy at compile time.
    s.vectorize(
        #[inline(always)]
        || {
            let (model, payload, single) = parse_model(input)?;
            let mut dense;
            let split;
            // A single gather per half pays off for wide packets. A single-symbol
            // model has a sentinel slot that the split table cannot represent.
            let table = if N == 2 || single.is_some() {
                dense = [0; TOTAL as usize];
                model.dense(single, &mut dense);
                if N != 2 {
                    return decode_payload(payload, &dense, output);
                }
                Lookup::Dense(fairway_simd::WordTable::new(&dense)?)
            } else {
                split = SymbolTable::new(&model);
                Lookup::Split(&split)
            };
            let (mut initial, mut words) = initial_states(payload)?;
            let (groups, _) = output.as_chunks_mut::<LANES>();
            let initial_rows = initial.as_chunks::<W>().0;
            let mut states: [_; N] =
                std::array::from_fn(|i| S::u32s::from_slice(s, &initial_rows[i]));
            let mut indices = states;
            let mut consumed = 0;
            for group in groups {
                if words.len() < LANES * 2 {
                    break;
                }
                let dst = group.as_chunks_mut::<W>().0;
                for i in 0..N {
                    states[i] = table.decode(s, states[i], indices[i], &mut dst[i]);
                }
                for (i, state) in states.iter_mut().enumerate() {
                    *state = renorm(s, *state, &mut indices[i], &mut words, i >= N / 2);
                }
                consumed += LANES;
            }
            for (state, dst) in states.iter().zip(initial.as_chunks_mut::<W>().0) {
                state.store_slice(dst);
            }
            let entry = |slot| match table {
                Lookup::Dense(entries) => entries.word(slot),
                Lookup::Split(table) => table.entry(slot),
            };
            decode_remaining(entry, &mut initial, words, &mut output[consumed..])
        },
    )
}

#[test]
fn renorm_tracks_both_word_cursors() {
    fn check<S: Simd>(s: S) {
        let input = core::array::from_fn::<_, 36, _>(|i| (i + 1) as u8);
        for reverse in [false, true] {
            for mask in 0..16 {
                let states = S::u32s::from_fn(s, |lane| {
                    let lo = 0xab10 + lane as u32;
                    if mask & (1 << (lane % 4)) == 0 {
                        lo | 0x1234_0000
                    } else {
                        lo
                    }
                });
                let mut words = input.as_slice();
                let mut index = states;
                let decoded = renorm(s, states, &mut index, &mut words, reverse);
                let mut rest = input.as_slice();
                for (&state, &actual) in states.as_slice().iter().zip(decoded.as_slice()) {
                    if state >= MIN_STATE {
                        assert_eq!(actual, state);
                        continue;
                    }
                    let word;
                    if reverse {
                        (rest, word) = rest.split_last_chunk::<2>().unwrap();
                    } else {
                        (word, rest) = rest.split_first_chunk::<2>().unwrap();
                    }
                    assert_eq!(
                        actual,
                        (state << RENORM_BITS) | u32::from(u16::from_le_bytes(*word))
                    );
                }
                assert_eq!(words, rest);
            }
        }
    }
    // Exercise 128-bit packets even on hosts with a wider runtime tier.
    fearless_simd::dispatch!(fearless_simd::Level::baseline(), s => check(s));
}
