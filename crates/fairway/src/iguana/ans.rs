//! Iguana ANS32 frequency model and dense decoding table.

const SCALE: u32 = 12;
const TOTAL: u32 = 1 << SCALE;
const ALPHABET: usize = 256;
const CONTROL_BYTES: usize = ALPHABET * 3 / 8;
const DATA_BYTES: usize = ALPHABET * 12 / 8;

/// Maximum serialized model size in bytes, including its format byte.
pub const MAX_MODEL_BYTES: usize = CONTROL_BYTES + DATA_BYTES + 1;

/// A full rANS frequency model.
pub struct Model {
    frequency: [u32; ALPHABET],
}

/// Each entry is a byte symbol, slot bias and a nonzero frequency.
pub type DenseTable = [u32; TOTAL as usize];

impl Model {
    /// Normalize observed symbol frequencies to the Iguana model precision.
    pub fn from_data(input: &[u8]) -> Option<Self> {
        let len = u32::try_from(input.len()).ok()?;
        let mut counts = [0u32; ALPHABET];
        for &byte in input {
            counts[byte as usize] += 1;
        }
        let mut frequency = [0; ALPHABET];
        if len == 0 {
            frequency[254..].fill(TOTAL / 2);
        } else if let Some(symbol) = counts.iter().position(|&n| n == len) {
            frequency[symbol] = TOTAL - 1;
        } else {
            let mut observed = 0u64;
            let mut previous = 0;
            for (&count, freq) in counts.iter().zip(&mut frequency) {
                observed += u64::from(count);
                let end = (observed * u64::from(TOTAL) / u64::from(len)) as u32;
                *freq = end - previous;
                previous = end;
            }
            // Recover rounded-to-zero symbols by taking one slot from the
            // smallest donor with more than one, breaking ties in byte order.
            for (symbol, &count) in counts.iter().enumerate() {
                if count != 0 && frequency[symbol] == 0 {
                    let (donor, _) = frequency
                        .iter()
                        .enumerate()
                        .filter(|&(_, &n)| n > 1)
                        .min_by_key(|&(_, &n)| n)?;
                    frequency[donor] -= 1;
                    frequency[symbol] = 1;
                }
            }
        }
        Some(Self { frequency })
    }

    /// Write the full model suffix. The output must hold MAX_MODEL_BYTES.
    pub fn serialize(&self, output: &mut [u8]) -> Option<usize> {
        let output = output.get_mut(..MAX_MODEL_BYTES)?;
        let mut data = [0; DATA_BYTES];
        let mut ctrl = [0; CONTROL_BYTES];
        let (mut cpos, mut dpos) = (0, 0);
        for &freq in &self.frequency {
            let (tag, value, bits) = match freq {
                0..5 => (freq, 0, 0),
                5..21 => (5, freq - 5, 4),
                21..277 => (6, freq - 21, 8),
                _ => (7, freq - 277, 12),
            };
            write_bits(&mut ctrl, cpos, tag, 3);
            write_bits(&mut data, dpos, value, bits);
            cpos += 3;
            dpos += bits;
        }
        let data_len = dpos.div_ceil(8);
        for (dst, &src) in output[..data_len]
            .iter_mut()
            .zip(data[..data_len].iter().rev())
        {
            *dst = src;
        }
        let end = data_len + CONTROL_BYTES;
        output[data_len..end].copy_from_slice(&ctrl);
        output[end] = 0;
        Some(end + 1)
    }
}

fn write_bits(output: &mut [u8], bit: usize, value: u32, count: usize) {
    if count == 0 {
        return;
    }
    let byte = bit / 8;
    let offset = bit % 8;
    let word = (value << offset).to_le_bytes();
    output[byte] |= word[0];
    if offset + count > 8 {
        output[byte + 1] |= word[1];
    }
}

/// Read the full model suffix and return the size of the preceding payload.
/// On invalid input no entries of the caller's table are changed.
pub fn deserialize_table(input: &[u8], table: &mut DenseTable) -> Option<usize> {
    let (model, payload, single) = parse_model(input)?;
    model.dense(single, table);
    Some(payload.len())
}

fn parse_model(input: &[u8]) -> Option<(Model, &[u8], Option<usize>)> {
    let (&level, rest) = input.split_last()?;
    if level != 0 {
        return None;
    }
    let (prefix, ctrl) = rest.split_last_chunk::<CONTROL_BYTES>()?;
    let (groups, _) = ctrl.as_chunks::<3>();
    let mut frequency = [0u32; ALPHABET];
    let mut nibble = 0usize;
    for (&[a, b, c], segment) in groups.iter().zip(frequency.as_chunks_mut::<8>().0) {
        let flags = u32::from_le_bytes([a, b, c, 0]);
        for (i, slot) in segment.iter_mut().enumerate() {
            let tag = (flags >> (i * 3)) & 7;
            let (base, count) = match tag {
                5 => (5, 1),
                6 => (21, 2),
                7 => (277, 3),
                base => (base, 0),
            };
            let mut value = 0;
            for n in 0..count {
                let byte = *prefix.iter().rev().nth(nibble / 2)?;
                value |= u32::from((byte >> (4 * (nibble % 2))) & 15) << (n * 4);
                nibble += 1;
            }
            *slot = base + value;
        }
    }

    if frequency.iter().any(|&f| f >= TOTAL) {
        return None;
    }
    let single = match frequency.iter().sum::<u32>() {
        TOTAL => None,
        total if total == TOTAL - 1 => Some(frequency.iter().position(|&f| f == total)?),
        _ => return None,
    };

    let payload = &prefix[..prefix.len() - nibble.div_ceil(2)];
    Some((Model { frequency }, payload, single))
}

impl Model {
    fn dense(&self, single: Option<usize>, table: &mut DenseTable) {
        let mut start = 0;
        for (symbol, &freq) in self.frequency.iter().enumerate() {
            let end = start + freq as usize;
            let base = ((symbol as u32) << 24) | freq;
            for (bias, slot) in table[start..end].iter_mut().enumerate() {
                *slot = base | ((bias as u32) << SCALE);
            }
            start = end;
        }
        if let Some(symbol) = single {
            table[start] = ((symbol as u32) << 24) | 1;
        }
    }
}

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
struct SymbolTable {
    slots: [u8; TOTAL as usize],
    freq_cum: [u32; ALPHABET],
}

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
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

const LANES: usize = 32;
const HALF: usize = LANES / 2;
const STATE_BYTES: usize = HALF * size_of::<u32>();
const RENORM_BITS: u32 = 16;
const MIN_STATE: u32 = 1 << RENORM_BITS;
const SCRATCH_SLACK: usize = 8;

/// Scratch required to encode the given number of input bytes.
pub const fn scratch_size(size: usize) -> Option<usize> {
    match size.checked_mul(2) {
        Some(bytes) => bytes.checked_add(2 * (128 + SCRATCH_SLACK) + MAX_MODEL_BYTES),
        None => None,
    }
}

#[derive(Clone, Copy)]
struct EncoderEntry {
    renorm: u32,
    reciprocal: u32,
    complement: u16,
    start: u16,
    shift: u8,
}

impl EncoderEntry {
    fn new(frequency: u32, start: u32) -> Self {
        let shift = if frequency <= 1 {
            0
        } else {
            u32::BITS - (frequency - 1).leading_zeros()
        };
        // When f > 1 the exact reciprocal is 2^32 + reciprocal.
        // The implicit high bit is restored by adding the unscaled state.
        let reciprocal = if frequency <= 1 {
            0
        } else {
            (1u64 << (32 + shift)).div_ceil(u64::from(frequency)) as u32
        };
        Self {
            renorm: frequency << (RENORM_BITS * 2 - SCALE),
            reciprocal,
            complement: (TOTAL - frequency) as u16,
            start: start as u16,
            shift: shift as u8,
        }
    }

    #[inline]
    fn advance(self, state: u32) -> u32 {
        let x = u64::from(state);
        let high = (x * u64::from(self.reciprocal)) >> 32;
        let quotient = ((x + high) >> self.shift) as u32;
        // q * TOTAL + (state % f) + start, rearranged to need no remainder.
        state + u32::from(self.start) + quotient * u32::from(self.complement)
    }
}

impl Model {
    fn encoder(&self) -> [EncoderEntry; ALPHABET] {
        let mut start = 0;
        self.frequency.map(|frequency| {
            let entry = EncoderEntry::new(frequency, start);
            start += frequency;
            entry
        })
    }
}

#[inline(always)]
fn put_half<const REVERSE: bool>(
    entries: &[EncoderEntry; ALPHABET],
    states: &mut [u32; HALF],
    bytes: &[u8],
    words: &mut [[u8; 2]],
    cursor: &mut usize,
) {
    for (&byte, state) in bytes.iter().zip(states.iter_mut()).rev() {
        let entry = entries[byte as usize];
        let emit = u32::from(*state >= entry.renorm);
        // The scratch bound leaves room for the tentative word even
        // when renormalization does not commit it.
        if REVERSE {
            words[*cursor - 1] = (*state as u16).to_le_bytes();
            *cursor -= emit as usize;
        } else {
            words[*cursor] = (*state as u16).to_le_bytes();
            *cursor += emit as usize;
        }
        *state = entry.advance(*state >> (RENORM_BITS * emit));
    }
}

/// Encode one wire-compatible ANS32 block into caller-owned scratch.
/// The returned subrange contains its interleaved payload and model.
pub fn encode<'a>(input: &[u8], scratch: &'a mut [u8]) -> Option<&'a [u8]> {
    let scratch = scratch.get_mut(..scratch_size(input.len())?)?;
    let model = Model::from_data(input)?;
    let entries = model.encoder();
    let [mut front_states, mut back_states] = [[MIN_STATE; HALF]; 2];
    let mid = SCRATCH_SLACK + input.len() + 128;
    let (left, right) = scratch.split_at_mut(mid);
    let left_words = left[(mid & 1)..].as_chunks_mut::<2>().0;
    let right_words = right.as_chunks_mut::<2>().0;
    let initial_front = left_words.len();
    let (mut front, mut back) = (initial_front, 0);
    let mut put = |lo, hi| {
        put_half::<true>(&entries, &mut front_states, lo, left_words, &mut front);
        put_half::<false>(&entries, &mut back_states, hi, right_words, &mut back);
    };
    let (groups, tail) = input.as_chunks::<LANES>();
    let (lo, hi) = tail.split_at(tail.len().min(HALF));
    put(lo, hi);
    for group in groups.iter().rev() {
        let (lo, hi) = group.split_at(HALF);
        put(lo, hi);
    }

    let mut front = mid - (initial_front - front) * 2;
    let mut back = mid + back * 2;
    front -= STATE_BYTES;
    for (dst, state) in scratch[front..front + STATE_BYTES]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(&front_states)
    {
        *dst = state.to_le_bytes();
    }
    for (dst, state) in scratch[back..back + STATE_BYTES]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(&back_states)
    {
        *dst = state.to_le_bytes();
    }
    back += STATE_BYTES;
    back += model.serialize(&mut scratch[back..])?;
    scratch.get(front..back)
}

/// Decode a complete ANS32 block to the original length, given by output.
pub fn decode(input: &[u8], output: &mut [u8]) -> Option<()> {
    let mut table = [0; TOTAL as usize];
    let size = deserialize_table(input, &mut table)?;
    decode_payload(&input[..size], &table, output)
}

/// Decode a complete ANS32 block, using the best available SIMD tier.
pub fn decode_simd(input: &[u8], output: &mut [u8]) -> Option<()> {
    fairytile::select_simd!(
        s,
        avx512 => decode_avx512(s, input, output),
        avx2 => decode_avx2(s, input, output),
        neon => decode_neon(s, input, output),
        wasm => decode_wasm(s, input, output),
        scalar => decode(input, output),
    )
}

fn initial_states(input: &[u8]) -> Option<([u32; LANES], &[u8])> {
    let (front, rest) = input.split_first_chunk::<STATE_BYTES>()?;
    let (words, back) = rest.split_last_chunk::<STATE_BYTES>()?;
    let mut states = [0u32; LANES];
    for (dst, bytes) in states.iter_mut().zip(
        front
            .as_chunks::<4>()
            .0
            .iter()
            .chain(back.as_chunks::<4>().0),
    ) {
        *dst = u32::from_le_bytes(*bytes);
    }
    Some((states, words))
}

/// Decode the interleaved payload with its previously parsed model.
pub fn decode_payload(input: &[u8], table: &DenseTable, output: &mut [u8]) -> Option<()> {
    let (mut states, words) = initial_states(input)?;
    decode_remaining(|slot| table[slot as usize], &mut states, words, output)
}

fn decode_remaining(
    entry_at: impl Fn(u32) -> u32,
    states: &mut [u32; LANES],
    mut words: &[u8],
    output: &mut [u8],
) -> Option<()> {
    let (groups, tail) = output.as_chunks_mut::<LANES>();
    for group in groups {
        // A complete front and back window proves every possible word read
        // for these 32 lanes. Cursor checks then belong to the tail only.
        if words.len() >= LANES * 2 {
            let (forward, rest) = words.split_first_chunk::<{ HALF * 2 }>()?;
            let (_, reverse) = rest.split_last_chunk::<{ HALF * 2 }>()?;
            let (front_states, rest) = states.split_first_chunk_mut::<HALF>()?;
            let back_states: &mut [u32; HALF] = rest.try_into().ok()?;
            let (head, end) = decode_window(
                &entry_at,
                group,
                front_states,
                back_states,
                forward,
                reverse,
            );
            words = &words[head..words.len() - end];
        } else {
            decode_symbols(&entry_at, states, group);
            for (lane, state) in states.iter_mut().enumerate() {
                if *state < MIN_STATE {
                    let bits = if lane < HALF {
                        let (bits, rest) = words.split_first_chunk::<2>()?;
                        words = rest;
                        bits
                    } else {
                        let (rest, bits) = words.split_last_chunk::<2>()?;
                        words = rest;
                        bits
                    };
                    *state = (*state << RENORM_BITS) | u32::from(u16::from_le_bytes(*bits));
                }
            }
        }
    }
    decode_symbols(&entry_at, states, tail);
    Some(())
}

#[inline]
fn decode_symbols(entry_at: &impl Fn(u32) -> u32, states: &mut [u32; LANES], output: &mut [u8]) {
    for (byte, state) in output.iter_mut().zip(states) {
        *byte = decode_symbol(entry_at, state);
    }
}

#[inline(always)]
fn decode_symbol(entry_at: &impl Fn(u32) -> u32, state: &mut u32) -> u8 {
    let entry = entry_at(*state & (TOTAL - 1));
    let frequency = entry & (TOTAL - 1);
    let bias = (entry >> SCALE) & (TOTAL - 1);
    *state = frequency * (*state >> SCALE) + bias;
    (entry >> 24) as u8
}

#[inline(always)]
fn decode_window(
    entry_at: &impl Fn(u32) -> u32,
    group: &mut [u8; LANES],
    front_states: &mut [u32; HALF],
    back_states: &mut [u32; HALF],
    front_bytes: &[u8; HALF * 2],
    back_bytes: &[u8; HALF * 2],
) -> (usize, usize) {
    let front_words = front_bytes.as_chunks::<2>().0;
    let back_words = back_bytes.as_chunks::<2>().0;
    let (mut head, mut tail) = (0, 0);
    // Interleave the two independent word cursors. Within each half,
    // the lane order and the sequence of consumed words are unchanged.
    for i in 0..HALF {
        let front = &mut front_states[i];
        let back = &mut back_states[i];
        group[i] = decode_symbol(entry_at, front);
        group[i + HALF] = decode_symbol(entry_at, back);
        let front_word = u32::from(u16::from_le_bytes(front_words[head]));
        let back_word = u32::from(u16::from_le_bytes(back_words[HALF - 1 - tail]));
        let need_front = *front < MIN_STATE;
        let need_back = *back < MIN_STATE;
        *front = if need_front {
            (*front << RENORM_BITS) | front_word
        } else {
            *front
        };
        *back = if need_back {
            (*back << RENORM_BITS) | back_word
        } else {
            *back
        };
        head += usize::from(need_front);
        tail += usize::from(need_back);
    }
    (head * 2, tail * 2)
}

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
macro_rules! simd_decoder {
    ($name:ident, $token:ident, $vector:ident, $width:literal, $vectors:tt) => {
        fn $name(
            s: fearless_simd::$token,
            input: &[u8],
            output: &mut [u8],
        ) -> Option<()> {
            use fearless_simd::{prelude::*, $vector};
            let (model, payload, single) = parse_model(input)?;
            // At one vector per half, a single gather replaces two dependent
            // lookups. Narrower vectors favor the smaller split table.
            enum Lookup<'a> {
                Dense(fearless_simd::WordTable<'a>),
                Split(&'a SymbolTable),
            }
            let mut dense;
            let split;
            let table = if $width == HALF || single.is_some() {
                dense = [0; TOTAL as usize];
                model.dense(single, &mut dense);
                // The last slot of a single-symbol model has a distinct
                // frequency and cannot use the split representation.
                if $width != HALF {
                    return decode_payload(payload, &dense, output);
                }
                Lookup::Dense(fearless_simd::WordTable::new(&dense)?)
            } else {
                split = SymbolTable::new(&model);
                Lookup::Split(&split)
            };
            let (mut initial, words) = initial_states(payload)?;
            let (groups, _) = output.as_chunks_mut::<LANES>();
            let (consumed, words) = s.vectorize(
                #[inline(always)]
                || {
                    let mut words = words;
                    const WIDTH: usize = $width;
                    const VECTORS: usize = $vectors;
                    let (initial_vectors, _) = initial.as_chunks::<WIDTH>();
                    let mut states: [_; VECTORS] =
                        std::array::from_fn(|i| $vector::load_array_ref(s, &initial_vectors[i]));
                    let mask12 = $vector::splat(s, TOTAL - 1);
                    let minimum = $vector::splat(s, MIN_STATE);
                    let mut consumed = 0;
                    macro_rules! renorm {
                        ($index:expr) => {{
                            const REVERSE: bool = $index >= VECTORS / 2;
                            let next = states[$index];
                            let mask = next.simd_lt(minimum);
                            let bytes = if REVERSE {
                                &words[words.len() - WIDTH * 2..]
                            } else {
                                &words[..WIDTH * 2]
                            };
                            let (pairs, _) = bytes.as_chunks::<2>();
                            let values = $vector::load_array(s, std::array::from_fn(|i| {
                                let i = if REVERSE { WIDTH - 1 - i } else { i };
                                u32::from(u16::from_le_bytes(pairs[i]))
                            }));
                            states[$index] = mask.select((next << RENORM_BITS) | values.expand(mask), next);
                            let advance = mask.to_bitmask().count_ones() as usize * 2;
                            words = if REVERSE { &words[..words.len() - advance] } else { &words[advance..] };
                        }};
                    }

                    for group in groups {
                        if words.len() < LANES * 2 {
                            break;
                        }
                        let (destinations, _) = group.as_chunks_mut::<WIDTH>();
                        macro_rules! decode_vector {
                            ($index:expr) => {{
                                let state = &mut states[$index];
                                let dst = &mut destinations[$index];
                                match table {
                                    Lookup::Dense(entries) => {
                                        let codes = s.gather_word_table(entries, *state);
                                        let mut bytes = [0; WIDTH];
                                        (codes >> 24).store_array(&mut bytes);
                                        *dst = bytes.map(|v| v as u8);
                                        *state = (codes & mask12) * (*state >> SCALE)
                                            + ((codes >> SCALE) & mask12);
                                    }
                                    Lookup::Split(table) => {
                                        let slot = *state & mask12;
                                        let mut slots = [0u32; WIDTH];
                                        slot.store_array(&mut slots);
                                        let codes = std::array::from_fn(|lane| {
                                            let symbol = table.slots[(slots[lane] & (TOTAL - 1)) as usize];
                                            dst[lane] = symbol;
                                            table.freq_cum[symbol as usize]
                                        });
                                        let codes = $vector::load_array(s, codes);
                                        *state = (codes & mask12) * (*state >> SCALE) + (slot - (codes >> 16));
                                    }
                                }
                            }};
                        }
                        fairytile::unroll!($vectors, decode_vector!);
                        fairytile::unroll!($vectors, renorm!);
                        consumed += LANES;
                    }
                    let (final_vectors, _) = initial.as_chunks_mut::<WIDTH>();
                    for (state, target) in states.into_iter().zip(final_vectors) {
                        state.store_array(target);
                    }
                    (consumed, words)
                },
            );
            let entry = |slot| match table {
                Lookup::Dense(entries) => entries.word(slot),
                Lookup::Split(table) => table.entry(slot),
            };
            decode_remaining(entry, &mut initial, words, &mut output[consumed..])
        }
    };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
simd_decoder!(decode_avx512, Avx512, u32x16, 16, 2);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
simd_decoder!(decode_avx2, Avx2, u32x8, 8, 4);

#[cfg(target_arch = "aarch64")]
simd_decoder!(decode_neon, Neon, u32x4, 4, 8);
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
simd_decoder!(decode_wasm, WasmSimd128, u32x4, 4, 8);
