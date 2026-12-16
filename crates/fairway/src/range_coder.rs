//! Interleaved 24-bit range coding in Highway's 16-stream format.

use fearless_simd::Simd;

mod vector;

const LANES: usize = 16;
const PROB_BITS: u32 = 12;
const SCALE: u32 = 1 << PROB_BITS;
const PROB_MASK: u32 = SCALE - 1;
const MIN_LEN: u32 = 1 << 16;
const MAX_LEN: u32 = (1 << 24) - 1;
const HEADER: usize = LANES * 3;

/// Scale 2–256 frequency counts into a cumulative distribution. A model
/// with only one live symbol assigns one count to the first unused symbol.
pub fn cumulative_probs(freq: &mut [u32]) -> Option<Vec<u32>> {
    if !(2..=256).contains(&freq.len()) {
        return None;
    }
    let mut total: u64 = freq.iter().copied().map(u64::from).sum();
    let mut used = freq.iter().filter(|&&f| f != 0).count() as u32;
    match used {
        0 => return None,
        1 => {
            *freq.iter_mut().find(|f| **f == 0)? = 1;
            used += 1;
            total += 1;
        }
        _ => {}
    }

    let scaled = |f, scale| (u64::from(f) * u64::from(scale) / total) as u32;
    let mut scale = SCALE;
    loop {
        // A positive count rounds to zero exactly below ceil(total / scale).
        // With at most 256 counts and scale >= SCALE - 256, the cutoff fits u32.
        let cutoff = total.div_ceil(u64::from(scale)) as u32;
        let truncated = freq.iter().filter(|&&f| f != 0 && f < cutoff).count() as u32;
        if truncated == 0 || SCALE - truncated == scale {
            break;
        }
        scale = SCALE - truncated;
    }

    let mut prefix = Vec::with_capacity(freq.len() + 1);
    let mut most = 0;
    let mut sum = 0;
    for (i, &f) in freq.iter().enumerate() {
        prefix.push(sum);
        if f != 0 {
            if f > freq[most] {
                most = i;
            }
            sum += scaled(f, scale).clamp(1, SCALE - (used - 1));
        }
    }
    let boost = SCALE.checked_sub(sum)?;
    prefix[most + 1..].iter_mut().for_each(|p| *p += boost);
    prefix.push(SCALE);
    Some(prefix)
}

/// A validated probability model shared by the encoder and decoder.
pub struct Model {
    intervals: [(u32, u32); 256],
    table: [u32; SCALE as usize],
}

impl Model {
    /// Build the model from scaled cumulative probabilities.
    pub fn from_cumulative(prefix: &[u32]) -> Option<Self> {
        if !(3..=257).contains(&prefix.len())
            || prefix.first() != Some(&0)
            || prefix.last() != Some(&SCALE)
        {
            return None;
        }
        let mut model = Self {
            intervals: [(0, 0); 256],
            table: [0; SCALE as usize],
        };
        for (symbol, pair) in prefix.windows(2).enumerate() {
            let (lo, hi) = (pair[0], pair[1]);
            let count = hi.checked_sub(lo)?;
            if hi > SCALE || count == SCALE {
                return None;
            }
            model.intervals[symbol] = (lo, hi);
            model.table[lo as usize..hi as usize].fill(symbol as u32 | (lo << 8) | (count << 20));
        }
        Some(model)
    }

    /// Packed Highway lookup table: symbol, lower probability, width.
    pub fn decode_table(&self) -> &[u32; SCALE as usize] {
        &self.table
    }

    /// Encode nonempty input, returning `None` for an unused symbol.
    pub fn encode(&self, input: &[u8]) -> Option<Vec<u8>> {
        if input.is_empty() {
            return None;
        }
        let active = input.len().min(LANES);
        let per_lane = input.len().div_ceil(LANES);
        // Each symbol can renormalize twice; finishing adds at most
        // two bytes plus two padding bytes. Keep the large-input hint.
        let capacity = (1 + input.len() / LANES).max(4096).min(2 * per_lane + 4);
        let mut streams: [Encoder; LANES] =
            std::array::from_fn(|lane| Encoder::new(if lane < active { capacity } else { 0 }));
        let mut renorm = Vec::with_capacity(input.len());
        for (i, &symbol) in input.iter().enumerate() {
            let (lo, hi) = self.intervals[symbol as usize];
            if lo == hi {
                return None;
            }
            renorm.push(streams[i % LANES].encode(lo, hi));
        }

        let streams_used = &mut streams[..active];
        // Before finalization, these lengths count exactly the emitted
        // renormalization bytes. No need to scan the per-symbol metadata.
        let encoded: usize = streams_used.iter().map(|stream| stream.bytes.len()).sum();
        let mut output = Vec::with_capacity(HEADER + encoded + 2);
        for stream in streams_used {
            stream.finish();
            output.extend_from_slice(&stream.bytes[..3]);
        }
        // An untouched lane flushes from base zero with one emitted
        // byte (MIN_LEN >> 16), then pads its three-byte header.
        for _ in active..LANES {
            output.extend_from_slice(&[(MIN_LEN >> 16) as u8, 0, 0]);
        }
        let mut offsets = [3; LANES];
        for (i, len) in renorm.into_iter().enumerate() {
            let lane = i % LANES;
            let start = offsets[lane];
            let end = start + usize::from(len);
            output.extend_from_slice(&streams[lane].bytes[start..end]);
            offsets[lane] = end;
        }
        output.extend_from_slice(&[0, 0]);
        Some(output)
    }

    /// Decode with the selected SIMD backend and a scalar tail.
    pub fn decode(&self, input: &[u8], output: &mut [u8]) -> Option<()> {
        fairytile::select_simd!(
            s,
            simd => s.vectorize(#[inline(always)] || vector::decode(s, &self.table, input, output)),
            scalar => self.decode_scalar(input, output),
        )
    }

    /// Decode into an output of the original length. Returns `None` if
    /// the input runs out; output can be partially written.
    pub fn decode_scalar(&self, input: &[u8], output: &mut [u8]) -> Option<()> {
        let (values, input) = parse_header(input)?;
        decode_tail(&self.table, input, output, values, [MAX_LEN; LANES])
    }
}

fn parse_header(input: &[u8]) -> Option<([u32; LANES], &[u8])> {
    let (header, input) = input.split_at_checked(HEADER)?;
    let words = header.as_chunks::<3>().0;
    Some((
        std::array::from_fn(|i| {
            let [a, b, c] = words[i];
            u32::from_be_bytes([0, a, b, c])
        }),
        input,
    ))
}

fn decode_tail(
    table: &[u32; SCALE as usize],
    mut input: &[u8],
    output: &mut [u8],
    mut values: [u32; LANES],
    mut lengths: [u32; LANES],
) -> Option<()> {
    for (i, symbol) in output.iter_mut().enumerate() {
        let lane = i % LANES;
        let r = lengths[lane] >> PROB_BITS;
        let q = values[lane] / r;
        let packed = table[(q & PROB_MASK) as usize];
        let lo = (packed >> 8) & PROB_MASK;
        let width = packed >> 20;
        let mut value = values[lane].wrapping_sub(lo * r);
        let mut length = width * r;
        while length < MIN_LEN {
            let (&byte, rest) = input.split_first()?;
            input = rest;
            value = (value << 8) | u32::from(byte);
            length <<= 8;
        }
        values[lane] = value;
        lengths[lane] = length;
        *symbol = packed as u8;
    }
    Some(())
}

struct Encoder {
    base: u32,
    length: u32,
    bytes: Vec<u8>,
}

impl Encoder {
    fn new(capacity: usize) -> Self {
        Self {
            base: 0,
            length: MAX_LEN,
            bytes: Vec::with_capacity(capacity),
        }
    }

    fn advance(&mut self, offset: u32, length: u32) -> u8 {
        let old = self.base;
        self.base = (old + offset) & MAX_LEN;
        self.length = length;
        if self.base < old {
            for byte in self.bytes.iter_mut().rev() {
                *byte = byte.wrapping_add(1);
                if *byte != 0 {
                    break;
                }
            }
        }
        let mut written = 0;
        while self.length < MIN_LEN {
            self.bytes.push((self.base >> 16) as u8);
            self.base = (self.base << 8) & MAX_LEN;
            self.length <<= 8;
            written += 1;
        }
        written
    }

    fn encode(&mut self, lo: u32, hi: u32) -> u8 {
        let r = self.length >> PROB_BITS;
        self.advance(lo * r, (hi - lo) * r)
    }

    fn finish(&mut self) {
        if self.length > 2 * MIN_LEN {
            self.advance(MIN_LEN, MIN_LEN >> 1);
        } else {
            self.advance(MIN_LEN >> 1, MIN_LEN >> 9);
        }
        self.bytes.resize(self.bytes.len().max(3) + 2, 0);
    }
}
