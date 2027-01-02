//! Bit placement of Highway's Pack8 / Pack16 formats, independent of SIMD lanes.

/// A contiguous run of bits shared by one raw row and one packed row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackRoute {
    pub raw_row: u8,
    pub packed_row: u8,
    pub raw_bit: u8,
    pub packed_bit: u8,
    pub bits: u8,
}

/// Literal shift and mask operands for one destination row.
pub struct PackShift {
    pub src: usize,
    pub dst: usize,
    pub right: usize,
    pub left: usize,
    pub mask: usize,
}
impl PackRoute {
    /// Lower this run for an 8- or 16-bit word. An all-ones mask needs no SIMD AND.
    pub fn shift(self, word_bits: usize, unpack: bool) -> PackShift {
        let Self {
            raw_row,
            packed_row,
            raw_bit,
            packed_bit,
            bits,
        } = self;
        let (src, dst, from, to) = if unpack {
            (packed_row, raw_row, packed_bit, raw_bit)
        } else {
            (raw_row, packed_row, raw_bit, packed_bit)
        };
        let right = usize::from(from.saturating_sub(to));
        let left = usize::from(to.saturating_sub(from));
        let full = (1usize << word_bits) - 1;
        let mask = ((1usize << bits) - 1) << to;
        let surviving = ((full >> right) << left) & full;
        PackShift {
            src: src.into(),
            dst: dst.into(),
            right,
            left,
            mask: if surviving == mask { full } else { mask },
        }
    }
}

/// Put whole fields in the low bits. Concatenate the leftover fields and
/// distribute that stream across the unused high bits of the packed rows.
const fn striped(w: usize, b: usize, row: usize, bit: usize) -> (usize, usize) {
    let whole = w / b * b;
    if bit < whole {
        (row + bit / b * b, bit % b)
    } else {
        let spill = row * (w - whole) + bit - whole;
        (whole + spill / b, spill % b)
    }
}

/// Two banks contribute one whole field each. Their last fields supply the
/// spill stream. Pack8<3> distributes that stream from the last output back.
const fn two_banks(w: usize, b: usize, row: usize, bit: usize) -> (usize, usize) {
    let bank = if b == 7 { 8 } else { 4 };
    let rows = bank - 1;
    let base = row / rows * (2 * bank);
    let i = row % rows;
    if bit < 2 * b {
        (base + i + bit / b * bank, bit % b)
    } else {
        let i = if w == 8 { rows - 1 - i } else { i };
        let spill = i * (w - 2 * b) + bit - 2 * b;
        (base + rows + spill / b * bank, spill % b)
    }
}

/// Each row in the first half takes a whole field and part of its partner.
/// The remaining partner bits are concatenated into the last packed rows.
const fn partners(w: usize, b: usize, row: usize, bit: usize) -> (usize, usize) {
    let half = w / 2;
    let gap = w - b;
    let rest = b - gap;
    if row < half {
        if bit < b {
            return (row, bit);
        }
        let start = if w == 8 { rest } else { 0 };
        (half + row, start + bit - b)
    } else {
        let spill = (row - half) * w + bit;
        let start = if w == 8 { 0 } else { gap };
        (half + spill / rest, start + spill % rest)
    }
}

/// Invert one packed bit to its (raw row, raw bit). The cases are wire-format
/// families, not interchangeable ways to pack the same number of bits.
const fn source(w: usize, b: usize, row: usize, bit: usize) -> (usize, usize) {
    match (w, b) {
        _ if b == w => (row, bit),
        (_, 1) => (bit, 0),
        (_, 2 | 4) | (16, 8) => {
            // Two output rows interleave the even and odd inputs in a group.
            (row / 2 * (2 * w / b) + row % 2 + 2 * (bit / b), bit % b)
        }
        (16, 3 | 5 | 14 | 15) => striped(w, b, row, bit),
        (8, 3) | (16, 6 | 7) => two_banks(w, b, row, bit),
        (8, 5) | (16, 9 | 10 | 12) => partners(w, b, row, bit),
        (8, 6 | 7) => {
            // Groups of four/eight inputs: split the last field from high to low.
            let rows = b / (w - b);
            let base = row / rows * (rows + 1);
            let i = row % rows;
            if bit < b {
                (base + i, bit)
            } else {
                (base + rows, (rows - 1 - i) * (w - b) + bit - b)
            }
        }
        (16, 11 | 13) => {
            // First pack the low bytes in adjacent pairs, then Pack16<3/5>
            // the remaining high bits using the same stripes as above.
            if row < 8 {
                (row * 2 + bit / 8, bit % 8)
            } else {
                let (raw, offset) = striped(w, b - 8, row - 8, bit);
                (raw, 8 + offset)
            }
        }
        _ => unreachable!(),
    }
}

/// Coalesce adjacent bits of the same raw field, stopping at an output row.
const fn next_run(w: usize, b: usize, pos: usize) -> PackRoute {
    let (row, bit) = (pos / w, pos % w);
    let (raw, offset) = source(w, b, row, bit);
    let mut count = 1;
    while bit + count < w {
        let (r, o) = source(w, b, row, bit + count);
        if r != raw || o != offset + count {
            break;
        }
        count += 1;
    }
    PackRoute {
        raw_row: raw as u8,
        packed_row: row as u8,
        raw_bit: offset as u8,
        packed_bit: bit as u8,
        bits: count as u8,
    }
}

const fn count_runs(w: usize, b: usize) -> usize {
    let (mut pos, mut count) = (0, 0);
    while pos < w * b {
        pos += next_run(w, b, pos).bits as usize;
        count += 1;
    }
    count
}

const fn routes<const N: usize>(w: usize, b: usize) -> [PackRoute; N] {
    let mut out = [next_run(w, b, 0); N];
    let (mut pos, mut i) = (0, 0);
    while i < N {
        out[i] = next_run(w, b, pos);
        pos += out[i].bits as usize;
        i += 1;
    }
    out
}

macro_rules! widths {
    ($w:literal; $($b:literal),*) => { [$( &routes::<{count_runs($w, $b)}>($w, $b) ),*] };
}
const BYTE: [&[PackRoute]; 8] = widths!(8; 1,2,3,4,5,6,7,8);
const HALF: [&[PackRoute]; 16] = widths!(16; 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16);

/// Routes in packed-row order. All schedules are built during const evaluation.
pub const fn pack_routes(word_bits: usize, field_bits: usize) -> Option<&'static [PackRoute]> {
    if field_bits == 0 || field_bits > word_bits {
        return None;
    }
    match word_bits {
        8 => Some(BYTE[field_bits - 1]),
        16 => Some(HALF[field_bits - 1]),
        _ => None,
    }
}
