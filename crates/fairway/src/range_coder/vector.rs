use fearless_simd::{f32x4, i32x4, prelude::*, u8x16, u32x4};

use super::{LANES, MAX_LEN, MIN_LEN, PROB_BITS, PROB_MASK, SCALE, decode_tail, parse_header};

const GROUP: usize = 4;
const GROUPS: usize = LANES / GROUP;

struct Renorm {
    shift: [[u8; 16]; 256],
    distribute: [[u8; 16]; 256],
    consumed: [u8; 256],
}

static RENORM: Renorm = {
    // A shuffle moves the old register bytes left by 0, 8 or 16 bits;
    // a second shuffle inserts the corresponding big-endian source bytes.
    let mut plans = Renorm {
        shift: [[0x80; 16]; 256],
        distribute: [[0x80; 16]; 256],
        consumed: [0; 256],
    };
    let mut mask = 0;
    while mask < 256 {
        let mut lane = 0;
        while lane < GROUP {
            let count = if mask & (16 << lane) != 0 {
                2
            } else {
                (mask >> lane) & 1
            };
            let mut j = 0;
            while j < 4 {
                let dst = lane * 4 + native_byte(j);
                if j < count {
                    plans.distribute[mask][dst] = plans.consumed[mask] + (count - 1 - j) as u8;
                } else {
                    plans.shift[mask][dst] = (lane * 4 + native_byte(j - count)) as u8;
                }
                j += 1;
            }
            plans.consumed[mask] += count as u8;
            lane += 1;
        }
        mask += 1;
    }
    plans
};

const fn native_byte(low_first: usize) -> usize {
    if cfg!(target_endian = "little") {
        low_first
    } else {
        3 - low_first
    }
}

struct State<S: Simd> {
    value: u32x4<S>,
    length: u32x4<S>,
}

impl<S: Simd> State<S> {
    #[inline(always)]
    fn decode(&mut self, table: &[u32; SCALE as usize], out: &mut [u8; GROUP]) {
        let s = self.value.token();
        let r = self.length >> PROB_BITS;
        // Valid 24-bit values convert exactly to f32. For q < 4096, a
        // non-integral quotient is at least 1/4095 from the next integer,
        // beyond the rounding distance of the float divide.
        let quotient = f32x4::float_from(self.value.bitcast::<i32x4<_>>())
            / f32x4::float_from(r.bitcast::<i32x4<_>>());
        let index =
            i32x4::truncate_from(quotient).bitcast::<u32x4<_>>() & u32x4::splat(s, PROB_MASK);
        let packed = u32x4::from_fn(s, |i| table[index[i] as usize]);
        const SYMBOL_BYTES: [u8; 16] = {
            let byte = native_byte(0) as u8;
            let mut indices = [0x80; 16];
            indices[0] = byte;
            indices[1] = 4 + byte;
            indices[2] = 8 + byte;
            indices[3] = 12 + byte;
            indices
        };
        let symbols = packed
            .to_bytes()
            .swizzle_dyn_within_blocks(u8x16::load_array(s, SYMBOL_BYTES));
        *out = symbols.bitcast::<u32x4<_>>()[0].to_ne_bytes();
        let lo = (packed >> 8) & u32x4::splat(s, PROB_MASK);
        self.value -= lo * r;
        self.length = (packed >> 20) * r;
    }

    #[inline(always)]
    fn normalize(&mut self, input: &[u8; 2 * LANES], offset: &mut usize) {
        let s = self.value.token();
        let single = self.length.simd_lt(u32x4::splat(s, MIN_LEN)).to_bitmask();
        let double = self.length.simd_lt(u32x4::splat(s, 256)).to_bitmask();
        let mask = (single | (double << GROUP)) as u8 as usize;
        let shift = u8x16::load_array_ref(s, &RENORM.shift[mask]);
        // Each group consumes at most eight bytes, even when every lane
        // renormalizes twice. The outer loop reserved all 32 bytes.
        let bytes = &input[*offset..][..8];
        let source = u8x16::from_fn(s, |i| if i < 8 { bytes[i] } else { 0 });
        let dist = u8x16::load_array_ref(s, &RENORM.distribute[mask]);
        self.value = (self.value.to_bytes().swizzle_dyn_within_blocks(shift)
            | source.swizzle_dyn_within_blocks(dist))
        .bitcast();
        self.length = self
            .length
            .to_bytes()
            .swizzle_dyn_within_blocks(shift)
            .bitcast();
        *offset += usize::from(RENORM.consumed[mask]);
    }
}

#[inline(always)]
pub(super) fn decode<S: Simd>(
    s: S,
    table: &[u32; SCALE as usize],
    input: &[u8],
    mut out: &mut [u8],
) -> Option<()> {
    let (values, mut input) = parse_header(input)?;
    let groups = values.as_chunks::<GROUP>().0;
    let mut state: [State<S>; GROUPS] = std::array::from_fn(|i| State {
        value: u32x4::load_array_ref(s, &groups[i]),
        length: u32x4::splat(s, MAX_LEN),
    });
    while let Some(window) = input.first_chunk::<{ 2 * LANES }>() {
        if out.len() < LANES {
            break;
        }
        let (block, tail) = core::mem::take(&mut out)
            .split_first_chunk_mut::<LANES>()
            .expect("one full output block");
        let groups = block.as_chunks_mut::<GROUP>().0;
        macro_rules! decode_group {
            ($i:literal) => {
                state[$i].decode(table, &mut groups[$i]);
            };
        }
        fairytile::unroll!(4, decode_group!);
        let mut offset = 0;
        macro_rules! normalize_group {
            ($i:literal) => {
                state[$i].normalize(window, &mut offset);
            };
        }
        fairytile::unroll!(4, normalize_group!);
        input = &input[offset..];
        out = tail;
    }

    let values = std::array::from_fn(|i| state[i / GROUP].value[i % GROUP]);
    let lengths = std::array::from_fn(|i| state[i / GROUP].length[i % GROUP]);
    decode_tail(table, input, out, values, lengths)
}
