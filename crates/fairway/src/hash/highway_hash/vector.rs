use fearless_simd::{prelude::*, u8x32, u32x8, u64x4};

use super::{INIT0, INIT1, ZIPPER, tail_packet};

const ZIPPER_256: [u8; 32] = {
    let mut indices = [0; 32];
    let mut i = 0;
    while i < 16 {
        indices[i] = ZIPPER[i] as u8;
        indices[i + 16] = ZIPPER[i] as u8;
        i += 1;
    }
    indices
};

#[inline(always)]
fn rotate32<S: Simd>(v: u64x4<S>) -> u64x4<S> {
    (v << 32) | (v >> 32)
}

#[inline(always)]
fn mul_lo_hi<S: Simd>(x: u64x4<S>, y: u64x4<S>) -> u64x4<S> {
    // Both factors fit in a 32-bit lane. Express their product
    // directly rather than forming a dot product with a zero term.
    (x & u64::from(u32::MAX)) * (y >> 32)
}

struct State<S: Simd> {
    v0: u64x4<S>,
    v1: u64x4<S>,
    mul0: u64x4<S>,
    mul1: u64x4<S>,
    zipper: u8x32<S>,
}

impl<S: Simd> State<S> {
    #[inline(always)]
    fn new(s: S, key: [u64; 4]) -> Self {
        let key = u64x4::load_array(s, key);
        let mul0 = u64x4::load_array(s, INIT0);
        let mul1 = u64x4::load_array(s, INIT1);
        Self {
            v0: key ^ mul0,
            v1: rotate32(key) ^ mul1,
            mul0,
            mul1,
            zipper: u8x32::load_array(s, ZIPPER_256),
        }
    }

    #[inline(always)]
    fn update(&mut self, packet: u64x4<S>) {
        self.v1 += packet + self.mul0;
        self.mul0 ^= mul_lo_hi(self.v1, self.v0);
        self.v0 += self.mul1;
        self.mul1 ^= mul_lo_hi(self.v0, self.v1);
        let mask = self.zipper;
        let zip = |v: u64x4<S>| {
            v.to_bytes()
                .swizzle_dyn_within_blocks(mask)
                .bitcast::<u64x4<S>>()
        };
        self.v0 += zip(self.v1);
        self.v1 += zip(self.v0);
    }
}

#[inline(always)]
pub(super) fn sums<S: Simd, const N: usize>(
    s: S,
    key: [u64; 4],
    input: &[u8],
) -> ([u64; 4], [u64; 4]) {
    let mut state = State::new(s, key);
    let (blocks, tail) = input.as_chunks::<32>();
    for block in blocks {
        state.update(u8x32::load_array_ref(s, block).bitcast());
    }
    if !tail.is_empty() {
        let n = tail.len() as u32;
        state.v0 += u64::from(n) | (u64::from(n) << 32);
        let v1 = state.v1.bitcast::<u32x8<_>>();
        state.v1 = ((v1 << n) | (v1 >> (32 - n))).bitcast();
        state.update(u8x32::load_array(s, tail_packet(tail)).bitcast());
    }
    for _ in 0..N {
        state.update(rotate32(state.v0).rotate_elements_left::<2>());
    }
    (
        (state.v0 + state.mul0).to_array(),
        (state.v1 + state.mul1).to_array(),
    )
}
