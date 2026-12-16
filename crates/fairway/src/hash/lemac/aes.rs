//! Portable AES arithmetic without secret-indexed lookup tables.

use super::Block;
pub(super) type Schedule = [Block; 11];

#[inline]
pub(super) fn xor(a: Block, b: Block) -> Block {
    core::array::from_fn(|i| a[i] ^ b[i])
}

#[inline]
const fn xtime(x: u8) -> u8 {
    (x << 1) ^ (0x1b & 0u8.wrapping_sub(x >> 7))
}

#[inline]
fn multiply(mut x: u8, mut y: u8) -> u8 {
    let mut result = 0;
    for _ in 0..8 {
        result ^= x & 0u8.wrapping_sub(y & 1);
        x = xtime(x);
        y >>= 1;
    }
    result
}

#[inline]
fn substitute(x: u8) -> u8 {
    let x2 = multiply(x, x);
    let x3 = multiply(x2, x);
    let x6 = multiply(x3, x3);
    let x12 = multiply(x6, x6);
    let x15 = multiply(x12, x3);
    let x30 = multiply(x15, x15);
    let x60 = multiply(x30, x30);
    let x120 = multiply(x60, x60);
    let x240 = multiply(x120, x120);
    let inverse = multiply(multiply(x240, x12), x2);
    inverse
        ^ inverse.rotate_left(1)
        ^ inverse.rotate_left(2)
        ^ inverse.rotate_left(3)
        ^ inverse.rotate_left(4)
        ^ 0x63
}

#[inline]
fn shift_sub(block: Block) -> Block {
    core::array::from_fn(|i| {
        let row = i % 4;
        let column = i / 4;
        substitute(block[4 * ((column + row) % 4) + row])
    })
}

#[inline]
pub(super) fn round(block: Block, key: Block) -> Block {
    let mut block = shift_sub(block);
    for column in block.as_chunks_mut::<4>().0 {
        let [a, b, c, d] = *column;
        let sum = a ^ b ^ c ^ d;
        *column = [
            a ^ sum ^ xtime(a ^ b),
            b ^ sum ^ xtime(b ^ c),
            c ^ sum ^ xtime(c ^ d),
            d ^ sum ^ xtime(d ^ a),
        ];
    }
    xor(block, key)
}

pub(super) fn expand(raw: Block, rounds: usize) -> Schedule {
    let mut keys = [[0; 16]; 11];
    keys[0] = raw;
    let mut rcon = 1;
    for i in 1..=rounds {
        let previous = keys[i - 1];
        let [a, b, c, d] = previous.as_chunks::<4>().0[3];
        let mut word = [
            substitute(b) ^ rcon,
            substitute(c),
            substitute(d),
            substitute(a),
        ];
        for (old, out) in previous
            .as_chunks::<4>()
            .0
            .iter()
            .zip(keys[i].as_chunks_mut::<4>().0)
        {
            for (byte, &before) in word.iter_mut().zip(old) {
                *byte ^= before;
            }
            *out = word;
        }
        rcon = xtime(rcon);
    }
    keys
}

pub(super) fn encrypt(block: Block, keys: &Schedule, rounds: usize) -> Block {
    Scalar.encrypt(block, keys, rounds)
}

pub(super) trait Mix: Copy {
    type Word: Copy;

    fn xor(self, a: Self::Word, b: Self::Word) -> Self::Word;
    fn round(self, block: Self::Word, key: Self::Word) -> Self::Word;
}

pub(super) trait Rounds: Mix {
    fn load(self, bytes: &Block) -> Self::Word;
    fn bytes(self, word: Self::Word) -> Block;
    fn last(self, block: Self::Word, key: Self::Word) -> Self::Word;

    #[inline(always)]
    fn encrypt(self, block: Self::Word, keys: &Schedule, rounds: usize) -> Self::Word {
        let mut block = self.xor(block, self.load(&keys[0]));
        for key in &keys[1..rounds] {
            block = self.round(block, self.load(key));
        }
        self.last(block, self.load(&keys[rounds]))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Scalar;

impl Mix for Scalar {
    type Word = Block;

    #[inline(always)]
    fn xor(self, a: Block, b: Block) -> Block {
        xor(a, b)
    }
    #[inline(always)]
    fn round(self, block: Block, key: Block) -> Block {
        round(block, key)
    }
}

impl Rounds for Scalar {
    #[inline(always)]
    fn load(self, bytes: &Block) -> Block {
        *bytes
    }
    #[inline(always)]
    fn bytes(self, word: Block) -> Block {
        word
    }
    #[inline(always)]
    fn last(self, block: Block, key: Block) -> Block {
        xor(shift_sub(block), key)
    }
}

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
impl Mix for fearless_simd::Aes {
    type Word = fearless_simd::AesBlock;

    #[inline(always)]
    fn xor(self, a: Self::Word, b: Self::Word) -> Self::Word {
        self.xor(a, b)
    }
    #[inline(always)]
    fn round(self, block: Self::Word, key: Self::Word) -> Self::Word {
        self.round(block, key)
    }
}

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
impl Rounds for fearless_simd::Aes {
    #[inline(always)]
    fn load(self, bytes: &Block) -> Self::Word {
        Self::Word::load(bytes)
    }
    #[inline(always)]
    fn bytes(self, word: Self::Word) -> Block {
        word.bytes()
    }
    #[inline(always)]
    fn last(self, block: Self::Word, key: Self::Word) -> Self::Word {
        self.last(block, key)
    }
}

#[cfg(target_arch = "x86_64")]
impl Mix for fearless_simd::AesPair {
    type Word = fearless_simd::AesPairBlock;

    #[inline(always)]
    fn xor(self, a: Self::Word, b: Self::Word) -> Self::Word {
        self.xor(a, b)
    }

    #[inline(always)]
    fn round(self, block: Self::Word, key: Self::Word) -> Self::Word {
        self.round(block, key)
    }
}
