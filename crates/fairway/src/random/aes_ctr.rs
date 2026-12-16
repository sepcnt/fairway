const ROUNDS: usize = 5;
const FIXED_SEED: [u64; 2] = [0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344];

/// Highway's five-round AES-CTR random engine for non-cryptographic sampling.
#[derive(Clone)]
pub struct AesCtrEngine {
    keys: [[u8; 16]; ROUNDS + 1],
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    hardware: Option<fearless_simd::Aes>,
}

impl AesCtrEngine {
    /// Use the fixed Highway deterministic seed.
    pub fn deterministic() -> Self {
        Self::from_seed(FIXED_SEED)
    }

    /// Use explicitly supplied seed words.
    pub fn from_seed(mut seed: [u64; 2]) -> Self {
        let keys = std::array::from_fn(|_| {
            let key = words(seed);
            seed = [
                seed[1].wrapping_add(0xa409_3822_299f_31d0),
                seed[0].wrapping_add(0x082e_fa98_ec4e_6c89),
            ];
            key
        });
        Self {
            keys,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
            hardware: fearless_simd::Aes::detect(),
        }
    }

    /// Read a seed from the operating system on Unix or WASI Preview 1.
    #[cfg(any(unix, all(target_os = "wasi", target_env = "p1")))]
    pub fn from_entropy() -> std::io::Result<Self> {
        let mut words = [[0; 8]; 2];
        #[cfg(unix)]
        {
            use std::io::Read;
            std::fs::File::open("/dev/urandom")?.read_exact(words.as_flattened_mut())?;
        }
        #[cfg(all(target_os = "wasi", target_env = "p1"))]
        getrandom::fill(words.as_flattened_mut()).map_err(std::io::Error::other)?;
        Ok(Self::from_seed(words.map(u64::from_le_bytes)))
    }

    /// Compute the draw at a stream/counter pair, without advancing state.
    pub fn word(&self, stream: u64, counter: u64) -> u64 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
        if let Some(aes) = self.hardware {
            return aes.full_rounds_low([counter, stream], &self.keys);
        }
        self.software_word(stream, counter)
    }

    // Keep the scalar round state out of the ARM hardware entry's frame.
    #[cfg_attr(target_arch = "aarch64", inline(never))]
    #[cfg_attr(not(target_arch = "aarch64"), inline(always))]
    fn software_word(&self, stream: u64, counter: u64) -> u64 {
        let mut state = words([counter, stream]);
        for (byte, key) in state.iter_mut().zip(self.keys[0]) {
            *byte ^= key;
        }
        for key in &self.keys[1..ROUNDS] {
            state = aes_round::<16>(state, key);
        }
        // Only the low two output columns are observable in the final round.
        u64::from_le_bytes(aes_round::<8>(state, &self.keys[ROUNDS]))
    }

    /// Start the named stream at counter zero.
    pub fn stream(&self, id: u64) -> RngStream<'_> {
        RngStream {
            engine: self,
            id,
            counter: 0,
        }
    }
}

/// A counter attached to a borrowed engine.
pub struct RngStream<'a> {
    engine: &'a AesCtrEngine,
    id: u64,
    counter: u64,
}

impl RngStream<'_> {
    /// Produce one word and advance the counter.
    pub fn next_u64(&mut self) -> u64 {
        let counter = self.counter;
        self.counter = counter.wrapping_add(1);
        self.engine.word(self.id, counter)
    }

    /// Produce a normalized float in `[-1, 1)`.
    pub fn normalized_f32(&mut self) -> f32 {
        let mantissa = self.next_u64() as u32 & 0x007f_ffff;
        // [2, 4) has the required 2^-22 spacing. Shifting down
        // by 3 gives the same exact grid in [-1, 1).
        f32::from_bits(2.0_f32.to_bits() | mantissa) - 3.0
    }

    /// Generate output in stream order, with the caller's word conversion.
    pub fn fill_with<T>(&mut self, output: &mut [T], project: impl Fn(u64) -> T) {
        for dst in output {
            *dst = project(self.next_u64());
        }
    }
}

#[inline]
fn words([low, high]: [u64; 2]) -> [u8; 16] {
    let mut block = [0; 16];
    let (left, right) = block.split_at_mut(8);
    left.copy_from_slice(&low.to_le_bytes());
    right.copy_from_slice(&high.to_le_bytes());
    block
}

const fn xtime(x: u8) -> u8 {
    (x << 1) ^ ((x >> 7).wrapping_mul(0x1b))
}

const fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut product = 0;
    while b != 0 {
        if b & 1 != 0 {
            product ^= a;
        }
        a = xtime(a);
        b >>= 1;
    }
    product
}

static SBOX: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < table.len() {
        // Multiplicative inverse in GF(2^8), then the AES affine transform.
        let mut x = i as u8;
        let mut power = 254_u8;
        let mut inv: u8 = 1;
        while power != 0 {
            if power & 1 != 0 {
                inv = gf_mul(inv, x);
            }
            x = gf_mul(x, x);
            power >>= 1;
        }
        table[i] = inv
            ^ inv.rotate_left(1)
            ^ inv.rotate_left(2)
            ^ inv.rotate_left(3)
            ^ inv.rotate_left(4)
            ^ 0x63;
        i += 1;
    }
    table
};

#[inline]
fn aes_round<const N: usize>(state: [u8; 16], key: &[u8; 16]) -> [u8; N] {
    let mut result = [0; N];
    for (column, dst) in result.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        // ShiftRows selects successive source columns for the four rows.
        let sub = |row| SBOX[state[4 * ((column + row) % 4) + row] as usize];
        let [a, b, c, d] = [sub(0), sub(1), sub(2), sub(3)];
        let total = a ^ b ^ c ^ d;
        let [ka, kb, kc, kd] = key.as_chunks::<4>().0[column];
        // MixColumns applies even on the final round of this engine.
        *dst = [
            a ^ total ^ xtime(a ^ b) ^ ka,
            b ^ total ^ xtime(b ^ c) ^ kb,
            c ^ total ^ xtime(c ^ d) ^ kc,
            d ^ total ^ xtime(d ^ a) ^ kd,
        ];
    }
    result
}
