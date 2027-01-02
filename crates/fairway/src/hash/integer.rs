//! Keyed bijections for integer lanes, including their masked domains.

use fearless_simd::prelude::*;

macro_rules! mixer {
    ($masked:ident, $name:ident, $scalar:ty, $lanes:ident, $width:expr,
        $(($shift:literal, $factor:literal)),+ ; $($last:literal),+ $(,)?) => {
        #[doc = concat!("Keyed ", stringify!($name), " permutation over a ", stringify!($width),
            "-bit or smaller integer domain.")]
        #[derive(Clone, Copy, Default)]
        pub struct $masked<const BITS: u32> {
            key: $scalar,
        }

        impl<const BITS: u32> $masked<BITS> {
            /// Mask selecting all bits of the requested domain.
            pub const MASK: $scalar = {
                assert!(BITS > 0 && BITS <= $width);
                <$scalar>::MAX >> ($width - BITS)
            };

            /// Construct a mixer with the key reduced to the domain.
            pub const fn new(key: $scalar) -> Self {
                Self { key: key & Self::MASK }
            }

            /// The effective key.
            pub const fn key(self) -> $scalar {
                self.key
            }

            /// Hash one value in the domain `0..=Self::MASK`.
            #[inline]
            pub const fn hash(self, value: $scalar) -> $scalar {
                let mut x = value ^ self.key;
                $(
                    x ^= x >> $shift;
                    x = x.wrapping_mul($factor) & Self::MASK;
                )+
                $(x ^= x >> $last;)+
                x
            }

            /// Hash a slice in place with portable SIMD when available.
            pub fn hash_slice(self, values: &mut [$scalar]) {
                fairytile::select_simd!(
                    s,
                    simd => s.vectorize(#[inline(always)] || self.hash_vector_slice(s, values)),
                    scalar => self.hash_slice_scalar(values),
                );
            }

            /// Hash a slice using the scalar implementation.
            pub fn hash_slice_scalar(self, values: &mut [$scalar]) {
                values.iter_mut().for_each(|x| *x = self.hash(*x));
            }

            #[inline(always)]
            pub(super) fn hash_vectors<S: Simd, const N: usize>(
                self,
                mut lanes: [S::$lanes; N],
            ) -> [S::$lanes; N] {
                for x in &mut lanes {
                    *x ^= self.key;
                }
                $(
                    for x in &mut lanes {
                        *x ^= *x >> $shift;
                        *x = (*x * ($factor as $scalar)) & Self::MASK;
                    }
                )+
                $(
                    for x in &mut lanes {
                        *x ^= *x >> $last;
                    }
                )+
                lanes
            }

            #[inline(always)]
            fn hash_vector_slice<S: Simd>(self, s: S, values: &mut [$scalar]) {
                let n = S::$lanes::LEN;
                let mut groups = values.chunks_exact_mut(4 * n);
                for group in &mut groups {
                    // Advance four independent vectors through each mix stage.
                    let lanes = core::array::from_fn(|i| {
                        S::$lanes::from_slice(s, &group[i * n..(i + 1) * n])
                    });
                    let mixed = self.hash_vectors::<S, 4>(lanes);
                    macro_rules! store {
                        ($i:literal) => {
                            mixed[$i].store_slice(&mut group[$i * n..($i + 1) * n]);
                        };
                    }
                    fairytile::unroll!(4, store!);
                }
                let mut singles = groups.into_remainder().chunks_exact_mut(n);
                for block in &mut singles {
                    let [mixed] = self.hash_vectors::<S, 1>([S::$lanes::from_slice(s, block)]);
                    mixed.store_slice(block);
                }
                self.hash_slice_scalar(singles.into_remainder());
            }

            /// Hash the shared prefix of two slices without changing the source.
            pub fn hash_into(self, input: &[$scalar], output: &mut [$scalar]) {
                for (&x, dst) in input.iter().zip(output) {
                    *dst = self.hash(x);
                }
            }
        }

        #[doc = concat!("Full-width ", stringify!($name), " permutation.")]
        pub type $name = $masked<$width>;
    };
}

mixer!(MaskedTriple32, Triple32, u32, u32s, 32,
    (17, 0xed5a_d4bb), (11, 0xac4c_1b51), (15, 0x3184_8bab); 14);
mixer!(MaskedWeakTwoMul, WeakTwoMul, u32, u32s, 32,
    (16, 0x21f0_aaad), (15, 0xf35a_2d97); 15);
mixer!(MaskedMoremur, Moremur, u64, u64s, 64,
    (27, 0x3c79_ac49_2ba7_b653), (33, 0x1c69_b3f7_4ac4_ae35); 27);
mixer!(MaskedWeakXmx, WeakXmx, u64, u64s, 64,
    (27, 0x3c79_ac49_2ba7_b653); 33, 27);
