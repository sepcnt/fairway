//! Pack32 and Pack64: fields can cross a word boundary.
use super::{
    Packing,
    word::{Word, block_pairs, load_row, store_row},
};
use crate::algo::CopyOutput;
use fairytile::VerticalBits;
use fearless_simd::prelude::*;
macro_rules! wide_api {
    ($ty:ty, $batch:ident, $pack:ident, $unpack:ident, $packs:ident, $unpacks:ident) => {
        /// Pack one wide block of BITS-bit fields.
        ///
        /// Source rows equal the word width; the destination receives BITS
        /// rows. Each row has `lanes` elements. Values (or wrapping unsigned
        /// deltas from the reference) must fit in BITS bits.
        pub fn $pack<const BITS: usize>(
            input: &[$ty],
            output: &mut [impl CopyOutput<$ty>],
            lanes: usize,
            packing: Packing<$ty>,
        ) -> Option<()> {
            $packs::<BITS>(input, output, lanes, 1, packing)
        }

        /// Unpack one wide block, preserving row and column order.
        pub fn $unpack<const BITS: usize>(
            input: &[$ty],
            output: &mut [impl CopyOutput<$ty>],
            lanes: usize,
            packing: Packing<$ty>,
        ) -> Option<()> {
            $unpacks::<BITS>(input, output, lanes, 1, packing)
        }

        /// Pack consecutive independent wide blocks in order.
        /// All blocks use the same packing mode and reference, if any.
        pub fn $packs<const BITS: usize>(
            input: &[$ty],
            output: &mut [impl CopyOutput<$ty>],
            lanes: usize,
            blocks: usize,
            packing: Packing<$ty>,
        ) -> Option<()> {
            $batch::<BITS, false>(input, output, lanes, blocks, packing)
        }

        /// Unpack consecutive independent wide blocks in order.
        /// All blocks use the same packing mode and reference, if any.
        pub fn $unpacks<const BITS: usize>(
            input: &[$ty],
            output: &mut [impl CopyOutput<$ty>],
            lanes: usize,
            blocks: usize,
            packing: Packing<$ty>,
        ) -> Option<()> {
            $batch::<BITS, true>(input, output, lanes, blocks, packing)
        }

        #[inline(always)]
        fn $batch<const BITS: usize, const INVERSE: bool>(
            input: &[$ty],
            output: &mut [impl CopyOutput<$ty>],
            lanes: usize,
            blocks: usize,
            packing: Packing<$ty>,
        ) -> Option<()> {
            let plan = (const { VerticalBits::new(<$ty>::WIDTH, BITS) })?;
            if blocks == 0 || lanes == 0 {
                return Some(());
            }
            if BITS == <$ty>::WIDTH && matches!(packing, Packing::Fixed) {
                let elements = lanes.checked_mul(BITS)?.checked_mul(blocks)?;
                return crate::algo::copy(input.get(..elements)?, output);
            }
            macro_rules! run {
                () => {
                    wide_scalar::<INVERSE, _, _>(input, output, lanes, blocks, packing, plan)
                };
                ($token:ident, $backend:ident, $row:ident) => {{
                    typed_kernel!(
                        $backend,
                        #[inline(always)]
                        fn run<const BITS: usize, const INVERSE: bool, const DELTA: bool>(
                            s: $backend,
                            input: &[$ty],
                            output: &mut [impl CopyOutput<$ty>],
                            blocks: usize,
                            reference: $ty,
                        ) -> Option<()> {
                            type Row = <$ty as Word>::$row<typed_kernel!(@type $backend)>;
                            for (a, b) in
                                block_pairs(input, output, Row::LEN, blocks, BITS, INVERSE)?
                            {
                                wide_rows::<BITS, INVERSE, DELTA, _, _, Row, _>(s, a, b, reference);
                            }
                            Some(())
                        }
                    );
                    match packing {
                        Packing::Fixed => {
                            run::<BITS, INVERSE, false>($token, input, output, blocks, 0)
                        }
                        Packing::FrameOfReference(value) => {
                            run::<BITS, INVERSE, true>($token, input, output, blocks, value)
                        }
                    }
                }};
            }
            dispatch_rows!($ty, lanes, run)
        }
    };
}

wide_api!(
    u32,
    blocks32,
    pack32,
    unpack32,
    pack32_blocks,
    unpack32_blocks
);
wide_api!(
    u64,
    blocks64,
    pack64,
    unpack64,
    pack64_blocks,
    unpack64_blocks
);

#[inline(always)]
fn wide_rows<
    const BITS: usize,
    const INVERSE: bool,
    const DELTA: bool,
    S: Simd,
    T: Word,
    V: SimdInt<S, Element = T>,
    O: CopyOutput<T>,
>(
    s: S,
    input: &[T],
    output: &mut [O],
    reference: T,
) {
    let load = |row| load_row::<S, V>(s, input, row);
    let mut store = |row, value| store_row::<S, V, O>(output, row, value);
    let reference = V::splat(s, reference);
    let mask = V::splat(s, T::ONES >> (T::WIDTH - BITS) as u32);
    let mut word = if INVERSE {
        load(0)
    } else {
        V::splat(s, T::default())
    };
    macro_rules! field {
        ($row:literal) => {
            if let Some(field) = const { VerticalBits::new(T::WIDTH, BITS).unwrap().field($row) } {
                if INVERSE {
                    let end = field.offset as usize + BITS;
                    let mut raw = word >> field.offset;
                    // A crossed word also supplies the beginning of the next field.
                    if end >= T::WIDTH && $row + 1 < T::WIDTH {
                        word = load(field.row + 1);
                    }
                    if field.crosses_word {
                        raw |= word << (T::WIDTH as u32 - field.offset);
                    }
                    let raw = if end == T::WIDTH { raw } else { raw & mask };
                    store($row, if DELTA { raw + reference } else { raw });
                } else {
                    let raw = load($row);
                    let raw = if DELTA { raw - reference } else { raw };
                    word |= raw << field.offset;
                    if field.offset as usize + BITS >= T::WIDTH {
                        store(field.row, word);
                        word = if field.crosses_word {
                            raw >> (T::WIDTH as u32 - field.offset)
                        } else {
                            V::splat(s, T::default())
                        };
                    }
                }
            }
        };
    }
    fairytile::unroll!(64, field!);
    let _ = word;
}

// The runtime fallback already has a complete vertical layout. Share its
// block loop across field widths and let native dispatch retain its literals.
#[inline(never)]
fn wide_scalar<const INVERSE: bool, T: Word, O: CopyOutput<T>>(
    input: &[T],
    output: &mut [O],
    lanes: usize,
    blocks: usize,
    packing: Packing<T>,
    plan: VerticalBits,
) -> Option<()> {
    let bits = plan.field_bits();
    let reference = match packing {
        Packing::Fixed => T::default(),
        Packing::FrameOfReference(value) => value,
    };
    let mask = T::ONES >> (T::WIDTH - bits) as u32;
    for (a, b) in block_pairs(input, output, lanes, blocks, bits, INVERSE)? {
        if INVERSE {
            unpack_scalar(a, b, lanes, reference, mask, plan);
        } else {
            pack_scalar(a, b, lanes, reference, plan);
        }
    }
    Some(())
}

fn pack_scalar<T: Word>(
    input: &[T],
    output: &mut [impl CopyOutput<T>],
    lanes: usize,
    reference: T,
    plan: VerticalBits,
) {
    let bits = plan.field_bits();
    for lane in 0..lanes {
        let mut word = T::default();
        for row in 0..T::WIDTH {
            let field = plan.field(row).unwrap();
            let raw = input[row * lanes + lane].wrapping_sub(reference);
            word |= raw << field.offset;
            if field.offset as usize + bits >= T::WIDTH {
                output[field.row * lanes + lane].store(word);
                word = if field.crosses_word {
                    raw >> (T::WIDTH as u32 - field.offset)
                } else {
                    T::default()
                };
            }
        }
    }
}

#[inline]
fn unpack_scalar<T: Word>(
    input: &[T],
    output: &mut [impl CopyOutput<T>],
    lanes: usize,
    reference: T,
    mask: T,
    plan: VerticalBits,
) {
    for row in 0..T::WIDTH {
        let field = plan.field(row).unwrap();
        let packed = field.row * lanes;
        for lane in 0..lanes {
            let mut raw = input[packed + lane] >> field.offset;
            if field.crosses_word {
                raw |= input[packed + lanes + lane] << (T::WIDTH as u32 - field.offset);
            }
            output[row * lanes + lane].store((raw & mask).wrapping_add(reference));
        }
    }
}
