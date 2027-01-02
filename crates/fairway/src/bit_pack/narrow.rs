//! Pack8 and Pack16: literal routes for the Highway wire formats.
use super::word::{Word, block_pairs, load_row, store_row};
use crate::algo::CopyOutput;
use fearless_simd::prelude::*;
macro_rules! join_high_bits {
    (($load:ident, $top:literal); ($src:literal)) => {
        $load($src) >> $top as u32
    };
    (($load:ident, $top:literal); ($width:literal, $lo:tt, $hi:tt)) => {
        join_high_bits!(($load, $top); $lo)
            | (join_high_bits!(($load, $top); $hi) << $width as u32)
    };
}

macro_rules! write_row {
    (($load:ident, $store:ident, $s:ident, $piece:ident, $bits:ident, $fitting:ident); $dst:literal;
        high_bits($top:literal, $tree:tt)) => {
        $store($dst, join_high_bits!(($load, $top); $tree));
    };
    (($load:ident, $store:ident, $s:ident, $piece:ident, $bits:ident, $fitting:ident); $dst:literal;
        ($src:literal, $r:literal, $l:literal, $mask:literal), $(
            ($srcs:literal, $rs:literal, $ls:literal, $masks:literal),
        )*) => {
        $store($dst, $piece::<$s, _, $r, $l, $mask, $bits, $fitting>($load($src))
            $(| $piece::<$s, _, $rs, $ls, $masks, $bits, $fitting>($load($srcs)))*);
    };
}

macro_rules! narrow {
    ($ty:ty, $word:tt, $piece:ident, $batch:ident, $pack:ident, $unpack:ident, $packs:ident, $unpacks:ident, $fit:ident) => {
        /// Pack one narrow block in the pinned Highway layout.
        pub fn $pack<const BITS: usize>(
            input: &[$ty],
            output: &mut [impl CopyOutput<$ty>],
            lanes: usize,
        ) -> Option<()> {
            $packs::<BITS>(input, output, lanes, 1)
        }

        /// Unpack one narrow block in the pinned Highway layout.
        pub fn $unpack<const BITS: usize>(
            input: &[$ty],
            output: &mut [impl CopyOutput<$ty>],
            lanes: usize,
        ) -> Option<()> {
            $unpacks::<BITS>(input, output, lanes, 1)
        }

        /// Pack consecutive independent narrow blocks, preserving their order.
        pub fn $packs<const BITS: usize>(
            input: &[$ty],
            output: &mut [impl CopyOutput<$ty>],
            lanes: usize,
            blocks: usize,
        ) -> Option<()> {
            $batch::<BITS, false, false, _>(input, output, lanes, blocks)
        }

        /// Unpack consecutive independent narrow blocks, preserving their order.
        pub fn $unpacks<const BITS: usize>(
            input: &[$ty],
            output: &mut [impl CopyOutput<$ty>],
            lanes: usize,
            blocks: usize,
        ) -> Option<()> {
            $batch::<BITS, true, false, _>(input, output, lanes, blocks)
        }

        /// Pack consecutive blocks when every input value fits in BITS bits.
        ///
        /// Values exceeding this range are not necessarily truncated and may
        /// affect other fields. The block dimensions are still validated.
        pub fn $fit<const BITS: usize>(
            input: &[$ty],
            output: &mut [impl CopyOutput<$ty>],
            lanes: usize,
            blocks: usize,
        ) -> Option<()> {
            $batch::<BITS, false, true, _>(input, output, lanes, blocks)
        }

        #[inline(always)]
        fn $batch<
            const BITS: usize,
            const INVERSE: bool,
            const FITTING: bool,
            O: CopyOutput<$ty>,
        >(
            input: &[$ty],
            output: &mut [O],
            lanes: usize,
            blocks: usize,
        ) -> Option<()> {
            #[inline(always)]
            fn lower<
                S: Simd,
                V: SimdIntWiden<S, Element = $ty, Widened: SimdInt<S, ByteVector = V::ByteVector>>,
                O: CopyOutput<$ty>,
                const BITS: usize,
                const INVERSE: bool,
                const FITTING: bool,
            >(
                s: S,
                input: &[$ty],
                output: &mut [O],
            ) {
                if INVERSE && $word == 16 && BITS == 14 {
                    // Each seven-row group carries seven low 14-bit fields
                    // plus all the two-bit pieces of its spill field.
                    let mask = 0x3fffu16 as $ty;
                    macro_rules! decode_group {
                        ($start:literal, $spill:literal) => {{
                            macro_rules! decode {
                                ($row:literal) => {{
                                    let packet = load_row::<S, V>(s, input, $start + $row);
                                    store_row::<S, V, O>(output, $start + $row, packet & mask);
                                    packet >> 14u32
                                }};
                            }
                            let low = (decode!(0) | (decode!(1) << 2u32))
                                | ((decode!(2) | (decode!(3) << 2u32)) << 4u32);
                            let high = (decode!(4) | (decode!(5) << 2u32)) | (decode!(6) << 4u32);
                            store_row::<S, V, O>(output, $spill, low | (high << 8u32));
                        }};
                    }
                    decode_group!(0, 14);
                    decode_group!(7, 15);
                    return;
                }
                // Spill fields come from the end of the raw block. Keep the
                // trailing rows available for reuse without reserving a whole
                // 16-vector register file; earlier rows stream from the input.
                let live_rows = if INVERSE { BITS } else { $word };
                let start = live_rows.saturating_sub(8);
                let rows: [V; 8] = core::array::from_fn(|i| {
                    if start + i < live_rows {
                        load_row::<S, V>(s, input, start + i)
                    } else {
                        V::splat(s, 0)
                    }
                });
                let load = |row: usize| {
                    if row < start {
                        load_row::<S, V>(s, input, row)
                    } else {
                        rows[row - start]
                    }
                };
                let mut store = |row, value| store_row::<S, V, O>(output, row, value);
                fairytile::pack_routes!(
                    $word,
                    BITS,
                    INVERSE,
                    write_row,
                    (load, store, S, $piece, BITS, FITTING),
                    gather_high_bits
                );
            }

            let routes = (const { fairytile::pack_routes($word, BITS) })?;
            if blocks == 0 || lanes == 0 {
                return Some(());
            }
            if $word == 8 && BITS == 8 {
                let elements = lanes.checked_mul($word)?.checked_mul(blocks)?;
                return crate::algo::copy(input.get(..elements)?, output);
            }
            macro_rules! run {
                () => {
                    narrow_scalar::<$ty, INVERSE>(input, output, lanes, blocks, BITS, routes)
                };
                ($token:ident, $backend:ident, $row:ident) => {{
                    typed_kernel!(
                        $backend,
                        #[inline(always)]
                        fn run<const BITS: usize, const INVERSE: bool, const FITTING: bool>(
                            s: $backend,
                            input: &[$ty],
                            output: &mut [impl CopyOutput<$ty>],
                            blocks: usize,
                        ) -> Option<()> {
                            type Row = <$ty as Word>::$row<typed_kernel!(@type $backend)>;
                            let lanes = Row::LEN;
                            for (a, b) in block_pairs(input, output, lanes, blocks, BITS, INVERSE)?
                            {
                                lower::<_, Row, _, BITS, INVERSE, FITTING>(s, a, b);
                            }
                            Some(())
                        }
                    );
                    run::<BITS, INVERSE, FITTING>($token, input, output, blocks)
                }};
            }
            dispatch_rows!($ty, lanes, run)
        }
    };
}
narrow!(
    u8,
    8,
    byte_piece,
    byte_blocks,
    pack8,
    unpack8,
    pack8_blocks,
    unpack8_blocks,
    pack8_blocks_fitting
);
narrow!(
    u16,
    16,
    half_piece,
    half_blocks,
    pack16,
    unpack16,
    pack16_blocks,
    unpack16_blocks,
    pack16_blocks_fitting
);

#[inline(always)]
fn byte_piece<
    S: Simd,
    V: SimdIntWiden<S, Element = u8, Widened: SimdInt<S, ByteVector = V::ByteVector>>,
    const R: usize,
    const L: usize,
    const MASK: usize,
    const BITS: usize,
    const FITTING: bool,
>(
    row: V,
) -> V {
    if R == 0 {
        // A left route needs a mask unless it consumes all live input bits.
        // Applying it at the source also prevents cross-byte carry.
        let keep = MASK >> L;
        let source = if FITTING && (1usize.wrapping_shl(BITS as u32) - 1) & !keep == 0 {
            row
        } else {
            row & keep as u8
        };
        if L == 0 {
            return source;
        }
        return (source.bitcast::<V::Widened>() << L as u32).bitcast();
    }
    // A right halfword shift can borrow bits above the byte's reachable
    // positions. Intersect those positions with the route mask.
    let reachable = (u8::MAX as usize) >> R;
    let shifted = row.bitcast::<V::Widened>() >> R as u32;
    shifted.bitcast::<V>() & (MASK & reachable) as u8
}

#[inline(always)]
fn half_piece<
    S: Simd,
    V: SimdInt<S, Element = u16>,
    const R: usize,
    const L: usize,
    const MASK: usize,
    const BITS: usize,
    const FITTING: bool,
>(
    row: V,
) -> V {
    let row = if R != 0 {
        row >> R as u32
    } else if L != 0 {
        row << L as u32
    } else {
        row
    };
    // Halfword shifts cannot carry between lanes. If the route already
    // accepts every remaining input bit, its explicit mask is redundant.
    let live = 1usize.wrapping_shl(BITS as u32) - 1;
    let reachable = if R != 0 {
        live >> R
    } else {
        (live << L) & 0xffff
    };
    if FITTING && reachable & !MASK == 0 {
        row
    } else {
        row & MASK as u16
    }
}

// The format route already carries the width-dependent bit placement.
// Keep one scalar block loop per word and direction, not per field width.
#[inline(never)]
fn narrow_scalar<T: Word, const INVERSE: bool>(
    input: &[T],
    output: &mut [impl CopyOutput<T>],
    lanes: usize,
    blocks: usize,
    bits: usize,
    routes: &[fairytile::PackRoute],
) -> Option<()> {
    let target_rows = if INVERSE { T::WIDTH } else { bits };
    // Narrow layouts have at most 16 rows, including when unpacking.
    let mut words = [T::default(); 16];
    let words = &mut words[..target_rows];
    for (input, output) in block_pairs(input, output, lanes, blocks, bits, INVERSE)? {
        for lane in 0..lanes {
            words.fill(T::default());
            for &fairytile::PackRoute {
                raw_row,
                packed_row,
                raw_bit: raw_shift,
                packed_bit: packed_shift,
                bits: len,
            } in routes
            {
                let (src, dst, down, up) = if INVERSE {
                    (packed_row, raw_row, packed_shift, raw_shift)
                } else {
                    (raw_row, packed_row, raw_shift, packed_shift)
                };
                let mask = T::ONES >> (T::WIDTH as u32 - u32::from(len));
                let piece = (input[usize::from(src) * lanes + lane] >> u32::from(down)) & mask;
                let dst = &mut words[usize::from(dst)];
                *dst |= piece << u32::from(up);
            }
            for (row, &word) in words.iter().enumerate() {
                output[row * lanes + lane].store(word);
            }
        }
    }
    Some(())
}
