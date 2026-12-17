//! Pack8 and Pack16: literal routes for the Highway wire formats.
use super::word::{Word, load_row, store_row};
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
        byte_spill(($src:literal, $right:literal) $(, ($srcs:literal, $rights:literal))*)) => {{
        // Only the top bit in each byte is live before shifting. The
        // routed bits are disjoint, so halfword addition cannot carry.
        let acc = (($load($src) & 0x80u8).bitcast::<<$s as Simd>::u16s>() >> $right as u32)
            $(+ (($load($srcs) & 0x80u8).bitcast::<<$s as Simd>::u16s>() >> $rights as u32))*;
        $store($dst, acc.bitcast());
    }};
    (($load:ident, $store:ident, $s:ident, $piece:ident, $bits:ident, $fitting:ident); $dst:literal;
        high_bits($top:literal, $tree:tt)) => {
        $store($dst, join_high_bits!(($load, $top); $tree));
    };
    (($load:ident, $store:ident, $s:ident, $piece:ident, $bits:ident, $fitting:ident); $dst:literal;
        ($src:literal, $r:literal, $l:literal, $mask:literal), $(
            ($srcs:literal, $rs:literal, $ls:literal, $masks:literal),
        )*) => {
        $store($dst, $piece::<$s, $r, $l, $mask, $bits, $fitting>($load($src))
            $(| $piece::<$s, $rs, $ls, $masks, $bits, $fitting>($load($srcs)))*);
    };
}

macro_rules! narrow {
    ($ty:ty, $word:tt, $vector:ident, $piece:ident, $pack:ident, $unpack:ident, $packs:ident, $unpacks:ident, $fit:ident) => {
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
            narrow_blocks::<$ty, BITS, false, false, _>(input, output, lanes, blocks)
        }

        /// Unpack consecutive independent narrow blocks, preserving their order.
        pub fn $unpacks<const BITS: usize>(
            input: &[$ty],
            output: &mut [impl CopyOutput<$ty>],
            lanes: usize,
            blocks: usize,
        ) -> Option<()> {
            narrow_blocks::<$ty, BITS, true, false, _>(input, output, lanes, blocks)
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
            narrow_blocks::<$ty, BITS, false, true, _>(input, output, lanes, blocks)
        }

        impl NarrowWord for $ty {
            type Vector<S: Simd> = S::$vector;

            #[inline(always)]
            fn lower<
                S: Simd,
                O: CopyOutput<Self>,
                const BITS: usize,
                const INVERSE: bool,
                const FITTING: bool,
            >(
                s: S,
                input: &[Self],
                output: &mut [O],
            ) {
                type Vector<S> = <S as Simd>::$vector;
                if INVERSE && $word == 16 && BITS == 14 {
                    // Each seven-row group carries seven low 14-bit fields
                    // plus all the two-bit pieces of its spill field.
                    let mask = 0x3fffu16 as $ty;
                    macro_rules! decode_group {
                        ($start:literal, $spill:literal) => {{
                            macro_rules! decode {
                                ($row:literal) => {{
                                    let packet = load_row::<S, Vector<S>>(s, input, $start + $row);
                                    store_row::<S, Vector<S>, O>(
                                        output,
                                        $start + $row,
                                        packet & mask,
                                    );
                                    packet >> 14u32
                                }};
                            }
                            let low = (decode!(0) | (decode!(1) << 2u32))
                                | ((decode!(2) | (decode!(3) << 2u32)) << 4u32);
                            let high = (decode!(4) | (decode!(5) << 2u32)) | (decode!(6) << 4u32);
                            store_row::<S, Vector<S>, O>(output, $spill, low | (high << 8u32));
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
                let rows: [Vector<S>; 8] = core::array::from_fn(|i| {
                    if start + i < live_rows {
                        load_row::<S, Vector<S>>(s, input, start + i)
                    } else {
                        <Vector<S>>::splat(s, 0)
                    }
                });
                let load = |row: usize| {
                    if row < start {
                        load_row::<S, Vector<S>>(s, input, row)
                    } else {
                        rows[row - start]
                    }
                };
                let mut store = |row, value| store_row::<S, Vector<S>, O>(output, row, value);
                fairytile::pack_routes!(
                    $word,
                    BITS,
                    INVERSE,
                    write_row,
                    (load, store, S, $piece, BITS, FITTING),
                    gather_high_bits
                );
            }
        }
    };
}
narrow!(
    u8,
    8,
    u8s,
    byte_piece,
    pack8,
    unpack8,
    pack8_blocks,
    unpack8_blocks,
    pack8_blocks_fitting
);
narrow!(
    u16,
    16,
    u16s,
    half_piece,
    pack16,
    unpack16,
    pack16_blocks,
    unpack16_blocks,
    pack16_blocks_fitting
);

trait NarrowWord: Word + SimdIntElement {
    type Vector<S: Simd>: SimdInt<S, Element = Self>;

    fn lower<
        S: Simd,
        O: CopyOutput<Self>,
        const BITS: usize,
        const INVERSE: bool,
        const FITTING: bool,
    >(
        s: S,
        input: &[Self],
        output: &mut [O],
    );
}

fn narrow_blocks<
    T: NarrowWord,
    const BITS: usize,
    const INVERSE: bool,
    const FITTING: bool,
    O: CopyOutput<T>,
>(
    input: &[T],
    output: &mut [O],
    lanes: usize,
    blocks: usize,
) -> Option<()> {
    let routes = (const { fairytile::pack_routes(T::WIDTH, BITS) })?;
    if blocks == 0 || lanes == 0 {
        return Some(());
    }
    let (read, write) = if INVERSE {
        (BITS, T::WIDTH)
    } else {
        (T::WIDTH, BITS)
    };
    // Validate both sides against the same batch of lanes.
    let lanes_in_batch = lanes.checked_mul(blocks)?;
    let input = input.get(..read.checked_mul(lanes_in_batch)?)?;
    let output = output.get_mut(..write.checked_mul(lanes_in_batch)?)?;
    if T::WIDTH == 8 && BITS == 8 {
        // The full-byte layout leaves every row unchanged. Wider rows
        // keep their native SIMD copy schedule.
        O::store_slice(output, input);
        return Some(());
    }
    let scalar = |output: &mut [O]| {
        // At least one block was validated above, so its stride fits.
        narrow_scalar::<T, INVERSE>(input, output, (read * lanes, write * lanes), lanes, routes);
        Some(())
    };
    fairytile::select_simd!(
        s,
        simd => {
            if lanes == narrow_lanes(s, input) {
                narrow_native::<_, T, BITS, INVERSE, FITTING, O>(s, input, output);
                Some(())
            } else {
                scalar(output)
            }
        },
        scalar => scalar(output),
    )
}

#[inline(always)]
fn narrow_native<
    S: Simd,
    T: NarrowWord,
    const BITS: usize,
    const INVERSE: bool,
    const FITTING: bool,
    O: CopyOutput<T>,
>(
    s: S,
    input: &[T],
    output: &mut [O],
) {
    s.vectorize(
        #[inline(always)]
        || {
            let (read, write) = const {
                let width = T::Vector::<S>::LEN;
                let raw = T::WIDTH * width;
                let packed = BITS * width;
                if INVERSE {
                    (packed, raw)
                } else {
                    (raw, packed)
                }
            };
            for (a, b) in input.chunks_exact(read).zip(output.chunks_exact_mut(write)) {
                T::lower::<_, _, BITS, INVERSE, FITTING>(s, a, b);
            }
        },
    )
}

#[inline(always)]
fn narrow_lanes<S: Simd, T: NarrowWord>(_: S, _: &[T]) -> usize {
    T::Vector::<S>::LEN
}

#[inline(always)]
fn byte_piece<
    S: Simd,
    const R: usize,
    const L: usize,
    const MASK: usize,
    const BITS: usize,
    const FITTING: bool,
>(
    row: S::u8s,
) -> S::u8s {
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
        return (source.bitcast::<S::u16s>() << L as u32).bitcast();
    }
    // A right halfword shift can borrow bits above the byte's reachable
    // positions. Intersect those positions with the route mask.
    let reachable = (u8::MAX as usize) >> R;
    let shifted = row.bitcast::<S::u16s>() >> R as u32;
    shifted.bitcast::<S::u8s>() & (MASK & reachable) as u8
}

#[inline(always)]
fn half_piece<
    S: Simd,
    const R: usize,
    const L: usize,
    const MASK: usize,
    const BITS: usize,
    const FITTING: bool,
>(
    row: S::u16s,
) -> S::u16s {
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
    (read, write): (usize, usize),
    lanes: usize,
    routes: &[fairytile::PackRoute],
) {
    let target_rows = write / lanes;
    // Narrow layouts have at most 16 rows, including when unpacking.
    let mut words = [T::default(); 16];
    let words = &mut words[..target_rows];
    for (input, output) in input.chunks_exact(read).zip(output.chunks_exact_mut(write)) {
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
                *dst = *dst | (piece << u32::from(up));
            }
            for (row, &word) in words.iter().enumerate() {
                output[row * lanes + lane].store(word);
            }
        }
    }
}
