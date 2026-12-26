use fairway::bit_pack::{Packing, pack32_blocks, pack64_blocks, unpack32_blocks, unpack64_blocks};

#[test]
fn crossed_fields_follow_the_row_width_and_wrapping_reference() {
    macro_rules! case {
        ($ty:ty, $bits:literal, $pack:ident, $unpack:ident) => {{
            let width = <$ty>::BITS as usize;
            let size = size_of::<$ty>();
            let mask = ((1u128 << $bits) - 1) as $ty;
            let base = <$ty>::MAX - 37;
            for lanes in [1, 3, 16 / size, 32 / size, 64 / size] {
                let mut values = vec![0 as $ty; 3 * width * lanes];
                let mut expected = vec![0 as $ty; 3 * $bits * lanes];
                for (i, field) in values.iter_mut().enumerate() {
                    // Build the vertical bitstream one bit at a time, including
                    // crossings and the high bits of 64-bit rows.
                    *field = (i as $ty).wrapping_mul(0x9e3779b9) & mask;
                    for bit in 0..$bits {
                        let pos = (i / lanes) * $bits + bit;
                        expected[pos / width * lanes + i % lanes] |=
                            ((*field >> bit) & 1) << (pos % width);
                    }
                }
                for (reference, mode) in
                    [(0, Packing::Fixed), (base, Packing::FrameOfReference(base))]
                {
                    let input: Vec<_> = values.iter().map(|x| x.wrapping_add(reference)).collect();
                    let mut coded = vec![0; expected.len() + 1];
                    $pack::<$bits>(&input, &mut coded[1..], lanes, 3, mode).unwrap();
                    assert_eq!(&coded[1..], expected);
                    let mut output = vec![0; input.len() + 1];
                    $unpack::<$bits>(&coded[1..], &mut output[1..], lanes, 3, mode).unwrap();
                    assert_eq!(&output[1..], input);
                }
            }
        }};
    }
    case!(u32, 11, pack32_blocks, unpack32_blocks);
    case!(u64, 41, pack64_blocks, unpack64_blocks);
}
