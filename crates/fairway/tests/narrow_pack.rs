use fairway::bit_pack::{pack8, pack16, unpack8, unpack16};

// Exercise both the scalar route walker and the macro-generated native shifts.
// 3 and 11 include split fields, not just whole-row permutations.
#[test]
fn packed_words_match_the_layout_in_both_directions() {
    macro_rules! case {
        ($ty:ty, $bits:literal, $pack:ident, $unpack:ident) => {{
            let w = <$ty>::BITS as usize;
            for lanes in [1, 8, 16, 32, 64] {
                let raw: Vec<_> = (0..w * lanes)
                    .map(|i| ((i * 301 + i / lanes * 13) & ((1 << $bits) - 1)) as $ty)
                    .collect();
                let mut expected = vec![0 as $ty; lanes * $bits];
                for &run in fairytile::pack_routes(w, $bits).unwrap() {
                    let fairytile::PackRoute {
                        raw_row: r,
                        packed_row: p,
                        raw_bit: from,
                        packed_bit: to,
                        bits: n,
                    } = run;
                    let (r, p) = (usize::from(r), usize::from(p));
                    for lane in 0..lanes {
                        expected[p * lanes + lane] |=
                            ((raw[r * lanes + lane] >> from) & ((1 << n) - 1)) << to;
                    }
                }
                let mut packed = vec![0 as $ty; expected.len()];
                $pack::<$bits>(&raw, &mut packed, lanes).unwrap();
                assert_eq!(packed, expected);
                let mut out = vec![0 as $ty; raw.len()];
                $unpack::<$bits>(&expected, &mut out, lanes).unwrap();
                assert_eq!(out, raw);
            }
        }};
    }
    case!(u8, 3, pack8, unpack8);
    case!(u16, 11, pack16, unpack16);
}

#[test]
fn batches_validate_both_extents_before_writing() {
    use fairway::bit_pack::{pack16_blocks_fitting, unpack16_blocks};

    for lanes in [1, 7, 8, 16, 32] {
        let input: Vec<_> = (0..3 * 16 * lanes)
            .map(|i| (i * 73 % 2048) as u16)
            .collect();
        let mut packed = vec![0xffff; 3 * 11 * lanes];
        let short = packed.len() - 1;
        assert_eq!(
            pack16_blocks_fitting::<11>(&input, &mut packed[..short], lanes, 3),
            None
        );
        assert!(packed.iter().all(|&x| x == 0xffff));
        pack16_blocks_fitting::<11>(&input, &mut packed, lanes, 3).unwrap();
        let mut out = vec![0xffff; input.len()];
        assert_eq!(
            unpack16_blocks::<11>(&packed[..short], &mut out, lanes, 3),
            None
        );
        assert!(out.iter().all(|&x| x == 0xffff));
        unpack16_blocks::<11>(&packed, &mut out, lanes, 3).unwrap();
        assert_eq!(out, input);

        // A full-width packet is just a copy, even for a non-native stride.
        out.fill(0xffff);
        pack16_blocks_fitting::<16>(&input, &mut out, lanes, 3).unwrap();
        assert_eq!(out, input);
    }
    let mut empty = [0u16; 0];
    assert_eq!(
        pack16_blocks_fitting::<11>(&[], &mut empty, usize::MAX, 0),
        Some(())
    );
    assert_eq!(
        pack16_blocks_fitting::<11>(&[], &mut empty, usize::MAX, 2),
        None
    );
    assert_eq!(unpack16_blocks::<11>(&[], &mut empty, 8, usize::MAX), None);
}
