use fairway::bit_pack::{pack8, pack16, unpack8, unpack16};

// Exercise both the scalar route walker and the macro-generated native shifts.
// 3 and 11 include split fields, not just whole-row permutations.
#[test]
fn packed_words_match_the_layout_in_both_directions() {
    macro_rules! case {
        ($ty:ty, $bits:literal, $pack:ident, $unpack:ident) => {{
            let w = <$ty>::BITS as usize;
            for lanes in [1, 16, 32, 64] {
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
