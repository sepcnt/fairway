use fairytile::{const_bool, merge_rows, pack_routes, sort_columns, unroll};

#[test]
fn callbacks_and_literals() {
    let mut from_macro = Vec::new();
    let mut from_fn = Vec::new();
    macro_rules! emit {
        ($a:literal, $b:literal, $flip:expr) => {
            from_macro.push(($a, $b, $flip))
        };
    }
    merge_rows!(8, emit!);
    fairytile_schedule::merge_steps(8, |a, b, f| from_fn.push((a, b, f)));
    assert_eq!(from_macro, from_fn);

    let __fairytile_emit = 7;
    let mut seen = Vec::new();
    sort_columns!(1, |_, _| unreachable!());
    sort_columns!(2, |a, b| seen.push((a, b, __fairytile_emit)));
    assert_eq!(seen, [(0, 1, 7)]);
    let mut indices = Vec::new();
    macro_rules! push {
        ($i:literal) => {
            indices.push($i)
        };
    }
    unroll!(4, push!);
    assert_eq!(indices, [0, 1, 2, 3]);
    assert_eq!(
        fairytile::LaneXor::new(4, 1)
            .then(fairytile::LaneXor::new(4, 3))
            .distance(),
        2
    );
    let mut n = 0;
    let mut choose = || {
        n += 1;
        n == 1
    };
    let value = const_bool!(FLAG, choose(), { FLAG });
    assert!(value);
    assert_eq!(n, 1);
}

#[test]
fn narrow_layout_covers_each_bit_once() {
    for w in [8, 16] {
        for b in 1..=w {
            let mut raw = [0u32; 16];
            let mut packed = 0;
            for &fairytile::PackRoute {
                raw_row: r,
                packed_row: p,
                raw_bit: from,
                packed_bit: to,
                bits: n,
            } in pack_routes(w, b).unwrap()
            {
                let [r, p, from, to, n] = [r, p, from, to, n].map(usize::from);
                assert_eq!(p * w + to, packed);
                assert!(to + n <= w && from + n <= b && n != 0);
                let mask = ((1u32 << n) - 1) << from;
                assert_eq!(raw[r] & mask, 0);
                raw[r] |= mask;
                packed += n;
            }
            assert_eq!(packed, w * b);
            assert!(raw[..w].iter().all(|&row| row == (1u32 << b) - 1));
        }
    }
    // Pack8<3> puts the high bits of raw row 7 at the end of output row 0.
    let last = pack_routes(8, 3).unwrap()[2];
    assert_eq!(
        last,
        fairytile::PackRoute {
            raw_row: 7,
            packed_row: 0,
            raw_bit: 1,
            packed_bit: 6,
            bits: 2
        }
    );
    for (w, b) in [(8, 0), (8, 9), (16, 17), (32, 2)] {
        assert!(pack_routes(w, b).is_none());
    }
}
