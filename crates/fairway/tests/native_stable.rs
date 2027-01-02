use fairway::{
    prelude::*,
    random::Xoshiro,
    sort::{K32V32, K64V64, Key},
};

fn stable<T: Key>(mut v: Vec<T>, order: Order) -> Vec<T> {
    match order {
        Order::Ascending => v.simd_sort(),
        Order::Descending => v.simd_sort_in(order),
    }
    v
}

#[test]
fn float_ties_preserve_every_bit_in_both_directions() {
    let mut rng = Xoshiro::new(2359);
    macro_rules! check {
        ($t:ty,$bits:ty,$sign:expr,$nan:expr) => {{
            for n in [
                0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 33, 127, 128, 129, 777, 16385,
            ] {
                let v: Vec<_> = (0..n)
                    .map(|i| {
                        let bits: $bits = rng.next_u64() as $bits;
                        <$t>::from_bits(match i % 9 {
                            0 => 0,
                            1 | 6 => $sign,
                            2 | 4 => bits | $nan,
                            3 => $nan,
                            _ => bits,
                        })
                    })
                    .collect();
                for order in [Order::Ascending, Order::Descending] {
                    let mut reference = v.clone();
                    reference.sort_by(|&a, &b| match a.partial_cmp(&b) {
                        Some(ord) if order == Order::Descending => ord.reverse(),
                        Some(ord) => ord,
                        None => a.is_nan().cmp(&b.is_nan()),
                    });
                    let result = stable(v.clone(), order);
                    assert!(
                        result
                            .iter()
                            .zip(&reference)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{} {order:?} n={n}",
                        stringify!($t)
                    );
                }
            }
        }};
    }
    check!(f32, u32, 1 << 31, 0x7f80_0001);
    check!(f64, u64, 1 << 63, 0x7ff0_0000_0000_0001);
    #[cfg(feature = "half")]
    check!(fairway::sort::f16, u16, 1 << 15, 0x7c01);
}

#[test]
fn associated_values_keep_their_original_order() {
    macro_rules! check {
        ($t:ident,$lane:ty) => {{
            for (n, mask) in [
                (0, 0),
                (1, 0),
                (256, 0x00ff_ffff),
                (256, 255),
                (257, 255),
                (257, 511),
                (257, 0x00ff_ffff),
                (16385, 0),
                (16385, 0xff),
                (16385, 0xffff),
                (16385, 0x1ffff),
                (16385, 0x3ffff),
                (16385, 0x0001_ffff_ffff_ffffu64 as $lane),
                (16385, 0x0003_ffff_ffff_ffffu64 as $lane),
                (16385, <$lane>::MAX),
            ] {
                let v: Vec<_> = (0..n as $lane)
                    .map(|i| $t {
                        value: i,
                        key: ((i % 1281) as u64).wrapping_mul(0x573e_4930_cefe_db81) as $lane
                            | !mask,
                    })
                    .collect();
                let mut expected = v.clone();
                expected.sort_by_key(|x| x.key);
                assert_eq!(stable(v.clone(), Order::Ascending), expected);
                expected.sort_by_key(|x| core::cmp::Reverse(x.key));
                assert_eq!(stable(v, Order::Descending), expected);
            }
        }};
    }
    check!(K32V32, u32);
    check!(K64V64, u64);
}

#[test]
fn integer_order_agrees_with_sort_at_network_boundaries() {
    let mut rng = Xoshiro::new(8321);
    for n in (0..=135).chain([255, 256, 257, 16385]) {
        for _ in 0..6 {
            let mut v: Vec<_> = (0..n).map(|_| rng.next_u64() as i32).collect();
            if n >= 2 {
                v[0] = i32::MAX;
                v[n - 1] = i32::MIN;
            }
            let mut want = v.clone();
            want.sort();
            assert_eq!(stable(v.clone(), Order::Ascending), want);
            want.reverse();
            assert_eq!(stable(v, Order::Descending), want);
        }
    }
    let mut ix = [usize::MAX, 3, 1, usize::MAX, 0];
    ix.simd_sort();
    assert_eq!(ix, [0, 1, 3, usize::MAX, usize::MAX]);
}

#[test]
fn pairs_move_float_bits_without_changing_them() {
    let values = [
        -0.0f32,
        0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1.0,
        1.0,
        f32::from_bits(0x7f80_1234),
        f32::from_bits(0xffc0_abcd),
    ];
    for a in values {
        for b in values {
            for order in [Order::Ascending, Order::Descending] {
                let mut pair = [a, b];
                pair.simd_sort_unstable_in(order);
                let [x, y] = pair;
                assert!(
                    y.is_nan()
                        || if order == Order::Ascending {
                            x <= y
                        } else {
                            x >= y
                        }
                );
                let bits = pair.map(f32::to_bits);
                assert!(bits == [a, b].map(f32::to_bits) || bits == [b, a].map(f32::to_bits));
            }
        }
    }
}
