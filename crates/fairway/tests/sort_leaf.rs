use fairway::sort::{Order, partial_sort_unstable_in, select_nth_unstable_in, sort_unstable_in};

#[test]
fn u32_leaf_sorts_all_binary_patterns_and_lengths() {
    for n in 0..=8 {
        for pattern in 0..1u32 << n {
            let input: [u32; 8] =
                core::array::from_fn(|i| if pattern & (1 << i) != 0 { u32::MAX } else { 0 });
            let mut expected = input;
            expected[..n].sort_unstable();
            let mut actual = input;
            sort_unstable_in(&mut actual[..n], Order::Ascending);
            assert_eq!(actual, expected);
            expected[..n].reverse();
            actual = input;
            sort_unstable_in(&mut actual[..n], Order::Descending);
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn halfword_direct_sort_handles_unsigned_edges_and_partial_blocks() {
    let edges = [0, 1, 0x7fff, 0x8000, 0x8001, u16::MAX];
    for n in [
        0, 1, 3, 15, 16, 17, 31, 32, 63, 127, 128, 255, 256, 257, 383, 511, 513, 4099,
    ] {
        for shape in 0..6 {
            let mut input = vec![0x5555; n + 2];
            for (i, key) in input[1..=n].iter_mut().enumerate() {
                *key = match shape {
                    0 => edges[(i * 17 + i / 7) % edges.len()],
                    1 => (i as u16).wrapping_mul(40503),
                    2 if i % 13 == 0 => 0,
                    2 => u16::MAX,
                    3 => i as u16,
                    4 => u16::MAX - i as u16,
                    _ => 0x8000,
                };
            }
            for order in [Order::Ascending, Order::Descending] {
                let mut want = input.clone();
                want[1..=n].sort_unstable();
                if order == Order::Descending {
                    want[1..=n].reverse();
                }
                let mut got = input.clone();
                sort_unstable_in(&mut got[1..=n], order);
                assert_eq!(got, want, "n={n}, shape={shape}, {order:?}");
            }
        }
    }
}

#[test]
fn signed_word_networks_preserve_both_orders() {
    for n in (1..=65).chain([127, 128, 129, 256, 1093]) {
        let keys: Vec<i32> = (0..n).map(|i| (i * 17 % 31) - 15).collect();
        for order in [Order::Ascending, Order::Descending] {
            let mut expected = keys.clone();
            expected.sort_unstable();
            if order == Order::Descending {
                expected.reverse();
            }
            let mut actual = keys.clone();
            sort_unstable_in(&mut actual, order);
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn i64_register_rows_sort_and_select_extrema() {
    let keys = [i64::MAX, -1, i64::MIN, 0, 19, -1, 37, i64::MAX];
    for len in [4, 8] {
        for order in [Order::Ascending, Order::Descending] {
            let mut expected = keys[..len].to_vec();
            expected.sort_unstable();
            if order == Order::Descending {
                expected.reverse();
            }
            let mut actual = keys;
            sort_unstable_in(&mut actual[..len], order);
            assert_eq!(actual[..len], expected);
            let mut actual = keys;
            assert_eq!(
                *select_nth_unstable_in(&mut actual[..len], 2, order).1,
                expected[2]
            );
        }
    }
}

#[test]
fn unsigned_qword_order_crosses_the_sign_bit() {
    let sign = 1 << 63;
    let edges = [0, 1, sign - 1, sign, sign + 1, u64::MAX];
    for n in [3, 16, 17, 63, 64, 65, 127, 128, 129, 2049] {
        let input: Vec<_> = (0..n)
            .map(|i| edges[(i * 17 + i / 7) % edges.len()])
            .collect();
        for order in [Order::Ascending, Order::Descending] {
            let mut expected = input.clone();
            expected.sort_unstable();
            if order == Order::Descending {
                expected.reverse();
            }
            let mut keys = input.clone();
            sort_unstable_in(&mut keys, order);
            assert_eq!(keys, expected);
            let precedes = |a: u64, b: u64| match order {
                Order::Ascending => a <= b,
                Order::Descending => a >= b,
            };
            for k in [0, n / 2, n - 1] {
                keys.copy_from_slice(&input);
                assert_eq!(*select_nth_unstable_in(&mut keys, k, order).1, expected[k]);
                assert!(keys[..k].iter().all(|&x| precedes(x, keys[k])));
                assert!(keys[k..].iter().all(|&x| precedes(keys[k], x)));
            }
            keys.copy_from_slice(&input);
            partial_sort_unstable_in(&mut keys, n / 3, order);
            assert_eq!(&keys[..n / 3], &expected[..n / 3]);
        }
    }
}

#[test]
fn shared_high_word_sort_restores_overlapping_tails_and_late_mismatches() {
    for n in (17..=40).chain([
        63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 1031, 1032, 1039, 1040, 1041, 10_000,
    ]) {
        let input: Vec<_> = (0..n)
            .map(|i| (-73i64 << 32) | i64::from((i as u32).wrapping_mul(0x9e37_79b9)))
            .collect();
        for mismatch in [None, Some(16), Some(n - 1)] {
            let mut input = input.clone();
            if let Some(i) = mismatch {
                input[i] = i64::MIN;
            }
            for order in [Order::Ascending, Order::Descending] {
                let mut expected = input.clone();
                expected.sort_unstable();
                if order == Order::Descending {
                    expected.reverse();
                }
                let mut actual = input.clone();
                sort_unstable_in(&mut actual, order);
                assert_eq!(actual, expected);
            }
        }
    }
}

#[cfg(feature = "half")]
#[test]
fn half_leaf_retains_nan_payloads_and_signed_zeros() {
    use fairway::sort::f16;
    let bits = [
        0xfc01, 0x7c01, 0xffff, 0x7fff, 0xfc00, 0x7c00, 0x8000, 0, 1, 0x8001, 0x3800, 0xb800,
    ];
    for n in 2..=257 {
        for order in [Order::Ascending, Order::Descending] {
            let mut keys: Vec<_> = bits
                .iter()
                .copied()
                .cycle()
                .take(n)
                .map(f16::from_bits)
                .collect();
            let mut expected: Vec<_> = keys.iter().copied().map(f16::to_bits).collect();
            sort_unstable_in(&mut keys, order);
            assert!(keys.windows(2).all(|p| p[1].is_nan()
                || match order {
                    Order::Ascending => p[0] <= p[1],
                    Order::Descending => p[0] >= p[1],
                }));
            let mut actual: Vec<_> = keys.into_iter().map(f16::to_bits).collect();
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn record_sort_keeps_values_and_restores_partial_compaction() {
    use fairway::sort::K64V64;
    for n in [
        9, 16, 17, 18, 19, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257,
    ] {
        let mut input: Vec<u128> = (0..n)
            .map(|i| {
                let hi = 0xfe00_0000_0000_0000u64 | ((i * 7 % 11) << 28);
                let lo = 0xa500_0000_0000_0000u64 | u64::from((i as u32).wrapping_mul(0x9e37_79b9));
                (u128::from(hi) << 64) | u128::from(lo)
            })
            .collect();
        for (at, change) in [
            (0, 0),
            (n / 2, 1 << 57),
            (n - 2, 1 << 127),
            (n - 1, 1 << 57),
            (n - 1, 1 << 127),
        ] {
            input[at as usize] ^= change;
            for order in [Order::Ascending, Order::Descending] {
                let mut expected = input.clone();
                expected.sort_unstable();
                let mut pairs: Vec<_> = input
                    .iter()
                    .map(|&x| K64V64 {
                        key: (x >> 64) as u64,
                        value: x as u64,
                    })
                    .collect();
                sort_unstable_in(&mut pairs, order);
                assert!(pairs.windows(2).all(|p| match order {
                    Order::Ascending => p[0].key <= p[1].key,
                    Order::Descending => p[0].key >= p[1].key,
                }));
                let mut records: Vec<_> = pairs
                    .iter()
                    .map(|p| (u128::from(p.key) << 64) | u128::from(p.value))
                    .collect();
                records.sort_unstable();
                assert_eq!(records, expected);
                if order == Order::Descending {
                    expected.reverse();
                }
                let mut words = input.clone();
                sort_unstable_in(&mut words, order);
                assert_eq!(words, expected);
            }
            input[at as usize] ^= change;
        }
    }
}

#[test]
fn record_tiles_keep_both_sign_bits_and_extreme_padding_values() {
    let fields = [0, 1, i64::MAX as u64, 1 << 63, u64::MAX];
    for n in [3, 8, 9, 16, 17, 31, 32, 33, 63, 64, 97, 127, 128, 257] {
        let mut records: Vec<_> = (0..n)
            .map(|i| {
                let j = (i * 17) % 25;
                (u128::from(fields[j / 5]) << 64) | u128::from(fields[j % 5])
            })
            .collect();
        let mut expected = records.clone();
        expected.sort_unstable();
        for order in [Order::Ascending, Order::Descending] {
            for k in [0, n / 2, n - 1] {
                let mut work = records.clone();
                assert_eq!(*select_nth_unstable_in(&mut work, k, order).1, expected[k]);
            }
            sort_unstable_in(&mut records, order);
            assert_eq!(records, expected);
            expected.reverse();
        }
    }
}

#[test]
fn packed_indices_keep_ties_and_fall_back_on_a_fractional_tail() {
    use fairway::sort::{IndexKey, Ties, arg_sort_with_scratch};
    fn check<T: IndexKey + PartialOrd>(keys: &[T]) {
        let n = keys.len();
        for order in [Order::Ascending, Order::Descending] {
            let mut expected: Vec<_> = (0..n).collect();
            expected.sort_by(|&a, &b| {
                let cmp = keys[a].partial_cmp(&keys[b]).unwrap();
                if order == Order::Descending {
                    cmp.reverse()
                } else {
                    cmp
                }
            });
            for ties in [Ties::OriginalOrder, Ties::Arbitrary] {
                let mut indices = vec![n; n + 1];
                arg_sort_with_scratch(keys, &mut indices, &mut vec![0; n], order, ties);
                assert_eq!(indices.pop(), Some(n));
                if ties == Ties::OriginalOrder {
                    assert_eq!(indices, expected);
                } else {
                    assert!(
                        indices
                            .iter()
                            .zip(&expected)
                            .all(|(&a, &b)| keys[a] == keys[b])
                    );
                    indices.sort_unstable();
                    assert!(indices.into_iter().eq(0..n));
                }
            }
        }
    }
    for n in [16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129] {
        let mut keys: Vec<_> = (0..n).map(|i| -1 - (i * 13 % 29)).collect();
        check(&keys);
        *keys.last_mut().unwrap() = i32::MIN;
        check(&keys);
        let mut fp: Vec<_> = (0..n).map(|i| (i % 9) as f64).collect();
        for tail in [f64::from(u32::MAX), -0.0, 0.125, f64::NEG_INFINITY] {
            *fp.last_mut().unwrap() = tail;
            check(&fp);
            check(&fp.iter().map(|&x| x as f32).collect::<Vec<_>>());
        }
    }
}
