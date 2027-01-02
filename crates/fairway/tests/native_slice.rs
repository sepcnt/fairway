use fairway::{
    prelude::*,
    sort::{K32V32, Key, partition_by_pivot},
};

fn check_ranks<T: Key + Ord + core::fmt::Debug>(input: &[T]) {
    let n = input.len();
    for order in [Order::Ascending, Order::Descending] {
        let mut expected = input.to_vec();
        expected.sort_unstable();
        if order == Order::Descending {
            expected.reverse();
        }
        let mut actual = input.to_vec();
        actual.simd_sort_unstable_in(order);
        assert_eq!(actual, expected);
        if n == 0 {
            continue;
        }
        for k in [0, n / 2, n - 1] {
            actual.copy_from_slice(input);
            let (l, x, r) = actual.simd_select_nth_unstable_in(k, order);
            assert_eq!(l.len(), k);
            assert_eq!(*x, expected[k]);
            let before = |a: T, b: T| {
                if order == Order::Ascending {
                    a <= b
                } else {
                    a >= b
                }
            };
            assert!(l.iter().all(|&v| before(v, *x)));
            assert!(r.iter().all(|&v| before(*x, v)));
            actual.sort_unstable();
            if order == Order::Descending {
                actual.reverse();
            }
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn integer_sign_boundaries_tiles_and_ranks() {
    for n in [
        0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513,
        4099,
    ] {
        let input: Vec<u32> = (0..n)
            .map(|i: u32| match i % 9 {
                0 => 0,
                1 => u32::MAX,
                2 => 1 << 31,
                3 => i32::MAX as u32,
                _ => i.wrapping_mul(0x9e37_79b9),
            })
            .collect();
        check_ranks(&input);
        let wide: Vec<_> = input
            .iter()
            .map(|&x| (u64::from(x) << 32) | u64::from(x.reverse_bits()))
            .collect();
        check_ranks(&wide);
        let signed = wide.iter().map(|&x| x as i64).collect::<Vec<_>>();
        check_ranks(&signed);
        for order in [Order::Ascending, Order::Descending] {
            for pivot in [i64::MIN, 0, i64::MAX] {
                let mut actual = signed.clone();
                let cut = partition_by_pivot(&mut actual, pivot, order);
                let left = |&v: &i64| {
                    if order == Order::Ascending {
                        v <= pivot
                    } else {
                        v >= pivot
                    }
                };
                assert!(actual[..cut].iter().all(left));
                assert!(actual[cut..].iter().all(|x| !left(x)));
                let mut expected = signed.clone();
                expected.sort_unstable();
                actual.sort_unstable();
                assert_eq!(actual, expected);
            }
        }
        check_ranks(&input.iter().map(|&x| x as i16).collect::<Vec<_>>());
        check_ranks(&input.iter().map(|&x| x as u16).collect::<Vec<_>>());
        for pivot in [0, 1 << 31, u32::MAX] {
            for order in [Order::Ascending, Order::Descending] {
                let mut data = input.clone();
                let cut = partition_by_pivot(&mut data, pivot, order);
                let left = |&x: &u32| {
                    if order == Order::Ascending {
                        x <= pivot
                    } else {
                        x >= pivot
                    }
                };
                assert!(data[..cut].iter().all(left));
                assert!(data[cut..].iter().all(|x| !left(x)));
                let mut expected = input.clone();
                expected.sort_unstable();
                data.sort_unstable();
                assert_eq!(data, expected);
            }
        }
    }
}

#[test]
fn wide_tiles_with_partial_rows_and_extreme_keys() {
    // Both padding values also occur as live keys. Include partial tiles
    // after a split, not just at the root of a selection.
    let mut rng = fairway::random::Xoshiro::new(2026);
    for n in 9..112 {
        let keys: Vec<_> = (0..n)
            .map(|i| match i % 7 {
                0 => u64::MAX,
                1 => 0,
                2 => 1 << 63,
                _ => rng.next_u64(),
            })
            .collect();
        check_ranks(&keys);
    }
}

#[test]
fn every_rank_across_sample_boundaries_and_duplicate_runs() {
    for input in [
        (0..259u64)
            .map(|i| i.wrapping_mul(0xa123_4567_8521_fec1))
            .collect::<Vec<_>>(),
        (0..259u64)
            .map(|i| if i % 5 == 0 { i } else { 113 })
            .collect(),
    ] {
        let mut expected = input.clone();
        expected.sort_unstable();
        let mut buf = vec![0; 1 + input.len()];
        for (rank, &value) in expected.iter().enumerate() {
            for (order, k) in [
                (Order::Ascending, rank),
                (Order::Descending, input.len() - 1 - rank),
            ] {
                let work = &mut buf[1..];
                work.copy_from_slice(&input);
                let (l, x, r) = work.simd_select_nth_unstable_in(k, order);
                assert_eq!(*x, value);
                let (lo, hi) = if order == Order::Ascending {
                    (l, r)
                } else {
                    (r, l)
                };
                assert!(lo.iter().all(|&v| v <= value));
                assert!(hi.iter().all(|&v| v >= value));
                work.sort_unstable();
                assert_eq!(work, expected);
            }
        }
    }
}

#[test]
fn four_lane_partition_keeps_both_groups_in_order() {
    use fairway_simd::{Native, Partition};
    use fearless_simd::{i64x4, mask64x4, prelude::*};
    fn run<S: Native>(s: S) {
        let keys = [i64::MIN, 1 << 33, -7, i64::MAX];
        for bits in 0u64..16 {
            let mask = mask64x4::from_bitmask(s, bits);
            let (packed, n) = i64x4::load_array_ref(s, &keys).partition(mask);
            let mut indices = [0, 1, 2, 3];
            indices.sort_by_key(|i| bits & (1 << i) == 0);
            assert_eq!(n, bits.count_ones() as usize);
            assert_eq!(packed.as_slice(), indices.map(|i| keys[i]));
        }
    }
    fairytile::select_simd!(s,simd => run(s),scalar => ());
}

#[test]
fn monotone_runs_and_counted_unsigned_domains() {
    let mut a: Vec<_> = (0..17003).map(|i| i / 3 - 4000).collect();
    check_ranks(&a);
    a.reverse();
    check_ranks(&a);
    a.swap(1, 2_048);
    check_ranks(&a);
    let v: Vec<_> = (0..17003).map(|i| u32::MAX - (i * 59 % 256)).collect();
    check_ranks(&v);
}

#[test]
fn double_ranks_keep_nan_payloads_zeros_and_infinities() {
    let values = [
        f64::from_bits(0xfff8_0000_0000_0001),
        5.0,
        -0.0,
        f64::INFINITY,
        -17.0,
        0.0,
        f64::from_bits(0x7ff0_0000_0000_0123),
        f64::NEG_INFINITY,
        f64::from_bits(1),
        // Endpoints of both NaN intervals, including live values whose
        // encoded ranks coincide with the tile's padding.
        f64::from_bits(0xfff0_0000_0000_0001),
        f64::from_bits(0x7ff0_0000_0000_0001),
        f64::from_bits(u64::MAX),
        f64::from_bits(i64::MAX as u64),
        f64::MAX,
        f64::MIN,
    ];
    for n in [
        1, 2, 3, 7, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 1027, 65_537,
    ] {
        let input: Vec<_> = (0..n).map(|i| values[i % values.len()]).collect();
        let bits = |xs: &[f64]| {
            let mut sorted: Vec<_> = xs.iter().map(|x| x.to_bits()).collect();
            sorted.sort_unstable();
            sorted
        };
        let original = bits(&input);
        for order in [Order::Ascending, Order::Descending] {
            let cmp = |a: &f64, b: &f64| match a.partial_cmp(b) {
                Some(c) if order == Order::Descending => c.reverse(),
                Some(c) => c,
                None => a.is_nan().cmp(&b.is_nan()),
            };
            let mut xs = input.clone();
            xs.simd_sort_unstable_in(order);
            assert!(xs.is_sorted_by(|a, b| cmp(a, b).is_le()));
            assert_eq!(bits(&xs), original);
            for k in [0, n / 2, n - 1] {
                let mut work = input.clone();
                let (l, x, r) = work.simd_select_nth_unstable_in(k, order);
                assert!(cmp(x, &xs[k]).is_eq());
                assert!(l.iter().all(|v| cmp(v, x).is_le()));
                assert!(r.iter().all(|v| cmp(x, v).is_le()));
                assert_eq!(bits(&work), original);
            }
        }
    }
}

#[test]
fn packed_records_never_exchange_payloads_between_keys() {
    let input: Vec<_> = (0..4097)
        .map(|i| K32V32 {
            key: [u32::MAX, 0, 1 << 31, 7, 1, 7, 7][i % 7],
            value: i as u32,
        })
        .collect();
    for order in [Order::Ascending, Order::Descending] {
        let mut rows = input.clone();
        rows.simd_sort_unstable_in(order);
        let ordered = |a: &K32V32, b: &K32V32| {
            if order == Order::Ascending {
                a.key <= b.key
            } else {
                a.key >= b.key
            }
        };
        assert!(rows.is_sorted_by(ordered));
        let mid = rows[2048].key;
        rows.sort_unstable_by_key(|e| e.value);
        assert_eq!(rows, input);
        let (l, x, r) = rows.simd_select_nth_unstable_in(2048, order);
        assert_eq!(x.key, mid);
        assert!(l.iter().all(|v| ordered(v, x)));
        assert!(r.iter().all(|v| ordered(x, v)));
        rows.sort_unstable_by_key(|e| e.value);
        assert_eq!(rows, input);
    }
}

#[test]
fn methods_follow_slice_and_iterator_semantics() {
    let empty: [i32; 0] = [];
    assert_eq!((empty.simd_min(), empty.simd_max()), (None, None));
    let mut v = [i32::MAX, 5, 5, -1, i32::MIN];
    assert_eq!(empty.simd_min_max(), None);
    assert_eq!(v.simd_position(&5), Some(1));
    assert_eq!(v.simd_rposition(&5), Some(2));
    assert_eq!(v.simd_rposition(&4), None);
    assert_eq!(v.simd_min_max(), Some((i32::MIN, i32::MAX)));
    assert_eq!(v.simd_count(&5), 2);
    assert!(v.simd_contains(&-1));
    assert_eq!(v.simd_min(), Some(i32::MIN));
    assert_eq!(v.simd_max(), Some(i32::MAX));
    assert_eq!(v.simd_dedup_prefix(), [i32::MAX, 5, -1, i32::MIN]);
    for i in 0..35 {
        let mut x = [2.0f32; 35];
        x[i] = f32::NAN;
        assert_eq!(x.simd_is_sorted(), x.is_sorted());
        assert_eq!(x[..=i].simd_is_sorted(), x[..=i].is_sorted());
    }
}

#[test]
fn partial_sort_exposes_disjoint_prefix_and_remainder() {
    let original = [8u32, 2, 0, u32::MAX, 5, 0, 4];
    for k in 0..=original.len() {
        let mut sorted = original;
        sorted.sort_unstable();
        let mut work = original;
        let (prefix, rest) = work.simd_partial_sort_unstable(k);
        assert_eq!(prefix, &sorted[..k]);
        rest.sort_unstable();
        assert_eq!(rest, &sorted[k..]);
        let (high, low) = work.simd_partial_sort_unstable_in(k, Order::Descending);
        assert!(high.iter().eq(sorted.iter().rev().take(k)));
        assert_eq!(low.len(), sorted.len() - k);
    }
}

#[test]
fn index_permutations_refine_equal_ranks_without_moving_keys() {
    use fairway::sort::{IndexKey, Ties, arg_sort};
    fn check<T: IndexKey>(keys: &[T]) {
        for order in [Order::Ascending, Order::Descending] {
            let mut reference: Vec<_> = (0..keys.len()).collect();
            let compare = |&i: &usize, &j: &usize| T::compare(keys[i], keys[j], order);
            reference.sort_by(compare);
            let (stable, mut arbitrary) = match order {
                Order::Ascending => (keys.simd_argsort(), keys.simd_argsort_unstable()),
                Order::Descending => (
                    keys.simd_argsort_in(order),
                    keys.simd_argsort_unstable_in(order),
                ),
            };
            assert_eq!(stable, reference);
            assert!(arbitrary.is_sorted_by(|i, j| compare(i, j).is_le()));
            arbitrary.sort_unstable();
            assert!(arbitrary.into_iter().eq(0..keys.len()));
            let mut out = vec![usize::MAX; keys.len() + 1];
            arg_sort(keys, &mut out, order, Ties::OriginalOrder);
            assert_eq!(out.pop(), Some(usize::MAX));
            assert_eq!(out, reference);
        }
    }
    check::<u64>(&[]);
    check(&[i64::MIN, i64::MAX, 0, 0, -1, 1]);
    check(&[
        0.0f64,
        -0.0,
        f64::INFINITY,
        f64::NAN,
        f64::NEG_INFINITY,
        0.0,
        -f64::NAN,
        f64::from_bits(1),
    ]);
    let mut rng = fairway::random::Xoshiro::new(13);
    let words: Vec<_> = (0..4099)
        .map(|i| match i % 4 {
            0 => rng.next_u64(),
            1 => rng.next_u64() & 0xffff_ffff,
            2 => u64::MAX - 7,
            _ => 0x8000_0000_0000_0000 | (rng.next_u64() % 17),
        })
        .collect();
    check(&words);
    check(&words.iter().map(|&x| x as i64).collect::<Vec<_>>());
    check(&words.iter().map(|&x| x as u32).collect::<Vec<_>>());
    check(&words.iter().map(|&x| x as u16).collect::<Vec<_>>());
    check(&words.iter().map(|&x| x as i16).collect::<Vec<_>>());
    check(&words.iter().map(|&x| f64::from_bits(x)).collect::<Vec<_>>());
}

#[test]
fn float_word_tiles_keep_nan_payloads_and_ordered_prefixes() {
    let mut rng = fairway::random::Xoshiro::new(391);
    for n in [3, 5, 8, 9, 16, 64, 65, 96, 127, 128, 129, 513] {
        let mut input: Vec<_> = (0..n)
            .map(|_| f32::from_bits(rng.next_u64() as u32))
            .collect();
        input[n / 2] = f32::from_bits(0xff80_0031);
        input[n - 1] = f32::from_bits(0x7fc0_0013);
        let mut bits: Vec<_> = input.iter().map(|x| x.to_bits()).collect();
        bits.sort_unstable();
        for order in [Order::Ascending, Order::Descending] {
            let mut work = input.clone();
            work.simd_sort_unstable_in(order);
            assert!(work.is_sorted_by(|&x, &y| f32::compare(x, y, order).is_le()));
            let mut actual: Vec<_> = work.iter().map(|x| x.to_bits()).collect();
            actual.sort_unstable();
            assert_eq!(actual, bits);
            let (_, mid, _) = input.simd_select_nth_unstable_in(n / 2, order);
            assert!(f32::compare(*mid, work[n / 2], order).is_eq());
        }
    }
}

#[test]
fn reductions_infer_types_and_zip_the_common_prefix() {
    let xs: Vec<_> = (1i32..=4).collect();
    assert_eq!(xs.simd_sum(), xs.iter().sum::<i32>());
    assert_eq!([i32::MAX, 1].simd_sum(), i32::MIN);
    assert_eq!([i32::MAX; 35].simd_dot(&[2; 34]), -68);
    assert_eq!([1i32].simd_dot(&[]), 0);
    assert_eq!([0f32; 0].simd_sum(), 0.0);
    assert_eq!([1f32, -2., 4.].simd_sum(), 3.);
    assert_eq!([2f32, 3.].simd_dot(&[1f32, 4., 5.]), 14.);
    let values: Vec<_> = (0..137).map(f64::from).collect();
    for n in 0..=values.len() {
        assert_eq!(values[..n].simd_sum(), values[..n].iter().sum::<f64>());
    }
    assert_eq!([2f64, 3., 7.].simd_dot(&[1., 4.]), 14.);
    let wide: u32 = [255u8; 31].simd_dot(&[255; 32]);
    assert_eq!(wide, 31 * 255 * 255);
    let signed: i32 = [i16::MIN; 32].simd_dot(&[i16::MIN; 2]);
    assert_eq!(signed, i32::MIN);
}

#[cfg(feature = "half")]
#[test]
fn half_dot_products_use_the_kernel_result_type() {
    use fairway::dot::{Bf16, F16};
    let half: F16 = [F16::ONE; 3].simd_dot(&[F16::ONE; 2]);
    assert_eq!(half.to_f32(), 2.);
    let bf = [Bf16::ONE; 3];
    let full: f32 = bf.simd_dot(&bf);
    assert_eq!(full, 3.);
    assert_eq!([1f32, 3.].simd_dot(&bf), 4.);
}

#[test]
fn cached_key_sort_matches_std_without_revisiting_records() {
    use std::cmp::Reverse;

    struct Record {
        id: usize,
        score: i32,
        touched: std::cell::Cell<bool>,
    }

    for n in [0, 1, 2, 3, 17, 65, 513, 4099, 17321] {
        let scores: Vec<_> = (0..n)
            .map(|i| match i % 7 {
                0 => i32::MIN,
                1 => i32::MAX,
                2 => -1,
                _ => (i as i32).wrapping_mul(-1640531527),
            })
            .collect();
        let mut records: Vec<_> = scores
            .iter()
            .enumerate()
            .map(|(id, &score)| Record {
                id,
                score,
                touched: false.into(),
            })
            .collect();
        records.simd_sort_by_cached_key(|record| {
            assert!(!record.touched.replace(true));
            Reverse(record.score)
        });
        let mut expected: Vec<_> = (0..n).collect();
        expected.sort_by_cached_key(|&i| Reverse(scores[i]));
        assert!(records.iter().map(|r| r.id).eq(expected.iter().copied()));
        let wide = |x: i32| i64::from(x).wrapping_mul(4_294_967_311);
        records.simd_sort_by_cached_key_in(|r| wide(r.score), Order::Descending);
        expected.sort_by_cached_key(|&i| Reverse(wide(scores[i])));
        assert!(records.iter().map(|r| r.id).eq(expected));
        records.simd_sort_by_cached_key(|r| r.id);
        assert!(records.iter().map(|r| r.score).eq(scores));
    }
}

#[test]
fn cached_float_keys_keep_ties_and_nans_in_input_order() {
    let keys = [
        f64::NAN,
        -0.,
        8.,
        0.,
        -f64::NAN,
        -1.,
        8.,
        f64::NEG_INFINITY,
        f64::INFINITY,
    ];
    for (order, expected) in [
        (Order::Ascending, [7, 5, 1, 3, 2, 6, 8, 0, 4]),
        (Order::Descending, [8, 2, 6, 1, 3, 5, 7, 0, 4]),
    ] {
        let mut rows = core::array::from_fn::<_, 9, _>(|i| i);
        let mut single = rows;
        rows.simd_sort_by_cached_key_in(|&i| keys[i], order);
        single.simd_sort_by_cached_key_in(|&i| keys[i] as f32, order);
        assert_eq!(rows, expected);
        assert_eq!(single, expected);
    }
}

#[test]
fn cached_key_panic_leaves_owned_records_in_place() {
    let mut words = ["orange", "pear", "fig", "kiwi"].map(String::from);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        words.simd_sort_by_cached_key(|s| {
            assert_ne!(s, "kiwi");
            s.len()
        });
    }));
    assert!(result.is_err());
    assert_eq!(words, ["orange", "pear", "fig", "kiwi"]);
}

#[test]
fn native_index_slices_sort_select_and_order_indices_without_conversion() {
    let keys = [usize::MAX, 0, 1, 3, 0, 1 << (usize::BITS - 1), 2].repeat(241);
    let signed: Vec<_> = keys.iter().map(|&x| x as isize).collect();
    check_ranks(&keys);
    check_ranks(&signed);
    fn check<T: fairway::sort::IndexKey + Ord + core::fmt::Debug>(data: &[T]) {
        let mut order: Vec<_> = (0..data.len()).collect();
        order.sort_by_key(|&i| data[i]);
        assert_eq!(data.simd_argsort(), order);
        order.sort_by_key(|&i| core::cmp::Reverse(data[i]));
        assert_eq!(data.simd_argsort_in(Order::Descending), order);
        let mut copy = data.to_vec();
        let (lo, _) = copy.simd_partial_sort_unstable(65);
        assert!(
            lo.iter()
                .copied()
                .eq(order.iter().rev().take(65).map(|&i| data[i]))
        );
        let mut values = data.to_vec();
        let pivot = data[3];
        let pos = partition_by_pivot(&mut values, pivot, Order::Ascending);
        assert!(values[..pos].iter().all(|&x| x <= pivot));
        assert!(values[pos..].iter().all(|&x| x > pivot));
    }
    check(&keys);
    check(&signed);
}

#[test]
fn integer_sums_wrap_in_the_input_type_across_packets() {
    macro_rules! check {
        ($($t:ty),+) => {$(
            let mut values = vec![<$t>::MAX, 1, 2, <$t>::MIN];
            values.extend((0..1030).map(|i| (i as $t).wrapping_mul(137u8 as $t)));
            let mut expected = 0 as $t;
            for n in 0..=values.len() {
                assert_eq!(values[..n].simd_sum(), expected, "{} n={n}", stringify!($t));
                if let Some(&x) = values.get(n) {
                    expected = expected.wrapping_add(x);
                }
            }
        )+};
    }
    check!(u8, i8, u16, i16, u32, i32, u64, i64, usize, isize);
}

#[test]
fn wrapping_dot_uses_the_common_prefix() {
    let a: Vec<_> = (0i32..519).map(|x| x.wrapping_mul(i32::MAX)).collect();
    let reversed = a.iter().rev().copied().collect::<Vec<_>>();
    for n in 0..=a.len() {
        let b = &a[..n];
        let expected = a
            .iter()
            .rev()
            .zip(b)
            .fold(0i32, |acc, (&x, &y)| acc.wrapping_add(x.wrapping_mul(y)));
        assert_eq!(fairway::dot::i32_scalar(&reversed, b), expected);
        assert_eq!(b.simd_dot(&reversed), expected);
    }
}

#[test]
fn reusable_index_buffers_borrow_only_the_permutation() {
    use fairway::sort::{IndexOp, Ties, arg_partial_sort, arg_select, order_indices_with_scratch};
    for n in 0..=32 {
        let keys: Vec<i32> = (0..n).map(|i| ((i * 11 + 3) % 7) as i32 - 2).collect();
        let mut expected: Vec<usize> = (0..n).collect();
        expected.sort_by_key(|&i| keys[i]);
        let mut out = vec![usize::MAX; n + 3];
        assert_eq!(keys.simd_argsort_into(&mut out), expected);
        let arbitrary = keys.simd_argsort_unstable_into(&mut out);
        assert!(arbitrary.is_sorted_by_key(|&i| keys[i]));
        arbitrary.sort_unstable();
        assert!(arbitrary.iter().copied().eq(0..n));
        for k in 0..=n {
            let (head, tail) =
                arg_partial_sort(&keys, &mut out, k, Order::Ascending, Ties::OriginalOrder);
            assert_eq!(head, &expected[..k]);
            assert_eq!(tail.len(), n - k);
            let mut all = head.iter().chain(tail.iter()).copied().collect::<Vec<_>>();
            all.sort_unstable();
            assert!(all.into_iter().eq(0..n));
            if k < n {
                assert_eq!(
                    arg_select(&keys, &mut out, k, Order::Ascending, Ties::OriginalOrder),
                    expected[k]
                );
                assert_eq!(
                    order_indices_with_scratch(
                        &keys,
                        &mut out,
                        &mut vec![0; n],
                        Order::Ascending,
                        Ties::OriginalOrder,
                        IndexOp::Select(k)
                    ),
                    Some(expected[k])
                );
            }
        }
        assert_eq!(&out[n..], &[usize::MAX; 3]);
    }
}
