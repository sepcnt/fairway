use fairway::{
    prelude::*,
    random::Xoshiro,
    sort::{self, IndexKey, Ips4o, Ties},
};

fn check<T: IndexKey + Ord + std::fmt::Debug + Send + Sync + 'static>(
    data: &[T],
    order: Order,
    sorter: &Ips4o,
) {
    let cmp = |a: &T, b: &T| match order {
        Order::Ascending => a.cmp(b),
        Order::Descending => b.cmp(a),
    };
    let mut expected = data.to_vec();
    expected.sort_by(cmp);
    let mut values = data.to_vec();
    values.simd_sort_in(order);
    assert_eq!(values, expected);
    let mut indices: Vec<_> = (0..data.len()).collect();
    indices.sort_by(|&a, &b| cmp(&data[a], &data[b]));
    assert_eq!(data.simd_argsort_in(order), indices);
    let mut perm = data.simd_argsort_unstable_in(order);
    assert!(perm.iter().map(|&i| data[i]).eq(expected.iter().copied()));
    perm.sort_unstable();
    assert!(perm.into_iter().eq(0..data.len()));
    values.copy_from_slice(data);
    sorter.sort_unstable_in(&mut values, order);
    assert_eq!(values, expected);

    for k in [
        0,
        data.len() / 3,
        data.len() / 2,
        data.len().saturating_sub(1),
    ] {
        if k >= data.len() {
            continue;
        }
        values.copy_from_slice(data);
        let (less, nth, greater) = values.simd_select_nth_unstable_in(k, order);
        assert_eq!(*nth, expected[k]);
        assert_eq!(less.len(), k);
        assert!(less.iter().all(|x| !cmp(x, nth).is_gt()));
        assert!(greater.iter().all(|x| !cmp(x, nth).is_lt()));
        values.sort_by(cmp);
        assert_eq!(values, expected);
        let mut buf = vec![usize::MAX; data.len() + 1];
        assert_eq!(
            sort::arg_select(data, &mut buf, k, order, Ties::OriginalOrder),
            indices[k]
        );
        assert_eq!(buf[data.len()], usize::MAX);
    }
    let k = data.len() / 3;
    values.copy_from_slice(data);
    assert_eq!(
        values.simd_partial_sort_unstable_in(k, order).0,
        &expected[..k]
    );
}

#[test]
fn bytes_cover_signed_boundaries_and_stable_indices() {
    let sorter = Ips4o::new(4).unwrap();
    let mut rng = Xoshiro::new(718);
    for n in [
        0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 23, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256,
        257, 511, 1023, 16383, 16384, 32775,
    ] {
        let mut bytes: Vec<_> = (0..n).map(|_| rng.next_u64() as u8).collect();
        for (dst, v) in bytes.iter_mut().zip([0, 128, 127, 255, 0, 128]) {
            *dst = v;
        }
        for order in [Order::Ascending, Order::Descending] {
            check(&bytes, order, &sorter);
            check(bytemuck::cast_slice::<u8, i8>(&bytes), order, &sorter);
        }
    }
}

#[test]
fn all_byte_ranks_and_ties() {
    for n in (0..=257).chain([4097, 65536]) {
        let mut bytes: Vec<u8> = (0..n).map(|i| (i as u8).wrapping_mul(149)).collect();
        let mut want = bytes.clone();
        want.sort_unstable();
        bytes.simd_sort_unstable();
        assert_eq!(bytes, want);
    }
    let mut same = vec![i8::MIN; 65537];
    same.simd_sort();
    assert!(same.into_iter().all(|x| x == i8::MIN));
}

#[test]
fn equal_prefix_in_both_directions() {
    for n in [129, 255, 257, 511, 1025, 10000] {
        for i in [0, 1, 15, 16, 17, n / 2, n - 3, n - 1] {
            for other in [0, 2, u64::MAX] {
                let mut data = vec![1u64; n];
                data[i] = other;
                for third in [1, 3] {
                    data[(i + 123) % n] = third;
                    let mut expected = data.clone();
                    expected.sort_unstable();
                    let mut v = data.clone();
                    v.simd_sort_unstable();
                    assert_eq!(v, expected);
                    let mut v = data.clone();
                    expected.reverse();
                    v.simd_sort_unstable_in(Order::Descending);
                    assert_eq!(v, expected);
                    let mut signed: Vec<_> = data.iter().map(|&x| x as i32).collect();
                    let mut sorted = signed.clone();
                    sorted.sort_unstable();
                    signed.simd_sort_unstable();
                    assert_eq!(signed, sorted);
                }
            }
        }
    }
}
