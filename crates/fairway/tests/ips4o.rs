use fairway::{
    random::Xoshiro,
    sort::{Ips4o, Order},
};

#[test]
fn striped_blocks_and_margins() {
    let mut rng = Xoshiro::new(741);
    // Non-aligned endings, partially flushed stripes and a recursive split.
    for (workers, n) in [
        (1, 32771),
        (3, 65537),
        (4, 262144),
        (8, 81919),
        (4, 1048593),
    ] {
        let sorter = Ips4o::with_leaf_size(workers, 4096).unwrap();
        let mut keys: Vec<_> = (0..n).map(|_| rng.next_u64()).collect();
        let mut expected = keys.clone();
        expected.sort_unstable();
        sorter.sort_unstable(&mut keys);
        assert_eq!(keys, expected);
    }
}

#[test]
fn parallel_equality_buckets() {
    let mut rng = Xoshiro::new(43);
    let sorter = Ips4o::new(4).unwrap();
    let mut keys: Vec<_> = (0..131087)
        .map(|i| {
            let x = rng.next_u64();
            if i % 5 == 0 { x } else { x % 5 }
        })
        .collect();
    let mut expected = keys.clone();
    expected.sort_unstable_by(|a, b| b.cmp(a));
    sorter.sort_unstable_in(&mut keys, Order::Descending);
    assert_eq!(keys, expected);
}

#[test]
fn native_indices_preserve_extreme_keys_across_parallel_partitions() {
    let sorter = Ips4o::new(4).unwrap();
    let mut rng = Xoshiro::new(327);
    let mut offsets: Vec<_> = (0..65_537).map(|_| rng.next_u64() as usize).collect();
    offsets[..3].copy_from_slice(&[0, usize::MAX, isize::MIN as usize]);
    let mut signed: Vec<_> = offsets.iter().map(|&x| x as isize).collect();
    let mut expected = offsets.clone();
    expected.sort_unstable();
    sorter.sort_unstable(&mut offsets);
    assert_eq!(offsets, expected);
    let mut expected = signed.clone();
    expected.sort_unstable_by(|a, b| b.cmp(a));
    sorter.sort_unstable_in(&mut signed, Order::Descending);
    assert_eq!(signed, expected);
}
