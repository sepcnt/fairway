use fairway::btree::{BTreeMap, BTreeSet, Cursor};

#[test]
fn bounds_rank_equal_fences_without_counting_padding() {
    for step in [1u64, 19, 90_000, 1 << 34] {
        // A partially filled final leaf, and a real MAX next to its padding.
        let keys: Vec<_> = (0..577).rev().map(|i| u64::MAX - i * step).collect();
        let set = BTreeSet::build(&keys);
        let queries: Vec<_> = keys
            .iter()
            .flat_map(|&k| [k - 1, k, k.saturating_add(1)])
            .collect();
        let mut entries = Vec::new();
        set.visit_lower_bounds(&queries, |k| entries.push(k));
        assert!(
            entries.iter().copied().eq(queries
                .iter()
                .map(|q| keys.get(keys.partition_point(|k| k < q)).copied()))
        );
        entries.clear();
        set.visit_upper_bounds(&queries, |k| entries.push(k));
        assert!(
            entries.iter().copied().eq(queries
                .iter()
                .map(|q| keys.get(keys.partition_point(|k| k <= q)).copied()))
        );
    }
}

#[test]
fn bounds_across_splits_and_packed_widths() {
    for (len, step, last) in [
        (0_usize, 1, 0),
        (1, 1, 5),
        (997, 1, 2048),
        (997, 79, u64::MAX - 1),
        (997, 100_000, u64::MAX),
        (997, 1_u64 << 34, u64::MAX),
    ] {
        let mut map = BTreeMap::new();
        let mut set = BTreeSet::new();
        let pairs: Vec<_> = (0..len)
            .map(|i| (last - (len - 1 - i) as u64 * step, !(i as u64)))
            .collect();
        // 997 is prime. Non-monotone inserts exercise full leaves and sibling transfers.
        for i in 0..len {
            let (k, v) = pairs[i * 461 % len];
            map.insert(k, v);
            set.insert(k);
        }
        assert!(map.iter().eq(pairs.iter().copied()));
        assert!(set.iter().rev().eq(pairs.iter().rev().map(|e| e.0)));

        let mut queries = vec![u64::MAX, 0, u64::MAX];
        for &(k, _) in &pairs {
            queries.extend([k.saturating_sub(1), k, k.saturating_add(1)]);
        }
        let sentinel = Some((123, 456));
        for batch in std::iter::once(&queries[..0]).chain(queries.chunks(17)) {
            let n = batch.len();
            let mut entries = vec![sentinel; n + 1];
            let mut keys = vec![Some(123); n + 1];
            let mut cursors = vec![Cursor::default(); n];
            map.lower_bound_batch(batch, &mut entries);
            set.lower_bound_batch(batch, &mut keys);
            map.lower_bound_cursors(batch, &mut cursors);
            for (i, &q) in batch.iter().enumerate() {
                let lower = pairs.get(pairs.partition_point(|e| e.0 < q)).copied();
                let upper = pairs.get(pairs.partition_point(|e| e.0 <= q)).copied();
                assert_eq!(map.lower_bound(q), lower);
                assert_eq!(map.upper_bound(q), upper);
                assert_eq!(entries[i], lower);
                assert_eq!(cursors[i].entry(), lower);
                assert_eq!(keys[i], lower.map(|e| e.0));
                assert_eq!(set.lower_bound(q), keys[i]);
                assert_eq!(set.upper_bound(q), upper.map(|e| e.0));
            }
            assert_eq!(entries[n], sentinel);
            assert_eq!(keys[n], Some(123));
        }
    }
}

#[test]
fn grouped_visitors_preserve_order_across_levels_and_tail() {
    // One more leaf than fits under two full levels of set branches.
    let keys: Vec<_> = (1..=17 * 17 * 244 + 1).map(|i| i * 10u64).collect();
    let set = BTreeSet::build(&keys);
    let map = BTreeMap::build_columns(&keys, &keys, 1.0);
    let mut queries = vec![u64::MAX, 0, keys[244] - 1];
    for &k in keys.iter().rev().step_by(244 * 17) {
        queries.extend([k + 1, k, k - 1]);
    }
    let mut upper = Vec::new();
    set.visit_upper_bounds(&queries, |v| upper.push(v));
    let mut found = Vec::new();
    map.visit_find_values(&queries, |v| found.push(v.copied()));
    let expected_upper = queries
        .iter()
        .map(|q| keys.get(keys.partition_point(|k| k <= q)).copied());
    let expected_found = queries
        .iter()
        .map(|q| keys.binary_search(q).ok().map(|j| keys[j]));
    assert!(upper.into_iter().eq(expected_upper));
    assert!(found.into_iter().eq(expected_found));
}

#[test]
fn grouped_bounds_use_signed_storage_order_in_full_groups_and_tail() {
    let keys: Vec<i32> = (-1200..=1200).map(|i| i * 3).collect();
    let set = BTreeSet::from_sorted(&keys).unwrap();
    let group = [i32::MAX, -1, 0, 1, -3600, 3600, i32::MIN, -3];
    let queries: Vec<_> = group.into_iter().cycle().take(19).collect();
    let mut upper = Vec::new();
    set.visit_upper_bounds(&queries, |entry| upper.push(entry));
    assert!(
        upper.into_iter().eq(queries
            .iter()
            .map(|q| keys.get(keys.partition_point(|k| k <= q)).copied()))
    );
}
