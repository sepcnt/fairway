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
        assert!(map.iter().map(|(k, &v)| (k, v)).eq(pairs.iter().copied()));
        assert!(set.iter().rev().eq(pairs.iter().rev().map(|e| e.0)));

        let mut queries = vec![u64::MAX, 0, u64::MAX];
        for &(k, _) in &pairs {
            queries.extend([k.saturating_sub(1), k, k.saturating_add(1)]);
        }
        let sentinel = Some((123, 456));
        // Exercise multiple groups of both eight and ten, plus a partial tail.
        for batch in std::iter::once(&queries[..0]).chain(queries.chunks(23)) {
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
    let queries: Vec<_> = group.into_iter().cycle().take(23).collect();
    let map = BTreeMap::build_columns(&keys, &keys, 1.0);
    let mut lower = vec![None; queries.len()];
    map.lower_bound_batch(&queries, &mut lower);
    assert!(
        lower.into_iter().eq(queries
            .iter()
            .map(|q| { keys.get(keys.partition_point(|k| k < q)).map(|&k| (k, k)) }))
    );

    let mut upper = Vec::new();
    set.visit_upper_bounds(&queries, |entry| upper.push(entry));
    assert!(
        upper.into_iter().eq(queries
            .iter()
            .map(|q| keys.get(keys.partition_point(|k| k <= q)).copied()))
    );
}

#[test]
fn grouped_map_bounds_across_root_vector_widths() {
    // Fill several levels, then exercise both sides of a root split.
    for n in [1_400, 6_000, 10_000] {
        let keys: Vec<_> = (0..n).rev().map(|i| u64::MAX - i * 10).collect();
        let values: Vec<_> = keys.iter().map(|&k| !k).collect();
        let map = BTreeMap::build_columns(&keys, &values, 1.0);
        let mut queries = vec![u64::MAX, 0, keys[0] - 1];
        for &key in keys.iter().rev().step_by(47) {
            queries.extend([key - 1, key, key.saturating_add(1)]);
        }
        let mut out = vec![Cursor::default(); queries.len()];
        map.lower_bound_cursors(&queries, &mut out);
        for (position, &key) in out.iter().zip(&queries) {
            let slot = keys.partition_point(|&k| k < key);
            assert_eq!(position.entry(), Some((keys[slot], values[slot])));
        }
    }
}

#[test]
fn grouped_u32_queries_ignore_non_key_bytes_and_preserve_misses() {
    for step in [1u32, 10, 100_000] {
        // Include the start and end of each packed leaf, with gaps on both
        // sides of the midpoint and a partial group at the end.
        let keys: Vec<_> = (1..=1001).map(|i| i * step).collect();
        let values: Vec<_> = keys.iter().map(|&k| !u64::from(k)).collect();
        let set = BTreeSet::from_sorted(&keys).unwrap();
        let map = BTreeMap::build_columns(&keys, &values, 1.0);
        let mut queries = vec![0, u32::MAX, 1];
        for &key in keys.iter().rev() {
            queries.extend([key, key - 1, key + 1]);
        }

        let mut present = vec![false; queries.len()];
        let mut found = vec![false; queries.len()];
        let mut out = vec![0; queries.len()];
        let mut lower = vec![None; queries.len()];
        set.contains_batch(&queries, &mut present);
        map.lookup_batch_into(&queries, &mut out, &mut found);
        map.lower_bound_batch(&queries, &mut lower);
        for (i, &key) in queries.iter().enumerate() {
            let slot = keys.partition_point(|&k| k < key);
            let hit = keys.get(slot) == Some(&key);
            assert_eq!(present[i], hit);
            assert_eq!(found[i], hit);
            assert_eq!(out[i], if hit { values[slot] } else { 0 });
            assert_eq!(lower[i], keys.get(slot).map(|&k| (k, values[slot])));
        }
    }
}

// Each pass fills gaps between existing keys, including the first and last
// SIMD rows. A duplicate must not alter the column or its length.
#[test]
fn set_inserts_preserve_packed_neighbors() {
    for step in [1u32, 17, 100_000] {
        let keys: Vec<_> = (0..1024).rev().map(|i| u32::MAX - i * step).collect();
        let mut set = BTreeSet::new();
        for parity in [0, 1] {
            for &key in keys[parity..].iter().step_by(2) {
                assert!(set.insert(key));
                assert!(!set.insert(key));
            }
        }
        assert_eq!(set.len(), keys.len());
        assert!(set.iter().eq(keys));
    }
}

#[test]
fn halfword_map_lower_bounds_distinguish_max_from_padding() {
    for bias in [3, u64::MAX - 65_535] {
        let keys = [bias, bias + 1, bias + 65_534, bias + 65_535];
        for len in [3, 4] {
            let keys = &keys[..len];
            let map = BTreeMap::build_columns(keys, keys, 1.0);
            let queries = [
                0,
                bias - 1,
                bias,
                bias + 1,
                bias + 2,
                bias + 65_534,
                bias + 65_535,
                u64::MAX,
            ];
            let mut cursors = [Cursor::default(); 8];
            map.lower_bound_cursors(&queries, &mut cursors);
            for (q, cursor) in queries.into_iter().zip(cursors) {
                let want = keys.iter().find(|&&k| k >= q).map(|&k| (k, k));
                assert_eq!(cursor.entry(), want);
            }
        }
    }
}

// Drain full leaves past the merge threshold. The odd keys exercise
// interior erases first, then the remaining minima and parent repairs.
#[test]
fn erase_across_packed_columns_and_sibling_merges() {
    for step in [1u64, 17, 100_000, 1 << 34] {
        let keys: Vec<_> = (0..5000).rev().map(|i| u64::MAX - i * step).collect();
        let mut set = BTreeSet::from_sorted(&keys).unwrap();
        for &key in keys.iter().skip(1).step_by(2) {
            assert!(set.remove(&key));
            assert!(!set.remove(&key));
        }
        assert!(set.iter().eq(keys.iter().step_by(2).copied()));
        let mut lower = vec![None; keys.len()];
        set.lower_bound_batch(&keys, &mut lower);
        for (i, entry) in lower.into_iter().enumerate() {
            assert_eq!(entry, keys.get(i.next_multiple_of(2)).copied());
        }
        for &key in keys.iter().step_by(2) {
            assert!(set.remove(&key));
        }
        assert!(set.is_empty());
    }
}

#[test]
fn nonfinite_fill_uses_highway_leaf_occupancy() {
    let keys: Vec<_> = (0..200u64).collect();
    let height = |fill| {
        BTreeSet::from_sorted_with_fill(&keys, fill)
            .unwrap()
            .height()
    };
    for fill in [f32::NAN, f32::from_bits(u32::MAX), f32::INFINITY] {
        assert_eq!(height(fill), height(1.0));
    }
    assert_eq!(height(f32::NEG_INFINITY), height(0.1));
    assert!(height(0.1) > height(1.0));
}

#[test]
fn map_inserts_across_halfword_rows_and_the_padding_boundary() {
    let entries: Vec<_> = (0..96u32).map(|i| (i * 1024, u64::from(i))).collect();
    let mut map = BTreeMap::from_sorted_with_fill(&entries, 0.75).unwrap();
    let mut expected: std::collections::BTreeMap<_, _> = entries.into_iter().collect();
    // The last leaf accepts a real MAX offset before widening. Fill the
    // interior gaps in reverse order to force shifts and redistribution.
    let last_base = 72 * 1024;
    for key in [last_base + 65535, last_base + 65536]
        .into_iter()
        .chain((0..96).rev().map(|i| i * 1024 + 1))
    {
        for value in [u64::from(key), u64::MAX] {
            assert_eq!(map.insert(key, value), expected.insert(key, value));
        }
    }
    assert!(map.iter().map(|(k, &v)| (k, v)).eq(expected));
}

#[test]
fn map_erase_keeps_values_with_keys_through_merges() {
    // Each full halfword leaf ends in a live MAX offset. A second
    // removal must not match the sentinel that took its place.
    let halfword = |i: u64| (i / 48) * 65536 + (i % 48) * 65535 / 47;
    for key in [halfword as fn(u64) -> u64, |i| i * 100_000, |i| i << 34] {
        let entries: Vec<_> = (0..5003).map(|i| (key(i), i ^ 0xdead_beef)).collect();
        let mut map = BTreeMap::from_sorted(&entries).unwrap();
        for &(key, value) in entries.iter().skip(1).step_by(2) {
            assert_eq!(map.remove(&key), Some(value));
            assert_eq!(map.remove(&key), None);
        }
        assert!(
            map.iter()
                .map(|(k, &v)| (k, v))
                .eq(entries.iter().step_by(2).copied())
        );
        for &(key, value) in entries.iter().step_by(2) {
            assert_eq!(map.remove(&key), Some(value));
        }
        assert!(map.is_empty());
    }
}

#[test]
fn short_root_routes_the_maximum_to_the_last_live_child() {
    // More than one branch of 48-entry leaves, but just two children
    // at the root. Include both a real MAX and a group tail.
    let keys: Vec<_> = (0..1000u32).rev().map(|i| u32::MAX - 10 * i).collect();
    let values: Vec<_> = keys.iter().map(|&k| u64::from(k)).collect();
    let map = BTreeMap::build_columns(&keys, &values, 1.0);
    let queries = [
        u32::MAX,
        0,
        keys[0],
        keys[512] + 1,
        keys[998],
        keys[900],
        keys[998] + 1,
        u32::MAX,
        u32::MAX - 1,
    ];
    let mut out = [Cursor::default(); 9];
    map.lower_bound_cursors(&queries, &mut out);
    for (q, c) in queries.into_iter().zip(out) {
        let want = keys.iter().find(|&&k| k >= q).map(|&k| (k, u64::from(k)));
        assert_eq!(c.entry(), want);
    }
}
