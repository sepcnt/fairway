use fairway::btree::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Included};

#[test]
fn two_ends_can_finish_in_either_claimed_leaf() {
    for n in [0, 1, 2, 47, 48, 49, 101, 4097] {
        let entries: Vec<_> = (0..n).map(|i| (i as i64 * 17 - 200, !i)).collect();
        let tree = BTreeMap::from_sorted(&entries).unwrap();
        for pattern in [0x00_u8, 0xff, 0xaa, 0x1f, 0xe0] {
            let mut it = tree.iter();
            let mut expected = entries.as_slice();
            for i in 0..n {
                assert_eq!(it.len(), expected.len());
                let (actual, want) = if (pattern >> (i % 8)) & 1 == 0 {
                    (it.next(), expected.split_off_first())
                } else {
                    (it.next_back(), expected.split_off_last())
                };
                assert_eq!(actual, want.map(|(k, v)| (*k, v)));
            }
            assert_eq!(it.size_hint(), (0, Some(0)));
            assert_eq!(it.next_back(), None);
            assert_eq!(it.next(), None);
        }
    }
}

#[test]
fn packed_walk_preserves_each_width_and_terminal_word() {
    for step in [1_u64, 47, 80_000, 1 << 33] {
        let keys: Vec<_> = (0..4097).map(|i| u64::MAX - (4096 - i) * step).collect();
        let set = BTreeSet::from_sorted(&keys).unwrap();
        assert!(set.iter().eq(keys.iter().copied()));
        assert!(set.iter().rev().eq(keys.iter().rev().copied()));
        let values: Vec<_> = (0..keys.len())
            .map(|i| f64::from_bits(u64::MAX - i as u64))
            .collect();
        let map = BTreeMap::build_columns(&keys, &values, 0.75);
        assert!(
            map.iter().map(|(k, v)| (k, v.to_bits())).eq(keys
                .iter()
                .copied()
                .zip(values.into_iter().map(f64::to_bits)))
        );
        assert!(
            set.range((Excluded(keys[43]), Included(keys[2991])))
                .eq(keys[44..=2991].iter().copied())
        );
        assert_eq!(
            set.range((Excluded(u64::MAX), Included(u64::MAX))).next(),
            None
        );
    }
    // Full raw-u32 set leaves end at byte 492, not at a u64 boundary.
    let keys: Vec<u32> = (0..4000).map(|i| i * 100_000).collect();
    let set = BTreeSet::from_sorted(&keys).unwrap();
    assert!(set.iter().rev().eq(keys.into_iter().rev()));

    for stride in [1u32, 10, 100_000] {
        let entries: Vec<_> = (0..4000)
            .rev()
            .map(|i| (u32::MAX - i * stride, u64::from(i)))
            .collect();
        let map = BTreeMap::from_sorted(&entries).unwrap();
        assert!(map.iter().map(|(k, &v)| (k, v)).eq(entries.iter().copied()));
        assert!(
            map.iter()
                .rev()
                .map(|(k, &v)| (k, v))
                .eq(entries.into_iter().rev())
        );
    }
}

#[test]
fn map_walk_reads_keys_past_byte_255_when_values_are_narrow() {
    // A full Raw64 leaf with u32 values holds 40 entries: slot 32 starts
    // at byte 256, unlike a map whose values are as wide as its keys.
    let entries: Vec<_> = (0..81_u32).map(|i| (u64::from(i) << 33, i)).collect();
    let tree = BTreeMap::from_sorted(&entries).unwrap();
    assert!(
        tree.iter()
            .map(|(k, &v)| (k, v))
            .eq(entries.iter().copied())
    );
    assert!(
        tree.iter()
            .rev()
            .map(|(k, &v)| (k, v))
            .eq(entries.iter().rev().copied())
    );
    assert!(
        tree.range(entries[31].0..=entries[40].0)
            .map(|(k, &v)| (k, v))
            .eq(entries[31..=40].iter().copied())
    );
}

#[test]
fn set_walk_meets_in_a_partially_consumed_block() {
    let steps = [1_i64, 10, 3000, 1 << 32];
    let mut key = i64::MIN;
    let keys: Vec<_> = (0..4097)
        .map(|i| {
            key += steps[i / 512 % steps.len()];
            key
        })
        .collect();
    for n in [0, 1, 254, 255, 256, 257, keys.len()] {
        let set = BTreeSet::from_sorted(&keys[..n]).unwrap();
        let mut actual = set.iter();
        let mut expected = keys[..n].iter().copied();
        for i in 0..n {
            assert_eq!(actual.len(), expected.len());
            if (i / 63) % 3 == 1 {
                assert_eq!(actual.next_back(), expected.next_back());
            } else {
                assert_eq!(actual.next(), expected.next());
            }
        }
        assert_eq!(actual.next_back(), None);
        assert_eq!(actual.next(), None);
        let mut actual = set.iter();
        let mut expected = keys[..n].iter().copied();
        actual.nth(63);
        expected.nth(63);
        actual.nth_back(127);
        expected.nth_back(127);
        let mut rest = Vec::new();
        actual.for_each(|k| rest.push(k));
        assert!(expected.eq(rest));
    }
}

#[test]
fn set_refill_between_full_leaves_and_a_singleton() {
    let keys: Vec<_> = (0..=512).map(|i| u32::MAX - 512 + i).collect();
    let set = BTreeSet::from_sorted(&keys).unwrap();
    let mut iter = set.iter();
    assert_eq!(iter.nth(255), Some(keys[255]));
    assert_eq!(iter.next(), Some(keys[256]));
    assert_eq!(iter.next_back(), Some(keys[512]));
    assert_eq!(iter.len(), 255);
    assert!(iter.eq(keys[257..512].iter().copied()));
}

#[test]
fn fold_consumes_only_the_remaining_entries_in_order() {
    fn collect<T>(mut out: Vec<T>, x: T) -> Vec<T> {
        out.push(x);
        out
    }
    for step in [1i64, 47, 80_000, 1 << 33] {
        let keys: Vec<_> = (-320..320).map(|i| i * step).collect();
        let pairs: Vec<_> = keys.iter().map(|&k| (k, !k)).collect();
        let set = BTreeSet::from_sorted(&keys).unwrap();
        let map = BTreeMap::from_sorted(&pairs).unwrap();
        for (front, back) in [(0, 0), (1, 17), (213, 215), (319, 320), (320, 320)] {
            let (mut si, mut mi) = (set.iter(), map.iter());
            for _ in 0..front {
                si.next();
                mi.next();
            }
            for _ in 0..back {
                si.next_back();
                mi.next_back();
            }
            let left = front..keys.len() - back;
            assert_eq!(si.fold(Vec::new(), collect), keys[left.clone()]);
            assert_eq!(
                mi.map(|(k, &v)| (k, v)).fold(Vec::new(), collect),
                pairs[left]
            );
        }
    }
}

#[test]
fn sparse_leaf_fold_preserves_remaining_float_bits() {
    for step in [1, 47, 80_000, 1 << 33] {
        // Cross multiple branch levels between the two partially consumed leaves.
        let entries: Vec<_> = (0..2049)
            .rev()
            .map(|i| (u64::MAX - i * step, f64::from_bits(!i)))
            .collect();
        let tree = BTreeMap::from_sorted_with_fill(&entries, 0.1).unwrap();
        let mut walk = tree.iter().map(|(k, v)| (k, v.to_bits()));
        let mut want = entries.iter().map(|&(k, v)| (k, v.to_bits()));
        assert_eq!(walk.next_back(), want.next_back());
        assert_eq!(walk.next(), want.next());
        walk.for_each(|entry| assert_eq!(Some(entry), want.next()));
        assert_eq!(want.next(), None);
    }
}

#[test]
fn bounds_and_ranges_after_edits() {
    let mut tree = BTreeMap::new();
    let mut reference = std::collections::BTreeMap::new();
    for i in 0..3300 {
        let k = (i * 997 % 3301 - 1650) * 10_i32;
        tree.insert(k, i);
        reference.insert(k, i);
    }
    for k in (-1650..1650).step_by(3) {
        tree.remove(&(k * 10));
        reference.remove(&(k * 10));
    }
    let queries: Vec<_> = [i32::MIN]
        .into_iter()
        .chain(-16501..16502)
        .chain([i32::MAX])
        .collect();
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    tree.visit_lower_bounds(&queries, |e| lower.push(e));
    tree.visit_upper_bounds(&queries, |e| upper.push(e));
    for ((&key, lb), ub) in queries.iter().zip(lower).zip(upper) {
        let copied = |(&k, &v): (&i32, &i32)| (k, v);
        assert_eq!(tree.get(&key), reference.get(&key));
        assert_eq!(lb, reference.range(key..).next().map(copied));
        assert_eq!(tree.lower_bound(key), lb);
        assert_eq!(tree.upper_bound(key), ub);
        assert_eq!(
            ub,
            reference
                .range((Excluded(key), std::ops::Bound::Unbounded))
                .next()
                .map(copied)
        );
    }
    assert!(
        tree.range(-500..1001)
            .eq(reference.range(-500..1001).map(|(&k, v)| (k, v)))
    );
}

#[test]
fn lookup_distinguishes_live_max_from_padding() {
    for max in [255_u64, 65535, u64::from(u32::MAX), u64::MAX] {
        for (n, last) in [(2, max - 1), (2, max), (91, max - 1), (91, max)] {
            // Test a single short leaf and hits across vector blocks, with
            // the all-ones offset either live or present only in padding.
            let keys: Vec<_> = (0..n).map(|i| i * 2).chain([last]).collect();
            let entries: Vec<_> = keys
                .iter()
                .enumerate()
                .map(|(i, &k)| (k, i as i32))
                .collect();
            let map = BTreeMap::from_sorted(&entries).unwrap();
            let set = BTreeSet::from_sorted(&keys).unwrap();
            let queries: Vec<_> = (0..183).chain([max - 1, max]).collect();
            let mut batch = vec![true; queries.len() + 1];
            set.contains_batch(&queries, &mut batch);
            for (&k, &hit) in queries.iter().zip(&batch) {
                let slot = keys.binary_search(&k).ok();
                assert_eq!(map.get(&k), slot.map(|i| &entries[i].1));
                assert_eq!(set.contains(&k), slot.is_some());
                assert_eq!(hit, slot.is_some());
            }
            assert!(batch[queries.len()]);
        }
    }
}

#[test]
fn point_and_batch_lookup_on_both_sides_of_leaf_and_branch_fences() {
    // All four physical widths, including short final leaves and a live MAX.
    // 5,000 keys also exercise a binary root above other branch nodes.
    for step in [1u64, 10, 2048, 1 << 32] {
        for n in [280, 5_000] {
            let keys: Vec<_> = (0..n).rev().map(|i| u64::MAX - i * step).collect();
            let set = BTreeSet::from_sorted(&keys).unwrap();
            let queries: Vec<_> = keys
                .iter()
                .rev()
                .flat_map(|&k| [k - 1, k, k.wrapping_add(1)])
                .collect();
            let mut hits = vec![false; queries.len()];
            set.contains_batch(&queries, &mut hits);
            for (&query, hit) in queries.iter().zip(hits) {
                let expected = keys.binary_search(&query).is_ok();
                assert_eq!(set.contains(&query), expected);
                assert_eq!(hit, expected);
            }
        }
    }
}

#[test]
fn point_lookup_after_empty_to_live_transitions() {
    const EMPTY: BTreeMap<u32, u64> = BTreeMap::new();
    let mut map = EMPTY;
    assert_eq!(map.get(&7), None);
    map.insert(7, 42);
    assert_eq!(map.get(&7), Some(&42));
    assert_eq!(map.remove(&7), Some(42));
    map.insert(9, 81);

    let mut bulk = BTreeMap::from_sorted(&[(1, 10), (3, 30)]).unwrap();
    bulk.swap(&mut map);
    assert_eq!(bulk.get(&9), Some(&81));
    assert_eq!(map.get(&3), Some(&30));
    bulk.clear();
    bulk.insert(2, 20);
    assert_eq!(bulk.get(&2), Some(&20));
    assert_eq!(bulk.get(&9), None);
}
