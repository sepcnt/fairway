use fairway::btree::{BTreeMap, BTreeSet, Entry};
use std::ops::Bound::Excluded;

#[test]
fn collected_and_inserted_maps_keep_the_last_value() {
    let rows = [(3u32, 1u64), (0, 9), (3, 2), (u32::MAX, 0), (0, 8)];
    let map: BTreeMap<_, _> = rows.into_iter().collect();
    assert_eq!(map.get(&3), Some(&2));
    assert_eq!(BTreeMap::from(rows)[&3], 2);
    assert!(BTreeSet::from([3u32, 0, 3, u32::MAX]).iter().eq(map.keys()));
    assert!(core::ptr::eq(map.values().next().unwrap(), &map[&0]));
    assert!(map.range(0..=3).eq([(0, &8), (3, &2)]));
    assert_eq!(map.first_key_value(), Some((0, &8)));
    assert_eq!(map.last_key_value(), Some((u32::MAX, &0)));
    assert!(map.keys().eq([0, 3, u32::MAX]));
    assert!(map.values().rev().copied().eq([0, 2, 8]));
    let mut other = BTreeMap::new();
    other.extend(rows);
    assert!(other.iter().eq(&map));
    let mut wide: BTreeMap<_, _> = [(i64::MIN, 1), (0, 0), (i64::MIN, 3)].into_iter().collect();
    assert_eq!(wide.remove(&i64::MIN), Some(3));
    let columns = BTreeMap::build_columns(&[3, 3], &[1, 2], 1.0);
    assert_eq!(columns.get(&3), Some(&1));
}

#[test]
fn entry_defers_creation_and_mutates_packed_leaves() {
    let mut map = BTreeMap::<i32, u64>::new();
    for i in 0..4500 {
        let key = (i * 1733 % 4501) - 2000;
        *map.entry(key)
            .or_insert_with_key(|&k| k.unsigned_abs() as u64) += 1;
    }
    for i in 0..4500 {
        let key = (i * 1733 % 4501) - 2000;
        let v = map
            .entry(key)
            .and_modify(|v| *v += 10)
            .or_insert_with(|| panic!("occupied"));
        assert_eq!(*v, key.unsigned_abs() as u64 + 11);
    }
    assert_eq!(map.len(), 4500);
    let key = i32::MAX;
    let Entry::Vacant(e) = map.entry(key) else {
        panic!()
    };
    *e.insert(8) += 1;
    let Entry::Occupied(mut e) = map.entry(key) else {
        panic!()
    };
    assert_eq!(e.insert(77), 9);
    assert_eq!(e.get(), &77);
    *e.into_mut() = 3;
    assert_eq!(map.get(&key), Some(&3));
    *map.get_mut(&key).unwrap() = 4;
    assert_eq!(map.remove(&key), Some(4));
    assert_eq!(map.entry(key).or_default(), &0);
}

#[test]
fn consuming_walk_can_meet_in_a_partially_drained_leaf() {
    for n in [0, 1, 2, 33, 128, 1023, 23017] {
        let data: Vec<_> = (0..n).map(|i| (i as u64 * 11, i as u32)).collect();
        let map: BTreeMap<_, _> = data.iter().copied().collect();
        if n > 1 {
            let mut values = map.values();
            assert_eq!(values.next(), Some(&data[0].1));
            assert_eq!(values.next_back(), Some(&data[n - 1].1));
            assert_eq!(values.len(), n - 2);
            assert_eq!(
                values.copied().collect::<Vec<_>>(),
                (1..n as u32 - 1).collect::<Vec<_>>()
            );
        }
        let mut set: BTreeSet<_> = map.keys().collect();
        assert_eq!(set.first(), data.first().map(|x| x.0));
        assert_eq!(set.last(), data.last().map(|x| x.0));
        assert!(map.keys().eq(&set));
        let mut it = map.into_iter();
        let mut expected = data.iter().copied();
        for i in 0..n {
            assert_eq!(it.len(), n - i);
            if i % 3 == 0 {
                assert_eq!(it.next_back(), expected.next_back());
            } else {
                assert_eq!(it.next(), expected.next());
            }
        }
        assert_eq!(it.next(), None);
        assert_eq!(it.next_back(), None);
        set.extend([u64::MAX, u64::MAX]);
        assert!(set.contains(&u64::MAX));
        assert!(set.remove(&u64::MAX));
        assert!(set.into_iter().rev().eq(data.iter().rev().map(|x| x.0)));
    }
}

#[test]
#[should_panic(expected = "reversed range")]
fn reversed_range_panics() {
    let set = BTreeSet::build(&[1, 2, 3]);
    let _ = set.range((Excluded(3), std::ops::Bound::Included(2)));
}

#[test]
#[should_panic(expected = "exclusive range")]
fn doubly_excluded_same_endpoint_panics() {
    let map = BTreeMap::build(&[(1u32, 1u64)]);
    let _ = map.range((Excluded(1), Excluded(1)));
}

#[test]
fn ranges_meet_from_either_end() {
    use std::ops::Bound::{Included, Unbounded};
    let rows = (0..8192).map(|n| (3 * n - 10000, n as u64));
    let map: BTreeMap<i32, u64> = rows.clone().collect();
    let reference: std::collections::BTreeMap<_, _> = rows.collect();
    let set: BTreeSet<_> = map.keys().collect();
    for bounds in [
        (Unbounded, Unbounded),
        (Included(i32::MIN), Excluded(i32::MAX)),
        (Excluded(-10000), Included(-9001)),
        (Included(-133), Excluded(520)),
        (Included(-1), Included(-1)),
        (Excluded(-1), Included(-1)),
        (Unbounded, Excluded(-10000)),
        (Included(i32::MAX), Unbounded),
    ] {
        let expected = || reference.range(bounds).map(|(&k, v)| (k, v));
        assert!(set.range(bounds).rev().eq(expected().rev().map(|(k, _)| k)));
        let mut keys = Vec::new();
        set.range(bounds).for_each(|k| keys.push(k));
        assert!(keys.into_iter().eq(expected().map(|(k, _)| k)));
        let mut work = map.range(bounds);
        let mut other = expected();
        for step in 0.. {
            let (a, b) = if step % 3 == 0 {
                (work.next(), other.next())
            } else {
                (work.next_back(), other.next_back())
            };
            assert_eq!(a, b);
            if step < 4 {
                let mut entries = Vec::new();
                work.clone().for_each(|pair| entries.push(pair));
                assert!(entries.into_iter().eq(other.clone()));
            }
            if b.is_none() {
                break;
            }
        }
        assert_eq!(work.next(), None);
        assert_eq!(work.next_back(), None);
    }
}

#[test]
fn map_and_set_endpoints_match_std_through_root_collapse() {
    for direction in [0, 1, 2] {
        let keys: Vec<i64> = (0..7000i64)
            .map(|i| match i {
                0 => i64::MIN,
                6999 => i64::MAX,
                _ => ((i / 211) << 37) + i * 17 - (1 << 39),
            })
            .collect();
        let mut map = BTreeMap::new();
        let mut reference = std::collections::BTreeMap::new();
        let mut set = BTreeSet::new();
        for i in 0..keys.len() {
            let k = keys[i * 1979 % keys.len()];
            map.insert(k, i as u64);
            reference.insert(k, i as u64);
            set.insert(k);
        }
        for i in 0..keys.len() {
            let front = direction == 0 || (direction == 2 && i % 2 == 0);
            let expected = if front {
                reference.pop_first()
            } else {
                reference.pop_last()
            };
            assert_eq!(
                if front {
                    map.pop_first()
                } else {
                    map.pop_last()
                },
                expected
            );
            assert_eq!(
                if front {
                    set.pop_first()
                } else {
                    set.pop_last()
                },
                expected.map(|(k, _)| k)
            );
            assert_eq!(map.len(), reference.len());
            assert_eq!(set.len(), reference.len());
            if let Some((&key, &value)) = reference.first_key_value() {
                assert_eq!(map.get_key_value(&key), Some((key, &value)));
                assert_eq!(set.get(&key), Some(key));
            }
        }
        assert!(map.is_empty() && set.is_empty());
        assert_eq!(map.pop_first(), None);
        assert_eq!(set.pop_last(), None);
        map.insert(-1, 7);
        assert_eq!(map.pop_last(), Some((-1, 7)));
    }
}

#[test]
fn borrowed_extend_lookup_and_removal() {
    let source = std::collections::BTreeMap::from([(0u32, 5i32), (3, -4), (u32::MAX, 7)]);
    let mut map = BTreeMap::new();
    map.extend(&source);
    let mut copy = BTreeMap::from([(3, -1)]);
    copy.extend(&map);
    assert_eq!(copy.get_key_value(&3), Some((3, &-4)));
    *copy.get_mut(&3).unwrap() = 31;
    assert_eq!(copy.get_mut(&4), None);
    assert_eq!(copy.remove_entry(&3), Some((3, 31)));
    assert_eq!(copy.remove_entry(&3), None);
    assert!(copy.into_keys().rev().eq([u32::MAX, 0]));
    assert!(map.into_values().eq([5, -4, 7]));
    let mut set = BTreeSet::new();
    set.extend(source.keys());
    assert_eq!(set.take(&3), Some(3));
    assert_eq!(set.take(&3), None);
    assert_eq!(set.replace(3), None);
    assert_eq!(set.replace(3), Some(3));
    assert!(set.into_iter().eq(source.into_keys()));
}

#[test]
fn get_mut_and_remove_after_mixed_end_pops() {
    let mut m: BTreeMap<u32, i64> = (0..9000).map(|k| (k, -i64::from(k))).collect();
    for i in 0..3000 {
        assert_eq!(m.pop_first(), Some((i, -i64::from(i))));
        let k = 8999 - i;
        *m.get_mut(&k).unwrap() = 1;
        assert_eq!(m.pop_last(), Some((k, 1)));
        let middle = 3000 + (i * 127 % 3000);
        assert_eq!(m.remove_entry(&middle), Some((middle, -i64::from(middle))));
    }
    assert!(m.is_empty());
}

#[test]
fn mutable_iteration_keeps_both_ends_disjoint() {
    for n in [0, 1, 65, 8192] {
        for stride in [1i64, 10, 100_000, 1 << 34] {
            let sorted: Vec<_> = (0..n)
                .map(|i| ((i as i64 - 4096) * stride, i as u64))
                .collect();
            let mut map = BTreeMap::from_sorted(&sorted).unwrap();
            let mut iter = map.iter_mut();
            let mut held = Vec::new();
            for i in 0..n {
                assert_eq!(iter.len(), n - i);
                let (slot, item) = if i % 2 == 0 {
                    (i / 2, iter.next())
                } else {
                    (n - 1 - i / 2, iter.next_back())
                };
                let (key, value) = item.unwrap();
                assert_eq!((key, *value), sorted[slot]);
                held.push((key, value));
            }
            assert_eq!(iter.len(), 0);
            assert_eq!(iter.next(), None);
            assert_eq!(iter.next_back(), None);
            for (k, v) in held {
                *v = k as u64;
            }
            for v in map.values_mut().rev() {
                *v ^= 1;
            }
            for (k, v) in &mut map {
                assert_eq!(*v, (k as u64) ^ 1);
                *v = 42;
            }
            assert!(map.values().all(|&v| v == 42));
        }
    }
}

#[test]
fn mutable_unit_values_do_not_truncate_key_columns() {
    let mut map: BTreeMap<u32, ()> = (0..4000).map(|i| (i, ())).collect();
    assert!(map.iter_mut().map(|(k, _)| k).eq(0..4000));
    assert_eq!(map.values_mut().rev().count(), 4000);
}

#[test]
fn shuffled_bulk_build_preserves_duplicate_order_across_leaves() {
    let rows: Vec<_> = (0..9007u64)
        .map(|i| (((i * 1759) % 4099) as i32 * 100_003 - 200_000_000, i))
        .collect();
    let last: std::collections::BTreeMap<_, _> = rows.iter().copied().collect();
    let first: std::collections::BTreeMap<_, _> = rows.iter().rev().copied().collect();
    let (keys, values): (Vec<_>, Vec<_>) = rows.iter().copied().unzip();
    for fill in [0.1, 0.8, 1.0] {
        let map = BTreeMap::build_with_fill(&rows, fill);
        assert!(map.iter().eq(last.iter().map(|(&k, v)| (k, v))));
        let columns = BTreeMap::build_columns(&keys, &values, fill);
        assert!(columns.iter().eq(first.iter().map(|(&k, v)| (k, v))));
    }
}

#[test]
fn range_mut_yields_disjoint_values_with_std_bounds() {
    use std::ops::Bound::{Excluded, Included, Unbounded};
    for n in [0, 1, 49, 1400, 20000] {
        let rows: Vec<_> = (0..n).map(|i| ((i as i64 - 800) * 17, i as u64)).collect();
        let mut map = BTreeMap::from_sorted(&rows).unwrap();
        let mut reference: std::collections::BTreeMap<_, _> = rows.iter().copied().collect();
        let bounds = [
            (Unbounded, Unbounded),
            (Unbounded, Excluded(-800 * 17)),
            (Included(-800 * 17), Included(-800 * 17)),
            (Excluded(-799 * 17), Included(-795 * 17)),
            (Included(-800 * 17 + 15), Excluded(-800 * 17 + 16)),
            (Included(-10001), Excluded(-990)),
            (Excluded(-8501), Excluded(150000)),
            (Included(0), Excluded(0)),
            (Excluded(0), Included(0)),
            (Excluded(170), Unbounded),
            (Included(i64::MAX), Unbounded),
            (Excluded(i64::MIN), Included(i64::MAX)),
        ];
        for range in bounds {
            let mut actual = map.range_mut(range);
            let mut expected = reference.range_mut(range);
            let mut held = Vec::new();
            loop {
                let (pair, want) = if held.len() % 3 == 0 {
                    (actual.next_back(), expected.next_back())
                } else {
                    (actual.next(), expected.next())
                };
                let Some((&k, v)) = want else {
                    assert!(pair.is_none());
                    break;
                };
                let (key, value) = pair.unwrap();
                assert_eq!((key, *value), (k, *v));
                *v += k.unsigned_abs();
                held.push((key, value));
            }
            assert_eq!(actual.next(), None);
            assert_eq!(actual.next_back(), None);
            for (k, v) in held {
                *v += k.unsigned_abs();
            }
        }
        assert!(map.into_iter().eq(reference));
    }
}

#[test]
fn range_mut_after_wide_key_merges() {
    let mut map = BTreeMap::new();
    let mut reference = std::collections::BTreeMap::new();
    for i in 0..5000u64 {
        let k = (i * 1831 % 5000) * 4294967311;
        map.insert(k, i);
        reference.insert(k, i);
    }
    for i in 0..4100u64 {
        let k = (i * 919 % 5000) * 4294967311;
        assert_eq!(map.remove_entry(&k), reference.remove_entry(&k));
    }
    for i in (0..5000u64).step_by(7) {
        let r = i * 4294967311..(i + 12) * 4294967311;
        let a = map.range_mut(r.clone()).rev().map(|(k, v)| {
            *v += 1;
            (k, *v)
        });
        let b = reference.range_mut(r).rev().map(|(&k, v)| {
            *v += 1;
            (k, *v)
        });
        assert!(a.eq(b));
    }
    assert!(map.into_iter().eq(reference));
}

#[test]
#[should_panic]
fn range_mut_rejects_reversed_bounds() {
    let mut map = BTreeMap::from([(0u32, ())]);
    let _ = map.range_mut((std::ops::Bound::Included(2), std::ops::Bound::Included(1)));
}

#[test]
#[should_panic]
fn range_mut_rejects_equal_exclusive_bounds() {
    use std::ops::Bound::Excluded;
    let mut map = BTreeMap::from([(3u64, ())]);
    let _ = map.range_mut((Excluded(3), Excluded(3)));
}

#[test]
fn partial_consumption_then_fold_respects_both_edges() {
    for stride in [1u64, 40, 90_000, 1 << 35] {
        let mut map: BTreeMap<_, _> = (0..5100).map(|i| (i * stride, i)).collect();
        let mut range = map.range_mut(11 * stride..=5002 * stride);
        assert_eq!(range.next().unwrap().0, 11 * stride);
        assert_eq!(range.next_back().unwrap().0, 5002 * stride);
        let end = range.fold(12, |i, (k, v)| {
            assert_eq!(k, i * stride);
            *v += 1;
            i + 1
        });
        assert_eq!(end, 5002);
        let mut values = map.values_mut();
        *values.next().unwrap() = 123;
        *values.next_back().unwrap() = 456;
        values.for_each(|v| *v += 2);
        map.iter_mut().for_each(|(k, v)| {
            let i = k / stride;
            let expected = match i {
                0 => 123,
                5099 => 456,
                12..=5001 => i + 3,
                _ => i + 2,
            };
            assert_eq!(*v, expected);
        });
    }
}

#[test]
fn packed_collection_traits_compare_contents_not_layout() {
    let rows: Vec<_> = (0..450u32).map(|k| (k, 450 - k)).collect();
    let mut inserted = BTreeMap::new();
    inserted.extend(rows.iter().rev().copied());
    let bulk = BTreeMap::from_sorted_with_fill(&rows, 0.4).unwrap();
    assert_eq!(inserted, bulk);
    assert_eq!(
        format!("{inserted:?}"),
        format!(
            "{:?}",
            rows.iter()
                .copied()
                .collect::<std::collections::BTreeMap<_, _>>()
        )
    );
    *inserted.get_mut(&299).unwrap() = 0;
    assert!(inserted < bulk);
    assert_eq!(inserted.cmp(&bulk), std::cmp::Ordering::Less);
    let a = BTreeSet::from([3, 1, 2]);
    assert_eq!(a, BTreeSet::from([1, 2, 3]));
    assert!(a < BTreeSet::from([1, 2, 4]));
    assert_eq!(format!("{a:?}"), "{1, 2, 3}");
    let nan = BTreeMap::from([(0i64, f32::NAN)]);
    assert_ne!(nan, nan);
    assert_eq!(nan.partial_cmp(&nan), None);
}

#[test]
fn retain_visits_once_in_order_and_reuses_the_tree() {
    for stride in [1i64, 41, 300_000, 1 << 35] {
        let rows: Vec<_> = (0..14000u64)
            .map(|i| ((i as i64 - 7000) * stride, i))
            .collect();
        let mut m = BTreeMap::from_sorted(&rows).unwrap();
        let mut std: std::collections::BTreeMap<_, _> = rows.iter().copied().collect();
        let mut set: BTreeSet<_> = m.keys().collect();
        for step in [1, 2, 7, 100] {
            let mut seen = Vec::new();
            let keep = |k: i64| (k / stride) % step == 0;
            m.retain(|&k, v| {
                seen.push(k);
                *v += 5;
                keep(k)
            });
            assert!(seen.into_iter().eq(std.keys().copied()));
            set.retain(|&k| keep(k));
            std.retain(|&k, v| {
                *v += 5;
                keep(k)
            });
            assert_eq!(std.len(), m.len());
            assert!(m.iter().eq(std.iter().map(|(&k, v)| (k, v))));
            assert!(set.iter().eq(std.keys().copied()));
            for (&k, v) in &std {
                assert_eq!(m.get(&k), Some(v));
                assert!(set.contains(&k));
            }
            for i in -100..100 {
                let k = i * stride + 1;
                assert_eq!(m.insert(k, 2), std.insert(k, 2));
                set.insert(k);
            }
            for i in -400..400 {
                let k = i * stride;
                assert_eq!(m.remove_entry(&k), std.remove_entry(&k));
                set.remove(&k);
            }
        }
        m.retain(|_, _| false);
        set.retain(|_| false);
        assert!(m.is_empty() && set.is_empty());
        m.retain(|_, _| unreachable!());
        m.insert(i64::MAX, 8);
        assert_eq!(m.pop_first(), Some((i64::MAX, 8)));
    }
}

#[test]
fn retain_keeps_extreme_keys_and_zero_sized_values() {
    let mut m: BTreeMap<u32, ()> = (0..10000).chain([u32::MAX]).map(|k| (k, ())).collect();
    m.retain(|k, _| *k % 257 == 0 || *k == u32::MAX);
    assert!(m.keys().eq((0..10000).step_by(257).chain([u32::MAX])));
    assert!(m.contains_key(&u32::MAX));
    let mut map: BTreeMap<i64, u32> = [(i64::MIN, 10), (-1, 2), (i64::MAX, 0)].into();
    map.retain(|_, v| *v == 0);
    assert_eq!(map.pop_last(), Some((i64::MAX, 0)));
}

#[test]
fn retain_predicate_panic_leaves_the_index_usable() {
    let mut map: BTreeMap<u32, i64> = (0..1000).map(|k| (k, 0)).collect();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        map.retain(|&k, v| {
            if k == 501 {
                panic!("predicate")
            }
            *v = 1;
            k % 3 == 0
        });
    }));
    assert!(result.is_err());
    assert_eq!(map.get(&300), Some(&1));
    assert_eq!(map.get(&777), Some(&0));
    assert_eq!(map.len(), map.iter().count());
    assert_eq!(map.remove_entry(&999), Some((999, 0)));
    map.retain(|_, v| *v == 0);
    assert!(map.keys().eq(501..999));
}

#[test]
fn borrowed_iterator_clones_keep_independent_positions() {
    fn check<T: std::fmt::Debug + PartialEq>(
        mut iter: impl DoubleEndedIterator<Item = T> + std::iter::FusedIterator + Clone,
    ) {
        let _ = iter.next();
        let _ = iter.next_back();
        let mut copy = iter.clone();
        let front = copy.next();
        let back = iter.next_back();
        assert_eq!(front, iter.next());
        assert_eq!(back, copy.next_back());
        assert!(iter.eq(copy));
    }
    let map: BTreeMap<_, _> = (0..5000u32).map(|i| (i, i * 11)).collect();
    let set: BTreeSet<_> = map.keys().collect();
    check(map.iter());
    check(map.keys());
    check(map.values());
    check(map.range(25..3500));
    check(set.iter());
    check(set.range(77..=4097));
}

#[test]
fn split_off_and_append_keep_both_trees_mutable() {
    for stride in [1i64, 40, 100_000, 1 << 35] {
        let data: Vec<_> = (-5000..5000).map(|v| (v * stride, v)).collect();
        for cut in [
            -5001 * stride,
            -5000 * stride,
            -4999 * stride,
            -4720 * stride,
            -1,
            0,
            1,
            27 * stride,
            4999 * stride,
            5001 * stride,
        ] {
            let mut left = BTreeMap::from_sorted(&data).unwrap();
            let mut set: BTreeSet<_> = left.keys().collect();
            let mut right = left.split_off(&cut);
            let mut high = set.split_off(&cut);
            let at = data.partition_point(|&(k, _)| k < cut);
            for (m, s, want) in [(&left, &set, &data[..at]), (&right, &high, &data[at..])] {
                assert_eq!(m.len(), want.len());
                assert_eq!(s.len(), want.len());
                assert!(m.iter().rev().eq(want.iter().rev().map(|(k, v)| (*k, v))));
                assert!(s.iter().eq(want.iter().map(|p| p.0)));
                for (k, v) in want {
                    assert_eq!(m.get(k), Some(v));
                    assert!(s.contains(k));
                }
            }
            left.append(&mut right);
            high.append(&mut set);
            assert!(right.is_empty() && set.is_empty());
            assert!(left.iter().eq(data.iter().map(|(k, v)| (*k, v))));
            assert!(high.iter().eq(left.keys()));
            for &(k, v) in data.iter().step_by(179) {
                assert_eq!(left.remove_entry(&k), Some((k, v)));
                assert!(high.remove(&k));
                assert_eq!(left.insert(k, v), None);
                assert!(high.insert(k));
            }
            right.insert(cut, 1);
            set.insert(cut);
            assert_eq!(right.pop_last(), Some((cut, 1)));
            assert_eq!(set.pop_first(), Some(cut));
        }
    }
}

#[test]
fn append_overlapping_keys_keeps_other_values() {
    let mut a: BTreeMap<u32, u64> = (0..12001)
        .step_by(2)
        .chain([u32::MAX])
        .map(|k| (k, 0))
        .collect();
    let mut b: BTreeMap<_, _> = (0..15000)
        .step_by(3)
        .chain([u32::MAX])
        .map(|k| (k, 1u64))
        .collect();
    let mut s: BTreeSet<_> = a.keys().collect();
    let mut t: BTreeSet<_> = b.keys().collect();
    let mut want: std::collections::BTreeMap<_, _> =
        a.iter().chain(&b).map(|(k, &v)| (k, v)).collect();
    a.append(&mut b);
    s.append(&mut t);
    assert!(b.is_empty() && t.is_empty());
    assert!(a.iter().eq(want.iter().map(|(&k, v)| (k, v))));
    assert!(s.iter().eq(want.keys().copied()));
    for k in [u32::MAX, 0, 300, 999, 12000] {
        assert_eq!(a.remove_entry(&k), want.remove_entry(&k));
        assert!(s.remove(&k));
    }
    let mut same = a.clone();
    a.append(&mut same);
    assert_eq!(a.len(), want.len());
    assert!(same.is_empty());
}

#[test]
fn split_extremes_and_rejoin_across_gaps() {
    let mut m = BTreeMap::<i64, u32>::new();
    assert!(m.split_off(&0).is_empty());
    for (i, k) in [i64::MIN, -100, -1, 0, 1, 100, i64::MAX]
        .into_iter()
        .enumerate()
    {
        m.insert(k, i as u32);
    }
    let expected = m.clone();
    for k in [i64::MIN, -101, -100, -2, -1, 0, 1, 2, i64::MAX] {
        let mut right = m.split_off(&k);
        assert!(m.keys().all(|x| x < k));
        assert!(right.keys().all(|x| x >= k));
        m.append(&mut right);
        assert_eq!(m, expected);
    }
}

#[test]
fn split_sparse_branches_then_edit_both_borders() {
    // A low fill makes several full branch levels and cuts on either
    // side of a single-child fringe. Include gaps between stored keys.
    let rows: Vec<_> = (0..20000u32).map(|k| (k * 997, k as u64)).collect();
    for i in [
        1, 4, 5, 68, 69, 1155, 1156, 1157, 19651, 19652, 19653, 19999, 14567, 5555,
    ] {
        let mut map = BTreeMap::from_sorted_with_fill(&rows, 0.1).unwrap();
        let mut expected: std::collections::BTreeMap<_, _> = rows.iter().copied().collect();
        let cut = i * 997 - 37;
        let mut upper = map.split_off(&cut);
        let mut right = expected.split_off(&cut);
        for (side, reference) in [(&mut map, &mut expected), (&mut upper, &mut right)] {
            for _ in 0..57 {
                assert_eq!(side.pop_first(), reference.pop_first());
                assert_eq!(side.pop_last(), reference.pop_last());
            }
            assert_eq!(side.len(), reference.len());
            assert!(side.iter().eq(reference.iter().map(|(&k, v)| (k, v))));
        }
        for k in cut - 30..cut + 30 {
            if k < cut {
                assert_eq!(map.insert(k, 8), expected.insert(k, 8));
            } else {
                assert_eq!(upper.insert(k, 7), right.insert(k, 7));
            }
        }
        for k in cut - 30..cut + 30 {
            assert_eq!(map.get(&k), expected.get(&k));
            assert_eq!(upper.get(&k), right.get(&k));
        }
        map.append(&mut upper);
        expected.append(&mut right);
        assert!(map.iter().eq(expected.iter().map(|(&k, v)| (k, v))));
    }
}

#[test]
fn split_after_erasing_interior_leaf_minima() {
    for stride in [1u64, 75, 100_001, 1 << 35] {
        let rows: Vec<_> = (0..8000).map(|v| (v * stride, v)).collect();
        let mut m = BTreeMap::from_sorted_with_fill(&rows, 0.2).unwrap();
        let mut reference: std::collections::BTreeMap<_, _> = rows.iter().copied().collect();
        // Leave the outer minima intact while collapsing interior siblings.
        for &(k, _) in &rows[113..7501] {
            assert_eq!(m.remove_entry(&k), reference.remove_entry(&k));
        }
        let mut other = m.split_off(&(5000 * stride));
        let mut upper = reference.split_off(&(5000 * stride));
        for v in [114, 2500, 4999, 5000, 5001, 7499] {
            let (tree, want) = if v < 5000 {
                (&mut m, &mut reference)
            } else {
                (&mut other, &mut upper)
            };
            assert_eq!(tree.insert(v * stride, v), want.insert(v * stride, v));
        }
        m.append(&mut other);
        reference.append(&mut upper);
        assert!(m.iter().eq(reference.iter().map(|(&k, v)| (k, v))));
        for (k, v) in reference {
            assert_eq!(m.get(&k), Some(&v));
        }
    }
}

#[test]
fn set_algebra_matches_std_on_packed_and_sparse_inputs() {
    fn check<I: Iterator<Item = i64> + Clone + core::iter::FusedIterator>(
        mut got: I,
        want: Vec<i64>,
    ) {
        let (min, max) = got.size_hint();
        assert!(min <= want.len() && max.is_none_or(|n| n >= want.len()));
        assert_eq!(got.next(), want.first().copied());
        let mut copy = got.clone();
        assert!(got.by_ref().eq(want.iter().skip(1).copied()));
        assert_eq!(got.next(), None);
        assert!(copy.by_ref().eq(want.into_iter().skip(1)));
    }
    for stride in [1i64, 75, 900_000, 1 << 35] {
        for (n, m) in [
            (0, 0),
            (1, 0),
            (0, 3),
            (7, 7),
            (3000, 1),
            (31, 4200),
            (7500, 7300),
        ] {
            let a: std::collections::BTreeSet<_> =
                (0..n).map(|i| (i - 2000) * stride * 2).collect();
            let b: std::collections::BTreeSet<_> =
                (0..m).map(|i| (i - 2000) * stride * 3).collect();
            let left: BTreeSet<_> = a.iter().copied().collect();
            let right: BTreeSet<_> = b.iter().copied().collect();
            check(left.union(&right), a.union(&b).copied().collect());
            check(
                left.intersection(&right),
                a.intersection(&b).copied().collect(),
            );
            check(
                left.symmetric_difference(&right),
                a.symmetric_difference(&b).copied().collect(),
            );
            check(left.difference(&right), a.difference(&b).copied().collect());
            assert!((&left | &right).iter().eq(&a | &b));
            assert!((&left & &right).iter().eq(&a & &b));
            assert!((&left ^ &right).iter().eq(&a ^ &b));
            assert!((&left - &right).iter().eq(&a - &b));
            assert_eq!(left.is_disjoint(&right), a.is_disjoint(&b));
            assert_eq!(left.is_subset(&right), a.is_subset(&b));
            assert_eq!(left.is_superset(&right), a.is_superset(&b));
            assert!(left.is_subset(&left));
            assert!((&left - &left).is_empty());
        }
    }
    let a = BTreeSet::from([i64::MIN, 0, i64::MAX]);
    let b = BTreeSet::from([-1, 1]);
    assert!(a.is_disjoint(&b));
    assert!((&a | &b).is_superset(&a));
    assert!(
        a.symmetric_difference(&b)
            .eq([i64::MIN, -1, 0, 1, i64::MAX])
    );
}

#[test]
fn split_and_remove_through_small_root_transitions() {
    for n in [1, 2, 30, 54, 55, 256, 513, 918, 919, 1024, 1782] {
        let initial: BTreeMap<u32, u64> = (0..n).map(|k| (k, k as u64)).collect();
        for cut in [0, 1, n / 2, n - 1, n] {
            let mut left = initial.clone();
            let mut right = left.split_off(&cut);
            for k in (0..n).rev().step_by(2).chain((0..n - 1).rev().step_by(2)) {
                let map = if k < cut { &mut left } else { &mut right };
                assert_eq!(map.remove_entry(&k), Some((k, k as u64)));
            }
            assert!(left.is_empty() && right.is_empty());
            assert_eq!((left.height(), right.height()), (0, 0));
        }
    }
}

#[test]
fn erase_live_sentinel_next_to_packed_padding() {
    // Leave each leaf below capacity so MAX has identical padding neighbors.
    for (span, cap) in [(255u32, 54), (65535, 48)] {
        let keys: Vec<_> = (0..32)
            .flat_map(|i| {
                let first = i * 100_000;
                (first..first + cap - 1).chain([first + span])
            })
            .collect();
        let mut map: BTreeMap<_, _> = keys.iter().map(|&k| (k, k as u64)).collect();
        for i in 0..32 {
            let interior = i * 100_000 + 2;
            assert_eq!(map.remove(&interior), Some(interior as u64));
            let k = i * 100_000 + span;
            assert_eq!(map.remove_entry(&k), Some((k, k as u64)));
            assert_eq!(map.remove_entry(&k), None);
            assert_eq!(map.insert(k, k as u64), None);
            map.insert(interior, interior as u64);
        }
        assert!(map.keys().eq(keys));
    }
}

#[test]
fn insert_entry_tracks_values_across_splits_and_replacements() {
    use std::collections::BTreeMap as Std;
    for stride in [1i64, 270, 70000, 1 << 35] {
        let mut map = BTreeMap::new();
        let mut want = Std::new();
        for i in 0..2003i64 {
            let key = (i * 239 % 2003 - 1001) * stride;
            let mut e = map.entry(key).insert_entry(i);
            assert_eq!(e.key(), &key);
            assert_eq!(e.insert(i + 1), i);
            *e.get_mut() *= 2;
            want.insert(key, 2 * (i + 1));
        }
        for i in 0..2003i64 {
            let key = (i * 349 % 2003 - 1001) * stride;
            let Entry::Occupied(e) = map.entry(key) else {
                panic!()
            };
            assert_eq!(e.get(), &want[&key]);
            assert_eq!(map.remove_entry(&key), want.remove_entry(&key));
            assert_eq!(map.len(), want.len());
        }
        assert_eq!(map.height(), 0);
    }
}

#[test]
fn edge_entries_edit_both_ends_after_split() {
    let mut a: BTreeMap<_, _> = (0..7000u32).map(|i| (i * 13, i as u64)).collect();
    let mut b = a.split_off(&42000);
    for map in [&mut a, &mut b] {
        let mut want: std::collections::BTreeMap<_, _> = map.iter().map(|(k, &v)| (k, v)).collect();
        while !want.is_empty() {
            let front = want.len() % 2 == 0;
            let mut got = if front {
                map.first_entry()
            } else {
                map.last_entry()
            }
            .unwrap();
            let mut reference = if front {
                want.first_entry()
            } else {
                want.last_entry()
            }
            .unwrap();
            assert_eq!(got.key(), reference.key());
            *got.get_mut() += 100;
            *reference.get_mut() += 100;
            let expected = reference.remove_entry();
            assert_eq!(
                if front {
                    map.pop_first()
                } else {
                    map.pop_last()
                },
                Some(expected)
            );
        }
        assert!(map.first_entry().is_none());
        assert!(map.last_entry().is_none());
        assert_eq!(map.height(), 0);
    }
}

#[test]
fn vacant_and_existing_insert_entry_replace_in_place() {
    let mut map = BTreeMap::<u64, i32>::new();
    let Entry::Vacant(e) = map.entry(u64::MAX) else {
        panic!()
    };
    *e.insert_entry(7).into_mut() += 1;
    assert_eq!(map.last_entry().unwrap().get(), &8);
    let e = map.entry(u64::MAX).insert_entry(11);
    assert_eq!(e.get(), &11);
    assert_eq!(map.remove_entry(&u64::MAX), Some((u64::MAX, 11)));
    assert!(map.is_empty());
}

#[test]
fn wide_key_erasure_preserves_live_maxima_and_value_bits() {
    macro_rules! check {
        ($ty:ty, $step:expr) => {{
            let data: Vec<_> = (0..2000)
                .rev()
                .map(|i| {
                    (
                        <$ty>::MAX - i as $ty * $step,
                        f32::from_bits(0x7fc00000 + i),
                    )
                })
                .collect();
            let mut map = BTreeMap::from_sorted(&data).unwrap();
            for i in 0..data.len() {
                let (k, value) = data[(i * 137 + 1998) % data.len()];
                assert_eq!(map.remove(&k).unwrap().to_bits(), value.to_bits());
                assert!(map.remove(&k).is_none());
            }
            assert!(map.is_empty());
        }};
    }
    check!(u32, 1_000_003);
    check!(u64, 1_000_003);
    check!(u64, 1 << 40);
}

#[test]
fn extract_if_matches_std_through_merges_and_partial_consumption() {
    use std::collections::BTreeMap as Std;
    for stride in [1i64, 503, 1 << 22, 1 << 36] {
        let data: Vec<_> = (-6000..6000).map(|i| (i * stride, i as i32)).collect();
        let mut ours = BTreeMap::from_sorted(&data).unwrap();
        let mut reference: Std<_, _> = data.iter().copied().collect();
        for (lo, hi, stop, modulus) in [
            (-5000, 4200, 0, 1),
            (-4000, 2000, 127, 3),
            (-5023, 5007, 7000, 17),
            (-5513, 5999, 2600, 2),
            (-6001, 6001, 12000, 1),
        ] {
            let range = (
                Excluded(lo * stride),
                std::ops::Bound::Included(hi * stride),
            );
            let pred = |k: &i64, v: &mut i32| {
                *v += 33;
                (k / stride) % modulus == 0
            };
            let left = ours.extract_if(range, pred).take(stop).collect::<Vec<_>>();
            let right = reference
                .extract_if(range, pred)
                .take(stop)
                .collect::<Vec<_>>();
            assert_eq!(left, right);
            assert!(ours.iter().eq(reference.iter().map(|(&k, v)| (k, v))));
            assert_eq!(ours.len(), reference.len());
        }
        assert_eq!(ours.height(), 0);
    }
}

#[test]
fn extract_if_set_bounds_and_domain_endpoints() {
    let mut set = BTreeSet::from([i64::MIN, -1, 0, 7, i64::MAX]);
    use std::ops::Bound::{Included, Unbounded};
    for range in [
        (Excluded(i64::MAX), Unbounded),
        (Unbounded, Excluded(i64::MIN)),
        (Included(9), Included(-1)),
        (Excluded(7), Excluded(7)),
    ] {
        assert_eq!(set.extract_if(range, |_| panic!()).next(), None);
    }
    assert!(set.extract_if(..=i64::MIN, |_| true).eq([i64::MIN]));
    assert!(
        set.extract_if((Excluded(-1), Unbounded), |&k| k != 7)
            .eq([0, i64::MAX])
    );
    assert!(set.into_iter().eq([-1, 7]));
    let mut dense: BTreeSet<_> = (0..20000u32).chain([u32::MAX]).collect();
    {
        let mut it = dense.extract_if(.., |k| *k % 7 == 0 || *k == u32::MAX);
        assert!(it.by_ref().eq((0..20000).step_by(7).chain([u32::MAX])));
        assert_eq!(it.next(), None);
    }
    assert!(dense.iter().eq((0..20000).filter(|k| k % 7 != 0)));
}

#[test]
fn extract_if_stops_at_a_panicking_predicate() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let mut tree: BTreeMap<_, _> = (0..1400u32).map(|k| (k, k)).collect();
    let result = catch_unwind(AssertUnwindSafe(|| {
        tree.extract_if(20.., |&k, v| {
            *v += 1;
            assert_ne!(k, 513);
            k % 2 != 0
        })
        .for_each(drop)
    }));
    assert!(result.is_err());
    for k in 0..1400 {
        let value = if (20..513).contains(&k) && k % 2 != 0 {
            None
        } else {
            Some(k + u32::from((20..=513).contains(&k)))
        };
        assert_eq!(tree.get(&k).copied(), value);
    }
    let len = tree.len();
    assert_eq!(tree.extract_if(.., |_, _| true).count(), len);
    assert!(tree.is_empty());
}

#[test]
fn ordered_collections_can_key_hash_maps_regardless_of_layout() {
    use std::collections::HashMap;
    let a: BTreeMap<_, _> = (0..1500i64).map(|k| (k * 325, k)).collect();
    let mut b = BTreeMap::new();
    for (k, &v) in a.iter().rev() {
        b.insert(k, v);
    }
    let mut scores = HashMap::from([(a, 5)]);
    assert_eq!(scores.get(&b), Some(&5));
    b.insert(0, 9);
    assert_eq!(scores.insert(b, 6), None);
    let mut x: BTreeSet<_> = (0..1200u32).collect();
    let mut y = x.split_off(&731);
    y.append(&mut x);
    let set: BTreeSet<_> = (0..1200u32).collect();
    assert!(std::collections::HashSet::from([set]).contains(&y));
}

#[test]
fn extraction_edits_survive_early_stop_and_panic_in_the_same_leaf() {
    let mut m: BTreeMap<_, _> = (0..100u32).map(|k| (k, 0)).collect();
    let mut visited = Vec::new();
    {
        let mut it = m.extract_if(5..18, |&k, v| {
            visited.push(k);
            *v += 1;
            k % 3 == 0
        });
        assert_eq!(it.next(), Some((6, 1)));
        assert_eq!(it.next(), Some((9, 1)));
    }
    assert_eq!(visited, [5, 6, 7, 8, 9]);
    assert_eq!(m.get(&7), Some(&1));
    assert_eq!(m.get(&10), Some(&0));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        m.extract_if(10.., |&k, v| {
            *v += 10;
            assert_ne!(k, 13);
            k == 11
        })
        .for_each(drop)
    }));
    assert!(result.is_err());
    assert_eq!(m.get(&11), None);
    assert_eq!(m.get(&13), Some(&10));
    assert_eq!(m.get(&14), Some(&0));
    assert_eq!(m.len(), 97);
}

#[test]
fn extract_fold_resumes_after_next_and_commits_before_consumer_panic() {
    let mut map: BTreeMap<_, _> = (0..5000u32).map(|k| (k, k)).collect();
    let mut it = map.extract_if(240..=4801, |&k, v| {
        *v += 1;
        k % 3 == 0
    });
    assert_eq!(it.next(), Some((240, 241)));
    let keys = it.fold(Vec::new(), |mut out, (k, v)| {
        assert_eq!(k + 1, v);
        out.push(k);
        out
    });
    assert!(keys.into_iter().eq((243..=4801).step_by(3)));
    assert_eq!(map.get(&4801), Some(&4802));
    assert_eq!(map.get(&4802), Some(&4802));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        map.extract_if(.., |_, _| true)
            .for_each(|(k, _)| assert_ne!(k, 27));
    }));
    assert!(result.is_err());
    assert_eq!(map.first_key_value(), Some((28, &28)));
}

#[test]
fn named_collection_iterators_can_be_taken_and_reused() {
    use fairway::collections::{BTreeMap, BTreeSet, btree_map, btree_set};

    fn take<I: Iterator + Default + core::iter::FusedIterator>(mut iter: I) -> I {
        let old = core::mem::take(&mut iter);
        assert!(iter.next().is_none());
        assert!(iter.next().is_none());
        old
    }
    let mut map = BTreeMap::from([(4u32, 40), (1, 10), (2, 20)]);
    let entry: btree_map::Entry<'_, _, _> = map.entry(2);
    *entry.or_default() += 1;
    let entries: btree_map::Iter<'_, _, _> = map.iter();
    assert_eq!(take(entries).len(), 3);
    let keys: btree_map::Keys<'_, _, _> = map.keys();
    assert!(take(keys).eq([1, 2, 4]));
    let values: btree_map::Values<'_, _, _> = map.values();
    assert!(take(values).rev().copied().eq([40, 21, 10]));
    let range: btree_map::Range<'_, _, _> = map.range(2..);
    assert_eq!(take(range).last(), Some((4, &40)));
    let entries: btree_map::IterMut<'_, _, _> = map.iter_mut();
    *take(entries).next().unwrap().1 += 1;
    let values: btree_map::ValuesMut<'_, _, _> = map.values_mut();
    *take(values).next_back().unwrap() += 1;
    let range: btree_map::RangeMut<'_, _, _> = map.range_mut(2..4);
    *take(range).next().unwrap().1 += 1;
    let keys: btree_map::IntoKeys<_, _> = map.clone().into_keys();
    assert!(take(keys).rev().eq([4, 2, 1]));
    let values: btree_map::IntoValues<_, _> = map.clone().into_values();
    assert!(take(values).eq([11, 22, 41]));
    let items: btree_map::IntoIter<_, _> = map.into_iter();
    assert_eq!(take(items).len(), 3);

    let set = BTreeSet::from([1u32, 3, 7]);
    let other = BTreeSet::from([2, 3]);
    let keys: btree_set::Iter<'_, _> = set.iter();
    assert!(take(keys).eq([1, 3, 7]));
    let range: btree_set::Range<'_, _> = set.range(1..7);
    assert!(take(range).rev().eq([3, 1]));
    let union: btree_set::Union<'_, _> = set.union(&other);
    let intersection: btree_set::Intersection<'_, _> = set.intersection(&other);
    let difference: btree_set::Difference<'_, _> = set.difference(&other);
    let symmetric: btree_set::SymmetricDifference<'_, _> = set.symmetric_difference(&other);
    assert!(union.eq([1, 2, 3, 7]));
    assert!(intersection.eq([3]));
    assert!(difference.eq([1, 7]));
    assert!(symmetric.eq([1, 2, 7]));
    let mut copy = set.clone();
    let mut removed: btree_set::ExtractIf<'_, _, _, _> = copy.extract_if(2.., |_| true);
    assert_eq!(removed.next(), Some(3));
    assert_eq!(removed.sum::<u32>(), 7);
    assert!(copy.iter().eq([1]));
    let owned: btree_set::IntoIter<_> = set.into_iter();
    assert!(take(owned).rev().eq([7, 3, 1]));
}

#[test]
fn owned_folds_resume_between_both_ends() {
    for n in [0usize, 1, 29, 65, 700, 17000] {
        let rows: Vec<_> = (0..n)
            .map(|i| ((i as i64 - 20) * 4294967311, i as u64))
            .collect();
        let m = BTreeMap::from_sorted(&rows).unwrap();
        for (front, back) in [
            (0, 0),
            (1, 2),
            (36, 23),
            (100, 130),
            (n / 2, n.saturating_sub(1) / 2),
        ] {
            if front + back > n {
                continue;
            }
            let mut it = m.clone().into_iter();
            for _ in 0..front {
                it.next();
            }
            for _ in 0..back {
                it.next_back();
            }
            let mut remaining = Vec::new();
            it.for_each(|row| remaining.push(row));
            assert_eq!(remaining, rows[front..n - back]);
        }
        let mut borrowed = m.values();
        borrowed.next();
        borrowed.next_back();
        assert_eq!(
            borrowed.copied().sum::<u64>(),
            rows.iter()
                .skip(1)
                .take(n.saturating_sub(2))
                .map(|p| p.1)
                .sum::<u64>()
        );
        let mut keys = m.clone().into_keys();
        let mut vals = m.into_values();
        keys.next();
        vals.next_back();
        assert_eq!(
            keys.sum::<i64>(),
            rows.iter().skip(1).map(|p| p.0).sum::<i64>()
        );
        assert_eq!(
            vals.sum::<u64>(),
            rows.iter().rev().skip(1).map(|p| p.1).sum::<u64>()
        );
    }
    let set: BTreeSet<_> = (0..20000u32).collect();
    let mut owned = set.into_iter();
    assert_eq!(owned.next_back(), Some(19999));
    assert_eq!(owned.next(), Some(0));
    assert_eq!(owned.sum::<u32>(), (1..19999).sum::<u32>());
}

#[test]
fn sparse_extract_visits_each_in_range_key_once_across_gaps() {
    use std::ops::Bound::Included;
    let data: Vec<_> = (0..32000i64)
        .map(|i| ((i - 16000) * 4294967311, i))
        .collect();
    let mut map = BTreeMap::from_sorted(&data).unwrap();
    let mut std: std::collections::BTreeMap<_, _> = data.iter().copied().collect();
    let bounds = (Excluded(data[39].0 + 1), Included(data[31640].0 - 1));
    let pred = |_: &i64, v: &mut i64| {
        *v += 1;
        *v % 257 == 0
    };
    let mut removed = Vec::new();
    map.extract_if(bounds, pred)
        .for_each(|row| removed.push(row));
    assert!(std.extract_if(bounds, pred).eq(removed));
    assert!(map.into_iter().eq(std));
}

#[test]
fn native_indices_and_signed_offsets_round_trip() {
    use fairway::collections::{BTreeMap, BTreeSet};
    let mut map: BTreeMap<usize, isize> = (-2000..2000isize).enumerate().collect();
    map.insert(usize::MAX, isize::MIN);
    *map.entry(17).or_default() += 1;
    assert_eq!(map[&17], -1982);
    assert_eq!(map.pop_last(), Some((usize::MAX, isize::MIN)));
    assert_eq!(map.values().sum::<isize>(), -1999);
    let mut offsets: BTreeMap<isize, usize> = [isize::MIN, -1, 0, 1, isize::MAX]
        .into_iter()
        .map(|key| (key, key.unsigned_abs()))
        .collect();
    offsets.insert(-1, usize::MAX);
    assert_eq!(offsets[&-1], usize::MAX);
    let keys: BTreeSet<_> = offsets.into_keys().collect();
    assert!(keys.into_iter().eq([isize::MIN, -1, 0, 1, isize::MAX]));
}

#[test]
fn extract_set_fold_matches_std_across_packed_modes_and_a_panic() {
    let data = (0..5000i64).map(|i| (i - 2000) * 4294967311);
    let mut set: BTreeSet<_> = data.clone().collect();
    let mut expected: std::collections::BTreeSet<_> = data.collect();
    let mut selected = Vec::new();
    set.extract_if(-777777777777.., |k| k & 7 == 0)
        .for_each(|k| selected.push(k));
    assert!(
        expected
            .extract_if(-777777777777.., |k| k & 7 == 0)
            .eq(selected)
    );
    let mut visited = Vec::new();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        set.extract_if(.., |k| k & 3 == 1).for_each(|k| {
            visited.push(k);
            assert_ne!(visited.len(), 91);
        });
    }));
    assert!(result.is_err());
    assert!(expected.extract_if(.., |k| k & 3 == 1).take(91).eq(visited));
    assert!(set.into_iter().eq(expected));
}

#[test]
fn byte_search_distinguishes_a_live_maximum_from_padding() {
    for n in [1usize, 15, 16, 17, 31, 32, 33, 47, 48, 53, 54, 79, 98] {
        let keys: Vec<_> = (0..n as u32)
            .map(|i| if i + 1 == n as u32 { 255 } else { i * 2 })
            .collect();
        let map: BTreeMap<_, _> = keys.iter().map(|&k| (k, u64::from(k))).collect();
        let narrow: BTreeMap<_, _> = keys.iter().map(|&k| (k, k)).collect();
        for k in 0..=256 {
            let found = keys.binary_search(&k).ok().map(|i| keys[i]);
            assert_eq!(map.get(&k).copied(), found.map(u64::from));
            assert_eq!(narrow.get(&k).copied(), found);
        }
    }
}

#[test]
fn iterator_debug_shows_only_remaining_entries_without_consuming_them() {
    let mut tree: BTreeMap<_, _> = (0..3000usize).map(|i| (i, i + 5)).collect();
    let mut std: std::collections::BTreeMap<_, _> = (0..3000usize).map(|i| (i, i + 5)).collect();
    macro_rules! same {
        ($a:expr,$b:expr) => {{
            let (mut a, mut b) = ($a, $b);
            a.nth(68);
            b.nth(68);
            a.nth_back(112);
            b.nth_back(112);
            assert_eq!(format!("{a:?}"), format!("{b:?}"));
            assert_eq!(format!("{:?}", a.next()), format!("{:?}", b.next()));
        }};
    }
    same!(tree.iter(), std.iter());
    same!(tree.keys(), std.keys());
    same!(tree.values(), std.values());
    same!(tree.range(50..900), std.range(50..900));
    same!(tree.range_mut(42..2217), std.range_mut(42..2217));
    same!(tree.iter_mut(), std.iter_mut());
    same!(tree.values_mut(), std.values_mut());
    same!(tree.clone().into_keys(), std.clone().into_keys());
    same!(tree.clone().into_values(), std.clone().into_values());
    same!(tree.into_iter(), std.into_iter());
    let mut last = BTreeMap::from([(1, 9), (2, 8), (3, 7), (4, 6)]).into_iter();
    last.next_back();
    last.next();
    assert_eq!(format!("{last:?}"), "[(2, 8), (3, 7)]");
    let set = BTreeSet::from([1, 3, 5, 7]);
    let mut borrowed = set.iter();
    borrowed.next();
    assert_eq!(format!("{borrowed:?}"), "[3, 5, 7]");
    assert_eq!(format!("{:?}", set.range(3..6)), "[3, 5]");
    assert_eq!(
        format!("{:?}", set.union(&BTreeSet::from([2, 5]))),
        "[1, 2, 3, 5, 7]"
    );
}

#[test]
fn borrowed_value_folds_meet_across_both_leaf_boundaries() {
    for n in [0usize, 1, 54, 55, 100, 1024, 40000] {
        let tree: BTreeMap<_, _> = (0..n).map(|i| (i as u32, i as u64)).collect();
        for (left, right) in [(0, 0), (1, 1), (37, 19), (56, 124), (n / 2, n / 2)] {
            if left + right > n {
                continue;
            }
            let mut values = tree.values();
            for i in 0..left {
                assert_eq!(values.next().copied(), Some(i as u64));
            }
            for i in 0..right {
                assert_eq!(values.next_back().copied(), Some((n - 1 - i) as u64));
            }
            let rest = left as u64..(n - right) as u64;
            let mut rev = Vec::new();
            values.clone().rev().for_each(|&v| rev.push(v));
            assert!(rev.into_iter().eq(rest.clone().rev()));
            assert_eq!(values.len(), n - left - right);
            assert_eq!(values.copied().sum::<u64>(), rest.sum::<u64>());
        }
    }
}

#[test]
fn extract_types_and_debug_follow_std_without_running_the_predicate() {
    use fairway::collections::{btree_map, btree_set};
    use std::{cell::Cell, ops::RangeInclusive};

    fn evens<F: FnMut(&u32, &mut u64) -> bool>(
        map: &mut BTreeMap<u32, u64>,
        pred: F,
    ) -> btree_map::ExtractIf<'_, u32, u64, RangeInclusive<u32>, F> {
        map.extract_if(49..=222, pred)
    }

    let mut map: BTreeMap<_, _> = (0..350).map(|k| (k, u64::from(k))).collect();
    let mut reference: std::collections::BTreeMap<_, _> =
        map.iter().map(|(k, &v)| (k, v)).collect();
    let calls = Cell::new(0);
    let mut got = evens(&mut map, |&k, v| {
        calls.set(calls.get() + 1);
        *v += 1;
        k % 2 == 0
    });
    let mut want = reference.extract_if(49..=222, |&k, v| {
        *v += 1;
        k % 2 == 0
    });
    loop {
        let before = calls.get();
        assert_eq!(format!("{got:?}"), format!("{want:?}"));
        assert_eq!(calls.get(), before);
        let v = got.next();
        assert_eq!(v, want.next());
        if v.is_none() {
            break;
        }
    }
    assert_eq!(format!("{got:?}"), format!("{want:?}"));

    let mut set: BTreeSet<_> = (0..1000i64).collect();
    let mut reference: std::collections::BTreeSet<_> = (0..1000i64).collect();
    let mut got: btree_set::ExtractIf<'_, i64, std::ops::RangeFrom<i64>, _> =
        set.extract_if(7.., |k| k % 5 == 0);
    let mut want = reference.extract_if(7.., |k| k % 5 == 0);
    for _ in 0..90 {
        assert_eq!(format!("{got:?}"), format!("{want:?}"));
        assert_eq!(got.next(), want.next());
    }
}

#[test]
fn reverse_keys_keep_native_order_in_build_splits_and_bounds() {
    use std::cmp::Reverse;
    let data = (0..3000)
        .chain([u32::MAX, u32::MAX - 1])
        .rev()
        .map(|k| (Reverse(k), k));
    let mut got: BTreeMap<_, _> = data.clone().collect();
    let mut want: std::collections::BTreeMap<_, _> = data.collect();
    assert_eq!(got.first_key_value(), Some((Reverse(u32::MAX), &u32::MAX)));
    for k in [u32::MAX, 1, 0, 1024, 2999, 4000] {
        assert_eq!(got.get(&Reverse(k)), want.get(&Reverse(k)));
    }
    let range = Reverse(2997)..Reverse(10);
    assert!(
        got.range(range.clone())
            .eq(want.range(range).map(|(&k, v)| (k, v)))
    );
    let right = got.split_off(&Reverse(799));
    assert!(right.into_iter().eq(want.split_off(&Reverse(799))));
    got.entry(Reverse(4001)).or_insert(7);
    want.insert(Reverse(4001), 7);
    assert!(got.into_iter().eq(want));

    let mut keys: BTreeSet<_> = [0i64, i64::MIN, -1, i64::MAX, 2]
        .into_iter()
        .map(Reverse)
        .collect();
    assert_eq!(keys.pop_first(), Some(Reverse(i64::MAX)));
    assert_eq!(keys.pop_last(), Some(Reverse(i64::MIN)));
    assert!(keys.into_iter().map(|r| r.0).eq([2, 0, -1]));
}

#[test]
fn value_folds_preserve_order_in_partial_and_full_columns() {
    for step in [1u32, 257, 1 << 16] {
        let data: Vec<_> = (0..4000).map(|i| (i * step, i)).collect();
        for fill in [0.6, 1.0] {
            let map = BTreeMap::from_sorted_with_fill(&data, fill).unwrap();
            let mut values = map.values();
            values.nth(13);
            values.nth_back(9);
            let mut seen = Vec::new();
            values.for_each(|&v| seen.push(v));
            assert!(seen.into_iter().eq(14..3990));
        }
    }
}

#[test]
fn std_trees_convert_in_both_directions_by_value_or_reference() {
    use std::{
        cmp::Reverse,
        collections::{BTreeMap as StdMap, BTreeSet as StdSet},
    };
    for n in [0, 1, 257, 13001] {
        let rows: StdMap<_, _> = (0..n)
            .map(|i| (Reverse((i as i64 - 6200) * 4294967311), i as u32))
            .collect();
        let keys: StdSet<_> = rows.keys().copied().collect();
        let map = BTreeMap::from(&rows);
        let set = BTreeSet::from(&keys);
        assert_eq!(StdMap::from(&map), rows);
        assert_eq!(StdSet::from(&set), keys);
        assert_eq!(StdMap::from(map), rows);
        assert_eq!(StdSet::from(set), keys);
        let owned_map: BTreeMap<_, _> = rows.into();
        let owned_set: BTreeSet<_> = keys.into();
        assert!(owned_map.keys().eq(&owned_set));
        assert!(owned_map.into_values().eq((0..n as u32).rev()));
    }
}

#[test]
fn extending_empty_then_populated_trees_matches_repeated_insertions() {
    let entries: Vec<_> = (0..8192u32).map(|i| ((i * 31) % 2039, i)).collect();
    let mut map = BTreeMap::new();
    let mut set = BTreeSet::new();
    let mut expected = std::collections::BTreeMap::new();
    for part in [&entries[..0], &entries[..5000], &entries[5000..]] {
        map.extend(part.iter().copied());
        set.extend(part.iter().map(|p| &p.0));
        expected.extend(part.iter().copied());
        assert_eq!(std::collections::BTreeMap::from(&map), expected);
        assert!(set.iter().eq(expected.keys().copied()));
    }
}
