use fairway::hash::cuckoo::{BuildOptions, Config, Iter, Placement, Table};
use std::iter::FusedIterator;

fn exact<I: ExactSizeIterator + DoubleEndedIterator + FusedIterator>(_: &I) {}

#[test]
fn occupied_entries_in_both_directions() {
    for n in [
        0, 1, 2, 3, 7, 8, 15, 31, 64, 127, 128, 511, 1023, 4096, 29001,
    ] {
        let keys: Vec<u32> = (0..n as u32).map(|k| k.wrapping_mul(2654435761)).collect();
        for (width, placement) in [
            (1, Placement::LocalSearch),
            (2, Placement::LocalSearch),
            (4, Placement::LocalSearch),
            (8, Placement::HopcroftKarp),
            (4, Placement::MinCost),
        ] {
            let cfg = Config::new(n, if width == 1 { 2.0 } else { 0.25 }, width, 2, false).unwrap();
            let table = Table::build(
                cfg,
                &keys,
                BuildOptions {
                    placement,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(table.len(), n);
            assert_eq!(table.is_empty(), n == 0);
            assert!(!table.contains(&u32::MAX));
            for key in &keys {
                assert!(table.contains(key));
            }
            let mut it: Iter<'_> = (&table).into_iter();
            exact(&it);
            let mut slots = table.slots().iter().filter(|&&key| key != u32::MAX);
            for left in (1..=n).rev() {
                assert_eq!(it.len(), left);
                if left % 2 == 0 {
                    assert_eq!(it.next(), slots.next());
                } else {
                    assert_eq!(it.next_back(), slots.next_back());
                }
            }
            assert!(it.next().is_none());
            assert!(it.next_back().is_none());
            assert_eq!(
                table.iter().map(|&k| u64::from(k)).sum::<u64>(),
                keys.iter().map(|&k| u64::from(k)).sum()
            );
            assert!(
                table
                    .iter()
                    .rev()
                    .eq(table.slots().iter().rev().filter(|&&x| x != u32::MAX))
            );
        }
    }
}

#[test]
fn fingerprints_remember_the_entry_count() {
    let keys = [0, 1, 2, 19, 20, 54, 878];
    let cfg = Config::new(keys.len(), 1.0, 2, 1 << 18, true).unwrap();
    let table = Table::build(cfg, &keys, Default::default())
        .unwrap()
        .into_fingerprints()
        .unwrap();
    assert_eq!(table.len(), keys.len());
    assert!(!table.is_empty());
    assert!(keys.iter().all(|k| table.contains(k)));
}

#[test]
fn batch_membership_matches_borrowed_queries() {
    use fairway::hash::cuckoo2x2::Cuckoo2x2;
    let keys: Vec<_> = (0..150).map(|i| 2 * i).collect();
    let mut mixed = keys.clone();
    for i in [0, 3, 8, 15, 32, 63, 64, 65, 127, 149] {
        mixed[i] += 1;
    }
    mixed[3] = u32::MAX;
    macro_rules! check {
        ($set:expr) => {{
            let set = &$set;
            assert_eq!(set.len(), keys.len());
            assert!(!set.is_empty());
            for n in 0..=keys.len() {
                assert!(set.contains_all(&keys[..n]));
                assert_eq!(set.missing_mask(&keys[..n]), 0);
                let part = &mixed[mixed.len() - n..];
                let missing = part
                    .iter()
                    .take(64)
                    .enumerate()
                    .fold(0u64, |m, (i, k)| m | (u64::from(!set.contains(k)) << i));
                assert_eq!(set.missing_mask(part), missing);
                assert_eq!(set.contains_all(part), part.iter().all(|k| set.contains(k)));
            }
            let mut tail = keys.clone();
            tail[140] = 3;
            assert_eq!(set.missing_mask(&tail), 0);
            assert_eq!(set.contains_all(&tail), set.contains(&3));
        }};
    }
    for width in [2, 4, 8, 16, 32] {
        for pow in [true, false] {
            let config = Config::new(keys.len(), 0.5, width, 1, pow).unwrap();
            check!(Table::build(config, &keys, Default::default()).unwrap());
        }
    }
    for (width, pow) in [(4, false), (16, true)] {
        let config = Config::new(keys.len(), 0.5, width, 1 << 18, pow).unwrap();
        check!(
            Table::build(config, &keys, Default::default())
                .unwrap()
                .into_fingerprints()
                .unwrap()
        );
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let table = Cuckoo2x2::build(&keys, &pool).unwrap();
    check!(table);
    let expected: Vec<_> = mixed.iter().map(|k| u8::from(table.contains(k))).collect();
    for n in [0, 1, 63, 64, 65, 128, 150, 176] {
        let mut dst = vec![2; n];
        assert_eq!(
            table.query_into(&mixed, &mut dst),
            &expected[..expected.len().min(n)]
        );
        assert!(dst.iter().skip(keys.len()).all(|&v| v == 2));
    }
}
