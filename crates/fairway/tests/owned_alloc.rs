use fairway::{
    collections::{BTreeMap, BTreeSet},
    iguana,
    sort::Ips4o,
};
use std::{
    alloc::{AllocError, Allocator, Layout, System},
    ptr::NonNull,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

#[derive(Default)]
struct Tracking {
    live: AtomicUsize,
    peak: AtomicUsize,
    calls: AtomicUsize,
}

// SAFETY: all layouts are forwarded unchanged to System. Each owner
// keeps the same borrowed counter until its storage has been released.
unsafe impl Allocator for Tracking {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let memory = System.allocate(layout)?;
        let before = self.live.fetch_add(layout.size(), Relaxed);
        self.peak.fetch_max(before + layout.size(), Relaxed);
        self.calls.fetch_add(1, Relaxed);
        Ok(memory)
    }
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        self.live.fetch_sub(layout.size(), Relaxed);
        // SAFETY: this allocation came from System with the supplied layout.
        unsafe { System.deallocate(ptr, layout) }
    }
}

#[test]
fn nodes_follow_their_allocator_across_splits_and_appends() {
    let (a, b) = (Tracking::default(), Tracking::default());
    let mut map = BTreeMap::new_in(&a);
    let mut other = BTreeMap::new_in(&b);
    for k in 0..12000u32 {
        *map.entry(k).or_insert(0u64) += u64::from(k);
    }
    assert_eq!(a.live.load(Relaxed), map.allocated_node_bytes());
    assert!(map.height() >= 3);
    let mut tail = map.split_off(&4831);
    assert_eq!(
        a.live.load(Relaxed),
        map.allocated_node_bytes() + tail.allocated_node_bytes()
    );
    assert!(std::ptr::eq(*tail.allocator(), &a));
    other.extend((12000..18000).map(|k| (k, u64::from(k))));
    tail.append(&mut other);
    assert!(other.is_empty());
    assert!(std::ptr::eq(*other.allocator(), &b));
    map.append(&mut tail);
    assert!(map.keys().eq(0..18000));
    assert_eq!(
        map.allocated_node_bytes(),
        a.live.load(Relaxed) + b.live.load(Relaxed)
    );
    let mut copy = map.clone();
    other.extend([(11, 100), (18000, 200)]);
    copy.append(&mut other);
    assert_eq!(copy[&11], 100);
    assert_eq!(copy.remove_entry(&18000), Some((18000, 200)));
    copy.retain(|k, _| k % 2 == 0);
    for x in copy.values_mut() {
        *x += 1;
    }
    assert_eq!(copy.extract_if(10..20, |_, _| true).count(), 5);
    assert_eq!(copy.into_iter().rev().count(), 8995);
    let std_map = std::collections::BTreeMap::from(&map);
    assert_eq!(std_map.len(), map.len());
    map.clear();
    assert_eq!(a.live.load(Relaxed), 0);
    assert_eq!(b.live.load(Relaxed), 0);
    map.insert(3, 4);
    other.append(&mut map);
    assert!(std::ptr::eq(*other.allocator(), &b));
    other.clear();
    assert_eq!(a.live.load(Relaxed), 0);
}

#[test]
fn bulk_sets_with_non_comparable_allocators() {
    let a = Tracking::default();
    let keys: Vec<_> = (0..4567i64).rev().collect();
    let mut set = BTreeSet::build_in(&keys, &a);
    assert_eq!(set.allocated_node_bytes(), a.live.load(Relaxed));
    let mut second = set.split_off(&2345);
    assert!(set.is_disjoint(&second));
    let combined = &set | &second;
    set.append(&mut second);
    assert_eq!(combined, set);
    assert!(set.iter().eq(0..4567));
    let std_set = std::collections::BTreeSet::from(combined);
    assert!(std_set.into_iter().eq(set.iter()));
    drop(set);
    assert_eq!(a.live.load(Relaxed), 0);
}

#[test]
fn codec_reuses_reserved_parallel_scratch() {
    let alloc = Tracking::default();
    let mut ws = iguana::Workspace::new_in(3, &alloc).unwrap();
    let input: Vec<_> = (0..800_321).map(|i| (i % 123) as u8).collect();
    let mut encoded = vec![0; iguana::max_compressed_size(input.len()).unwrap()];
    let mut decoded = vec![0; input.len()];
    ws.reserve(input.len()).unwrap();
    let calls = alloc.calls.load(Relaxed);
    assert!(alloc.live.load(Relaxed) >= ws.capacity());
    for _ in 0..2 {
        let n = ws
            .encoder()
            .unwrap()
            .compress(&input, &mut encoded)
            .unwrap();
        assert_eq!(
            ws.decoder()
                .unwrap()
                .decompress(&encoded[..n], &mut decoded),
            Some(input.len())
        );
        assert_eq!(decoded, input);
    }
    assert_eq!(calls, alloc.calls.load(Relaxed));
    drop(ws);
    assert_eq!(alloc.live.load(Relaxed), 0);
}

#[test]
fn ips4o_uses_the_supplied_allocator_for_every_phase() {
    let alloc = Tracking::default();
    for workers in [1, 4] {
        let sorter = Ips4o::new_in(workers, &alloc).unwrap();
        let mut keys: Vec<_> = (0..98_351u64)
            .map(|i| i.wrapping_mul(0x9e3779b97f4a7c15))
            .collect();
        let count = alloc.calls.load(Relaxed);
        sorter.sort_unstable(&mut keys);
        assert!(keys.is_sorted());
        assert!(alloc.calls.load(Relaxed) > count);
        assert_eq!(alloc.live.load(Relaxed), 0);
    }
}

#[test]
fn tree_iterators_own_their_paths_in_the_tree_allocator() {
    let a = Tracking::default();
    let items: Vec<_> = (0..16_384u32).map(|k| (k, u64::from(k))).collect();
    let mut map = BTreeMap::from_sorted_in(&items, &a).unwrap();
    let nodes = map.allocated_node_bytes();
    {
        let mut range = map.range_mut(37..15_399);
        let (_, first) = range.next().unwrap();
        let (_, last) = range.next_back().unwrap();
        assert!(a.live.load(Relaxed) > nodes);
        for (key, value) in range.rev() {
            *value += u64::from(key);
        }
        *first *= 2;
        *last *= 2;
    }
    assert_eq!(a.live.load(Relaxed), nodes);
    assert_eq!(map[&37], 74);
    assert_eq!(map[&15_398], 30_796);
    assert_eq!(map[&15_399], 15_399);
    let mut it = map.into_iter();
    assert!(a.live.load(Relaxed) > nodes);
    for i in 0..3000 {
        assert_eq!(it.next_back().unwrap().0, 16_383 - i);
        assert_eq!(it.next().unwrap().0, i);
    }
    drop(it);
    assert_eq!(a.live.load(Relaxed), 0);

    let single = BTreeMap::build_in(&items[..8], &a);
    let calls = a.calls.load(Relaxed);
    assert!(single.into_keys().rev().eq((0..8).rev()));
    assert_eq!(calls, a.calls.load(Relaxed));
}

#[test]
fn cuckoo_matching_releases_scratch_on_success_and_exhaustion() {
    use fairway::hash::cuckoo::{BuildOptions, Config, Placement, Table};
    let keys: Vec<_> = (0..8192u32).map(|i| i.wrapping_mul(2654435761)).collect();
    for (width, placement) in [
        (1, Placement::LocalSearch),
        (4, Placement::LocalSearch),
        (1, Placement::HopcroftKarp),
        (4, Placement::HopcroftKarp),
        (1, Placement::MinCost),
        (2, Placement::MinCost),
        (4, Placement::MinCost),
    ] {
        let a = Tracking::default();
        let epsilon = if width == 1 { 2.0 } else { 0.25 };
        let config = Config::new(keys.len(), epsilon, width, 2, false).unwrap();
        let options = BuildOptions {
            placement,
            ..Default::default()
        };
        let table = Table::build_in(config, &keys, options, &a).unwrap();
        assert!(table.contains_all(&keys));
        let resident = a.live.load(Relaxed);
        assert!(a.peak.load(Relaxed) >= resident + std::mem::size_of_val(&keys[..]) * 2);
        drop(table);
        assert_eq!(a.live.load(Relaxed), 0);
    }

    let a = Tracking::default();
    let config = Config::new(64, 0.0, 2, 2, true).unwrap();
    let options = BuildOptions {
        attempts: 2,
        ..Default::default()
    };
    assert!(Table::build_in(config, &[7; 64], options, &a).is_none());
    assert_eq!(a.live.load(Relaxed), 0);
}

#[test]
fn packed_cuckoo_workers_release_scratch_before_returning() {
    use fairway::hash::cuckoo2x2::{BuildError, Cuckoo2x2};
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let a = Tracking::default();
    let keys: Vec<_> = (0..32_768u32).collect();
    let table = Cuckoo2x2::build_in(&keys, &pool, &a).unwrap();
    let resident = std::mem::size_of_val(table.entries());
    assert_eq!(a.live.load(Relaxed), resident);
    assert!(a.peak.load(Relaxed) > resident * 2);
    assert!(table.contains_all(&keys));
    drop(table);
    assert!(matches!(
        Cuckoo2x2::build_in(&[7, 7], &pool, &a),
        Err(BuildError::DuplicateKey)
    ));
    assert_eq!(a.live.load(Relaxed), 0);
}
