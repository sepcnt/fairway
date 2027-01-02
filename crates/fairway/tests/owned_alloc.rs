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
    calls: AtomicUsize,
}

// SAFETY: all layouts are forwarded unchanged to System. Each owner
// keeps the same borrowed counter until its storage has been released.
unsafe impl Allocator for Tracking {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let memory = System.allocate(layout)?;
        self.live.fetch_add(layout.size(), Relaxed);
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
