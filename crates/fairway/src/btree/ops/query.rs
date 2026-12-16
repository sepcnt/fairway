//! Dispatch point and batch queries over borrowed leaves.
use crate::btree::{
    Branch, Leaf, Root, Slots, TreeKey, TreeValue,
    cursor::Cursor,
    leaf::search::{find_value, leaf_bound},
    ops::descend::{LeafRoute, route, route_group, route_group_with},
};
use fearless_simd::prelude::*;

// Select the backend and root before crossing target features, so a
// read-only query loop can lift both decisions out of the loop.
#[inline(always)]
pub(in crate::btree) fn get<K: TreeKey, V: TreeValue>(
    level: fearless_simd::Level,
    root: &Root<K>,
    key: u64,
) -> Option<&V> {
    fairytile::select_simd!(
        s,
        level = level,
        simd => match root {
            Root::Empty => None,
            Root::Leaf(leaf) => s.vectorize(
                #[inline(always)] move || find_value::<K, V, _>(s, leaf, key)
            ),
            Root::Branch(branch) => s.vectorize(
                #[inline(always)] move || find_value::<K, V, _>(s, route(s, branch, key), key)
            ),
        },
        scalar => {
            let leaf = root.leaf(key)?;
            leaf.find(key).map(|slot| leaf.value_ref::<K, V>(slot))
        },
    )
}

#[inline(always)]
fn visit<'a, K: TreeKey, S: Simd, const BATCH: bool, const PREFIX: bool, const QUERIES: usize>(
    s: S,
    root: &'a Root<K>,
    keys: &[K],
    mut f: impl FnMut(Option<&'a Leaf>, u64),
) {
    match root {
        Root::Empty => {
            for &key in keys {
                f(None, key.storage());
            }
        }
        Root::Leaf(leaf) => {
            for &key in keys {
                f(Some(leaf), key.storage());
            }
        }
        Root::Branch(branch) => {
            let mut rest = keys;
            if BATCH {
                // Keep more independent borrowed leaves in flight on the plain batch path.
                let (groups, tail) = keys.as_chunks::<QUERIES>();
                rest = tail;
                for group in groups {
                    let keys = group.map(TreeKey::storage);
                    for (leaf, key) in route_group::<K, S, PREFIX, QUERIES>(s, branch, &keys)
                        .into_iter()
                        .zip(keys)
                    {
                        f(Some(leaf), key);
                    }
                }
            }
            for &key in rest {
                let key = key.storage();
                f(Some(route(s, branch, key)), key);
            }
        }
    }
}

// Group only wide visitor queries. Keep the existing batch API's inlined
// descent, which lets the compiler schedule leaf and output work together.
#[inline(never)]
fn visit_find_group<'a, K: TreeKey, S: Simd>(
    s: S,
    branch: &'a Branch<K>,
    keys: &[u64; 8],
) -> [&'a Leaf; 8] {
    s.vectorize(
        #[inline(always)]
        || route_group::<K, S, true, 8>(s, branch, keys),
    )
}

#[inline(always)]
fn visit_find_requests<'a, K: TreeKey, S: Simd, const BATCH: bool>(
    s: S,
    root: &'a Root<K>,
    keys: &[K],
    mut emit: impl FnMut(Option<&'a Leaf>, u64),
) {
    let mut tail = keys;
    if !BATCH
        && wide_routing(s)
        && size_of::<K::Word>() == 8
        && let Root::Branch(branch) = root
    {
        let (groups, rest) = keys.as_chunks::<8>();
        tail = rest;
        for group in groups {
            let words = group.map(TreeKey::storage);
            let leaves = visit_find_group(s, branch, &words);
            for (leaf, word) in leaves.into_iter().zip(words) {
                emit(Some(leaf), word);
            }
        }
    }
    visit::<K, _, BATCH, true, 8>(s, root, tail, emit);
}

pub(in crate::btree) fn find<'a, K: TreeKey, V: TreeValue + 'a, const BATCH: bool>(
    root: &'a Root<K>,
    keys: &[K],
    mut f: impl FnMut(Option<&'a V>),
) -> bool {
    fairytile::select_simd!(
        s,
        simd => {
            s.vectorize(#[inline(always)] || {
                visit_find_requests::<K, _, BATCH>(s, root, keys, #[inline(always)] |leaf, key| {
                    // The AVX2 membership mask reduces in this target scope
                    // only if the leaf operation stays in the query loop.
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if BATCH && matches!(s.level(), fearless_simd::Level::Avx2(_))
                    {
                        f(match leaf {
                            Some(leaf) => find_value::<K, V, _>(s, leaf, key),
                            None => None,
                        });
                        return;
                    }
                    f(leaf.and_then(|leaf| find_value::<K, V, _>(s, leaf, key)));
                })
            });
            true
        },
        scalar => false,
    )
}

#[inline(always)]
fn visit_bound_requests<'a, K: TreeKey, S: Simd, const BATCH: bool>(
    s: S,
    root: &'a Root<K>,
    keys: &[K],
    has_values: bool,
    emit: impl FnMut(Option<&'a Leaf>, u64),
) {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = has_values;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if !BATCH
        && has_values
        && size_of::<K::Word>() == 8
        && matches!(s.level(), fearless_simd::Level::Avx2(_))
    {
        // Match the established narrow batch route for independent requests.
        visit::<K, _, true, false, 16>(s, root, keys, emit);
        return;
    }
    visit::<K, _, BATCH, false, 8>(s, root, keys, emit);
}

pub(in crate::btree) fn bounds<
    'a,
    K: TreeKey,
    V: TreeValue,
    const BATCH: bool,
    const UPPER: bool,
>(
    root: &'a Root<K>,
    keys: &[K],
    mut f: impl FnMut(Cursor<'a, K>),
) {
    if BATCH && !UPPER && size_of::<V>() != 0 {
        return map_lower_bounds::<K, V>(root, keys, f);
    }
    fairytile::select_simd!(
        s,
        simd => {
            s.vectorize(#[inline(always)] move || {
                let mut tail = keys;
                if !BATCH
                    && wide_routing(s)
                    && (size_of::<V>() == 0 || size_of::<K::Word>() == 8)
                    && let Root::Branch(branch) = root
                {
                    let (groups, rest) = keys.as_chunks::<8>();
                    tail = rest;
                    for group in groups {
                        let words = group.map(TreeKey::storage);
                        for (route, word) in visit_bound_group(s, branch, &words).into_iter().zip(words) {
                            let slot = leaf_bound::<K, V, _>(s, route.leaf, word, UPPER);
                            f(Cursor::from_leaf_route(root, route.leaf, slot, || {
                                route.successor()
                            }));
                        }
                    }
                }
                visit_bound_requests::<K, _, BATCH>(s, root, tail, size_of::<V>() != 0, #[inline(always)] |leaf, key| {
                    let slot = match leaf {
                        Some(leaf) => leaf_bound::<K, V, _>(s, leaf, key, UPPER),
                        None => 0,
                    };
                    f(Cursor::from_leaf(root, leaf, slot));
                })
            })
        },
        scalar => scalar_bounds::<K, UPPER>(root, keys, f),
    )
}

// The visitor returns its routes from an out-of-line group. Carry
// just the next slot's address, and load that child only on a leaf end.
#[derive(Clone, Copy)]
struct CompactBoundRoute<'a> {
    leaf: &'a Leaf,
    next: Option<&'a Option<Box<Leaf>>>,
}

impl<'a> CompactBoundRoute<'a> {
    #[inline(always)]
    fn new(leaf: &'a Leaf, siblings: &'a Slots<Leaf>, slot: usize) -> Self {
        Self {
            leaf,
            next: siblings.get(slot + 1),
        }
    }

    #[inline(always)]
    fn successor(self) -> Option<&'a Leaf> {
        self.next?.as_deref()
    }
}

#[inline(never)]
fn visit_bound_group<'a, K: TreeKey, S: Simd>(
    s: S,
    branch: &'a Branch<K>,
    keys: &[u64; 8],
) -> [CompactBoundRoute<'a>; 8] {
    s.vectorize(
        #[inline(always)]
        || route_group_with::<K, S, _, false, 8>(s, branch, keys, CompactBoundRoute::new),
    )
}

// Select the wider pipeline by lane shape, not by host model or key data.
#[inline(always)]
fn wide_routing<S: Simd>(_: S) -> bool {
    S::u64s::LEN >= 8
}

// Map leaves are smaller than set leaves; keep the last branch available
// for the local successor only on the value-bearing batch path.
fn map_lower_bounds<'a, K: TreeKey, V: TreeValue>(
    root: &'a Root<K>,
    keys: &[K],
    mut f: impl FnMut(Cursor<'a, K>),
) {
    fairytile::select_simd!(
        s,
        simd => {
            s.vectorize(#[inline(always)] move || {
                if !wide_routing(s) {
                    visit::<K, _, true, false, 16>(s, root, keys, #[inline(always)] |leaf, key| {
                        let slot = match leaf {
                            Some(leaf) => leaf_bound::<K, V, _>(s, leaf, key, false),
                            None => 0,
                        };
                        f(Cursor::from_leaf(root, leaf, slot));
                    });
                    return;
                }
                let mut tail = keys;
                if let Root::Branch(branch) = root {
                    let (groups, rest) = keys.as_chunks::<8>();
                    tail = rest;
                    for group in groups {
                        let keys = group.map(TreeKey::storage);
                        for (route, key) in route_group_with::<K, _, _, false, 8>(s, branch, &keys, LeafRoute::new)
                            .into_iter()
                            .zip(keys)
                        {
                            let slot = leaf_bound::<K, V, _>(s, route.leaf, key, false);
                            f(Cursor::from_leaf_route(root, route.leaf, slot, || {
                                route.successor()
                            }));
                        }
                    }
                }
                visit::<K, _, false, false, 8>(s, root, tail, #[inline(always)] |leaf, key| {
                    let slot = leaf.map_or(0, |leaf| leaf_bound::<K, V, _>(s, leaf, key, false));
                    f(Cursor::from_leaf(root, leaf, slot));
                });
            })
        },
        scalar => scalar_bounds::<K, false>(root, keys, f),
    )
}

#[inline]
fn scalar_bounds<'a, K: TreeKey, const UPPER: bool>(
    root: &'a Root<K>,
    keys: &[K],
    mut visitor: impl FnMut(Cursor<'a, K>),
) {
    for &key in keys {
        visitor(Cursor::bound(root, key.storage(), UPPER));
    }
}
