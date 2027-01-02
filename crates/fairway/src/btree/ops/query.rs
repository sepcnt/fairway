//! Dispatch point and batch queries over borrowed leaves.
use crate::btree::{
    BTreeMap, Branch, Children, Leaf, Root, Slots, TreeKey, TreeValue,
    cursor::Cursor,
    leaf::search::{find_value, leaf_bound},
    ops::descend::{Probe, Scalar, Vector, route, route_group, route_group_with},
};
use fearless_simd::prelude::*;
use std::alloc::Allocator;

// Select the backend and root before crossing target features, so a
// read-only query loop can lift both decisions out of the loop.
#[inline(always)]
pub(in crate::btree) fn get<K: TreeKey, V: TreeValue, A: Allocator + Clone>(
    level: fearless_simd::Level,
    root: &Root<K, A>,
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

// A mutable lookup never has to hand the whole tree back as a vacant
// entry. Borrow the child directly, without saving or replaying a path.
#[inline]
pub(in crate::btree) fn get_mut<K: TreeKey, V: TreeValue, A: Allocator + Clone>(
    level: fearless_simd::Level,
    root: &mut Root<K, A>,
    key: u64,
) -> Option<&mut V> {
    #[inline(always)]
    fn find<K: TreeKey, V: TreeValue, A: Allocator + Clone>(
        root: &mut Root<K, A>,
        key: u64,
        probe: impl Probe<K, V, A>,
    ) -> Option<&mut V> {
        let leaf = match root {
            Root::Empty => return None,
            Root::Leaf(leaf) => leaf.as_mut(),
            Root::Branch(node) => {
                let mut branch = node.as_mut();
                loop {
                    let slot = probe.rank(branch, key);
                    match &mut branch.children {
                        Children::Branches(slots) => branch = slots[slot].as_deref_mut().unwrap(),
                        Children::Leaves(slots) => break slots[slot].as_deref_mut().unwrap(),
                    }
                }
            }
        };
        let slot = probe.locate(leaf, key).ok()?;
        Some(leaf.value_mut::<K, V>(slot))
    }
    fairytile::select_simd!(
        s,
        level = level,
        simd => s.vectorize(#[inline(always)] move || find(root, key, Vector::<_, false>(s))),
        scalar => find(root, key, Scalar),
    )
}

#[inline(always)]
fn visit<'a, K: TreeKey, S: Simd, const FIND: bool, const QUERIES: usize, A: Allocator + Clone>(
    s: S,
    root: &'a Root<K, A>,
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
            let (groups, rest) = keys.as_chunks::<QUERIES>();
            for group in groups {
                let words = group.map(TreeKey::storage);
                let leaves = route_group::<K, S, FIND, QUERIES, _>(s, branch, &words);
                // A short find can reread the original keys without moving
                // the expanded array. Longer groups reuse the routing words.
                if FIND && QUERIES == 8 {
                    for (leaf, &key) in leaves.into_iter().zip(group) {
                        f(Some(leaf), key.storage());
                    }
                } else {
                    for (leaf, word) in leaves.into_iter().zip(words) {
                        f(Some(leaf), word);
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

pub(in crate::btree) fn find<
    'a,
    K: TreeKey,
    V: TreeValue + 'a,
    const BATCH: bool,
    A: Allocator + Clone,
>(
    root: &'a Root<K, A>,
    keys: &[K],
    mut f: impl FnMut(Option<&'a V>),
) -> bool {
    fairytile::select_simd!(
        s,
        simd => {
            s.vectorize(#[inline(always)] || {
                visit_requests::<K, _, true, _>(s, root, keys, BATCH, #[inline(always)] |leaf, key| {
                    // Keep the leaf operation in this target-feature scope.
                    f(match leaf {
                        Some(leaf) => find_value::<K, V, _>(s, leaf, key),
                        None => None,
                    });
                })
            });
            true
        },
        scalar => false,
    )
}

#[inline(always)]
fn visit_requests<'a, K: TreeKey, S: Simd, const FIND: bool, A: Allocator + Clone>(
    s: S,
    root: &'a Root<K, A>,
    keys: &[K],
    short_group: bool,
    emit: impl FnMut(Option<&'a Leaf>, u64),
) {
    // Overlap independent descents before emitting answers in request order.
    if short_group || routing_lanes(s) >= 8 {
        visit::<K, _, FIND, 8, _>(s, root, keys, emit);
    } else {
        visit::<K, _, FIND, 16, _>(s, root, keys, emit);
    }
}

pub(in crate::btree) fn bounds<
    'a,
    K: TreeKey,
    V: TreeValue,
    const BATCH: bool,
    const UPPER: bool,
    A: Allocator + Clone,
>(
    map: &'a BTreeMap<K, V, A>,
    keys: &[K],
    mut f: impl FnMut(Cursor<'a, K, A>),
) {
    let root = &map.root;
    fairytile::select_simd!(
        s,
        simd => {
            s.vectorize(#[inline(always)] move || {
                let mut tail = keys;
                // Keep the local successor for short map leaves. With wide
                // vectors the same route pays off for 32-bit sets too.
                let keep_successor = !BATCH || size_of::<V>() != 0 || (routing_lanes(s) >= 8 && K::WIDTH == 4);
                // Short groups retain a cheap local successor for shallow
                // maps. Deeper routes need more outstanding requests to
                // cover the next level's latency.
                if keep_successor
                    && (routing_lanes(s) >= 8
                        || (BATCH && (K::WIDTH == 4 || routing_lanes(s) >= 4) && keys.len() >= 8 && map.height() <= 4))
                    && let Root::Branch(branch) = root
                {
                    // Keep the leaf search inside the selected SIMD kernel
                    // when the same closure serves multiple group shapes.
                    let emit = {
                        #[inline(always)]
                        |route: &BoundRoute<'a, A>, word| {
                            let slot = leaf_bound::<K, V, _>(s, route.leaf, word, UPPER);
                            f(Cursor::from_leaf_route(root, route.leaf, slot, || {
                                route.successor()
                            }));
                        }
                    };
                    // Eight-lane word vectors can overlap two more map probes
                    // before the cost of carrying their successors outweighs the gain.
                    tail = if BATCH && size_of::<V>() != 0 && routing_lanes(s) == 8 {
                        // Only the shallow pipeline repays loading the root separately.
                        if keys.len() >= 10 && map.height() <= 4 {
                            bound_groups::<_, _, 10, true, _>(s, branch, keys, emit)
                        } else {
                            bound_groups::<_, _, 10, false, _>(s, branch, keys, emit)
                        }
                    } else {
                        bound_groups::<_, _, 8, false, _>(s, branch, keys, emit)
                    };
                }
                visit_requests::<K, _, false, _>(s, root, tail, !keep_successor, #[inline(always)] |leaf, key| {
                    let slot = match leaf {
                        Some(leaf) => leaf_bound::<K, V, _>(s, leaf, key, UPPER),
                        None => 0,
                    };
                    f(Cursor::from_leaf(root, leaf, slot));
                })
            })
        },
        scalar => scalar_bounds::<K, UPPER, _>(root, keys, f),
    )
}

#[inline(always)]
fn bound_groups<
    'a,
    'q,
    K: TreeKey,
    S: Simd,
    const N: usize,
    const SHALLOW: bool,
    A: Allocator + Clone,
>(
    s: S,
    branch: &'a Branch<K, A>,
    keys: &'q [K],
    mut emit: impl FnMut(&BoundRoute<'a, A>, u64),
) -> &'q [K] {
    let (groups, rest) = keys.as_chunks::<N>();
    for group in groups {
        let routes = if SHALLOW && K::WIDTH == 4 {
            // Broadcast directly from the original words instead of
            // expanding each 32-bit key into a scratch array.
            route_group_with::<K, _, _, true, false, N, _>(s, branch, group, BoundRoute::new)
        } else {
            let words = group.map(TreeKey::storage);
            route_group_with::<K, _, _, SHALLOW, false, N, _>(s, branch, &words, BoundRoute::new)
        };
        // Keep the expanded words out of the cursor loop.
        for (route, &key) in routes.iter().zip(group) {
            emit(route, key.storage());
        }
    }
    rest
}

// Carry only the next slot's address. Load the child only on a leaf end.
struct BoundRoute<'a, A: Allocator + Clone> {
    leaf: &'a Leaf,
    next: Option<&'a Option<Box<Leaf, A>>>,
}

impl<'a, A: Allocator + Clone> BoundRoute<'a, A> {
    #[inline(always)]
    fn new(leaf: &'a Leaf, siblings: &'a Slots<Leaf, A>, slot: usize) -> Self {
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

// Select the wider pipeline by lane shape, not by host model or key data.
#[inline(always)]
fn routing_lanes<S: Simd>(_: S) -> usize {
    S::u64s::LEN
}

#[inline]
fn scalar_bounds<'a, K: TreeKey, const UPPER: bool, A: Allocator + Clone>(
    root: &'a Root<K, A>,
    keys: &[K],
    mut visitor: impl FnMut(Cursor<'a, K, A>),
) {
    for &key in keys {
        visitor(Cursor::bound(root, key.storage(), UPPER));
    }
}

impl<A: Allocator + Clone> Copy for BoundRoute<'_, A> {}
impl<A: Allocator + Clone> Clone for BoundRoute<'_, A> {
    fn clone(&self) -> Self {
        *self
    }
}
