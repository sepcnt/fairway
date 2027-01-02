use crate::btree::leaf::search::leaf_locate;
use crate::btree::leaf::split::{redistribute_leaf_insert, split_leaf_insert};
use crate::btree::ops::descend::{Probe, Scalar, Vector, leaf_parent_mut};
use crate::btree::{Branch, BranchWord, Child, Children, Leaf, MAX_CHILDREN, Root, TreeKey};
use crate::btree::{TreeValue, leaf::Mode};
use fearless_simd::prelude::Simd;
use std::alloc::Allocator;

// A second descent may reuse the slot found by the local insertion path.
struct InsertPath {
    edges: [bool; 2],
    split_at: Option<usize>,
}

enum Added<K: TreeKey, V: TreeValue, A: Allocator + Clone> {
    Present(V),
    New {
        minimum: Option<K::Word>,
        sibling: Option<(K::Word, Child<K, A>)>,
    },
}

fn try_insert<K: TreeKey, V: TreeValue, A: Allocator + Clone>(
    leaf: &mut Leaf,
    key: u64,
    value: V,
    replace: bool,
    probe: &impl Probe<K, V, A>,
) -> Result<Added<K, V, A>, usize> {
    match probe.locate(leaf, key) {
        Ok(slot) => {
            let old = leaf.value::<K, V>(slot);
            if replace {
                leaf.set_value::<K, V>(slot, value);
            }
            Ok(Added::Present(old))
        }
        Err(slot) if leaf.insert::<K, V>(slot, key, value) => Ok(Added::New {
            minimum: (slot == 0).then(|| K::Word::narrow(key)),
            sibling: None,
        }),
        Err(slot) => Err(slot),
    }
}

fn split<K: TreeKey, V: TreeValue, A: Allocator + Clone>(
    leaf: &mut Leaf,
    at: usize,
    key: u64,
    value: V,
    edges: [bool; 2],
    alloc: &A,
) -> Added<K, V, A> {
    let (left, right, fence) = split_leaf_insert::<K, V>(leaf, at, key, value, edges);
    *leaf = left;
    Added::New {
        minimum: (at == 0).then(|| K::Word::narrow(key)),
        sibling: Some((
            K::Word::narrow(fence),
            Child::Leaf(Box::new_in(right, alloc.clone())),
        )),
    }
}

impl<K: TreeKey, A: Allocator + Clone> Branch<K, A> {
    fn redistribute<V: TreeValue>(&mut self, slot: usize, at: usize, key: u64, value: V) -> bool {
        for (left, target_right) in [
            (slot.checked_sub(1), true),
            ((slot + 1 < self.len).then_some(slot), false),
        ] {
            let Some(left) = left else { continue };
            let Children::Leaves(slots) = &mut self.children else {
                unreachable!()
            };
            let [a, b] = slots
                .get_disjoint_mut([left, left + 1])
                .expect("valid siblings");
            let a = a.as_deref_mut().expect("allocated leaf");
            let b = b.as_deref_mut().expect("allocated leaf");
            if let Some((lo, fence)) =
                redistribute_leaf_insert::<K, V>([a, b], target_right, at, key, value)
            {
                self.set_minimum(left, K::Word::narrow(lo));
                self.separators[left] = K::Word::narrow(fence);
                return true;
            }
        }
        false
    }

    fn insert<V: TreeValue>(
        &mut self,
        key: u64,
        value: V,
        replace: bool,
        path: InsertPath,
        probe: &impl Probe<K, V, A>,
        alloc: &A,
    ) -> Added<K, V, A> {
        let InsertPath {
            edges: [first, last],
            split_at,
        } = path;
        let slot = probe.rank(self, key);
        let edges = [first && slot == 0, last && slot + 1 == self.len];
        let outcome = match &mut self.children {
            Children::Branches(children) => children[slot]
                .as_deref_mut()
                .expect("allocated branch")
                .insert(
                    key,
                    value,
                    replace,
                    InsertPath { edges, split_at },
                    probe,
                    alloc,
                ),
            Children::Leaves(children) => {
                let leaf = children[slot].as_deref_mut().expect("allocated leaf");
                let attempt = match split_at {
                    // The local path already located the key and neither
                    // insertion nor rebalancing could change the tree.
                    Some(at) => Err(at),
                    None => try_insert::<K, V, _>(leaf, key, value, replace, probe),
                };
                match attempt {
                    Ok(outcome) => outcome,
                    Err(at) => {
                        let old_minimum = self.minimum;
                        if split_at.is_none() && self.redistribute(slot, at, key, value) {
                            return Added::New {
                                minimum: (old_minimum != self.minimum).then_some(self.minimum),
                                sibling: None,
                            };
                        }
                        let Children::Leaves(children) = &mut self.children else {
                            unreachable!()
                        };
                        split(
                            children[slot].as_deref_mut().expect("allocated leaf"),
                            at,
                            key,
                            value,
                            edges,
                            alloc,
                        )
                    }
                }
            }
        };
        let Added::New { minimum, sibling } = outcome else {
            return outcome;
        };
        if let Some(minimum) = minimum {
            self.set_minimum(slot, minimum);
        }
        let sibling = sibling.and_then(|(minimum, child)| {
            self.insert_sibling(slot + 1, child, minimum, alloc)
                .map(|right| (right.minimum, Child::Branch(right)))
        });
        Added::New {
            minimum: minimum.filter(|_| slot == 0),
            sibling,
        }
    }
}

impl<K: TreeKey, A: Allocator + Clone> Root<K, A> {
    pub(in crate::btree) fn insert<V: TreeValue>(
        &mut self,
        level: fearless_simd::Level,
        key: K,
        value: V,
        replace: bool,
        alloc: &A,
    ) -> Option<V> {
        let key = key.storage();
        fairytile::select_simd!(
            s,
            level = level,
            simd => {
                let local = s.vectorize(
                    #[inline(always)]
                    || self.insert_in_leaf(s, key, value, replace),
                );
                match local {
                    Ok(result) => result,
                    Err(split_at) => self.insert_with(key, value, replace, &Vector::<_, false>(s), split_at, alloc),
                }
            },
            scalar => self.insert_with(key, value, replace, &Scalar, None, alloc),
        )
    }

    // A local insertion does not need to keep ancestors live. A change to
    // the minimum or to the tree shape uses the structural insertion path.
    #[inline(always)]
    fn insert_in_leaf<V: TreeValue, S: Simd>(
        &mut self,
        simd: S,
        key: u64,
        value: V,
        replace: bool,
    ) -> Result<Option<V>, Option<usize>> {
        let Self::Branch(branch) = self else {
            return Err(None);
        };
        let (branch, child_slot) = leaf_parent_mut(simd, branch, key);
        let Children::Leaves(children) = &mut branch.children else {
            unreachable!()
        };
        let leaf = children[child_slot].as_deref_mut().expect("allocated leaf");
        if size_of::<V>() == 0
            && let Some(inserted) = leaf.edit_set_key::<K, S, true>(simd, key)
        {
            return Ok((!inserted).then_some(value));
        }
        match leaf_locate::<K, V, _>(simd, leaf, key) {
            Ok(slot) => {
                let old = leaf.value::<K, V>(slot);
                if replace {
                    leaf.set_value::<K, V>(slot, value);
                }
                Ok(Some(old))
            }
            Err(0) => Err(None),
            Err(at) => {
                // The inserted key follows an existing key in the leaf.
                // Redistributing with a sibling cannot change the parent
                // minimum, so there is nothing to propagate to ancestors.
                let inserted = if Mode::Offset16.capacity::<K, V>() == 48
                    && leaf.allocation_mode() == Mode::Offset16
                    && let Ok(offset) = u16::try_from(key - leaf.first_key())
                {
                    leaf.insert_halfword(simd, at, offset, value)
                } else {
                    leaf.insert::<K, V>(at, key, value)
                };
                if inserted || branch.redistribute(child_slot, at, key, value) {
                    Ok(None)
                } else {
                    Err(Some(at))
                }
            }
        }
    }

    #[inline(never)]
    fn insert_with<V: TreeValue>(
        &mut self,
        key: u64,
        value: V,
        replace: bool,
        probe: &impl Probe<K, V, A>,
        split_at: Option<usize>,
        alloc: &A,
    ) -> Option<V> {
        let outcome = match self {
            Self::Empty => {
                self.install_first_leaf(key, value, alloc);
                return None;
            }
            Self::Leaf(leaf) => try_insert::<K, V, _>(leaf, key, value, replace, probe)
                .unwrap_or_else(|at| split(leaf, at, key, value, [true; 2], alloc)),
            Self::Branch(branch) => branch.insert(
                key,
                value,
                replace,
                InsertPath {
                    edges: [true; 2],
                    split_at,
                },
                probe,
                alloc,
            ),
        };
        match outcome {
            Added::Present(old) => Some(old),
            Added::New {
                sibling: Some((fence, right)),
                ..
            } => {
                self.promote_root(fence, right, alloc);
                None
            }
            Added::New { sibling: None, .. } => None,
        }
    }

    #[cold]
    #[inline(never)]
    fn install_first_leaf<V: TreeValue>(&mut self, key: u64, value: V, alloc: &A) {
        let leaf = Leaf::from_entries::<K, V>(Mode::Offset8, key, core::iter::once((key, value)));
        *self = Self::Leaf(Box::new_in(leaf, alloc.clone()));
    }

    #[cold]
    #[inline(never)]
    fn promote_root(&mut self, fence: K::Word, right: Child<K, A>, alloc: &A) {
        let (children, minimum) = match (core::mem::replace(self, Self::Empty), right) {
            (Self::Leaf(left), Child::Leaf(right)) => {
                let minimum = K::Word::narrow(left.key(0));
                (Children::Leaves(two(left, right)), minimum)
            }
            (Self::Branch(left), Child::Branch(right)) => {
                let minimum = left.minimum;
                (Children::Branches(two(left, right)), minimum)
            }
            _ => unreachable!("root children share level"),
        };
        let mut separators = [K::Word::MAX; MAX_CHILDREN - 1];
        separators[0] = fence;
        *self = Self::Branch(Box::new_in(
            Branch {
                separators,
                children,
                len: 2,
                minimum,
            },
            alloc.clone(),
        ));
    }
}

fn two<T, A: Allocator + Clone>(left: Box<T, A>, right: Box<T, A>) -> crate::btree::Slots<T, A> {
    let mut slots = core::array::from_fn(|_| None);
    slots[0] = Some(left);
    slots[1] = Some(right);
    slots
}
