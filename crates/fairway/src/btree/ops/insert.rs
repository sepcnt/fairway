use crate::btree::leaf::search::leaf_locate;
use crate::btree::leaf::split::{redistribute_leaf_insert, split_leaf_insert};
use crate::btree::ops::descend::{BranchTarget, Probe, Scalar, Vector};
use crate::btree::{Branch, BranchWord, Child, Children, Leaf, MAX_CHILDREN, Root, TreeKey};
use crate::btree::{TreeValue, leaf::Mode};
use fearless_simd::prelude::Simd;

enum Added<K: TreeKey, V: TreeValue> {
    Present(V),
    New {
        minimum: Option<K::Word>,
        sibling: Option<(K::Word, Child<K>)>,
    },
}

fn try_insert<K: TreeKey, V: TreeValue>(
    leaf: &mut Leaf,
    key: u64,
    value: V,
    replace: bool,
    probe: &impl Probe<K, V>,
) -> Result<Added<K, V>, usize> {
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

fn split<K: TreeKey, V: TreeValue>(
    leaf: &mut Leaf,
    at: usize,
    key: u64,
    value: V,
    edges: [bool; 2],
) -> Added<K, V> {
    let (left, right, fence) = split_leaf_insert::<K, V>(leaf, at, key, value, edges);
    *leaf = left;
    Added::New {
        minimum: (at == 0).then(|| K::Word::narrow(key)),
        sibling: Some((K::Word::narrow(fence), Child::Leaf(Box::new(right)))),
    }
}

impl<K: TreeKey> Branch<K> {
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
        [first, last]: [bool; 2],
        probe: &impl Probe<K, V>,
        split_at: Option<usize>,
    ) -> Added<K, V> {
        let slot = probe.rank(self, key);
        let edges = [first && slot == 0, last && slot + 1 == self.len];
        let outcome = match &mut self.children {
            Children::Branches(children) => children[slot]
                .as_deref_mut()
                .expect("allocated branch")
                .insert(key, value, replace, edges, probe, split_at),
            Children::Leaves(children) => {
                let leaf = children[slot].as_deref_mut().expect("allocated leaf");
                let attempt = match split_at {
                    // The local path already located the key and neither
                    // insertion nor rebalancing could change the tree.
                    Some(at) => Err(at),
                    None => try_insert::<K, V>(leaf, key, value, replace, probe),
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
            self.insert_sibling(slot + 1, child, minimum)
                .map(|right| (right.minimum, Child::Branch(right)))
        });
        Added::New {
            minimum: minimum.filter(|_| slot == 0),
            sibling,
        }
    }
}

impl<K: TreeKey> Root<K> {
    pub(in crate::btree) fn insert<V: TreeValue>(
        &mut self,
        level: fearless_simd::Level,
        key: K,
        value: V,
        replace: bool,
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
                    Err(split_at) => self.insert_with(key, value, replace, &Vector::<_, false>(s), split_at),
                }
            },
            scalar => self.insert_with(key, value, replace, &Scalar, None),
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
        let mut branch = branch.as_mut();
        let target = BranchTarget::new::<K>(simd, key);
        let child_slot = loop {
            let slot = target.rank::<K, false, true>(branch);
            if matches!(branch.children, Children::Leaves(_)) {
                break slot;
            }
            let Children::Branches(children) = &mut branch.children else {
                unreachable!()
            };
            branch = children[slot].as_deref_mut().expect("allocated branch");
        };
        let Children::Leaves(children) = &mut branch.children else {
            unreachable!()
        };
        let leaf = children[child_slot].as_deref_mut().expect("allocated leaf");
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
                if leaf.insert::<K, V>(at, key, value)
                    || branch.redistribute(child_slot, at, key, value)
                {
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
        probe: &impl Probe<K, V>,
        split_at: Option<usize>,
    ) -> Option<V> {
        let outcome = match self {
            Self::Empty => {
                self.install_first_leaf(key, value);
                return None;
            }
            Self::Leaf(leaf) => try_insert::<K, V>(leaf, key, value, replace, probe)
                .unwrap_or_else(|at| split(leaf, at, key, value, [true; 2])),
            Self::Branch(branch) => branch.insert(key, value, replace, [true; 2], probe, split_at),
        };
        match outcome {
            Added::Present(old) => Some(old),
            Added::New {
                sibling: Some((fence, right)),
                ..
            } => {
                self.promote_root(fence, right);
                None
            }
            Added::New { sibling: None, .. } => None,
        }
    }

    #[cold]
    #[inline(never)]
    fn install_first_leaf<V: TreeValue>(&mut self, key: u64, value: V) {
        let leaf = Leaf::from_entries::<K, V>(Mode::Offset8, key, core::iter::once((key, value)));
        *self = Self::Leaf(Box::new(leaf));
    }

    #[cold]
    #[inline(never)]
    fn promote_root(&mut self, fence: K::Word, right: Child<K>) {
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
        *self = Self::Branch(Box::new(Branch {
            separators,
            children,
            len: 2,
            minimum,
        }));
    }
}

fn two<T>(left: Box<T>, right: Box<T>) -> crate::btree::Slots<T> {
    let mut slots = core::array::from_fn(|_| None);
    slots[0] = Some(left);
    slots[1] = Some(right);
    slots
}
