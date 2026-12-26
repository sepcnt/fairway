//! Branch paths belong to sequential walks, not every batch result.
use super::{Branch, Children, Leaf, MIN_CHILDREN, Root, TreeKey};
use crate::btree::{TreeValue, leaf::WalkKeys};

const DEPTH: usize = (usize::MAX / 2).ilog(MIN_CHILDREN) as usize + 1;

#[derive(Clone, Copy)]
struct Frame<'a, K: TreeKey> {
    node: &'a Branch<K>,
    slot: usize,
}

pub(super) struct Path<'a, K: TreeKey> {
    frames: [Option<Frame<'a, K>>; DEPTH],
    depth: usize,
    siblings: LeafSiblings<'a>,
}

struct LeafSiblings<'a> {
    leaves: &'a [Option<Box<Leaf>>],
    slot: usize,
}

#[derive(Clone, Copy)]
enum PathRoute {
    Edge { backwards: bool },
    Key(u64),
}

impl PathRoute {
    fn slot<K: TreeKey>(self, branch: &Branch<K>) -> usize {
        match self {
            Self::Edge { backwards: true } => branch.len - 1,
            Self::Edge { backwards: false } => 0,
            Self::Key(key) => branch.rank(key),
        }
    }
}

impl<'a, K: TreeKey> Path<'a, K> {
    fn start(root: &'a Branch<K>, route: PathRoute) -> Self {
        let mut frames = [None; DEPTH];
        let (depth, siblings) = Self::descend(root, &mut frames, 0, route);
        Self {
            frames,
            depth,
            siblings,
        }
    }

    fn leaf(&self) -> &'a Leaf {
        self.siblings.leaves[self.siblings.slot]
            .as_deref()
            .expect("live leaf")
    }

    // Edge walks, keyed seeks and parent crossings share one path builder.
    #[inline(never)]
    fn descend(
        mut branch: &'a Branch<K>,
        frames: &mut [Option<Frame<'a, K>>; DEPTH],
        mut depth: usize,
        route: PathRoute,
    ) -> (usize, LeafSiblings<'a>) {
        loop {
            let slot = route.slot(branch);
            match &branch.children {
                Children::Branches(slots) => {
                    frames[depth] = Some(Frame { node: branch, slot });
                    depth += 1;
                    branch = slots[slot].as_deref().expect("live branch");
                }
                Children::Leaves(slots) => {
                    return (
                        depth,
                        LeafSiblings {
                            leaves: &slots[..branch.len],
                            slot,
                        },
                    );
                }
            }
        }
    }
    #[inline(always)]
    pub(super) fn adjacent(&mut self, backwards: bool) -> Option<&'a Leaf> {
        let index = if backwards {
            self.siblings.slot.wrapping_sub(1)
        } else {
            self.siblings.slot + 1
        };
        if let Some(child) = self.siblings.leaves.get(index) {
            self.siblings.slot = index;
            return child.as_deref();
        }
        self.cross_parent(backwards)
    }
    // Nearby siblings are individually allocated. Fetch the value column
    // along with the header; a header-only hint misses most of a full walk.
    #[inline(always)]
    pub(super) fn prefetch_sibling(&self) {
        use zerocopy::IntoBytes;

        if let Some(Some(leaf)) = self.siblings.leaves.get(self.siblings.slot + 2) {
            for line in leaf.as_bytes().as_chunks::<64>().0 {
                fearless_simd::prefetch_read(&line[0]);
            }
        }
    }

    #[inline(never)]
    fn cross_parent(&mut self, backwards: bool) -> Option<&'a Leaf> {
        for i in (0..self.depth).rev() {
            let Frame { node, slot } = self.frames[i].expect("selected path");
            let next = if backwards {
                slot.checked_sub(1)
            } else {
                (slot + 1 < node.len).then_some(slot + 1)
            };
            let Some(next) = next else { continue };
            let Children::Branches(slots) = &node.children else {
                unreachable!("a saved frame leads to another branch");
            };
            self.frames[i] = Some(Frame { node, slot: next });
            let child = slots[next].as_deref().expect("live branch");
            let (depth, siblings) = Self::descend(
                child,
                &mut self.frames,
                i + 1,
                PathRoute::Edge { backwards },
            );
            self.depth = depth;
            self.siblings = siblings;
            return Some(self.leaf());
        }
        None
    }
}

#[derive(Clone, Copy)]
pub(in crate::btree) struct Cursor<'a, K: TreeKey> {
    root: Option<&'a Root<K>>,
    leaf: Option<&'a Leaf>,
    slot: usize,
}

impl<K: TreeKey> Default for Cursor<'_, K> {
    fn default() -> Self {
        Self {
            root: None,
            leaf: None,
            slot: 0,
        }
    }
}

impl<'a, K: TreeKey> Cursor<'a, K> {
    pub(in crate::btree) fn bound(root: &'a Root<K>, key: u64, upper: bool) -> Self {
        let leaf = root.leaf(key);
        Self::from_leaf(root, leaf, leaf.map_or(0, |leaf| leaf.bound(key, upper)))
    }

    pub(super) fn from_leaf(root: &'a Root<K>, leaf: Option<&'a Leaf>, slot: usize) -> Self {
        if let Some(leaf) = leaf
            && slot == leaf.len()
        {
            return Self {
                root: Some(root),
                leaf: Self::adjacent(root, leaf, false),
                slot: 0,
            };
        }
        Self {
            root: Some(root),
            leaf,
            slot,
        }
    }

    #[inline(always)]
    pub(super) fn from_leaf_route(
        root: &'a Root<K>,
        leaf: &'a Leaf,
        slot: usize,
        successor: impl FnOnce() -> Option<&'a Leaf>,
    ) -> Self {
        if slot == leaf.len()
            && let Some(next) = successor()
        {
            return Self {
                root: Some(root),
                leaf: Some(next),
                slot: 0,
            };
        }
        Self::from_leaf(root, Some(leaf), slot)
    }

    #[inline(always)]
    pub(in crate::btree) fn entry<V: TreeValue>(self) -> Option<(K, V)> {
        Some(self.leaf?.entry(self.slot))
    }

    pub(in crate::btree) fn advance(&mut self) {
        if let Some(leaf) = self.leaf {
            self.slot += 1;
            if self.slot == leaf.len() {
                self.cross(leaf, false);
            }
        }
    }

    pub(in crate::btree) fn retreat(&mut self) {
        match self.leaf {
            Some(_) if self.slot > 0 => self.slot -= 1,
            Some(leaf) => self.cross(leaf, true),
            None => {
                self.leaf = match self.root {
                    Some(Root::Branch(branch)) => {
                        Some(Path::start(branch, PathRoute::Edge { backwards: true }).leaf())
                    }
                    Some(Root::Leaf(leaf)) => Some(leaf),
                    _ => None,
                };
                self.slot = self.leaf.map_or(0, |leaf| leaf.len() - 1);
            }
        }
    }

    fn adjacent(root: &'a Root<K>, leaf: &'a Leaf, backwards: bool) -> Option<&'a Leaf> {
        match root {
            Root::Branch(branch) => {
                let minimum = leaf.key(0);
                Path::start(branch, PathRoute::Key(minimum)).adjacent(backwards)
            }
            _ => None,
        }
    }

    fn cross(&mut self, leaf: &'a Leaf, backwards: bool) {
        self.leaf = self
            .root
            .and_then(|root| Self::adjacent(root, leaf, backwards));
        self.slot = if backwards {
            self.leaf.map_or(0, |leaf| leaf.len() - 1)
        } else {
            0
        };
    }
}

pub(in crate::btree) struct Walk<'a, K: TreeKey, V: TreeValue> {
    pub(super) path: Option<Path<'a, K>>,
    pub(super) run: LeafRun<'a, V>,
}

// Keep the hot slot interval separate from the branch stack. Only the path
// escapes to the out-of-line leaf transition, never these loop variables.
pub(super) struct LeafRun<'a, V: TreeValue> {
    keys: WalkKeys<'a>,
    // The live interval is lo..values.len(), even for zero-sized set values.
    values: &'a [V],
    lo: usize,
}

impl<'a, V: TreeValue> LeafRun<'a, V> {
    #[inline(always)]
    pub(super) fn new<K: TreeKey>(leaf: &'a Leaf, lo: usize) -> Self {
        Self {
            keys: leaf.walk_keys(),
            values: leaf.value_column::<K, V>(),
            lo,
        }
    }
}

impl<'a, K: TreeKey, V: TreeValue> Walk<'a, K, V> {
    fn at(path: Option<Path<'a, K>>, leaf: &'a Leaf, slot: usize) -> Self {
        Self {
            path,
            run: LeafRun::new::<K>(leaf, slot),
        }
    }

    #[inline(always)]
    pub(in crate::btree) fn edge(root: &'a Root<K>, backwards: bool) -> Option<Self> {
        match root {
            Root::Empty => None,
            Root::Leaf(leaf) => Some(Self::at(None, leaf, 0)),
            Root::Branch(branch) => {
                let path = Path::start(branch, PathRoute::Edge { backwards });
                let leaf = path.leaf();
                Some(Self::at(Some(path), leaf, 0))
            }
        }
    }

    pub(in crate::btree) fn seek(root: &'a Root<K>, key: u64, upper: bool) -> Option<Self> {
        match root {
            Root::Empty => None,
            Root::Leaf(leaf) => {
                let slot = leaf.bound(key, upper);
                (slot < leaf.len()).then(|| Self::at(None, leaf, slot))
            }
            Root::Branch(branch) => {
                let mut path = Path::start(branch, PathRoute::Key(key));
                let mut slot = path.leaf().bound(key, upper);
                if slot == path.leaf().len() {
                    path.adjacent(false)?;
                    slot = 0;
                }
                let leaf = path.leaf();
                Some(Self::at(Some(path), leaf, slot))
            }
        }
    }

    #[inline(always)]
    pub(in crate::btree) fn adjacent(&mut self, backwards: bool) -> Option<()> {
        let leaf = self.path.as_mut()?.adjacent(backwards)?;
        self.run = LeafRun::new::<K>(leaf, 0);
        Some(())
    }

    #[inline(always)]
    pub(in crate::btree) fn pop<const BACKWARDS: bool>(&mut self) -> Option<(K, V)> {
        self.run.pop::<K, BACKWARDS>()
    }
}

impl<V: TreeValue> LeafRun<'_, V> {
    pub(super) fn len(&self) -> usize {
        self.values.len() - self.lo
    }

    fn take_slots(&mut self) -> core::ops::Range<usize> {
        let end = self.values.len();
        core::mem::replace(&mut self.lo, end)..end
    }

    // The visitor must reach the width-specialized loop in the caller's ISA.
    #[inline(always)]
    pub(super) fn fold_remaining<K: TreeKey, B>(
        &mut self,
        accum: B,
        mut f: impl FnMut(B, (K, V)) -> B,
    ) -> B {
        let slots = self.take_slots();
        self.keys
            .fold_keys(slots.clone(), &self.values[slots], accum, |a, k, &v| {
                f(a, (k, v))
            })
    }

    #[inline(always)]
    pub(in crate::btree) fn pop<K: TreeKey, const BACKWARDS: bool>(&mut self) -> Option<(K, V)> {
        let (slot, value) = if BACKWARDS {
            let (&last, prefix) = self.values.split_last()?;
            if prefix.len() < self.lo {
                return None;
            }
            self.values = prefix;
            (prefix.len(), last)
        } else {
            let slot = self.lo;
            let value = *self.values.get(slot)?;
            self.lo += 1;
            (slot, value)
        };
        Some((K::from_storage(self.keys.entry_key::<K, V>(slot)), value))
    }
}

impl LeafRun<'_, ()> {
    pub(super) fn copy_keys<K: TreeKey>(
        &mut self,
        out: &mut [K; super::leaf::MAX_SET_KEYS],
    ) -> usize {
        // Widening into 64-bit keys benefits from the native vector width.
        // Keep the same decoder in the caller for smaller keys.
        if K::WIDTH == 8 {
            use fearless_simd::prelude::Simd;
            return fairytile::select_simd!(
                s,
                simd => s.vectorize(#[inline(always)] move || self.write_keys(out)),
                scalar => self.write_keys(out),
            );
        }
        self.write_keys(out)
    }

    #[inline(always)]
    fn write_keys<K: TreeKey>(&mut self, out: &mut [K; super::leaf::MAX_SET_KEYS]) -> usize {
        let slots = self.take_slots();
        let n = slots.len();
        self.keys
            .fold_keys(slots, &mut out[..n], (), |(), k, dst| *dst = k);
        n
    }
}

#[cfg(feature = "internal-inspect")]
impl<K: TreeKey> Cursor<'_, K> {
    pub(in crate::btree) fn physical_position(self) -> crate::btree::inspect::CursorState {
        crate::btree::inspect::CursorState {
            leaf: self
                .leaf
                .map_or(usize::MAX, |leaf| core::ptr::from_ref(leaf).addr()),
            slot: self.slot,
        }
    }
}
