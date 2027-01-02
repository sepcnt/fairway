//! Entry lookup separates the immutable search from the exclusive value borrow.
use super::{
    BTreeMap, Children, Leaf, Root, TreeKey, TreeValue,
    cursor::DEPTH,
    leaf::search::find_value_slot,
    ops::descend::{Probe, Scalar, Vector},
};
use core::fmt;
use fearless_simd::Simd;
use std::alloc::Allocator;

/// A single key in a packed map.
pub enum Entry<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global> {
    Occupied(OccupiedEntry<'a, K, V>),
    Vacant(VacantEntry<'a, K, V, A>),
}

impl<K: TreeKey + fmt::Debug, V: TreeValue + fmt::Debug, A: Allocator + Clone> fmt::Debug
    for Entry<'_, K, V, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Occupied(entry) => f.debug_tuple("Occupied").field(entry).finish(),
            Self::Vacant(entry) => f.debug_tuple("Vacant").field(entry).finish(),
        }
    }
}

/// An existing key and an exclusive borrow of its packed value.
pub struct OccupiedEntry<'a, K: TreeKey, V: TreeValue> {
    key: K,
    value: &'a mut V,
}

/// A missing key and the map in which to insert it.
pub struct VacantEntry<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global> {
    key: K,
    map: &'a mut BTreeMap<K, V, A>,
}

impl<K: TreeKey + fmt::Debug, V: TreeValue + fmt::Debug> fmt::Debug for OccupiedEntry<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OccupiedEntry")
            .field("key", &self.key)
            .field("value", self.value)
            .finish()
    }
}

impl<K: TreeKey + fmt::Debug, V: TreeValue, A: Allocator + Clone> fmt::Debug
    for VacantEntry<'_, K, V, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("VacantEntry").field(&self.key).finish()
    }
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> BTreeMap<K, V, A> {
    /// Access the smallest entry, or `None` if the map is empty.
    ///
    /// ```
    /// use fairway::btree::BTreeMap;
    /// let mut map = BTreeMap::from([(2u32, 20), (5, 50)]);
    /// *map.first_entry().unwrap().get_mut() += 1;
    /// assert_eq!(map[&2], 21);
    /// assert_eq!(*map.last_entry().unwrap().key(), 5);
    /// ```
    #[inline(always)]
    pub fn first_entry(&mut self) -> Option<OccupiedEntry<'_, K, V>> {
        self.edge_entry::<false>()
    }

    /// Access the largest entry, or `None` if the map is empty.
    #[inline(always)]
    pub fn last_entry(&mut self) -> Option<OccupiedEntry<'_, K, V>> {
        self.edge_entry::<true>()
    }

    // Both the child and the leaf slot are known by position. Borrow
    // the value on the way down, without looking up the decoded key.
    #[inline(always)]
    fn edge_entry<const BACK: bool>(&mut self) -> Option<OccupiedEntry<'_, K, V>> {
        let edge = |n: usize| if BACK { n - 1 } else { 0 };
        let leaf: &mut Leaf = match &mut self.root {
            Root::Empty => return None,
            Root::Leaf(leaf) => leaf,
            Root::Branch(root) => {
                let mut branch = root.as_mut();
                loop {
                    let i = edge(branch.len);
                    match &mut branch.children {
                        Children::Branches(slots) => branch = slots[i].as_deref_mut().unwrap(),
                        Children::Leaves(slots) => break slots[i].as_deref_mut().unwrap(),
                    }
                }
            }
        };
        let slot = edge(leaf.len());
        Some(OccupiedEntry {
            key: K::from_storage(leaf.key(slot)),
            value: leaf.value_mut::<K, V>(slot),
        })
    }

    /// Access an existing value or defer its construction until insertion.
    #[inline]
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V, A> {
        fairytile::select_simd!(
            s,
            level = self.level,
            simd => s.vectorize(#[inline(always)] move || {
                self.entry_with(key, Vector::<_, false>(s), |leaf, word| {
                    find_value_slot::<K, V, _>(s, leaf, word).map(|(_, slot)| slot)
                })
            }),
            scalar => self.entry_with(key, Scalar, Leaf::find),
        )
    }

    #[inline(always)]
    fn entry_with(
        &mut self,
        key: K,
        probe: impl Probe<K, V, A>,
        find: impl FnOnce(&Leaf, u64) -> Option<usize>,
    ) -> Entry<'_, K, V, A> {
        // Until a hit is known, a vacancy needs the whole mutable tree.
        // Remember child indices so taking the exclusive borrow does not
        // repeat separator comparisons or search the leaf again.
        let mut path = [0u8; DEPTH];
        let vacant = |map| Entry::Vacant(VacantEntry { key, map });
        let word = key.storage();
        let leaf = match &self.root {
            Root::Empty => return vacant(self),
            Root::Leaf(leaf) => leaf.as_ref(),
            Root::Branch(root) => {
                let mut branch = root.as_ref();
                let mut depth = 0;
                loop {
                    let slot = probe.rank(branch, word);
                    path[depth] = slot as u8;
                    depth += 1;
                    match &branch.children {
                        Children::Branches(slots) => branch = slots[slot].as_deref().unwrap(),
                        Children::Leaves(slots) => break slots[slot].as_deref().unwrap(),
                    }
                }
            }
        };
        let Some(slot) = find(leaf, word) else {
            return vacant(self);
        };
        let leaf: &mut Leaf = match &mut self.root {
            Root::Empty => unreachable!(),
            Root::Leaf(leaf) => leaf,
            Root::Branch(root) => {
                let mut branch = root.as_mut();
                let mut steps = path.into_iter();
                loop {
                    let index = usize::from(steps.next().unwrap());
                    match &mut branch.children {
                        Children::Branches(slots) => branch = slots[index].as_deref_mut().unwrap(),
                        Children::Leaves(slots) => break slots[index].as_deref_mut().unwrap(),
                    }
                }
            }
        };
        Entry::Occupied(OccupiedEntry {
            key,
            value: leaf.value_mut::<K, V>(slot),
        })
    }
}

impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> Entry<'a, K, V, A> {
    pub fn key(&self) -> &K {
        match self {
            Self::Occupied(e) => e.key(),
            Self::Vacant(e) => e.key(),
        }
    }

    /// Set the value, returning the occupied entry.
    ///
    /// ```
    /// use fairway::btree::BTreeMap;
    /// let mut map = BTreeMap::<i64, u32>::new();
    /// let mut entry = map.entry(7).insert_entry(4);
    /// assert_eq!(entry.insert(5), 4);
    /// *entry.into_mut() += 1;
    /// assert_eq!(map[&7], 6);
    /// ```
    #[inline]
    pub fn insert_entry(self, value: V) -> OccupiedEntry<'a, K, V> {
        match self {
            Self::Occupied(mut entry) => {
                entry.insert(value);
                entry
            }
            Self::Vacant(entry) => entry.insert_entry(value),
        }
    }

    #[inline]
    pub fn and_modify(mut self, edit: impl FnOnce(&mut V)) -> Self {
        if let Self::Occupied(e) = &mut self {
            edit(e.get_mut());
        }
        self
    }
    #[inline]
    pub fn or_insert(self, value: V) -> &'a mut V {
        self.or_insert_with(|| value)
    }
    #[inline]
    pub fn or_default(self) -> &'a mut V {
        self.or_insert_with(V::default)
    }
    #[inline]
    pub fn or_insert_with(self, make: impl FnOnce() -> V) -> &'a mut V {
        self.or_insert_with_key(|_| make())
    }
    #[inline]
    pub fn or_insert_with_key(self, make: impl FnOnce(&K) -> V) -> &'a mut V {
        match self {
            Self::Occupied(e) => e.into_mut(),
            Self::Vacant(e) => {
                let v = make(e.key());
                e.insert(v)
            }
        }
    }
}

impl<'a, K: TreeKey, V: TreeValue> OccupiedEntry<'a, K, V> {
    pub fn key(&self) -> &K {
        &self.key
    }
    pub fn get(&self) -> &V {
        self.value
    }
    pub fn get_mut(&mut self) -> &mut V {
        self.value
    }
    pub fn into_mut(self) -> &'a mut V {
        self.value
    }
    pub fn insert(&mut self, value: V) -> V {
        core::mem::replace(self.value, value)
    }
}

impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> VacantEntry<'a, K, V, A> {
    pub fn key(&self) -> &K {
        &self.key
    }
    pub fn into_key(self) -> K {
        self.key
    }
    /// Insert the value and return a handle to the new entry.
    #[inline]
    pub fn insert_entry(self, value: V) -> OccupiedEntry<'a, K, V> {
        OccupiedEntry {
            key: self.key,
            value: self.insert(value),
        }
    }

    pub fn insert(self, value: V) -> &'a mut V {
        self.map.insert_unique(self.key, value);
        // A split or redistribution can move the inserted value.
        self.map.get_mut(&self.key).expect("newly inserted key")
    }
}
