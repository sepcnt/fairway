use crate::{Column, Footprint, MemoryFixture};
use fairway::btree::{BTreeMap, BTreeSet, TreeKey, TreeValue};

fn memory_rows<K: Copy + Ord, T: Default>(
    dense: &[K],
    worst: &[K],
    erase_count: usize,
    build: impl Fn(&[K]) -> T,
    insert: impl Fn(&mut T, K),
    erase: impl Fn(&mut T, K),
    footprint: impl Fn(&T) -> Footprint,
) -> [Footprint; 7] {
    let insert_erase = |keys: &[K], erase_count| {
        let mut tree = T::default();
        for &key in keys {
            insert(&mut tree, key);
        }
        let after_insert = footprint(&tree);
        // The pinned InsertEraseMemory validates these same sizes.
        assert_eq!(after_insert.live, keys.len());
        for &key in &keys[..erase_count] {
            erase(&mut tree, key);
        }
        let after_erase = if erase_count == 0 {
            after_insert
        } else {
            footprint(&tree)
        };
        assert_eq!(after_erase.live, keys.len() - erase_count);
        (after_insert, after_erase)
    };
    let (random, erased) = insert_erase(dense, erase_count);
    let mut sorted = dense.to_vec();
    sorted.sort_unstable();
    let ascending = insert_erase(&sorted, 0).0;
    sorted.reverse();
    let descending = insert_erase(&sorted, 0).0;
    [
        footprint(&build(dense)),
        random,
        erased,
        ascending,
        descending,
        footprint(&build(worst)),
        insert_erase(worst, 0).0,
    ]
}

impl MemoryFixture<'_> {
    pub(crate) unsafe fn set<K: TreeKey>(&self) -> [Footprint; 7] {
        // SAFETY: the caller selects the matching key layout.
        let (dense, worst) = unsafe {
            (
                self.0.column::<K>(Column::MemoryKeys),
                self.0.column::<K>(Column::MemoryWorst),
            )
        };
        memory_rows(
            dense,
            worst,
            self.0.counts().erase,
            BTreeSet::build,
            |tree, key| {
                tree.insert(key);
            },
            |tree, key| {
                tree.remove(&key);
            },
            |tree| Footprint {
                bytes: tree.allocated_node_bytes(),
                live: tree.len(),
            },
        )
    }

    pub(crate) unsafe fn map<K: TreeKey, V: TreeValue>(
        &self,
        value: impl Fn(K) -> V,
    ) -> [Footprint; 7] {
        // SAFETY: the caller selects the matching key layout.
        let (dense, worst) = unsafe {
            (
                self.0.column::<K>(Column::MemoryKeys),
                self.0.column::<K>(Column::MemoryWorst),
            )
        };
        memory_rows(
            dense,
            worst,
            self.0.counts().erase,
            |keys| {
                let values: Vec<_> = keys.iter().copied().map(&value).collect();
                BTreeMap::build_columns(keys, &values, 1.0)
            },
            |tree, key| {
                tree.insert_unique(key, value(key));
            },
            |tree, key| {
                tree.remove(&key);
            },
            |tree| Footprint {
                bytes: tree.allocated_node_bytes(),
                live: tree.len(),
            },
        )
    }
}
