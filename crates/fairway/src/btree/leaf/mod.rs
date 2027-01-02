//! Ordered storage keys and packed leaf layout, following Highway's four
//! compression modes and 512-byte key/value payload budget.
use core::{mem, ops::Range};
use fearless_simd::prelude::*;
use std::alloc::Allocator;
use zerocopy::{
    FromBytes, Immutable, IntoBytes, KnownLayout,
    byteorder::native_endian::{U16, U32, U64},
};

pub const MAX_LEAF: usize = 492;
// A Set's byte offsets are distinct; all wider columns fit fewer than 256 keys.
pub(super) const MAX_SET_KEYS: usize = u8::MAX as usize + 1;
mod mode;
pub(super) mod search;
pub(super) mod split;
use super::{TreeKey, TreeValue};
pub(super) use mode::Mode;
// The payload still spans 512 bytes. Vector reads use unaligned loads,
// so only the packed columns require alignment.
#[repr(C)]
#[derive(Clone, IntoBytes, Immutable)]
pub(super) struct Leaf {
    base: [u8; 8],
    len: u16,
    mode: Mode,
    // The merge threshold fits in one of the alignment bytes.
    half_full: u8,
    pad: [u8; 4],
    packed: PackedBytes,
}

#[repr(C, align(8))]
#[derive(Clone, IntoBytes, Immutable)]
struct PackedBytes {
    data: [u8; MAX_LEAF],
    tail: [u8; 4],
}

#[derive(Clone)]
pub(super) struct WalkKeys<'a> {
    packed: &'a PackedBytes,
    bias: u64,
    width: usize,
    #[cfg(target_endian = "little")]
    mask: u64,
    #[cfg(target_endian = "big")]
    right_shift: u32,
}

impl WalkKeys<'_> {
    #[inline(always)]
    pub(super) fn at(&self, slot: usize) -> u64 {
        self.read_byte_offset(slot * self.width)
    }

    #[inline(always)]
    pub(super) fn entry_key<K: TreeKey, V: TreeValue>(&self, slot: usize) -> u64 {
        let at = slot * self.width;
        // A key is never wider than K. If each value is at least that wide,
        // the key column occupies at most half of the 492-byte payload.
        let at = if size_of::<V>() >= K::WIDTH {
            usize::from(at as u8)
        } else {
            at
        };
        self.read_byte_offset(at)
    }

    #[inline(always)]
    fn read_byte_offset(&self, at: usize) -> u64 {
        let bytes = self.packed.as_bytes();
        let word = if let Some(word) = bytes.array_windows::<8>().nth(at) {
            u64::from_ne_bytes(*word)
        } else {
            // Only byte and halfword keys can start near the end of
            // the payload. Keep their native-endian position in the word.
            let short = *bytes.array_windows::<4>().nth(at).unwrap();
            let [a, b, c, d] = short;
            u64::from_ne_bytes([a, b, c, d, 0, 0, 0, 0])
        };
        #[cfg(target_endian = "little")]
        let offset = word & self.mask;
        #[cfg(target_endian = "big")]
        let offset = word >> self.right_shift;
        self.bias + offset
    }

    // Dispatch once per run, whether pairing keys with map values or output slots.
    #[inline(always)]
    pub(super) fn fold_keys<K: TreeKey, T, B>(
        &self,
        slots: Range<usize>,
        paired: impl IntoIterator<Item = T>,
        accum: B,
        mut f: impl FnMut(B, K, T) -> B,
    ) -> B {
        macro_rules! fold {
            ($word:ty) => {{
                let words = self.packed.data.as_chunks::<{ size_of::<$word>() }>().0;
                words[slots]
                    .iter()
                    .zip(paired)
                    .fold(accum, |a, (bytes, item)| {
                        let offset = u64::from(<$word>::from_ne_bytes(*bytes));
                        // A full-width column stores keys, not offsets.
                        let key = if size_of::<$word>() == K::WIDTH {
                            offset
                        } else {
                            self.bias + offset
                        };
                        f(a, K::from_storage(key), item)
                    })
            }};
        }
        match self.width {
            1 => fold!(u8),
            2 => fold!(u16),
            4 => fold!(u32),
            _ => fold!(u64),
        }
    }
}

enum KeyWords<'a> {
    Byte(&'a [u8]),
    Half(&'a [U16]),
    Word(&'a [U32]),
    Long(&'a [U64]),
}

pub(super) struct KeyColumn<'a> {
    words: KeyWords<'a>,
    bias: u64,
}

impl<'a> KeyColumn<'a> {
    pub(super) fn empty() -> Self {
        Self::new(Mode::Offset8, 0, &[])
    }

    #[inline]
    fn new(mode: Mode, bias: u64, bytes: &'a [u8]) -> Self {
        let words = match mode {
            Mode::Offset8 => KeyWords::Byte(bytes),
            Mode::Offset16 => KeyWords::Half(<[U16]>::ref_from_bytes(bytes).unwrap()),
            Mode::Offset32 | Mode::Raw32 => KeyWords::Word(<[U32]>::ref_from_bytes(bytes).unwrap()),
            Mode::Raw64 => KeyWords::Long(<[U64]>::ref_from_bytes(bytes).unwrap()),
        };
        Self { words, bias }
    }

    // Dispatch the width once per run, not on every item of a reduction.
    #[inline(always)]
    pub(super) fn fold_mut<K: TreeKey, V, B>(
        self,
        start: usize,
        values: core::slice::IterMut<'a, V>,
        init: B,
        f: &mut impl FnMut(B, (K, &'a mut V)) -> B,
    ) -> B {
        macro_rules! fold {
            ($keys:expr) => {
                $keys[start..]
                    .iter()
                    .zip(values)
                    .fold(init, |acc, (&word, v)| {
                        let bits = self.bias + word.decode();
                        f(acc, (K::from_storage(bits), v))
                    })
            };
        }
        match self.words {
            KeyWords::Byte(words) => fold!(words),
            KeyWords::Half(words) => fold!(words),
            KeyWords::Word(words) => fold!(words),
            KeyWords::Long(words) => fold!(words),
        }
    }

    #[inline(always)]
    pub(super) fn at(&self, slot: usize) -> u64 {
        let word = match self.words {
            KeyWords::Byte(words) => u64::from(words[slot]),
            KeyWords::Half(words) => u64::from(words[slot].get()),
            KeyWords::Word(words) => u64::from(words[slot].get()),
            KeyWords::Long(words) => words[slot].get(),
        };
        self.bias + word
    }
}

/// The logical concatenation of two leaves with one inserted entry.
pub(super) struct LeafInsertion<'a, V: TreeValue> {
    pub left: &'a Leaf,
    pub right: Option<&'a Leaf>,
    pub at: usize,
    pub entry: (u64, V),
}

impl Leaf {
    pub(super) fn new() -> Self {
        Self {
            base: [0; 8],
            len: 0,
            mode: Mode::Offset8,
            half_full: 0,
            pad: [0; 4],
            packed: PackedBytes {
                data: [0xff; MAX_LEAF],
                tail: [0; 4],
            },
        }
    }

    #[cfg(feature = "internal-inspect")]
    pub(super) fn physical_data(&self) -> (u64, &[u8; MAX_LEAF]) {
        (u64::from_ne_bytes(self.base), &self.packed.data)
    }

    pub(super) fn len(&self) -> usize {
        usize::from(self.len)
    }

    pub(super) fn needs_repair(&self, len: usize) -> bool {
        len <= usize::from(self.half_full)
    }

    // Raw leaves also store their minimum; only their payload has no bias.
    pub(super) fn first_key(&self) -> u64 {
        u64::from_ne_bytes(self.base)
    }

    fn bias(&self) -> u64 {
        if self.mode.is_raw_mode() {
            0
        } else {
            self.first_key()
        }
    }

    fn pad_keys<K: TreeKey, V: TreeValue>(&mut self) {
        let width = self.mode.width();
        let end = self.mode.capacity::<K, V>() * width;
        let start = self.len() * width;
        self.packed.data[start..end].fill(0xff);
    }

    #[inline]
    pub(super) fn key(&self, index: usize) -> u64 {
        self.walk_keys().at(index)
    }

    fn set_key(&mut self, index: usize, key: u64) {
        let width = self.mode.width();
        let start = index * width;
        let diff = key - self.bias();
        self.write_offset(start, width, diff);
    }

    fn write_offset(&mut self, start: usize, width: usize, diff: u64) {
        let slot = &mut self.packed.data[start..start + width];
        match self.mode {
            Mode::Offset8 => slot[0] = diff as u8,
            Mode::Offset16 => slot.copy_from_slice(&(diff as u16).to_ne_bytes()),
            Mode::Offset32 | Mode::Raw32 => slot.copy_from_slice(&(diff as u32).to_ne_bytes()),
            Mode::Raw64 => slot.copy_from_slice(&diff.to_ne_bytes()),
        }
    }

    pub(super) fn value<K: TreeKey, V: TreeValue>(&self, index: usize) -> V {
        let offset = self.mode.value_start::<K, V>() + index * mem::size_of::<V>();
        V::read(&self.packed.data[offset..offset + mem::size_of::<V>()])
    }

    /// Borrow the initialized value column once for a full leaf walk.
    pub(super) fn value_column<K: TreeKey, V: TreeValue>(&self) -> &[V] {
        let len = self.len();
        let start = self.mode.value_start::<K, V>();
        let bytes = &self.packed.data[start..start + len * mem::size_of::<V>()];
        <[V]>::ref_from_bytes_with_elems(bytes, len).expect("aligned fixed-width value column")
    }

    // Use the same physical layout to determine both the value offset
    // and the reduction width. A full leaf is a single constant-size run.
    #[inline(always)]
    pub(super) fn fold_values<'a, K: TreeKey, V: TreeValue + 'a, B>(
        &'a self,
        mut acc: B,
        f: &mut impl FnMut(B, &'a V) -> B,
    ) -> B {
        macro_rules! reduce {
            ($mode:ident) => {{
                let values = self.value_column::<K, V>();
                let mut runs = values.chunks_exact(const { Mode::$mode.capacity::<K, V>() });
                for run in runs.by_ref() {
                    acc = run.iter().fold(acc, &mut *f);
                }
                runs.remainder().iter().fold(acc, f)
            }};
        }
        match self.mode {
            Mode::Offset8 => reduce!(Offset8),
            Mode::Offset16 => reduce!(Offset16),
            Mode::Offset32 | Mode::Raw32 => reduce!(Offset32),
            Mode::Raw64 => reduce!(Raw64),
        }
    }

    pub(super) fn value_ref<K: TreeKey, V: TreeValue>(&self, index: usize) -> &V {
        self.value_ref_in_mode::<K, V>(self.mode, index)
    }

    #[inline(always)]
    pub(super) fn value_ref_in_mode<K: TreeKey, V: TreeValue>(
        &self,
        mode: Mode,
        index: usize,
    ) -> &V {
        let start = mode.value_start::<K, V>();
        let offset = start + index * mem::size_of::<V>();
        V::ref_from_bytes(&self.packed.data[offset..offset + mem::size_of::<V>()])
            .expect("aligned fixed-width leaf value")
    }

    pub(super) fn value_mut<K: TreeKey, V: TreeValue>(&mut self, index: usize) -> &mut V {
        let offset = self.mode.value_start::<K, V>() + index * mem::size_of::<V>();
        V::mut_from_bytes(&mut self.packed.data[offset..offset + mem::size_of::<V>()])
            .expect("aligned fixed-width leaf value")
    }

    pub(super) fn set_value<K: TreeKey, V: TreeValue>(&mut self, index: usize, value: V) {
        let offset = self.mode.value_start::<K, V>() + index * mem::size_of::<V>();
        value.write(&mut self.packed.data[offset..offset + mem::size_of::<V>()]);
    }

    pub(super) fn allocation_mode(&self) -> Mode {
        self.mode
    }

    #[inline(always)]
    pub(super) fn prefetch_all(&self) {
        for line in self.as_bytes().as_chunks::<64>().0 {
            fairway_simd::prefetch_read(&line[0]);
        }
    }

    #[inline(always)]
    pub(super) fn prefetch_keys(&self) {
        // Two cache lines cover the header and a 48-halfword map column.
        fairway_simd::prefetch_read(&self.mode);
        fairway_simd::prefetch_read(&self.as_bytes()[64]);
    }

    // Cast only the initialized key column, once per leaf probe. The native
    // endian wrappers are alignment-agnostic and decode to a single load.
    #[inline(always)]
    fn offsets<T: FromBytes + Immutable + KnownLayout>(&self) -> &[T] {
        let end = self.len() * mem::size_of::<T>();
        <[T]>::ref_from_bytes(&self.packed.data[..end]).expect("fixed-width key column")
    }

    #[inline(always)]
    pub(super) fn search_payload<T: bytemuck::Pod>(&self) -> &[T] {
        // Prove the payload alignment at the representation boundary.
        // Key scans still exclude the final four bytes of load padding.
        let words: &[u64; mem::size_of::<PackedBytes>() / size_of::<u64>()] =
            zerocopy::transmute_ref!(&self.packed);
        &bytemuck::cast_slice(words)[..MAX_LEAF / mem::size_of::<T>()]
    }

    #[inline]
    pub(super) fn walk_keys(&self) -> WalkKeys<'_> {
        let width = self.mode.width();
        let right_shift = 64 - (width * 8) as u32;
        WalkKeys {
            packed: &self.packed,
            bias: self.bias(),
            width,
            #[cfg(target_endian = "little")]
            mask: u64::MAX >> right_shift,
            #[cfg(target_endian = "big")]
            right_shift,
        }
    }

    /// Keep a typed view for an entire leaf walk, rather than decoding the
    /// leaf header and rediscovering column bounds on every element.
    #[inline]
    pub(super) fn key_column(&self) -> KeyColumn<'_> {
        let bytes = &self.packed.data[..self.len() * self.mode.width()];
        KeyColumn::new(self.mode, self.bias(), bytes)
    }

    // WalkKeys may read padding across the key/value boundary. A mutable
    // walk uses only the exact key bytes, disjoint from the value column.
    pub(super) fn columns_mut<K: TreeKey, V: TreeValue>(&mut self) -> (KeyColumn<'_>, &mut [V]) {
        let len = self.len();
        let start = self.mode.value_start::<K, V>();
        let bias = self.bias();
        let (keys, values) = self.packed.data.split_at_mut(start);
        let keys = KeyColumn::new(self.mode, bias, &keys[..len * self.mode.width()]);
        let values = <[V]>::mut_from_bytes_with_elems(&mut values[..len * size_of::<V>()], len)
            .expect("aligned fixed-width value column");
        (keys, values)
    }

    #[inline(always)]
    pub(super) fn entry<K: TreeKey, V: TreeValue>(&self, slot: usize) -> (K, V) {
        (
            K::from_storage(self.walk_keys().entry_key::<K, V>(slot)),
            self.value::<K, V>(slot),
        )
    }

    pub(super) fn bound(&self, key: u64, upper: bool) -> usize {
        let Some(offset) = key.checked_sub(self.bias()) else {
            return 0;
        };
        macro_rules! bound {
            ($stored:ty, $key:ty, $decode:expr) => {{
                let Ok(offset) = <$key>::try_from(offset) else {
                    return self.len();
                };
                self.offsets::<$stored>().partition_point(|stored| {
                    let stored = $decode(stored);
                    if upper {
                        stored <= offset
                    } else {
                        stored < offset
                    }
                })
            }};
        }
        match self.mode {
            Mode::Offset8 => bound!(u8, u8, |v: &u8| *v),
            Mode::Offset16 => bound!(U16, u16, |v: &U16| v.get()),
            Mode::Offset32 | Mode::Raw32 => bound!(U32, u32, |v: &U32| v.get()),
            Mode::Raw64 => self.offsets::<U64>().partition_point(|stored| {
                if upper {
                    stored.get() <= offset
                } else {
                    stored.get() < offset
                }
            }),
        }
    }

    pub(super) fn find(&self, key: u64) -> Option<usize> {
        self.locate(key).ok()
    }

    /// Resolve the insertion slot and duplicate status with one typed probe.
    pub(super) fn locate(&self, key: u64) -> Result<usize, usize> {
        let offset = key.checked_sub(self.bias()).ok_or(0usize)?;
        macro_rules! find {
            ($stored:ty, $key:ty, $decode:expr) => {{
                let offset = <$key>::try_from(offset).map_err(|_| self.len())?;
                self.offsets::<$stored>()
                    .binary_search_by_key(&offset, $decode)
            }};
        }
        match self.mode {
            Mode::Offset8 => find!(u8, u8, |v: &u8| *v),
            Mode::Offset16 => find!(U16, u16, |v: &U16| v.get()),
            Mode::Offset32 | Mode::Raw32 => find!(U32, u32, |v: &U32| v.get()),
            Mode::Raw64 => self
                .offsets::<U64>()
                .binary_search_by_key(&offset, |v| v.get()),
        }
    }

    /// Rebuild one side of a redistribution. Source intervals are disjoint
    /// from this new leaf; split on the insertion and source-leaf boundaries
    /// once instead of selecting both for every copied record.
    pub(super) fn rewrite_insert_interval<K: TreeKey, V: TreeValue>(
        &mut self,
        plan: &LeafInsertion<'_, V>,
        interval: Range<usize>,
        first: u64,
        mode: Mode,
    ) {
        self.prepare_rewrite::<K, V>(mode, first, interval.len());
        let before = interval.end.min(plan.at);
        let mut write = 0;
        if interval.start < before {
            let source = interval.start..before;
            write = source.len();
            self.copy_insert_source::<K, V>(plan, source, 0);
        }
        if interval.contains(&plan.at) {
            self.set_key(write, plan.entry.0);
            self.set_value::<K, V>(write, plan.entry.1);
            write += 1;
        }
        if interval.end > plan.at + 1 {
            let source = interval.start.max(plan.at + 1) - 1..interval.end - 1;
            self.copy_insert_source::<K, V>(plan, source, write);
        }
    }

    pub(super) fn split_off<K: TreeKey, V: TreeValue, A: Allocator + Clone>(
        &mut self,
        key: u64,
        alloc: &A,
    ) -> Option<Box<Self, A>> {
        let at = self.bound(key, false);
        if at == self.len() {
            return None;
        }
        let mut right = Box::new_in(Self::new(), alloc.clone());
        let len = self.len();
        let first = self.key(at);
        let mode = Mode::choose::<K>(first, self.key(len - 1));
        right.prepare_rewrite::<K, V>(mode, first, len - at);
        right.copy_leaf_span::<K, V>(self, at..len, 0);
        self.len = at as u16;
        self.pad_keys::<K, V>();
        Some(right)
    }

    // A merge preserves the left base. Unless the combined span changes
    // the representation, its key and value columns are already in place.
    pub(super) fn append_leaf<K: TreeKey, V: TreeValue>(&mut self, right: &Leaf, last: u64) {
        let at = self.len();
        let len = at + right.len();
        let first = self.first_key();
        let mode = Mode::choose::<K>(first, last);
        if mode != self.mode {
            let left = self.clone();
            self.prepare_rewrite::<K, V>(mode, first, len);
            self.copy_leaf_span::<K, V>(&left, 0..at, 0);
        } else {
            self.len = len as u16;
        }
        self.copy_leaf_span::<K, V>(right, 0..right.len(), at);
    }

    fn copy_insert_source<K: TreeKey, V: TreeValue>(
        &mut self,
        plan: &LeafInsertion<'_, V>,
        source: Range<usize>,
        mut write: usize,
    ) {
        let left_len = plan.left.len();
        let left_end = source.end.min(left_len);
        if source.start < left_end {
            let left_range = source.start..left_end;
            let len = left_range.len();
            self.copy_leaf_span::<K, V>(plan.left, left_range, write);
            write += len;
        }
        if source.end > left_len {
            let right_range = source.start.saturating_sub(left_len)..source.end - left_len;
            self.copy_leaf_span::<K, V>(plan.right.expect("right source span"), right_range, write);
        }
    }

    fn copy_leaf_span<K: TreeKey, V: TreeValue>(
        &mut self,
        old: &Leaf,
        source: Range<usize>,
        write: usize,
    ) {
        let count = source.len();
        let width = self.mode.width();
        let old_width = old.mode.width();
        // Unsigned modular arithmetic encodes a potentially negative base
        // adjustment without overflowing at a valid u64 endpoint.
        let delta = old.bias().wrapping_sub(self.bias());
        let source_start = source.start * old_width;
        let source_keys = &old.packed.data[source_start..source_start + count * old_width];
        let target_start = write * width;
        let target_keys = &mut self.packed.data[target_start..target_start + count * width];
        if width == old_width && delta == 0 {
            target_keys.copy_from_slice(source_keys);
        } else {
            match width {
                1 => rebase_keys::<u8>(source_keys, target_keys, old_width, delta),
                2 => rebase_keys::<U16>(source_keys, target_keys, old_width, delta),
                4 => rebase_keys::<U32>(source_keys, target_keys, old_width, delta),
                _ => rebase_keys::<U64>(source_keys, target_keys, old_width, delta),
            }
        }
        if mem::size_of::<V>() != 0 {
            let bytes = mem::size_of::<V>();
            let src = old.mode.value_start::<K, V>() + source.start * bytes;
            let dst = self.mode.value_start::<K, V>() + write * bytes;
            self.packed.data[dst..dst + count * bytes]
                .copy_from_slice(&old.packed.data[src..src + count * bytes]);
        }
    }

    fn prepare_rewrite<K: TreeKey, V: TreeValue>(&mut self, mode: Mode, first: u64, len: usize) {
        self.mode = mode;
        // Wide keys have fewer slots. Even byte-offset leaves merge only
        // up to the halfword capacity used by repair_leaf.
        let merge_capacity = mode.max(Mode::Offset16).capacity::<K, V>();
        self.half_full = (merge_capacity / 2) as u8;
        self.base = first.to_ne_bytes();
        self.len = len as u16;
        self.pad_keys::<K, V>();
    }

    pub(super) fn from_entries<K: TreeKey, V: TreeValue>(
        mode: Mode,
        first: u64,
        entries: impl ExactSizeIterator<Item = (u64, V)>,
    ) -> Self {
        let mut leaf = Self::new();
        let len = entries.len();
        leaf.prepare_rewrite::<K, V>(mode, first, len);
        let value_start = mode.value_start::<K, V>();
        let (keys, values) = leaf.packed.data.split_at_mut(value_start);
        let keys = &mut keys[..len * mode.width()];
        let values = &mut values[..len * mem::size_of::<V>()];
        let bias = if mode.is_raw_mode() { 0 } else { first };
        match mode {
            Mode::Offset8 => write_columns(keys, values, entries, |key| (key - bias) as u8),
            Mode::Offset16 => {
                write_columns(keys, values, entries, |key| U16::new((key - bias) as u16))
            }
            Mode::Offset32 | Mode::Raw32 => {
                write_columns(keys, values, entries, |key| U32::new((key - bias) as u32))
            }
            Mode::Raw64 => write_columns(keys, values, entries, U64::new),
        }
        leaf
    }

    // Input words are already in key order. Pack keys without interleaving
    // the independent, contiguous copy of gathered values.
    pub(super) fn from_words32<K: TreeKey, V: TreeValue>(
        mode: Mode,
        first: u64,
        words: impl ExactSizeIterator<Item = u32>,
        values: &[V],
    ) -> Self {
        let mut leaf = Self::new();
        let n = words.len();
        leaf.prepare_rewrite::<K, V>(mode, first, n);
        let (keys, dst) = leaf.packed.data.split_at_mut(mode.value_start::<K, V>());
        dst[..size_of_val(values)].copy_from_slice(values.as_bytes());
        let keys = &mut keys[..n * mode.width()];
        match mode {
            Mode::Offset8 => {
                for (dst, k) in keys.iter_mut().zip(words) {
                    *dst = k.wrapping_sub(first as u32) as u8;
                }
            }
            Mode::Offset16 => {
                let keys = <[U16]>::mut_from_bytes(keys).expect("u16 key column");
                for (dst, k) in keys.iter_mut().zip(words) {
                    *dst = U16::new(k.wrapping_sub(first as u32) as u16);
                }
            }
            Mode::Raw32 => {
                let keys = <[U32]>::mut_from_bytes(keys).expect("u32 key column");
                for (dst, k) in keys.iter_mut().zip(words) {
                    *dst = U32::new(k);
                }
            }
            Mode::Offset32 | Mode::Raw64 => unreachable!("32-bit key storage"),
        }
        leaf
    }

    // A set has no value column to move. Report whether it changed, or
    // return None for an edge or a full insert that needs a scalar slot.
    #[inline(always)]
    pub(super) fn edit_set_key<K: TreeKey, S: Simd, const INSERT: bool>(
        &mut self,
        s: S,
        key: u64,
    ) -> Option<bool> {
        // Interior keys fit the current encoding and cannot equal MAX padding.
        if key <= self.first_key() || key >= self.key(self.len() - 1) {
            return None;
        }
        let offset = key - self.bias();
        let changed = match self.mode {
            Mode::Offset8 => self.edit_column::<S, _, INSERT>(
                Mode::Offset8.capacity::<K, ()>(),
                S::u8s::splat(s, offset as u8),
            ),
            Mode::Offset16 => self.edit_column::<S, _, INSERT>(
                Mode::Offset16.capacity::<K, ()>(),
                S::u16s::splat(s, offset as u16),
            ),
            Mode::Offset32 | Mode::Raw32 => self.edit_column::<S, _, INSERT>(
                Mode::Offset32.capacity::<K, ()>(),
                S::u32s::splat(s, offset as u32),
            ),
            Mode::Raw64 => self.edit_column::<S, _, INSERT>(
                Mode::Raw64.capacity::<K, ()>(),
                S::u64s::splat(s, offset),
            ),
        }?;
        if changed {
            if INSERT {
                self.len += 1;
            } else {
                self.len -= 1;
            }
        }
        Some(changed)
    }

    #[inline(always)]
    fn edit_column<S: Simd, V: SimdInt<S>, const INSERT: bool>(
        &mut self,
        capacity: usize,
        key: V,
    ) -> Option<bool>
    where
        V::Element: bytemuck::Pod,
    {
        if INSERT && self.len() == capacity {
            return None;
        }
        let bytes = &mut self.packed.data[..capacity * size_of::<V::Element>()];
        let keys: &mut [V::Element] = bytemuck::cast_slice_mut(bytes);
        let load = |p: usize| V::from_slice(key.token(), &keys[p..p + V::LEN]);
        let mut hit = V::Mask::splat(key.token(), false);
        for p in Self::column_starts(capacity, V::LEN) {
            hit |= load(p).simd_eq(key);
        }
        if hit.any_true() == INSERT {
            return Some(false);
        }
        Self::shift_column::<S, V, INSERT>(keys, key);
        Some(true)
    }

    // Shift adjacent pairs covering indices 1..capacity. Anchor the last
    // row at the column end so it never reads into the mapped values.
    #[inline(always)]
    fn column_starts(
        capacity: usize,
        lanes: usize,
    ) -> impl ExactSizeIterator<Item = usize> + Clone {
        let count = (capacity - 1).div_ceil(lanes);
        (0..count).map(move |i| {
            if i == 0 {
                1
            } else {
                capacity - (count - i) * lanes
            }
        })
    }

    #[inline(always)]
    fn shift_column<S: Simd, V: SimdInt<S>, const INSERT: bool>(keys: &mut [V::Element], key: V)
    where
        V::Element: bytemuck::Pod,
    {
        let starts = Self::column_starts(keys.len(), V::LEN);
        let load = |p: usize| V::from_slice(key.token(), &keys[p..p + V::LEN]);
        // Insertion clamps the key to each pair and writes the right slot.
        // Erasure writes the left slot, taking its successor from the
        // erased key onward. Read all pairs before storing overlapping rows.
        // The narrowest SIMD backend has 16-byte vectors.
        let mut rows = [key; size_of::<Self>() / 16];
        let rows = &mut rows[..starts.len()];
        for (row, p) in rows.iter_mut().zip(starts.clone()) {
            let left = load(p - 1);
            let right = load(p);
            *row = if INSERT {
                right.min(key.max(left))
            } else {
                left.simd_lt(key).select(left, right)
            };
        }
        for (row, p) in rows.iter().zip(starts) {
            let dst = p - usize::from(!INSERT);
            row.store_slice(&mut keys[dst..dst + V::LEN]);
        }
        if !INSERT {
            // The last lane may have held a live key in a full column.
            bytemuck::bytes_of_mut(keys.last_mut().unwrap()).fill(0xff);
        }
    }

    // In the 48-key layout the halfwords end on an aligned value
    // boundary. Shift the keys in parallel and move only live values.
    #[inline(always)]
    fn halfword_columns(&mut self) -> (&mut [u16], &mut [u8]) {
        let (keys, values) = self.packed.data.split_at_mut(48 * size_of::<u16>());
        (bytemuck::cast_slice_mut(keys), values)
    }

    #[inline(always)]
    pub(super) fn insert_halfword<S: Simd, V: TreeValue>(
        &mut self,
        s: S,
        at: usize,
        offset: u16,
        value: V,
    ) -> bool {
        let len = self.len();
        let (keys, values) = self.halfword_columns();
        if len == keys.len() {
            return false;
        }
        Self::shift_column::<S, _, true>(keys, S::u16s::splat(s, offset));
        let width = size_of::<V>();
        let start = at * width;
        values.copy_within(start..len * width, start + width);
        value.write(&mut values[start..start + width]);
        self.len += 1;
        true
    }

    // Unlike a set, a map needs the exact slot to return the erased value.
    #[inline(always)]
    pub(super) fn erase_packed<K: TreeKey, V: TreeValue, S: Simd>(
        &mut self,
        s: S,
        key: u64,
    ) -> Option<V> {
        let delta = key - self.first_key();
        let len = self.len();
        let (column, values) = self
            .packed
            .data
            .split_at_mut(self.mode.value_start::<K, V>());
        #[inline(always)]
        fn erase<S: Simd, W: SimdInt<S>>(
            s: S,
            keys: &mut [W::Element],
            len: usize,
            delta: W::Element,
        ) -> Option<usize>
        where
            W::Element: bytemuck::Pod,
        {
            // The minimum uses the rebasing path. Probe the successor
            // rows that shift_column will read, including the final lane.
            let slot = 1 + search::find_offset::<_, W>(s, &keys[1..], delta)?;
            // A live MAX sorts before padding with the same bit pattern.
            if slot >= len {
                return None;
            }
            Leaf::shift_column::<S, W, false>(keys, W::splat(s, delta));
            Some(slot)
        }
        let slot = match self.mode {
            // The shortest byte column holds 54 keys. Use overlapping
            // 32-byte rows so all reads stay inside the key column.
            Mode::Offset8 => erase::<S, fearless_simd::u8x32<S>>(
                s,
                &mut column[..Mode::Offset8.capacity::<K, V>()],
                len,
                u8::try_from(delta).ok()?,
            ),
            Mode::Offset16 => erase::<S, S::u16s>(
                s,
                bytemuck::cast_slice_mut(&mut column[..2 * Mode::Offset16.capacity::<K, V>()]),
                len,
                u16::try_from(delta).ok()?,
            ),
            Mode::Raw32 | Mode::Offset32 => erase::<S, S::u32s>(
                s,
                bytemuck::cast_slice_mut(&mut column[..4 * Mode::Offset32.capacity::<K, V>()]),
                len,
                u32::try_from(if self.mode == Mode::Raw32 { key } else { delta }).ok()?,
            ),
            Mode::Raw64 => erase::<S, S::u64s>(
                s,
                bytemuck::cast_slice_mut(&mut column[..8 * Mode::Raw64.capacity::<K, V>()]),
                len,
                key,
            ),
        }?;
        let width = size_of::<V>();
        let at = slot * width;
        let old = V::read(&values[at..at + width]);
        if width == 8 && self.mode == Mode::Offset8 {
            // Only the leading two rows can overlap. Hold the first one
            // back while advancing the remaining rows in place.
            let n = Mode::Offset8.capacity::<K, V>();
            let words: &mut [u64] = bytemuck::cast_slice_mut(&mut values[..n * 8]);
            let lanes = S::u64s::LEN;
            let removed = S::u64s::splat(s, slot as u64);
            let shifted = |words: &[u64], i: usize| {
                let index = S::u64s::from_fn(s, |lane| (i + lane) as u64);
                let left = S::u64s::from_slice(s, &words[i..i + lanes]);
                let right = S::u64s::from_slice(s, &words[i + 1..i + 1 + lanes]);
                index.simd_lt(removed).select(left, right)
            };
            let first = shifted(words, 0);
            for p in Self::column_starts(n, lanes).skip(1) {
                shifted(words, p - 1).store_slice(&mut words[p - 1..p - 1 + lanes]);
            }
            first.store_slice(&mut words[..lanes]);
        } else {
            values.copy_within(at + width..len * width, at);
        }
        self.len -= 1;
        Some(old)
    }

    /// Inserts when the enlarged leaf still fits. Rebuild only after its
    /// base or compression mode changes; otherwise shift the two columns.
    pub(super) fn insert<K: TreeKey, V: TreeValue>(
        &mut self,
        at: usize,
        key: u64,
        value: V,
    ) -> bool {
        let len = self.len();
        let (mode, first) = if at != 0 && at != len {
            (self.mode, u64::from_ne_bytes(self.base))
        } else {
            let first = if at == 0 { key } else { self.key(0) };
            let last = if at == len { key } else { self.key(len - 1) };
            // Deletion can leave a short span in a wider leaf. Like the
            // original fast path, keep that encoding until a split/rebuild
            // is needed, rather than narrowing on the next insertion.
            (Mode::choose::<K>(first, last).max(self.mode), first)
        };
        if len >= mode.capacity::<K, V>() {
            return false;
        }
        let base = first.to_ne_bytes();
        if mode != self.mode || (!mode.is_raw_mode() && base != self.base) {
            self.insert_reencoded::<K, V>(at, key, value, mode, first);
            return true;
        }
        self.base = base;
        let key_width = mode.width();
        let key_at = at * key_width;
        self.packed
            .data
            .copy_within(key_at..len * key_width, key_at + key_width);
        let value_width = mem::size_of::<V>();
        let start = self.mode.value_start::<K, V>();
        let value_at = start + at * value_width;
        let value_end = value_at + value_width;
        self.packed
            .data
            .copy_within(value_at..start + len * value_width, value_end);
        self.write_offset(key_at, key_width, key - self.bias());
        value.write(&mut self.packed.data[value_at..value_end]);
        self.len += 1;
        true
    }

    #[cold]
    #[inline(never)]
    fn insert_reencoded<K: TreeKey, V: TreeValue>(
        &mut self,
        at: usize,
        key: u64,
        value: V,
        mode: Mode,
        first: u64,
    ) {
        let old = self.clone();
        let plan = LeafInsertion {
            left: &old,
            right: None,
            at,
            entry: (key, value),
        };
        self.rewrite_insert_interval::<K, V>(&plan, 0..old.len() + 1, first, mode);
    }

    // A subsequence always fits the original encoding. Rebase offsets
    // against the first surviving word while moving both columns together.
    pub(super) fn compact<K: TreeKey, V: TreeValue>(&mut self, keep: &[bool]) {
        let Some(first) = keep.iter().position(|&yes| yes) else {
            self.len = 0;
            return;
        };
        let base = self.key(first);
        let shift = if self.mode.is_raw_mode() {
            0
        } else {
            base - self.first_key()
        };
        let start = self.mode.value_start::<K, V>();
        let (keys, values) = self.packed.data.split_at_mut(start);
        let values = <[V]>::mut_from_bytes_with_elems(
            &mut values[..keep.len() * size_of::<V>()],
            keep.len(),
        )
        .unwrap();
        fn pack<T: PackedWord + Copy, V: TreeValue>(
            bytes: &mut [u8],
            values: &mut [V],
            keep: &[bool],
            shift: u64,
        ) -> usize {
            let keys = <[T]>::mut_from_bytes(&mut bytes[..keep.len() * size_of::<T>()]).unwrap();
            let mut dst = 0;
            for (src, &yes) in keep.iter().enumerate() {
                // A rejected row is overwritten by the next survivor.
                // Before the first survivor its offset may be below shift.
                keys[dst] = T::encode(keys[src].decode().wrapping_sub(shift));
                values[dst] = values[src];
                dst += usize::from(yes);
            }
            dst
        }
        self.len = match self.mode {
            Mode::Offset8 => pack::<u8, _>(keys, values, keep, shift),
            Mode::Offset16 => pack::<U16, _>(keys, values, keep, shift),
            Mode::Offset32 | Mode::Raw32 => pack::<U32, _>(keys, values, keep, shift),
            Mode::Raw64 => pack::<U64, _>(keys, values, keep, shift),
        } as u16;
        self.base = base.to_ne_bytes();
        self.pad_keys::<K, V>();
    }

    pub(super) fn remove<K: TreeKey, V: TreeValue>(&mut self, at: usize) -> V {
        let start = self.mode.value_start::<K, V>();
        let width = mem::size_of::<V>();
        let value_at = start + at * width;
        let old = V::read(&self.packed.data[value_at..value_at + width]);
        let len = self.len();
        let new_len = len - 1;
        self.len = new_len as u16;
        if len == 1 {
            self.base = [0; 8];
            self.packed.data.fill(0xff);
            return old;
        }
        // Sets have no value column, so deletion can shift the
        // initialized key padding along with the live keys as Highway does.
        macro_rules! remove_key {
            ($mode:ident, $word:ty, $raw:literal) => {{
                let move_len = if size_of::<V>() == 0 {
                    Mode::$mode.capacity::<K, V>()
                } else {
                    len
                };
                self.remove_key::<$word, $raw>(at, len, move_len)
            }};
        }
        match self.mode {
            Mode::Offset8 => remove_key!(Offset8, u8, false),
            Mode::Offset16 => remove_key!(Offset16, U16, false),
            Mode::Offset32 => remove_key!(Offset32, U32, false),
            Mode::Raw32 => remove_key!(Raw32, U32, true),
            Mode::Raw64 => remove_key!(Raw64, U64, true),
        }
        self.packed
            .data
            .copy_within(value_at + width..start + len * width, value_at);
        old
    }

    #[inline]
    fn remove_key<T: PackedWord + Copy, const RAW: bool>(
        &mut self,
        at: usize,
        len: usize,
        move_len: usize,
    ) {
        let width = mem::size_of::<T>();
        let column = &mut self.packed.data[..move_len * width];
        if at == 0 && !RAW {
            let shift = rebase_after_first::<T>(&mut column[..len * width]);
            self.base = (u64::from_ne_bytes(self.base) + shift).to_ne_bytes();
        } else {
            column.copy_within((at + 1) * width.., at * width);
            if at == 0 {
                let first = T::read_from_bytes(&column[..width]).expect("packed first key");
                self.base = first.decode().to_ne_bytes();
            }
        }
        column[(len - 1) * width..len * width].copy_from_slice(T::encode(u64::MAX).as_bytes());
    }

    pub(super) const fn can_hold<K: TreeKey, V: TreeValue>(
        first: u64,
        last: u64,
        len: usize,
    ) -> bool {
        let mode = Mode::choose::<K>(first, last);
        len <= mode.capacity::<K, V>()
    }
}

// Create disjoint output columns once. Both native-endian offsets and
// mapped values are fully initialized bit-preserving words.
trait PackedWord: FromBytes + IntoBytes + Immutable + KnownLayout {
    fn decode(self) -> u64;
    fn encode(value: u64) -> Self;
}

impl PackedWord for u8 {
    #[inline(always)]
    fn decode(self) -> u64 {
        u64::from(self)
    }
    #[inline(always)]
    fn encode(value: u64) -> Self {
        value as u8
    }
}

macro_rules! packed_words {
    ($($word:ty => $scalar:ty),+ $(,)?) => {$(
        impl PackedWord for $word {
            #[inline(always)]
            fn decode(self) -> u64 { u64::from(self.get()) }
            #[inline(always)]
            fn encode(value: u64) -> Self { Self::new(value as $scalar) }
        }
    )+};
}
packed_words!(U16 => u16, U32 => u32, U64 => u64);

#[inline]
fn rebase_after_first<T: PackedWord + Copy>(column: &mut [u8]) -> u64 {
    let words = <[T]>::mut_from_bytes(column).expect("packed key column");
    let shift = words[1].decode();
    // Moving one slot towards the front leaves every later source intact.
    for i in 1..words.len() {
        words[i - 1] = T::encode(words[i].decode().wrapping_sub(shift));
    }
    shift
}

#[inline]
fn rebase_keys<T: PackedWord>(source: &[u8], target: &mut [u8], old_width: usize, delta: u64) {
    let target = <[T]>::mut_from_bytes(target).expect("packed destination key column");
    match old_width {
        1 => rebase_typed::<u8, T>(source, target, delta),
        2 => rebase_typed::<U16, T>(source, target, delta),
        4 => rebase_typed::<U32, T>(source, target, delta),
        _ => rebase_typed::<U64, T>(source, target, delta),
    }
}

#[inline]
fn rebase_typed<T: PackedWord + Copy, U: PackedWord>(source: &[u8], target: &mut [U], delta: u64) {
    let source = <[T]>::ref_from_bytes(source).expect("packed source key column");
    for (to, &from) in target.iter_mut().zip(source) {
        *to = U::encode(from.decode().wrapping_add(delta));
    }
}

#[inline(always)]
fn write_columns<T, V>(
    key_bytes: &mut [u8],
    value_bytes: &mut [u8],
    entries: impl Iterator<Item = (u64, V)>,
    encode: impl Fn(u64) -> T,
) where
    T: FromBytes + IntoBytes + Immutable + KnownLayout,
    V: TreeValue,
{
    let keys = <[T]>::mut_from_bytes(key_bytes).expect("packed key column");
    let values =
        <[V]>::mut_from_bytes_with_elems(value_bytes, keys.len()).expect("packed value column");
    for ((key, value), (source_key, source_value)) in keys.iter_mut().zip(values).zip(entries) {
        *key = encode(source_key);
        *value = source_value;
    }
}
