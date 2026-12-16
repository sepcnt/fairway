//! Ordered storage keys and packed leaf layout, following Highway's four
//! compression modes and 512-byte key/value payload budget.
use core::{mem, ops::Range};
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
// Keep the pinned leaf alignment and 492-byte payload budget.
#[repr(C, align(512))]
#[derive(Clone, IntoBytes, Immutable)]
pub(super) struct Leaf {
    base: [u8; 8],
    len: u16,
    mode: Mode,
    // Keep all value columns aligned without increasing the leaf's size.
    pad: [u8; 5],
    packed: PackedBytes,
}

#[repr(C, align(8))]
#[derive(Clone, IntoBytes, Immutable)]
struct PackedBytes {
    data: [u8; MAX_LEAF],
    tail: [u8; 4],
}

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

impl KeyColumn<'_> {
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
            pad: [0; 5],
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
        let offset = self.value_start::<K, V>() + index * mem::size_of::<V>();
        V::read(&self.packed.data[offset..offset + mem::size_of::<V>()])
    }

    /// Borrow the initialized value column once for a full leaf walk.
    pub(super) fn value_column<K: TreeKey, V: TreeValue>(&self) -> &[V] {
        let len = self.len();
        let start = self.value_start::<K, V>();
        let bytes = &self.packed.data[start..start + len * mem::size_of::<V>()];
        <[V]>::ref_from_bytes_with_elems(bytes, len).expect("aligned fixed-width value column")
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
        let start = mode.values_offset::<V>(mode.capacity::<K, V>());
        let offset = start + index * mem::size_of::<V>();
        V::ref_from_bytes(&self.packed.data[offset..offset + mem::size_of::<V>()])
            .expect("aligned fixed-width leaf value")
    }

    pub(super) fn value_mut<K: TreeKey, V: TreeValue>(&mut self, index: usize) -> &mut V {
        let offset = self.value_start::<K, V>() + index * mem::size_of::<V>();
        V::mut_from_bytes(&mut self.packed.data[offset..offset + mem::size_of::<V>()])
            .expect("aligned fixed-width leaf value")
    }

    pub(super) fn set_value<K: TreeKey, V: TreeValue>(&mut self, index: usize, value: V) {
        let offset = self.value_start::<K, V>() + index * mem::size_of::<V>();
        value.write(&mut self.packed.data[offset..offset + mem::size_of::<V>()]);
    }

    fn value_start<K: TreeKey, V: TreeValue>(&self) -> usize {
        self.mode.values_offset::<V>(self.mode.capacity::<K, V>())
    }

    pub(super) fn allocation_mode(&self) -> Mode {
        self.mode
    }

    #[inline(always)]
    pub(super) fn prefetch_header(&self) {
        // The header and initial keys share this cache line.
        fearless_simd::prefetch_read(&self.mode);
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
        let words = match self.mode {
            Mode::Offset8 => KeyWords::Byte(self.offsets()),
            Mode::Offset16 => KeyWords::Half(self.offsets()),
            Mode::Offset32 | Mode::Raw32 => KeyWords::Word(self.offsets()),
            Mode::Raw64 => KeyWords::Long(self.offsets()),
        };
        KeyColumn {
            words,
            bias: self.bias(),
        }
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

    pub(super) fn rewrite_join<K: TreeKey, V: TreeValue>(
        &mut self,
        left: &Leaf,
        right: &Leaf,
        first: u64,
        last: u64,
    ) {
        let len = left.len() + right.len();
        self.prepare_rewrite::<K, V>(Mode::choose::<K>(first, last), first, len);
        self.copy_leaf_span::<K, V>(left, 0..left.len(), 0);
        self.copy_leaf_span::<K, V>(right, 0..right.len(), left.len());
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
            let src = old.value_start::<K, V>() + source.start * bytes;
            let dst = self.value_start::<K, V>() + write * bytes;
            self.packed.data[dst..dst + count * bytes]
                .copy_from_slice(&old.packed.data[src..src + count * bytes]);
        }
    }

    fn prepare_rewrite<K: TreeKey, V: TreeValue>(&mut self, mode: Mode, first: u64, len: usize) {
        self.mode = mode;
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
        let value_start = mode.values_offset::<V>(mode.capacity::<K, V>());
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

    pub(super) fn from_biased_set32<K: TreeKey>(mode: Mode, first: u64, words: &[i32]) -> Self {
        let mut leaf = Self::new();
        leaf.prepare_rewrite::<K, ()>(mode, first, words.len());
        let keys = &mut leaf.packed.data[..words.len() * mode.width()];
        let raw = |x: i32| (x ^ i32::MIN) as u32;
        // The shared builder selects offset modes from the endpoints of
        // this sorted span. Every encoded offset therefore fits its column.
        let offset = |x: i32| raw(x).wrapping_sub(first as u32);
        match mode {
            Mode::Offset8 => {
                for (dst, &src) in keys.iter_mut().zip(words) {
                    *dst = offset(src) as u8;
                }
            }
            Mode::Offset16 => {
                let keys = <[U16]>::mut_from_bytes(keys).expect("u16 key column");
                for (dst, &src) in keys.iter_mut().zip(words) {
                    *dst = U16::new(offset(src) as u16);
                }
            }
            Mode::Raw32 => {
                let keys = <[U32]>::mut_from_bytes(keys).expect("u32 key column");
                for (dst, &src) in keys.iter_mut().zip(words) {
                    *dst = U32::new(raw(src));
                }
            }
            Mode::Offset32 | Mode::Raw64 => unreachable!("32-bit set storage"),
        }
        leaf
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
        let start = self.value_start::<K, V>();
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

    pub(super) fn remove<K: TreeKey, V: TreeValue>(&mut self, at: usize) -> (V, usize) {
        let start = self.value_start::<K, V>();
        let width = mem::size_of::<V>();
        let value_at = start + at * width;
        let old = V::read(&self.packed.data[value_at..value_at + width]);
        let len = self.len();
        let new_len = len - 1;
        self.len = new_len as u16;
        if len == 1 {
            self.base = [0; 8];
            self.packed.data.fill(0xff);
            return (old, 0);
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
        (old, new_len)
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
