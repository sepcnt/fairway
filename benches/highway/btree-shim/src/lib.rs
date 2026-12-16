//! ABI adapter for the selected original Highway test groups.
mod external;
mod keys;
use core::{ffi::c_void, slice};
use fairway::btree::{
    BTreeMap, BTreeSet, EnumKey, InsertHint,
    inspect::{CursorState, NodeState, Snapshot, TreeState},
};
use keys::AbiKey;

#[derive(Clone)]
enum Tree {
    S32(BTreeSet<i32>),
    S64(BTreeSet<i64>),
    US32(BTreeSet<u32>),
    US64(BTreeSet<u64>),
    M32x32(BTreeMap<i32, u32>),
    U32x32(BTreeMap<u32, u32>),
    M32x64(BTreeMap<i32, u64>),
    M64x32(BTreeMap<i64, u32>),
    M64x64(BTreeMap<i64, u64>),
    U32x64(BTreeMap<u32, u64>),
    U32F32(BTreeMap<u32, f32>),
    U64F64(BTreeMap<u64, f64>),
    U32I32(BTreeMap<u32, i32>),
    U32I64(BTreeMap<u32, i64>),
    U32F64(BTreeMap<u32, f64>),
    I32I32(BTreeMap<i32, i32>),
    I32I64(BTreeMap<i32, i64>),
    I32F32(BTreeMap<i32, f32>),
    I32F64(BTreeMap<i32, f64>),
    U64x32(BTreeMap<u64, u32>),
    U64I32(BTreeMap<u64, i32>),
    U64I64(BTreeMap<u64, i64>),
    U64F32(BTreeMap<u64, f32>),
    I64I32(BTreeMap<i64, i32>),
    I64I64(BTreeMap<i64, i64>),
    I64F32(BTreeMap<i64, f32>),
    ME32I32(BTreeMap<EnumKey<i32>, i32>),
    ME64V32(BTreeMap<EnumKey<i64>, u32>),
    SP(BTreeSet<*const c_void>),
    SE32(BTreeSet<EnumKey<i32>>),
    SUE32(BTreeSet<EnumKey<u32>>),
    SE64(BTreeSet<EnumKey<i64>>),
    SUE64(BTreeSet<EnumKey<u64>>),
    UP32(BTreeMap<*const c_void, u32>),
    UP64(BTreeMap<*const c_void, u64>),
    UPF64(BTreeMap<*const c_void, f64>),
    ME32V64(BTreeMap<EnumKey<i32>, u64>),
    MUE32F32(BTreeMap<EnumKey<u32>, f32>),
    ME64F64(BTreeMap<EnumKey<i64>, f64>),
    MUE64V64(BTreeMap<EnumKey<u64>, u64>),
    U64x64(BTreeMap<u64, u64>),
    I64F64(BTreeMap<i64, f64>),
}

// Boundary rows carry exact mapped-value bytes, not numeric casts.
trait ValueBits: Copy {
    fn from_word(word: u64) -> Self;
    fn word(self) -> u64;
}

macro_rules! value_bits {
    ($ty:ty, $decode:expr, $encode:expr) => {
        impl ValueBits for $ty {
            fn from_word(word: u64) -> Self {
                ($decode)(word)
            }
            fn word(self) -> u64 {
                ($encode)(self)
            }
        }
    };
}
value_bits!(i32, |word| word as i32, |value| u64::from(value as u32));
value_bits!(i64, |word| word as i64, |value| value as u64);
value_bits!(u32, |word| word as u32, u64::from);
value_bits!(u64, core::convert::identity, core::convert::identity);
value_bits!(f32, |word| f32::from_bits(word as u32), |value: f32| {
    u64::from(value.to_bits())
});
value_bits!(f64, f64::from_bits, f64::to_bits);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Row {
    key: u64,
    value: u64,
    found: bool,
}

impl Row {
    fn new(key: u64, value: u64) -> Self {
        Self {
            key,
            value,
            found: true,
        }
    }
}

/// # Safety
/// The supplied array contains `n` initialized inputs for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_build(
    bits: u32,
    value_bits: u32,
    rows: *const Row,
    n: usize,
    fill: f32,
) -> *mut c_void {
    let rows = if n == 0 {
        &[]
    } else {
        // SAFETY: caller holds n original input rows.
        unsafe { slice::from_raw_parts(rows, n) }
    };
    macro_rules! set {
        ($key:ty, $variant:ident) => {{
            let keys: Vec<_> = rows
                .iter()
                .map(|row| <$key as AbiKey>::decode(row.key))
                .collect();
            Tree::$variant(BTreeSet::build_with_fill(&keys, fill))
        }};
    }
    macro_rules! map {
        ($key:ty, $value:ty, $variant:ident) => {{
            let keys: Vec<_> = rows
                .iter()
                .map(|row| <$key as AbiKey>::decode(row.key))
                .collect();
            let values: Vec<_> = rows
                .iter()
                .map(|row| <$value as ValueBits>::from_word(row.value))
                .collect();
            Tree::$variant(BTreeMap::build_columns(&keys, &values, fill))
        }};
    }
    let tree = match (bits, value_bits) {
        (32, 0) => set!(i32, S32),
        (64, 0) => set!(i64, S64),
        (132, 0) => set!(u32, US32),
        (164, 0) => set!(u64, US64),
        (32, 32) => map!(i32, u32, M32x32),
        (132, 32) => map!(u32, u32, U32x32),
        (32, 64) => map!(i32, u64, M32x64),
        (64, 32) => map!(i64, u32, M64x32),
        (64, 64) => map!(i64, u64, M64x64),
        (132, 64) => map!(u32, u64, U32x64),
        (132, 132) => map!(u32, f32, U32F32),
        (164, 164) => map!(u64, f64, U64F64),
        (264, 0) => set!(*const c_void, SP),
        (332, 0) => set!(EnumKey<i32>, SE32),
        (432, 0) => set!(EnumKey<u32>, SUE32),
        (364, 0) => set!(EnumKey<i64>, SE64),
        (464, 0) => set!(EnumKey<u64>, SUE64),
        (264, 32) => map!(*const c_void, u32, UP32),
        (264, 64) => map!(*const c_void, u64, UP64),
        (264, 164) => map!(*const c_void, f64, UPF64),
        (332, 64) => map!(EnumKey<i32>, u64, ME32V64),
        (432, 132) => map!(EnumKey<u32>, f32, MUE32F32),
        (364, 164) => map!(EnumKey<i64>, f64, ME64F64),
        (464, 64) => map!(EnumKey<u64>, u64, MUE64V64),
        (164, 64) => map!(u64, u64, U64x64),
        (64, 164) => map!(i64, f64, I64F64),
        (132, 232) => map!(u32, i32, U32I32),
        (132, 264) => map!(u32, i64, U32I64),
        (132, 164) => map!(u32, f64, U32F64),
        (32, 232) => map!(i32, i32, I32I32),
        (32, 264) => map!(i32, i64, I32I64),
        (32, 132) => map!(i32, f32, I32F32),
        (32, 164) => map!(i32, f64, I32F64),
        (164, 32) => map!(u64, u32, U64x32),
        (164, 232) => map!(u64, i32, U64I32),
        (164, 264) => map!(u64, i64, U64I64),
        (164, 132) => map!(u64, f32, U64F32),
        (64, 232) => map!(i64, i32, I64I32),
        (64, 264) => map!(i64, i64, I64I64),
        (64, 132) => map!(i64, f32, I64F32),
        (332, 232) => map!(EnumKey<i32>, i32, ME32I32),
        (364, 32) => map!(EnumKey<i64>, u32, ME64V32),
        _ => unreachable!("original test shape"),
    };
    Box::into_raw(Box::new(tree)).cast()
}

/// # Safety
/// `tree` is a live handle from this adapter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_clone(tree: *const c_void) -> *mut c_void {
    // SAFETY: a clone operation only reads the existing owned Rust tree.
    let tree = unsafe { &*tree.cast::<Tree>() };
    Box::into_raw(Box::new(tree.clone())).cast()
}

/// # Safety
/// `tree` is an owned, unreleased handle from this adapter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_free(tree: *mut c_void) {
    // SAFETY: the C++ RAII owner releases the original allocation once.
    drop(unsafe { Box::from_raw(tree.cast::<Tree>()) });
}

/// # Safety
/// `tree` is a live handle from this adapter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_len(tree: *const c_void) -> usize {
    // SAFETY: borrowed for the duration of the call.
    match unsafe { &*tree.cast::<Tree>() } {
        Tree::S32(tree) => tree.len(),
        Tree::SE32(tree) => tree.len(),
        Tree::US32(tree) => tree.len(),
        Tree::SUE32(tree) => tree.len(),
        Tree::S64(tree) => tree.len(),
        Tree::SE64(tree) => tree.len(),
        Tree::US64(tree) => tree.len(),
        Tree::SP(tree) => tree.len(),
        Tree::SUE64(tree) => tree.len(),
        Tree::M32x32(tree) => tree.len(),
        Tree::I32I32(tree) => tree.len(),
        Tree::I32F32(tree) => tree.len(),
        Tree::ME32I32(tree) => tree.len(),
        Tree::U32x32(tree) => tree.len(),
        Tree::U32I32(tree) => tree.len(),
        Tree::UP32(tree) => tree.len(),
        Tree::M32x64(tree) => tree.len(),
        Tree::I32I64(tree) => tree.len(),
        Tree::I32F64(tree) => tree.len(),
        Tree::ME32V64(tree) => tree.len(),
        Tree::M64x32(tree) => tree.len(),
        Tree::I64I32(tree) => tree.len(),
        Tree::I64F32(tree) => tree.len(),
        Tree::ME64V32(tree) => tree.len(),
        Tree::M64x64(tree) => tree.len(),
        Tree::I64I64(tree) => tree.len(),
        Tree::MUE64V64(tree) => tree.len(),
        Tree::U64x64(tree) => tree.len(),
        Tree::U64x32(tree) => tree.len(),
        Tree::U64I32(tree) => tree.len(),
        Tree::U64I64(tree) => tree.len(),
        Tree::U32x64(tree) => tree.len(),
        Tree::U32I64(tree) => tree.len(),
        Tree::UP64(tree) => tree.len(),
        Tree::U32F32(tree) => tree.len(),
        Tree::U32F64(tree) => tree.len(),
        Tree::MUE32F32(tree) => tree.len(),
        Tree::U64F64(tree) => tree.len(),
        Tree::U64F32(tree) => tree.len(),
        Tree::UPF64(tree) => tree.len(),
        Tree::ME64F64(tree) => tree.len(),
        Tree::I64F64(tree) => tree.len(),
    }
}

/// # Safety
/// `output` is initialized writable storage for all `n` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_copy_entries(
    tree: *const c_void,
    output: *mut Row,
    n: usize,
) {
    if n == 0 {
        return;
    }
    // SAFETY: owner provides its length and distinct output storage.
    let output = unsafe { slice::from_raw_parts_mut(output, n) };
    macro_rules! set {
        ($tree:ident) => {
            for (row, key) in output.iter_mut().zip($tree.iter()) {
                *row = Row::new(AbiKey::raw(key), 0);
            }
        };
    }
    macro_rules! map {
        ($tree:ident) => {
            for (row, (key, value)) in output.iter_mut().zip($tree.iter()) {
                *row = Row::new(AbiKey::raw(key), value.word());
            }
        };
    }
    // SAFETY: borrowed for traversal only.
    match unsafe { &*tree.cast::<Tree>() } {
        Tree::S32(tree) => set!(tree),
        Tree::SE32(tree) => set!(tree),
        Tree::US32(tree) => set!(tree),
        Tree::SUE32(tree) => set!(tree),
        Tree::S64(tree) => set!(tree),
        Tree::SE64(tree) => set!(tree),
        Tree::US64(tree) => set!(tree),
        Tree::SP(tree) => set!(tree),
        Tree::SUE64(tree) => set!(tree),
        Tree::M32x32(tree) => map!(tree),
        Tree::I32I32(tree) => map!(tree),
        Tree::I32F32(tree) => map!(tree),
        Tree::ME32I32(tree) => map!(tree),
        Tree::U32x32(tree) => map!(tree),
        Tree::U32I32(tree) => map!(tree),
        Tree::UP32(tree) => map!(tree),
        Tree::M32x64(tree) => map!(tree),
        Tree::I32I64(tree) => map!(tree),
        Tree::I32F64(tree) => map!(tree),
        Tree::ME32V64(tree) => map!(tree),
        Tree::M64x32(tree) => map!(tree),
        Tree::I64I32(tree) => map!(tree),
        Tree::I64F32(tree) => map!(tree),
        Tree::ME64V32(tree) => map!(tree),
        Tree::M64x64(tree) => map!(tree),
        Tree::I64I64(tree) => map!(tree),
        Tree::MUE64V64(tree) => map!(tree),
        Tree::U64x64(tree) => map!(tree),
        Tree::U64x32(tree) => map!(tree),
        Tree::U64I32(tree) => map!(tree),
        Tree::U64I64(tree) => map!(tree),
        Tree::U32x64(tree) => map!(tree),
        Tree::U32I64(tree) => map!(tree),
        Tree::UP64(tree) => map!(tree),
        Tree::U32F32(tree) => map!(tree),
        Tree::U32F64(tree) => map!(tree),
        Tree::MUE32F32(tree) => map!(tree),
        Tree::U64F64(tree) => map!(tree),
        Tree::U64F32(tree) => map!(tree),
        Tree::UPF64(tree) => map!(tree),
        Tree::ME64F64(tree) => map!(tree),
        Tree::I64F64(tree) => map!(tree),
    }
}

/// # Safety
/// `tree` is live and the `n` input and output rows do not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_query(
    tree: *const c_void,
    input: *const u64,
    output: *mut Row,
    n: usize,
    lower: bool,
) {
    if n == 0 {
        return;
    }
    // SAFETY: C++ presents the original batch and initialized output storage.
    let (keys, rows) = unsafe {
        (
            slice::from_raw_parts(input, n),
            slice::from_raw_parts_mut(output, n),
        )
    };
    macro_rules! set {
        ($tree:ident,$key:ty) => {{
            let keys: Vec<_> = keys
                .iter()
                .map(|&key| <$key as AbiKey>::decode(key))
                .collect();
            if lower && keys.len() == 1 {
                $tree.visit_lower_bounds(&keys, |entry| {
                    rows[0] = entry.map_or_else(Row::default, |key| Row::new(AbiKey::raw(key), 0));
                });
            } else if lower {
                let mut out = vec![Default::default(); n];
                $tree.lower_bound_cursors(&keys, &mut out);
                for (row, cursor) in rows.iter_mut().zip(out) {
                    *row = cursor
                        .entry()
                        .map_or_else(Row::default, |(key, ())| Row::new(AbiKey::raw(key), 0));
                }
            } else {
                let mut out = vec![false; n];
                $tree.contains_batch(&keys, &mut out);
                for ((row, key), found) in rows.iter_mut().zip(keys).zip(out) {
                    *row = if found {
                        Row::new(AbiKey::raw(key), 0)
                    } else {
                        Row::default()
                    };
                }
            }
        }};
    }
    macro_rules! map {
        ($tree:ident,$key:ty) => {{
            let keys: Vec<_> = keys
                .iter()
                .map(|&key| <$key as AbiKey>::decode(key))
                .collect();
            if lower && keys.len() == 1 {
                $tree.visit_lower_bounds(&keys, |entry| {
                    rows[0] = entry.map_or_else(Row::default, |(key, value)| {
                        Row::new(AbiKey::raw(key), value.word())
                    });
                });
            } else if lower {
                let mut out = vec![Default::default(); n];
                $tree.lower_bound_cursors(&keys, &mut out);
                for (row, cursor) in rows.iter_mut().zip(out) {
                    *row = cursor.entry().map_or_else(Row::default, |(key, value)| {
                        Row::new(AbiKey::raw(key), value.word())
                    });
                }
            } else {
                let mut values = vec![Default::default(); n];
                let mut found = vec![false; n];
                $tree.lookup_batch_into(&keys, &mut values, &mut found);
                for (((row, key), found), value) in rows.iter_mut().zip(keys).zip(found).zip(values)
                {
                    *row = if found {
                        Row::new(AbiKey::raw(key), value.word())
                    } else {
                        Row::default()
                    };
                }
            }
        }};
    }
    // SAFETY: original handle is read-only during this call.
    match unsafe { &*tree.cast::<Tree>() } {
        Tree::S32(tree) => set!(tree, i32),
        Tree::SE32(tree) => set!(tree, EnumKey<i32>),
        Tree::US32(tree) => set!(tree, u32),
        Tree::SUE32(tree) => set!(tree, EnumKey<u32>),
        Tree::S64(tree) => set!(tree, i64),
        Tree::SE64(tree) => set!(tree, EnumKey<i64>),
        Tree::US64(tree) => set!(tree, u64),
        Tree::SP(tree) => set!(tree, *const c_void),
        Tree::SUE64(tree) => set!(tree, EnumKey<u64>),
        Tree::M32x32(tree) => map!(tree, i32),
        Tree::I32I32(tree) => map!(tree, i32),
        Tree::I32F32(tree) => map!(tree, i32),
        Tree::ME32I32(tree) => map!(tree, EnumKey<i32>),
        Tree::U32x32(tree) => map!(tree, u32),
        Tree::U32I32(tree) => map!(tree, u32),
        Tree::UP32(tree) => map!(tree, *const c_void),
        Tree::M32x64(tree) => map!(tree, i32),
        Tree::I32I64(tree) => map!(tree, i32),
        Tree::I32F64(tree) => map!(tree, i32),
        Tree::ME32V64(tree) => map!(tree, EnumKey<i32>),
        Tree::M64x32(tree) => map!(tree, i64),
        Tree::I64I32(tree) => map!(tree, i64),
        Tree::I64F32(tree) => map!(tree, i64),
        Tree::ME64V32(tree) => map!(tree, EnumKey<i64>),
        Tree::M64x64(tree) => map!(tree, i64),
        Tree::I64I64(tree) => map!(tree, i64),
        Tree::MUE64V64(tree) => map!(tree, EnumKey<u64>),
        Tree::U64x64(tree) => map!(tree, u64),
        Tree::U64x32(tree) => map!(tree, u64),
        Tree::U64I32(tree) => map!(tree, u64),
        Tree::U64I64(tree) => map!(tree, u64),
        Tree::U32x64(tree) => map!(tree, u32),
        Tree::U32I64(tree) => map!(tree, u32),
        Tree::UP64(tree) => map!(tree, *const c_void),
        Tree::U32F32(tree) => map!(tree, u32),
        Tree::U32F64(tree) => map!(tree, u32),
        Tree::MUE32F32(tree) => map!(tree, EnumKey<u32>),
        Tree::U64F64(tree) => map!(tree, u64),
        Tree::U64F32(tree) => map!(tree, u64),
        Tree::UPF64(tree) => map!(tree, *const c_void),
        Tree::ME64F64(tree) => map!(tree, EnumKey<i64>),
        Tree::I64F64(tree) => map!(tree, i64),
    }
}

/// # Safety
/// `tree` is a live handle borrowed for this query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_get(tree: *const c_void, key: u64) -> Row {
    macro_rules! set {
        ($tree:ident, $key:ty) => {
            $tree.contains(<$key as AbiKey>::decode(key)).then_some(0)
        };
    }
    macro_rules! map {
        ($tree:ident, $key:ty) => {
            $tree
                .get(<$key as AbiKey>::decode(key))
                .map(ValueBits::word)
        };
    }
    let value = match unsafe { &*tree.cast::<Tree>() } {
        Tree::S32(tree) => set!(tree, i32),
        Tree::SE32(tree) => set!(tree, EnumKey<i32>),
        Tree::US32(tree) => set!(tree, u32),
        Tree::SUE32(tree) => set!(tree, EnumKey<u32>),
        Tree::S64(tree) => set!(tree, i64),
        Tree::SE64(tree) => set!(tree, EnumKey<i64>),
        Tree::US64(tree) => set!(tree, u64),
        Tree::SP(tree) => set!(tree, *const c_void),
        Tree::SUE64(tree) => set!(tree, EnumKey<u64>),
        Tree::M32x32(tree) => map!(tree, i32),
        Tree::I32I32(tree) => map!(tree, i32),
        Tree::I32F32(tree) => map!(tree, i32),
        Tree::ME32I32(tree) => map!(tree, EnumKey<i32>),
        Tree::U32x32(tree) => map!(tree, u32),
        Tree::U32I32(tree) => map!(tree, u32),
        Tree::UP32(tree) => map!(tree, *const c_void),
        Tree::M32x64(tree) => map!(tree, i32),
        Tree::I32I64(tree) => map!(tree, i32),
        Tree::I32F64(tree) => map!(tree, i32),
        Tree::ME32V64(tree) => map!(tree, EnumKey<i32>),
        Tree::M64x32(tree) => map!(tree, i64),
        Tree::I64I32(tree) => map!(tree, i64),
        Tree::I64F32(tree) => map!(tree, i64),
        Tree::ME64V32(tree) => map!(tree, EnumKey<i64>),
        Tree::M64x64(tree) => map!(tree, i64),
        Tree::I64I64(tree) => map!(tree, i64),
        Tree::MUE64V64(tree) => map!(tree, EnumKey<u64>),
        Tree::U64x64(tree) => map!(tree, u64),
        Tree::U64x32(tree) => map!(tree, u64),
        Tree::U64I32(tree) => map!(tree, u64),
        Tree::U64I64(tree) => map!(tree, u64),
        Tree::U32x64(tree) => map!(tree, u32),
        Tree::U32I64(tree) => map!(tree, u32),
        Tree::UP64(tree) => map!(tree, *const c_void),
        Tree::U32F32(tree) => map!(tree, u32),
        Tree::U32F64(tree) => map!(tree, u32),
        Tree::MUE32F32(tree) => map!(tree, EnumKey<u32>),
        Tree::U64F64(tree) => map!(tree, u64),
        Tree::U64F32(tree) => map!(tree, u64),
        Tree::UPF64(tree) => map!(tree, *const c_void),
        Tree::ME64F64(tree) => map!(tree, EnumKey<i64>),
        Tree::I64F64(tree) => map!(tree, i64),
    };
    value.map_or_else(Row::default, |value| Row::new(AbiKey::raw(key), value))
}

/// # Safety
/// `tree` is a live handle exclusively borrowed for this mutation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_map_insert(
    tree: *mut c_void,
    key: u64,
    value: u64,
    replace: bool,
) -> bool {
    macro_rules! map {
        ($tree:ident, $key:ty, $value:ty) => {
            if replace {
                $tree
                    .insert(
                        <$key as AbiKey>::decode(key),
                        <$value as ValueBits>::from_word(value),
                    )
                    .is_none()
            } else {
                $tree
                    .insert_unique(
                        <$key as AbiKey>::decode(key),
                        <$value as ValueBits>::from_word(value),
                    )
                    .is_none()
            }
        };
    }
    match unsafe { &mut *tree.cast::<Tree>() } {
        Tree::S32(tree) => tree.insert(<i32 as AbiKey>::decode(key)),
        Tree::SE32(tree) => tree.insert(<EnumKey<i32> as AbiKey>::decode(key)),
        Tree::US32(tree) => tree.insert(<u32 as AbiKey>::decode(key)),
        Tree::SUE32(tree) => tree.insert(<EnumKey<u32> as AbiKey>::decode(key)),
        Tree::S64(tree) => tree.insert(<i64 as AbiKey>::decode(key)),
        Tree::SE64(tree) => tree.insert(<EnumKey<i64> as AbiKey>::decode(key)),
        Tree::US64(tree) => tree.insert(<u64 as AbiKey>::decode(key)),
        Tree::SP(tree) => tree.insert(<*const c_void as AbiKey>::decode(key)),
        Tree::SUE64(tree) => tree.insert(<EnumKey<u64> as AbiKey>::decode(key)),
        Tree::M32x32(tree) => map!(tree, i32, u32),
        Tree::I32I32(tree) => map!(tree, i32, i32),
        Tree::I32F32(tree) => map!(tree, i32, f32),
        Tree::ME32I32(tree) => map!(tree, EnumKey<i32>, i32),
        Tree::U32x32(tree) => map!(tree, u32, u32),
        Tree::U32I32(tree) => map!(tree, u32, i32),
        Tree::UP32(tree) => map!(tree, *const c_void, u32),
        Tree::M32x64(tree) => map!(tree, i32, u64),
        Tree::I32I64(tree) => map!(tree, i32, i64),
        Tree::I32F64(tree) => map!(tree, i32, f64),
        Tree::ME32V64(tree) => map!(tree, EnumKey<i32>, u64),
        Tree::M64x32(tree) => map!(tree, i64, u32),
        Tree::I64I32(tree) => map!(tree, i64, i32),
        Tree::I64F32(tree) => map!(tree, i64, f32),
        Tree::ME64V32(tree) => map!(tree, EnumKey<i64>, u32),
        Tree::M64x64(tree) => map!(tree, i64, u64),
        Tree::I64I64(tree) => map!(tree, i64, i64),
        Tree::MUE64V64(tree) => map!(tree, EnumKey<u64>, u64),
        Tree::U64x64(tree) => map!(tree, u64, u64),
        Tree::U64x32(tree) => map!(tree, u64, u32),
        Tree::U64I32(tree) => map!(tree, u64, i32),
        Tree::U64I64(tree) => map!(tree, u64, i64),
        Tree::U32x64(tree) => map!(tree, u32, u64),
        Tree::U32I64(tree) => map!(tree, u32, i64),
        Tree::UP64(tree) => map!(tree, *const c_void, u64),
        Tree::U32F32(tree) => map!(tree, u32, f32),
        Tree::U32F64(tree) => map!(tree, u32, f64),
        Tree::MUE32F32(tree) => map!(tree, EnumKey<u32>, f32),
        Tree::U64F64(tree) => map!(tree, u64, f64),
        Tree::U64F32(tree) => map!(tree, u64, f32),
        Tree::UPF64(tree) => map!(tree, *const c_void, f64),
        Tree::ME64F64(tree) => map!(tree, EnumKey<i64>, f64),
        Tree::I64F64(tree) => map!(tree, i64, f64),
    }
}

/// # Safety
/// `tree` is a live handle exclusively borrowed for this mutation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_map_erase(tree: *mut c_void, key: u64) -> bool {
    match unsafe { &mut *tree.cast::<Tree>() } {
        Tree::S32(tree) => tree.remove(<i32 as AbiKey>::decode(key)),
        Tree::SE32(tree) => tree.remove(<EnumKey<i32> as AbiKey>::decode(key)),
        Tree::US32(tree) => tree.remove(<u32 as AbiKey>::decode(key)),
        Tree::SUE32(tree) => tree.remove(<EnumKey<u32> as AbiKey>::decode(key)),
        Tree::S64(tree) => tree.remove(<i64 as AbiKey>::decode(key)),
        Tree::SE64(tree) => tree.remove(<EnumKey<i64> as AbiKey>::decode(key)),
        Tree::US64(tree) => tree.remove(<u64 as AbiKey>::decode(key)),
        Tree::SP(tree) => tree.remove(<*const c_void as AbiKey>::decode(key)),
        Tree::SUE64(tree) => tree.remove(<EnumKey<u64> as AbiKey>::decode(key)),
        Tree::U32x32(tree) => tree.remove(<u32 as AbiKey>::decode(key)).is_some(),
        Tree::U32I32(tree) => tree.remove(<u32 as AbiKey>::decode(key)).is_some(),
        Tree::UP32(tree) => tree
            .remove(<*const c_void as AbiKey>::decode(key))
            .is_some(),
        Tree::M32x32(tree) => tree.remove(<i32 as AbiKey>::decode(key)).is_some(),
        Tree::I32I32(tree) => tree.remove(<i32 as AbiKey>::decode(key)).is_some(),
        Tree::I32F32(tree) => tree.remove(<i32 as AbiKey>::decode(key)).is_some(),
        Tree::ME32I32(tree) => tree.remove(<EnumKey<i32> as AbiKey>::decode(key)).is_some(),
        Tree::M32x64(tree) => tree.remove(<i32 as AbiKey>::decode(key)).is_some(),
        Tree::I32I64(tree) => tree.remove(<i32 as AbiKey>::decode(key)).is_some(),
        Tree::I32F64(tree) => tree.remove(<i32 as AbiKey>::decode(key)).is_some(),
        Tree::ME32V64(tree) => tree.remove(<EnumKey<i32> as AbiKey>::decode(key)).is_some(),
        Tree::M64x32(tree) => tree.remove(<i64 as AbiKey>::decode(key)).is_some(),
        Tree::I64I32(tree) => tree.remove(<i64 as AbiKey>::decode(key)).is_some(),
        Tree::I64F32(tree) => tree.remove(<i64 as AbiKey>::decode(key)).is_some(),
        Tree::ME64V32(tree) => tree.remove(<EnumKey<i64> as AbiKey>::decode(key)).is_some(),
        Tree::M64x64(tree) => tree.remove(<i64 as AbiKey>::decode(key)).is_some(),
        Tree::I64I64(tree) => tree.remove(<i64 as AbiKey>::decode(key)).is_some(),
        Tree::MUE64V64(tree) => tree.remove(<EnumKey<u64> as AbiKey>::decode(key)).is_some(),
        Tree::U64x64(tree) => tree.remove(<u64 as AbiKey>::decode(key)).is_some(),
        Tree::U64x32(tree) => tree.remove(<u64 as AbiKey>::decode(key)).is_some(),
        Tree::U64I32(tree) => tree.remove(<u64 as AbiKey>::decode(key)).is_some(),
        Tree::U64I64(tree) => tree.remove(<u64 as AbiKey>::decode(key)).is_some(),
        Tree::U32x64(tree) => tree.remove(<u32 as AbiKey>::decode(key)).is_some(),
        Tree::U32I64(tree) => tree.remove(<u32 as AbiKey>::decode(key)).is_some(),
        Tree::UP64(tree) => tree
            .remove(<*const c_void as AbiKey>::decode(key))
            .is_some(),
        Tree::U32F32(tree) => tree.remove(<u32 as AbiKey>::decode(key)).is_some(),
        Tree::U32F64(tree) => tree.remove(<u32 as AbiKey>::decode(key)).is_some(),
        Tree::MUE32F32(tree) => tree.remove(<EnumKey<u32> as AbiKey>::decode(key)).is_some(),
        Tree::U64F64(tree) => tree.remove(<u64 as AbiKey>::decode(key)).is_some(),
        Tree::U64F32(tree) => tree.remove(<u64 as AbiKey>::decode(key)).is_some(),
        Tree::UPF64(tree) => tree
            .remove(<*const c_void as AbiKey>::decode(key))
            .is_some(),
        Tree::ME64F64(tree) => tree.remove(<EnumKey<i64> as AbiKey>::decode(key)).is_some(),
        Tree::I64F64(tree) => tree.remove(<i64 as AbiKey>::decode(key)).is_some(),
    }
}

/// # Safety
/// Both pointers are distinct live handles exclusively borrowed for this swap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_swap(a: *mut c_void, b: *mut c_void) {
    match unsafe { (&mut *a.cast::<Tree>(), &mut *b.cast::<Tree>()) } {
        (Tree::S32(a), Tree::S32(b)) => a.swap(b),
        (Tree::SE32(a), Tree::SE32(b)) => a.swap(b),
        (Tree::US32(a), Tree::US32(b)) => a.swap(b),
        (Tree::SUE32(a), Tree::SUE32(b)) => a.swap(b),
        (Tree::S64(a), Tree::S64(b)) => a.swap(b),
        (Tree::SE64(a), Tree::SE64(b)) => a.swap(b),
        (Tree::US64(a), Tree::US64(b)) => a.swap(b),
        (Tree::SP(a), Tree::SP(b)) => a.swap(b),
        (Tree::SUE64(a), Tree::SUE64(b)) => a.swap(b),
        (Tree::M32x32(a), Tree::M32x32(b)) => a.swap(b),
        (Tree::I32I32(a), Tree::I32I32(b)) => a.swap(b),
        (Tree::I32F32(a), Tree::I32F32(b)) => a.swap(b),
        (Tree::ME32I32(a), Tree::ME32I32(b)) => a.swap(b),
        (Tree::U32x32(a), Tree::U32x32(b)) => a.swap(b),
        (Tree::U32I32(a), Tree::U32I32(b)) => a.swap(b),
        (Tree::UP32(a), Tree::UP32(b)) => a.swap(b),
        (Tree::M32x64(a), Tree::M32x64(b)) => a.swap(b),
        (Tree::I32I64(a), Tree::I32I64(b)) => a.swap(b),
        (Tree::I32F64(a), Tree::I32F64(b)) => a.swap(b),
        (Tree::ME32V64(a), Tree::ME32V64(b)) => a.swap(b),
        (Tree::M64x32(a), Tree::M64x32(b)) => a.swap(b),
        (Tree::I64I32(a), Tree::I64I32(b)) => a.swap(b),
        (Tree::I64F32(a), Tree::I64F32(b)) => a.swap(b),
        (Tree::ME64V32(a), Tree::ME64V32(b)) => a.swap(b),
        (Tree::M64x64(a), Tree::M64x64(b)) => a.swap(b),
        (Tree::I64I64(a), Tree::I64I64(b)) => a.swap(b),
        (Tree::MUE64V64(a), Tree::MUE64V64(b)) => a.swap(b),
        (Tree::U64x64(a), Tree::U64x64(b)) => a.swap(b),
        (Tree::U64x32(a), Tree::U64x32(b)) => a.swap(b),
        (Tree::U64I32(a), Tree::U64I32(b)) => a.swap(b),
        (Tree::U64I64(a), Tree::U64I64(b)) => a.swap(b),
        (Tree::U32x64(a), Tree::U32x64(b)) => a.swap(b),
        (Tree::U32I64(a), Tree::U32I64(b)) => a.swap(b),
        (Tree::UP64(a), Tree::UP64(b)) => a.swap(b),
        (Tree::U32F32(a), Tree::U32F32(b)) => a.swap(b),
        (Tree::U32F64(a), Tree::U32F64(b)) => a.swap(b),
        (Tree::MUE32F32(a), Tree::MUE32F32(b)) => a.swap(b),
        (Tree::U64F64(a), Tree::U64F64(b)) => a.swap(b),
        (Tree::U64F32(a), Tree::U64F32(b)) => a.swap(b),
        (Tree::UPF64(a), Tree::UPF64(b)) => a.swap(b),
        (Tree::ME64F64(a), Tree::ME64F64(b)) => a.swap(b),
        (Tree::I64F64(a), Tree::I64F64(b)) => a.swap(b),
        _ => unreachable!("swap of unlike test trees"),
    }
}

macro_rules! with_tree {
    ($raw:expr, $name:ident, $expr:expr) => {
        match $raw {
            Tree::S32($name) => $expr,
            Tree::SE32($name) => $expr,
            Tree::US32($name) => $expr,
            Tree::SUE32($name) => $expr,
            Tree::S64($name) => $expr,
            Tree::SE64($name) => $expr,
            Tree::US64($name) => $expr,
            Tree::SP($name) => $expr,
            Tree::SUE64($name) => $expr,
            Tree::M32x32($name) => $expr,
            Tree::I32I32($name) => $expr,
            Tree::I32F32($name) => $expr,
            Tree::ME32I32($name) => $expr,
            Tree::U32x32($name) => $expr,
            Tree::U32I32($name) => $expr,
            Tree::UP32($name) => $expr,
            Tree::M32x64($name) => $expr,
            Tree::I32I64($name) => $expr,
            Tree::I32F64($name) => $expr,
            Tree::ME32V64($name) => $expr,
            Tree::M64x32($name) => $expr,
            Tree::I64I32($name) => $expr,
            Tree::I64F32($name) => $expr,
            Tree::ME64V32($name) => $expr,
            Tree::M64x64($name) => $expr,
            Tree::I64I64($name) => $expr,
            Tree::MUE64V64($name) => $expr,
            Tree::U64x64($name) => $expr,
            Tree::U64x32($name) => $expr,
            Tree::U64I32($name) => $expr,
            Tree::U64I64($name) => $expr,
            Tree::U32x64($name) => $expr,
            Tree::U32I64($name) => $expr,
            Tree::UP64($name) => $expr,
            Tree::U32F32($name) => $expr,
            Tree::U32F64($name) => $expr,
            Tree::MUE32F32($name) => $expr,
            Tree::U64F64($name) => $expr,
            Tree::U64F32($name) => $expr,
            Tree::UPF64($name) => $expr,
            Tree::ME64F64($name) => $expr,
            Tree::I64F64($name) => $expr,
        }
    };
}

/// # Safety
/// `tree` is a live handle borrowed for this representation read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_state(tree: *const c_void) -> TreeState {
    with_tree!(
        unsafe { &*tree.cast::<Tree>() },
        tree,
        tree.physical_state()
    )
}

/// # Safety
/// `tree` is a live original-test handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_snapshot_new(tree: *const c_void) -> *mut c_void {
    let image = with_tree!(
        unsafe { &*tree.cast::<Tree>() },
        tree,
        tree.physical_snapshot()
    );
    Box::into_raw(Box::new(image)).cast()
}

/// # Safety
/// `snapshot` is a live snapshot returned by this adapter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_snapshot_state(snapshot: *const c_void) -> TreeState {
    unsafe { &*snapshot.cast::<Snapshot>() }.state
}

/// # Safety
/// `snapshot` is live, index is in bounds, and `identity` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_snapshot_node(
    snapshot: *const c_void,
    index: usize,
    identity: *mut usize,
) -> NodeState {
    let image = unsafe { &*snapshot.cast::<Snapshot>() };
    let (address, node) = image.nodes[index];
    unsafe { identity.write(address) };
    node
}

/// # Safety
/// `snapshot` is a live snapshot and is not used again after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_snapshot_free(snapshot: *mut c_void) {
    drop(unsafe { Box::from_raw(snapshot.cast::<Snapshot>()) });
}

macro_rules! with_key {
    ($tree:expr, $name:ident, $key:ident, $expr:expr) => {
        match $tree {
            Tree::S32($name) => {
                let $key = <i32 as AbiKey>::decode($key);
                $expr
            }
            Tree::SE32($name) => {
                let $key = <EnumKey<i32> as AbiKey>::decode($key);
                $expr
            }
            Tree::US32($name) => {
                let $key = <u32 as AbiKey>::decode($key);
                $expr
            }
            Tree::SUE32($name) => {
                let $key = <EnumKey<u32> as AbiKey>::decode($key);
                $expr
            }
            Tree::S64($name) => {
                let $key = <i64 as AbiKey>::decode($key);
                $expr
            }
            Tree::SE64($name) => {
                let $key = <EnumKey<i64> as AbiKey>::decode($key);
                $expr
            }
            Tree::US64($name) => {
                let $key = <u64 as AbiKey>::decode($key);
                $expr
            }
            Tree::SP($name) => {
                let $key = <*const c_void as AbiKey>::decode($key);
                $expr
            }
            Tree::SUE64($name) => {
                let $key = <EnumKey<u64> as AbiKey>::decode($key);
                $expr
            }
            Tree::M32x32($name) => {
                let $key = <i32 as AbiKey>::decode($key);
                $expr
            }
            Tree::I32I32($name) => {
                let $key = <i32 as AbiKey>::decode($key);
                $expr
            }
            Tree::I32F32($name) => {
                let $key = <i32 as AbiKey>::decode($key);
                $expr
            }
            Tree::ME32I32($name) => {
                let $key = <EnumKey<i32> as AbiKey>::decode($key);
                $expr
            }
            Tree::U32x32($name) => {
                let $key = <u32 as AbiKey>::decode($key);
                $expr
            }
            Tree::U32I32($name) => {
                let $key = <u32 as AbiKey>::decode($key);
                $expr
            }
            Tree::UP32($name) => {
                let $key = <*const c_void as AbiKey>::decode($key);
                $expr
            }
            Tree::M32x64($name) => {
                let $key = <i32 as AbiKey>::decode($key);
                $expr
            }
            Tree::I32I64($name) => {
                let $key = <i32 as AbiKey>::decode($key);
                $expr
            }
            Tree::I32F64($name) => {
                let $key = <i32 as AbiKey>::decode($key);
                $expr
            }
            Tree::ME32V64($name) => {
                let $key = <EnumKey<i32> as AbiKey>::decode($key);
                $expr
            }
            Tree::M64x32($name) => {
                let $key = <i64 as AbiKey>::decode($key);
                $expr
            }
            Tree::I64I32($name) => {
                let $key = <i64 as AbiKey>::decode($key);
                $expr
            }
            Tree::I64F32($name) => {
                let $key = <i64 as AbiKey>::decode($key);
                $expr
            }
            Tree::ME64V32($name) => {
                let $key = <EnumKey<i64> as AbiKey>::decode($key);
                $expr
            }
            Tree::M64x64($name) => {
                let $key = <i64 as AbiKey>::decode($key);
                $expr
            }
            Tree::I64I64($name) => {
                let $key = <i64 as AbiKey>::decode($key);
                $expr
            }
            Tree::MUE64V64($name) => {
                let $key = <EnumKey<u64> as AbiKey>::decode($key);
                $expr
            }
            Tree::U64x64($name) => {
                let $key = <u64 as AbiKey>::decode($key);
                $expr
            }
            Tree::U64x32($name) => {
                let $key = <u64 as AbiKey>::decode($key);
                $expr
            }
            Tree::U64I32($name) => {
                let $key = <u64 as AbiKey>::decode($key);
                $expr
            }
            Tree::U64I64($name) => {
                let $key = <u64 as AbiKey>::decode($key);
                $expr
            }
            Tree::U32x64($name) => {
                let $key = <u32 as AbiKey>::decode($key);
                $expr
            }
            Tree::U32I64($name) => {
                let $key = <u32 as AbiKey>::decode($key);
                $expr
            }
            Tree::UP64($name) => {
                let $key = <*const c_void as AbiKey>::decode($key);
                $expr
            }
            Tree::U32F32($name) => {
                let $key = <u32 as AbiKey>::decode($key);
                $expr
            }
            Tree::U32F64($name) => {
                let $key = <u32 as AbiKey>::decode($key);
                $expr
            }
            Tree::MUE32F32($name) => {
                let $key = <EnumKey<u32> as AbiKey>::decode($key);
                $expr
            }
            Tree::U64F64($name) => {
                let $key = <u64 as AbiKey>::decode($key);
                $expr
            }
            Tree::U64F32($name) => {
                let $key = <u64 as AbiKey>::decode($key);
                $expr
            }
            Tree::UPF64($name) => {
                let $key = <*const c_void as AbiKey>::decode($key);
                $expr
            }
            Tree::ME64F64($name) => {
                let $key = <EnumKey<i64> as AbiKey>::decode($key);
                $expr
            }
            Tree::I64F64($name) => {
                let $key = <i64 as AbiKey>::decode($key);
                $expr
            }
        }
    };
}

/// # Safety
/// `tree` is a live original-test handle for both key representations.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_key_less(
    tree: *const c_void,
    left: u64,
    right: u64,
) -> bool {
    with_key!(
        unsafe { &*tree.cast::<Tree>() },
        tree,
        left,
        tree.compare_keys(left, AbiKey::decode(right)).is_lt()
    )
}

/// # Safety
/// `tree` is a currently borrowed live handle from the test harness.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_position(tree: *const c_void, key: u64) -> CursorState {
    with_key!(
        unsafe { &*tree.cast::<Tree>() },
        tree,
        key,
        tree.physical_position(key)
    )
}

/// # Safety
/// `tree` is a currently borrowed live handle from the test harness.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_reverse_entry(tree: *const c_void, offset: usize) -> Row {
    macro_rules! get {
        ($tree:ident, $pattern:pat, $row:expr) => {
            $tree.iter().nth_back(offset).map(|$pattern| $row)
        };
    }
    match unsafe { &*tree.cast::<Tree>() } {
        Tree::S32(tree) => get!(tree, key, Row::new(AbiKey::raw(key), 0)),
        Tree::SE32(tree) => get!(tree, key, Row::new(AbiKey::raw(key), 0)),
        Tree::US32(tree) => get!(tree, key, Row::new(AbiKey::raw(key), 0)),
        Tree::SUE32(tree) => get!(tree, key, Row::new(AbiKey::raw(key), 0)),
        Tree::S64(tree) => get!(tree, key, Row::new(AbiKey::raw(key), 0)),
        Tree::SE64(tree) => get!(tree, key, Row::new(AbiKey::raw(key), 0)),
        Tree::US64(tree) => get!(tree, key, Row::new(AbiKey::raw(key), 0)),
        Tree::SP(tree) => get!(tree, key, Row::new(AbiKey::raw(key), 0)),
        Tree::SUE64(tree) => get!(tree, key, Row::new(AbiKey::raw(key), 0)),
        Tree::M32x32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::I32I32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::I32F32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::ME32I32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::U32x32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::U32I32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::UP32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::M32x64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::I32I64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::I32F64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::ME32V64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::M64x32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::I64I32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::I64F32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::ME64V32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::M64x64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::I64I64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::MUE64V64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::U64x64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::U64x32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::U64I32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::U64I64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::U32x64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::U32I64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::UP64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::U32F32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::U32F64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::MUE32F32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::U64F64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::U64F32(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::UPF64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::ME64F64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
        Tree::I64F64(tree) => get!(tree, (key, value), Row::new(AbiKey::raw(key), value.word())),
    }
    .unwrap_or_default()
}

/// # Safety
/// `tree` is a live handle exclusively borrowed for removal.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_erase_next(tree: *mut c_void, key: u64) -> Row {
    macro_rules! get {
        ($tree:ident, $key:ty, $pattern:pat, $row:expr) => {
            $tree
                .remove_and_next(<$key as AbiKey>::decode(key))
                .map(|$pattern| $row)
        };
    }
    match unsafe { &mut *tree.cast::<Tree>() } {
        Tree::S32(tree) => get!(tree, i32, key, Row::new(AbiKey::raw(key), 0)),
        Tree::SE32(tree) => get!(tree, EnumKey<i32>, key, Row::new(AbiKey::raw(key), 0)),
        Tree::US32(tree) => get!(tree, u32, key, Row::new(AbiKey::raw(key), 0)),
        Tree::SUE32(tree) => get!(tree, EnumKey<u32>, key, Row::new(AbiKey::raw(key), 0)),
        Tree::S64(tree) => get!(tree, i64, key, Row::new(AbiKey::raw(key), 0)),
        Tree::SE64(tree) => get!(tree, EnumKey<i64>, key, Row::new(AbiKey::raw(key), 0)),
        Tree::US64(tree) => get!(tree, u64, key, Row::new(AbiKey::raw(key), 0)),
        Tree::SP(tree) => get!(tree, *const c_void, key, Row::new(AbiKey::raw(key), 0)),
        Tree::SUE64(tree) => get!(tree, EnumKey<u64>, key, Row::new(AbiKey::raw(key), 0)),
        Tree::M32x32(tree) => get!(
            tree,
            i32,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::I32I32(tree) => get!(
            tree,
            i32,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::I32F32(tree) => get!(
            tree,
            i32,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::ME32I32(tree) => get!(
            tree,
            EnumKey<i32>,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::U32x32(tree) => get!(
            tree,
            u32,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::U32I32(tree) => get!(
            tree,
            u32,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::UP32(tree) => get!(
            tree,
            *const c_void,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::M32x64(tree) => get!(
            tree,
            i32,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::I32I64(tree) => get!(
            tree,
            i32,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::I32F64(tree) => get!(
            tree,
            i32,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::ME32V64(tree) => get!(
            tree,
            EnumKey<i32>,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::M64x32(tree) => get!(
            tree,
            i64,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::I64I32(tree) => get!(
            tree,
            i64,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::I64F32(tree) => get!(
            tree,
            i64,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::ME64V32(tree) => get!(
            tree,
            EnumKey<i64>,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::M64x64(tree) => get!(
            tree,
            i64,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::I64I64(tree) => get!(
            tree,
            i64,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::MUE64V64(tree) => get!(
            tree,
            EnumKey<u64>,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::U64x64(tree) => get!(
            tree,
            u64,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::U64x32(tree) => get!(
            tree,
            u64,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::U64I32(tree) => get!(
            tree,
            u64,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::U64I64(tree) => get!(
            tree,
            u64,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::U32x64(tree) => get!(
            tree,
            u32,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::U32I64(tree) => get!(
            tree,
            u32,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::UP64(tree) => get!(
            tree,
            *const c_void,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::U32F32(tree) => get!(
            tree,
            u32,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::U32F64(tree) => get!(
            tree,
            u32,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::MUE32F32(tree) => get!(
            tree,
            EnumKey<u32>,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::U64F64(tree) => get!(
            tree,
            u64,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::U64F32(tree) => get!(
            tree,
            u64,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::UPF64(tree) => get!(
            tree,
            *const c_void,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::ME64F64(tree) => get!(
            tree,
            EnumKey<i64>,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
        Tree::I64F64(tree) => get!(
            tree,
            i64,
            (key, value),
            Row::new(AbiKey::raw(key), value.word())
        ),
    }
    .unwrap_or_default()
}

/// # Safety
/// `tree` is a live handle exclusively borrowed for the hinted insertion.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_insert_hint(
    tree: *mut c_void,
    key: u64,
    value: u64,
    hint: u64,
    at_end: bool,
    replace: bool,
) -> bool {
    macro_rules! hint_as {
        ($ty:ty) => {
            if at_end {
                InsertHint::End
            } else {
                InsertHint::At(<$ty as AbiKey>::decode(hint))
            }
        };
    }
    macro_rules! map {
        ($tree:ident, $key:ty, $value:ty) => {
            if replace {
                $tree
                    .insert_hinted(
                        hint_as!($key),
                        <$key as AbiKey>::decode(key),
                        <$value as ValueBits>::from_word(value),
                    )
                    .is_none()
            } else {
                $tree
                    .insert_unique_hinted(
                        hint_as!($key),
                        <$key as AbiKey>::decode(key),
                        <$value as ValueBits>::from_word(value),
                    )
                    .is_none()
            }
        };
    }
    match unsafe { &mut *tree.cast::<Tree>() } {
        Tree::S32(tree) => tree.insert_hinted(hint_as!(i32), <i32 as AbiKey>::decode(key)),
        Tree::SE32(tree) => tree.insert_hinted(
            hint_as!(EnumKey<i32>),
            <EnumKey<i32> as AbiKey>::decode(key),
        ),
        Tree::US32(tree) => tree.insert_hinted(hint_as!(u32), <u32 as AbiKey>::decode(key)),
        Tree::SUE32(tree) => tree.insert_hinted(
            hint_as!(EnumKey<u32>),
            <EnumKey<u32> as AbiKey>::decode(key),
        ),
        Tree::S64(tree) => tree.insert_hinted(hint_as!(i64), <i64 as AbiKey>::decode(key)),
        Tree::SE64(tree) => tree.insert_hinted(
            hint_as!(EnumKey<i64>),
            <EnumKey<i64> as AbiKey>::decode(key),
        ),
        Tree::US64(tree) => tree.insert_hinted(hint_as!(u64), <u64 as AbiKey>::decode(key)),
        Tree::SP(tree) => tree.insert_hinted(
            hint_as!(*const c_void),
            <*const c_void as AbiKey>::decode(key),
        ),
        Tree::SUE64(tree) => tree.insert_hinted(
            hint_as!(EnumKey<u64>),
            <EnumKey<u64> as AbiKey>::decode(key),
        ),
        Tree::M32x32(tree) => map!(tree, i32, u32),
        Tree::I32I32(tree) => map!(tree, i32, i32),
        Tree::I32F32(tree) => map!(tree, i32, f32),
        Tree::ME32I32(tree) => map!(tree, EnumKey<i32>, i32),
        Tree::U32x32(tree) => map!(tree, u32, u32),
        Tree::U32I32(tree) => map!(tree, u32, i32),
        Tree::UP32(tree) => map!(tree, *const c_void, u32),
        Tree::M32x64(tree) => map!(tree, i32, u64),
        Tree::I32I64(tree) => map!(tree, i32, i64),
        Tree::I32F64(tree) => map!(tree, i32, f64),
        Tree::ME32V64(tree) => map!(tree, EnumKey<i32>, u64),
        Tree::M64x32(tree) => map!(tree, i64, u32),
        Tree::I64I32(tree) => map!(tree, i64, i32),
        Tree::I64F32(tree) => map!(tree, i64, f32),
        Tree::ME64V32(tree) => map!(tree, EnumKey<i64>, u32),
        Tree::M64x64(tree) => map!(tree, i64, u64),
        Tree::I64I64(tree) => map!(tree, i64, i64),
        Tree::MUE64V64(tree) => map!(tree, EnumKey<u64>, u64),
        Tree::U64x64(tree) => map!(tree, u64, u64),
        Tree::U64x32(tree) => map!(tree, u64, u32),
        Tree::U64I32(tree) => map!(tree, u64, i32),
        Tree::U64I64(tree) => map!(tree, u64, i64),
        Tree::U32x64(tree) => map!(tree, u32, u64),
        Tree::U32I64(tree) => map!(tree, u32, i64),
        Tree::UP64(tree) => map!(tree, *const c_void, u64),
        Tree::U32F32(tree) => map!(tree, u32, f32),
        Tree::U32F64(tree) => map!(tree, u32, f64),
        Tree::MUE32F32(tree) => map!(tree, EnumKey<u32>, f32),
        Tree::U64F64(tree) => map!(tree, u64, f64),
        Tree::U64F32(tree) => map!(tree, u64, f32),
        Tree::UPF64(tree) => map!(tree, *const c_void, f64),
        Tree::ME64F64(tree) => map!(tree, EnumKey<i64>, f64),
        Tree::I64F64(tree) => map!(tree, i64, f64),
    }
}

/// # Safety
/// `tree` is a live handle. The returned borrow expires before any
/// structural operation or exclusive access to the same value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_value_ref(tree: *const c_void, key: u64) -> *const c_void {
    macro_rules! map {
        ($tree:ident, $key:ty) => {{
            let mut found = core::ptr::null();
            $tree.visit_find_values(&[<$key as AbiKey>::decode(key)], |entry| {
                found = entry.map_or(core::ptr::null(), |v| core::ptr::from_ref(v).cast());
            });
            found
        }};
    }
    match unsafe { &*tree.cast::<Tree>() } {
        Tree::S32(_)
        | Tree::S64(_)
        | Tree::US32(_)
        | Tree::US64(_)
        | Tree::SP(_)
        | Tree::SE32(_)
        | Tree::SUE32(_)
        | Tree::SE64(_)
        | Tree::SUE64(_) => core::ptr::null(),
        Tree::M32x32(tree) => map!(tree, i32),
        Tree::I32I32(tree) => map!(tree, i32),
        Tree::I32F32(tree) => map!(tree, i32),
        Tree::ME32I32(tree) => map!(tree, EnumKey<i32>),
        Tree::U32x32(tree) => map!(tree, u32),
        Tree::U32I32(tree) => map!(tree, u32),
        Tree::UP32(tree) => map!(tree, *const c_void),
        Tree::M32x64(tree) => map!(tree, i32),
        Tree::I32I64(tree) => map!(tree, i32),
        Tree::I32F64(tree) => map!(tree, i32),
        Tree::ME32V64(tree) => map!(tree, EnumKey<i32>),
        Tree::M64x32(tree) => map!(tree, i64),
        Tree::I64I32(tree) => map!(tree, i64),
        Tree::I64F32(tree) => map!(tree, i64),
        Tree::ME64V32(tree) => map!(tree, EnumKey<i64>),
        Tree::M64x64(tree) => map!(tree, i64),
        Tree::I64I64(tree) => map!(tree, i64),
        Tree::MUE64V64(tree) => map!(tree, EnumKey<u64>),
        Tree::U64x64(tree) => map!(tree, u64),
        Tree::U64x32(tree) => map!(tree, u64),
        Tree::U64I32(tree) => map!(tree, u64),
        Tree::U64I64(tree) => map!(tree, u64),
        Tree::U32x64(tree) => map!(tree, u32),
        Tree::U32I64(tree) => map!(tree, u32),
        Tree::UP64(tree) => map!(tree, *const c_void),
        Tree::U32F32(tree) => map!(tree, u32),
        Tree::U32F64(tree) => map!(tree, u32),
        Tree::MUE32F32(tree) => map!(tree, EnumKey<u32>),
        Tree::U64F64(tree) => map!(tree, u64),
        Tree::U64F32(tree) => map!(tree, u64),
        Tree::UPF64(tree) => map!(tree, *const c_void),
        Tree::ME64F64(tree) => map!(tree, EnumKey<i64>),
        Tree::I64F64(tree) => map!(tree, i64),
    }
}

/// # Safety
/// `tree` is a live, exclusive handle. Use returned storage before any
/// overlapping borrow or structural operation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_value_mut(
    tree: *mut c_void,
    key: u64,
    or_insert: bool,
) -> *mut c_void {
    macro_rules! map {
        ($tree:ident, $key:ty) => {
            if or_insert {
                core::ptr::from_mut($tree.get_or_insert_default(<$key as AbiKey>::decode(key)))
                    .cast()
            } else {
                $tree
                    .get_mut(<$key as AbiKey>::decode(key))
                    .map_or(core::ptr::null_mut(), |v| core::ptr::from_mut(v).cast())
            }
        };
    }
    match unsafe { &mut *tree.cast::<Tree>() } {
        Tree::S32(_)
        | Tree::S64(_)
        | Tree::US32(_)
        | Tree::US64(_)
        | Tree::SP(_)
        | Tree::SE32(_)
        | Tree::SUE32(_)
        | Tree::SE64(_)
        | Tree::SUE64(_) => core::ptr::null_mut(),
        Tree::M32x32(tree) => map!(tree, i32),
        Tree::I32I32(tree) => map!(tree, i32),
        Tree::I32F32(tree) => map!(tree, i32),
        Tree::ME32I32(tree) => map!(tree, EnumKey<i32>),
        Tree::U32x32(tree) => map!(tree, u32),
        Tree::U32I32(tree) => map!(tree, u32),
        Tree::UP32(tree) => map!(tree, *const c_void),
        Tree::M32x64(tree) => map!(tree, i32),
        Tree::I32I64(tree) => map!(tree, i32),
        Tree::I32F64(tree) => map!(tree, i32),
        Tree::ME32V64(tree) => map!(tree, EnumKey<i32>),
        Tree::M64x32(tree) => map!(tree, i64),
        Tree::I64I32(tree) => map!(tree, i64),
        Tree::I64F32(tree) => map!(tree, i64),
        Tree::ME64V32(tree) => map!(tree, EnumKey<i64>),
        Tree::M64x64(tree) => map!(tree, i64),
        Tree::I64I64(tree) => map!(tree, i64),
        Tree::MUE64V64(tree) => map!(tree, EnumKey<u64>),
        Tree::U64x64(tree) => map!(tree, u64),
        Tree::U64x32(tree) => map!(tree, u64),
        Tree::U64I32(tree) => map!(tree, u64),
        Tree::U64I64(tree) => map!(tree, u64),
        Tree::U32x64(tree) => map!(tree, u32),
        Tree::U32I64(tree) => map!(tree, u32),
        Tree::UP64(tree) => map!(tree, *const c_void),
        Tree::U32F32(tree) => map!(tree, u32),
        Tree::U32F64(tree) => map!(tree, u32),
        Tree::MUE32F32(tree) => map!(tree, EnumKey<u32>),
        Tree::U64F64(tree) => map!(tree, u64),
        Tree::U64F32(tree) => map!(tree, u64),
        Tree::UPF64(tree) => map!(tree, *const c_void),
        Tree::ME64F64(tree) => map!(tree, EnumKey<i64>),
        Tree::I64F64(tree) => map!(tree, i64),
    }
}

/// # Safety
/// `tree` is live and exclusively borrowed. The moved-from handle remains a
/// valid empty tree of the same type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_take(tree: *mut c_void) -> *mut c_void {
    macro_rules! take {
        ($($variant:ident),+) => {
            match unsafe { &mut *tree.cast::<Tree>() } {
                $(Tree::$variant(tree) => Tree::$variant(core::mem::take(tree))),+
            }
        };
    }
    let moved = take!(
        S32, S64, US32, US64, M32x32, U32x32, M32x64, M64x32, M64x64, U32x64, U32F32, U64F64, SP,
        SE32, SUE32, SE64, SUE64, UP32, UP64, UPF64, ME32V64, MUE32F32, ME64F64, MUE64V64, U64x64,
        I64F64, U32I32, U32I64, U32F64, I32I32, I32I64, I32F32, I32F64, U64x32, U64I32, U64I64,
        U64F32, I64I32, I64I64, I64F32, ME32I32, ME64V32
    );
    Box::into_raw(Box::new(moved)).cast()
}

/// # Safety
/// `tree` is live and exclusively borrowed for clear.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_clear(tree: *mut c_void) {
    with_tree!(unsafe { &mut *tree.cast::<Tree>() }, tree, tree.clear());
}

/// # Safety
/// `tree` is live and borrowed for the duration of the lookup.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_upper_bound(tree: *const c_void, key: u64) -> Row {
    macro_rules! set {
        ($tree:ident, $key:ty) => {{
            let mut result = None;
            $tree.visit_upper_bounds(&[<$key as AbiKey>::decode(key)], |entry| {
                result = entry.map(|key| Row::new(AbiKey::raw(key), 0));
            });
            result
        }};
    }
    macro_rules! map {
        ($tree:ident, $key:ty) => {{
            let mut result = None;
            $tree.visit_upper_bounds(&[<$key as AbiKey>::decode(key)], |entry| {
                result = entry.map(|(key, value)| Row::new(AbiKey::raw(key), value.word()));
            });
            result
        }};
    }
    match unsafe { &*tree.cast::<Tree>() } {
        Tree::S32(tree) => set!(tree, i32),
        Tree::SE32(tree) => set!(tree, EnumKey<i32>),
        Tree::S64(tree) => set!(tree, i64),
        Tree::SE64(tree) => set!(tree, EnumKey<i64>),
        Tree::US32(tree) => set!(tree, u32),
        Tree::SUE32(tree) => set!(tree, EnumKey<u32>),
        Tree::US64(tree) => set!(tree, u64),
        Tree::SP(tree) => set!(tree, *const c_void),
        Tree::SUE64(tree) => set!(tree, EnumKey<u64>),
        Tree::M32x32(tree) => map!(tree, i32),
        Tree::I32I32(tree) => map!(tree, i32),
        Tree::I32F32(tree) => map!(tree, i32),
        Tree::ME32I32(tree) => map!(tree, EnumKey<i32>),
        Tree::U32x32(tree) => map!(tree, u32),
        Tree::U32I32(tree) => map!(tree, u32),
        Tree::UP32(tree) => map!(tree, *const c_void),
        Tree::M32x64(tree) => map!(tree, i32),
        Tree::I32I64(tree) => map!(tree, i32),
        Tree::I32F64(tree) => map!(tree, i32),
        Tree::ME32V64(tree) => map!(tree, EnumKey<i32>),
        Tree::M64x32(tree) => map!(tree, i64),
        Tree::I64I32(tree) => map!(tree, i64),
        Tree::I64F32(tree) => map!(tree, i64),
        Tree::ME64V32(tree) => map!(tree, EnumKey<i64>),
        Tree::M64x64(tree) => map!(tree, i64),
        Tree::I64I64(tree) => map!(tree, i64),
        Tree::MUE64V64(tree) => map!(tree, EnumKey<u64>),
        Tree::U64x64(tree) => map!(tree, u64),
        Tree::U64x32(tree) => map!(tree, u64),
        Tree::U64I32(tree) => map!(tree, u64),
        Tree::U64I64(tree) => map!(tree, u64),
        Tree::U32x64(tree) => map!(tree, u32),
        Tree::U32I64(tree) => map!(tree, u32),
        Tree::UP64(tree) => map!(tree, *const c_void),
        Tree::U32F32(tree) => map!(tree, u32),
        Tree::U32F64(tree) => map!(tree, u32),
        Tree::MUE32F32(tree) => map!(tree, EnumKey<u32>),
        Tree::U64F64(tree) => map!(tree, u64),
        Tree::U64F32(tree) => map!(tree, u64),
        Tree::UPF64(tree) => map!(tree, *const c_void),
        Tree::ME64F64(tree) => map!(tree, EnumKey<i64>),
        Tree::I64F64(tree) => map!(tree, i64),
    }
    .unwrap_or_default()
}

/// # Safety
/// The tree is live; both distinct arrays have n elements. Output is
/// initialized bool storage and does not overlap the input or tree.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_btree_contains_batch(
    tree: *const c_void,
    input: *const u64,
    output: *mut bool,
    n: usize,
) {
    if n == 0 {
        return;
    }
    let (keys, found) = unsafe {
        (
            slice::from_raw_parts(input, n),
            slice::from_raw_parts_mut(output, n),
        )
    };
    macro_rules! contains {
        ($tree:ident, $key:ty) => {{
            let keys: Vec<_> = keys
                .iter()
                .map(|&key| <$key as AbiKey>::decode(key))
                .collect();
            $tree.contains_batch(&keys, found);
        }};
    }
    match unsafe { &*tree.cast::<Tree>() } {
        Tree::S32(tree) => contains!(tree, i32),
        Tree::SE32(tree) => contains!(tree, EnumKey<i32>),
        Tree::S64(tree) => contains!(tree, i64),
        Tree::SE64(tree) => contains!(tree, EnumKey<i64>),
        Tree::US32(tree) => contains!(tree, u32),
        Tree::SUE32(tree) => contains!(tree, EnumKey<u32>),
        Tree::US64(tree) => contains!(tree, u64),
        Tree::SP(tree) => contains!(tree, *const c_void),
        Tree::SUE64(tree) => contains!(tree, EnumKey<u64>),
        Tree::M32x32(tree) => contains!(tree, i32),
        Tree::I32I32(tree) => contains!(tree, i32),
        Tree::I32F32(tree) => contains!(tree, i32),
        Tree::ME32I32(tree) => contains!(tree, EnumKey<i32>),
        Tree::U32x32(tree) => contains!(tree, u32),
        Tree::U32I32(tree) => contains!(tree, u32),
        Tree::UP32(tree) => contains!(tree, *const c_void),
        Tree::M32x64(tree) => contains!(tree, i32),
        Tree::I32I64(tree) => contains!(tree, i32),
        Tree::I32F64(tree) => contains!(tree, i32),
        Tree::ME32V64(tree) => contains!(tree, EnumKey<i32>),
        Tree::M64x32(tree) => contains!(tree, i64),
        Tree::I64I32(tree) => contains!(tree, i64),
        Tree::I64F32(tree) => contains!(tree, i64),
        Tree::ME64V32(tree) => contains!(tree, EnumKey<i64>),
        Tree::M64x64(tree) => contains!(tree, i64),
        Tree::I64I64(tree) => contains!(tree, i64),
        Tree::MUE64V64(tree) => contains!(tree, EnumKey<u64>),
        Tree::U64x64(tree) => contains!(tree, u64),
        Tree::U64x32(tree) => contains!(tree, u64),
        Tree::U64I32(tree) => contains!(tree, u64),
        Tree::U64I64(tree) => contains!(tree, u64),
        Tree::U32x64(tree) => contains!(tree, u32),
        Tree::U32I64(tree) => contains!(tree, u32),
        Tree::UP64(tree) => contains!(tree, *const c_void),
        Tree::U32F32(tree) => contains!(tree, u32),
        Tree::U32F64(tree) => contains!(tree, u32),
        Tree::MUE32F32(tree) => contains!(tree, EnumKey<u32>),
        Tree::U64F64(tree) => contains!(tree, u64),
        Tree::U64F32(tree) => contains!(tree, u64),
        Tree::UPF64(tree) => contains!(tree, *const c_void),
        Tree::ME64F64(tree) => contains!(tree, EnumKey<i64>),
        Tree::I64F64(tree) => contains!(tree, i64),
    }
}
