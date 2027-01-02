//! FFI for the pinned engine-only adapter move test.
use super::ValueBits;
use core::ffi::c_void;
use fairway::btree::{BTreeMap, BTreeSet, EnumKey, SharedTree, TreeHandle, TreeKey, TreeValue};

trait AbiKey: TreeKey {
    fn decode(key: u64) -> Self;
}

impl AbiKey for u32 {
    fn decode(key: u64) -> Self {
        key as Self
    }
}
impl AbiKey for i64 {
    fn decode(key: u64) -> Self {
        key as Self
    }
}
impl AbiKey for u64 {
    fn decode(key: u64) -> Self {
        key
    }
}
impl AbiKey for EnumKey<i64> {
    fn decode(key: u64) -> Self {
        Self(key as i64)
    }
}
impl AbiKey for *mut c_void {
    fn decode(key: u64) -> Self {
        core::ptr::with_exposed_provenance_mut(key as usize)
    }
}
impl AbiKey for *const u64 {
    fn decode(key: u64) -> Self {
        core::ptr::with_exposed_provenance(key as usize)
    }
}

trait Engine {
    fn clone_box(&self) -> Box<dyn Engine>;
    fn insert(&mut self, key: u64, value: u64);
    fn contains(&self, key: u64) -> bool;
    fn len(&self) -> usize;
    fn root(&self) -> usize;
}

impl<K: AbiKey + 'static> Engine for BTreeSet<K> {
    fn clone_box(&self) -> Box<dyn Engine> {
        Box::new(self.clone())
    }
    fn insert(&mut self, key: u64, _value: u64) {
        self.insert(K::decode(key));
    }
    fn contains(&self, key: u64) -> bool {
        self.contains(&K::decode(key))
    }
    fn len(&self) -> usize {
        self.len()
    }
    fn root(&self) -> usize {
        self.physical_root_address()
    }
}

impl<K: AbiKey + 'static, V: TreeValue + ValueBits + 'static> Engine for BTreeMap<K, V> {
    fn clone_box(&self) -> Box<dyn Engine> {
        Box::new(self.clone())
    }
    fn insert(&mut self, key: u64, value: u64) {
        self.insert_unique(K::decode(key), V::from_word(value));
    }
    fn contains(&self, key: u64) -> bool {
        self.contains_key(&K::decode(key))
    }
    fn len(&self) -> usize {
        self.len()
    }
    fn root(&self) -> usize {
        self.physical_root_address()
    }
}

#[derive(Default)]
struct Contents(Option<Box<dyn Engine>>);

impl Clone for Contents {
    fn clone(&self) -> Self {
        Self(self.0.as_deref().map(Engine::clone_box))
    }
}

struct View {
    shape: u32,
    adapter: TreeHandle<Contents>,
}

fn new_engine(shape: u32) -> Box<dyn Engine> {
    match shape {
        0 => Box::new(BTreeSet::<u32>::new()),
        1 => Box::new(BTreeSet::<i64>::new()),
        2 => Box::new(BTreeSet::<*mut c_void>::new()),
        3 => Box::new(BTreeSet::<EnumKey<i64>>::new()),
        4 => Box::new(BTreeMap::<u32, u64>::new()),
        5 => Box::new(BTreeMap::<u64, f64>::new()),
        6 => Box::new(BTreeMap::<*const u64, u64>::new()),
        _ => unreachable!("pinned adapter shape"),
    }
}

#[unsafe(no_mangle)]
extern "C" fn fairway_btree_external_create() -> *mut c_void {
    Box::into_raw(Box::new(SharedTree::new(Contents::default()))).cast()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_btree_external_free(state: *mut c_void) {
    // SAFETY: the C++ state is the unique owner of this opaque allocation.
    drop(unsafe { Box::from_raw(state.cast::<SharedTree<Contents>>()) });
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_btree_view_create(shape: u32, state: *const c_void) -> *mut c_void {
    let adapter = if state.is_null() {
        TreeHandle::owned(Contents::default())
    } else {
        // SAFETY: external state outlives the attachment call.
        unsafe { &*state.cast::<SharedTree<Contents>>() }.attach()
    };
    Box::into_raw(Box::new(View { shape, adapter })).cast()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_btree_view_free(view: *mut c_void) {
    // SAFETY: the C++ adapter owns the view allocation.
    drop(unsafe { Box::from_raw(view.cast::<View>()) });
}

#[repr(C)]
struct State {
    root: usize,
    size: usize,
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_btree_view_state(view: *const c_void) -> State {
    // SAFETY: the handle is a live shared view.
    unsafe { &*view.cast::<View>() }.adapter.read(|tree| {
        tree.0
            .as_deref()
            .map_or(State { root: 0, size: 0 }, |engine| State {
                root: engine.root(),
                size: engine.len(),
            })
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_btree_view_insert(view: *mut c_void, key: u64, value: u64) {
    // SAFETY: the C++ adapter borrows the handle exclusively for this call.
    let view = unsafe { &mut *view.cast::<View>() };
    let shape = view.shape;
    view.adapter.write(|tree| {
        tree.0
            .get_or_insert_with(|| new_engine(shape))
            .insert(key, value)
    });
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_btree_view_contains(view: *const c_void, key: u64) -> bool {
    // SAFETY: the handle is a live shared view and no reference escapes.
    unsafe { &*view.cast::<View>() }
        .adapter
        .read(|tree| tree.0.as_deref().is_some_and(|engine| engine.contains(key)))
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_btree_view_clear(view: *mut c_void) {
    // SAFETY: the C++ adapter borrows the handle exclusively for this call.
    unsafe { &mut *view.cast::<View>() }
        .adapter
        .write(|tree| tree.0 = None);
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_btree_view_take(view: *mut c_void) -> *mut c_void {
    // SAFETY: the source handle is uniquely borrowed, not freed here.
    let view = unsafe { &mut *view.cast::<View>() };
    Box::into_raw(Box::new(View {
        shape: view.shape,
        adapter: view.adapter.take_owned(),
    }))
    .cast()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_btree_view_move(dest: *mut c_void, source: *mut c_void) {
    if dest != source {
        // SAFETY: distinct live handle allocations, even if they share state.
        let (dest, source) = unsafe { (&mut *dest.cast::<View>(), &mut *source.cast::<View>()) };
        dest.adapter.move_from(&mut source.adapter);
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_btree_view_copy(dest: *mut c_void, source: *const c_void) {
    if !core::ptr::eq(dest, source) {
        // SAFETY: distinct live handle allocations, even if they share state.
        let (dest, source) = unsafe { (&mut *dest.cast::<View>(), &*source.cast::<View>()) };
        dest.adapter.copy_from(&source.adapter);
    }
}
