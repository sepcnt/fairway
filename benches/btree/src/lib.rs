//! The original B-tree latency and memory workloads.
mod latency;
mod memory;
mod pair;

pub use pair::register_latency;

use core::ffi::c_void;
use libloading::Library;
use std::{cell::OnceCell, path::Path, ptr::NonNull, time::Duration};

#[repr(u32)]
#[derive(Clone, Copy)]
pub enum Target {
    Avx3Zen4,
    Avx2,
    Avx3,
    Avx3Spr,
    Neon,
}

#[repr(u32)]
#[derive(Clone, Copy)]
pub enum Shape {
    Set32,
    Set64,
    Map32x64,
    Map64xF64,
}

#[repr(u32)]
#[derive(Clone, Copy)]
pub enum Phase {
    Build,
    Find,
    Lower,
    Upper,
    Walk,
    BatchFind,
    BatchLower,
    Insert,
    Erase,
}

#[repr(u32)]
#[derive(Clone, Copy)]
enum Column {
    BuildKeys,
    BuildValues,
    Queries,
    MutationKeys,
    MutationValues,
    MemoryKeys,
    MemoryWorst,
}

#[repr(C)]
struct View {
    ptr: *const c_void,
    len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Counts {
    pub erase: usize,
    pub walk_passes: usize,
    pub walk_steps: usize,
}

#[repr(C)]
pub struct HighwaySample {
    pub seconds: f64,
    pub result: u64,
    pub target: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Footprint {
    pub bytes: usize,
    pub live: usize,
}

impl Footprint {
    pub fn bytes_per_element(self) -> f64 {
        self.bytes as f64 / self.live as f64
    }
}

#[repr(C)]
pub struct HighwayFootprints {
    /// Build, random insert/erase, ascending/descending insert, worst build/insert.
    pub rows: [Footprint; 7],
    pub target: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Expected {
    find: u64,
    lower: u64,
    walk: u64,
    unique_inserts: usize,
}

impl Expected {
    /// Returns only the original assertions applicable to the paired series.
    pub fn for_phase(&self, shape: Shape, phase: Phase) -> Option<u64> {
        match phase {
            Phase::Find => Some(self.find),
            Phase::BatchFind if matches!(shape, Shape::Set32 | Shape::Set64) => Some(self.find),
            Phase::Lower | Phase::BatchLower => Some(self.lower),
            Phase::Walk => Some(self.walk),
            Phase::Insert => Some(self.unique_inserts as u64),
            Phase::Build | Phase::Upper | Phase::BatchFind | Phase::Erase => None,
        }
    }
}

pub struct FairwaySample {
    pub elapsed: Duration,
    pub result: u64,
}

type Create = unsafe extern "C" fn(Shape, usize, bool) -> *mut c_void;
type Destroy = unsafe extern "C" fn(*mut c_void);
type GetColumn = unsafe extern "C" fn(*const c_void, Column) -> View;
type GetCounts = unsafe extern "C" fn(*const c_void) -> Counts;
type GetExpected = unsafe extern "C" fn(*const c_void, Shape) -> Expected;
type GetTarget = unsafe extern "C" fn(Target) -> i64;
type RunHighwayMemory = unsafe extern "C" fn(*const c_void, Shape, i64) -> HighwayFootprints;
type RunHighway = unsafe extern "C" fn(*const c_void, Shape, Phase, i64) -> HighwaySample;

pub struct Adapter {
    _library: Library,
    create: Create,
    destroy: Destroy,
    column: GetColumn,
    counts: GetCounts,
    run_highway: RunHighway,
    expected: GetExpected,
    target: GetTarget,
    run_highway_memory: RunHighwayMemory,
}

impl Adapter {
    /// # Safety
    /// The path must be the matching local adapter built from this workspace;
    /// both its initializers and its C signatures must satisfy their contracts.
    pub unsafe fn open(path: &Path) -> Result<Self, libloading::Error> {
        // SAFETY: provenance and ABI are required by the caller.
        unsafe {
            let library = Library::new(path)?;
            Ok(Self {
                create: *library.get(b"fairway_btree_fixture_create")?,
                destroy: *library.get(b"fairway_btree_fixture_destroy")?,
                column: *library.get(b"fairway_btree_fixture_column")?,
                counts: *library.get(b"fairway_btree_fixture_counts")?,
                run_highway: *library.get(b"fairway_btree_highway_latency")?,
                expected: *library.get(b"fairway_btree_expected")?,
                target: *library.get(b"fairway_btree_highway_target")?,
                run_highway_memory: *library.get(b"fairway_btree_highway_memory")?,
                _library: library,
            })
        }
    }

    pub fn select(&self, requested: Target) -> Option<HighwayTarget<'_>> {
        // SAFETY: the adapter intersects genuine CPU and compiled support.
        let bits = unsafe { (self.target)(requested) };
        (bits != 0).then_some(HighwayTarget {
            adapter: self,
            bits,
        })
    }

    pub fn fixture(&self, shape: Shape, len: usize) -> Option<Fixture<'_>> {
        self.create_fixture(shape, len, false)
    }

    pub fn memory_fixture(&self, shape: Shape, len: usize) -> Option<MemoryFixture<'_>> {
        self.create_fixture(shape, len, true).map(MemoryFixture)
    }

    fn create_fixture(&self, shape: Shape, len: usize, memory: bool) -> Option<Fixture<'_>> {
        // SAFETY: this creates a new, independently owned fixture.
        let ptr = NonNull::new(unsafe { (self.create)(shape, len, memory) })?;
        Some(Fixture {
            ptr,
            shape,
            expected: OnceCell::new(),
            adapter: self,
        })
    }
}

pub struct HighwayTarget<'a> {
    adapter: &'a Adapter,
    bits: i64,
}

impl HighwayTarget<'_> {
    pub fn bits(&self) -> i64 {
        self.bits
    }
}

pub struct Fixture<'a> {
    ptr: NonNull<c_void>,
    shape: Shape,
    expected: OnceCell<Expected>,
    adapter: &'a Adapter,
}

impl Drop for Fixture<'_> {
    fn drop(&mut self) {
        // SAFETY: this handle uniquely owns the created fixture.
        unsafe { (self.adapter.destroy)(self.ptr.as_ptr()) }
    }
}

impl Fixture<'_> {
    pub fn counts(&self) -> Counts {
        // SAFETY: the fixture and its adapter are live.
        unsafe { (self.adapter.counts)(self.ptr.as_ptr()) }
    }

    /// # Safety
    /// T must be the shape's exact C++ scalar type for this column.
    unsafe fn column<T>(&self, column: Column) -> &[T] {
        // SAFETY: the fixture retains the shared, immutable C++ vector; the
        // caller selects exactly its element type.
        unsafe {
            let view = (self.adapter.column)(self.ptr.as_ptr(), column);
            if view.len == 0 {
                &[]
            } else {
                std::slice::from_raw_parts(view.ptr.cast::<T>(), view.len)
            }
        }
    }

    pub fn expected(&self) -> Expected {
        // Both engines and all phases share this immutable input. Build
        // the reference containers once, outside the timed samples.
        *self.expected.get_or_init(|| {
            // SAFETY: the C++ reference reads the matching live latency fixture.
            unsafe { (self.adapter.expected)(self.ptr.as_ptr(), self.shape) }
        })
    }

    pub fn highway(&self, phase: Phase, target: &HighwayTarget<'_>) -> HighwaySample {
        assert!(core::ptr::eq(self.adapter, target.adapter));
        // SAFETY: shape identifies the exact original type used at creation.
        unsafe { (self.adapter.run_highway)(self.ptr.as_ptr(), self.shape, phase, target.bits) }
    }

    pub fn fairway(&self, phase: Phase) -> FairwaySample {
        // SAFETY: the fixed four shape IDs are the four adapter ABI shapes.
        unsafe {
            match self.shape {
                Shape::Set32 => self.set::<u32>(phase),
                Shape::Set64 => self.set::<u64>(phase),
                Shape::Map32x64 => self.map::<u32, u64>(phase),
                Shape::Map64xF64 => self.map::<u64, f64>(phase),
            }
        }
    }
}

pub struct MemoryFixture<'a>(Fixture<'a>);

impl MemoryFixture<'_> {
    pub fn highway(&self, target: &HighwayTarget<'_>) -> HighwayFootprints {
        let fixture = &self.0;
        assert!(core::ptr::eq(fixture.adapter, target.adapter));
        // SAFETY: only a live memory fixture with its original shape reaches here.
        unsafe {
            (fixture.adapter.run_highway_memory)(fixture.ptr.as_ptr(), fixture.shape, target.bits)
        }
    }

    pub fn fairway(&self) -> [Footprint; 7] {
        // SAFETY: the four shapes agree with the fixed C++ memory layout.
        unsafe {
            match self.0.shape {
                Shape::Set32 => self.set::<u32>(),
                Shape::Set64 => self.set::<u64>(),
                Shape::Map32x64 => self.map::<u32, u64>(u64::from),
                Shape::Map64xF64 => self.map::<u64, f64>(|key| key as f64),
            }
        }
    }
}
