//! Criterion timing adapters for pinned Highway sort workloads.
use std::{
    borrow::Cow,
    collections::BTreeSet,
    ffi::{CStr, OsStr},
    path::Path,
    time::Duration,
};

use criterion::{BenchmarkGroup, BenchmarkId, Throughput, measurement::WallTime};
use fairway_highway_sort_shim::{
    fairway_ips4o_for_upstream_test, fairway_scalar_base_case, fairway_scalar_for_upstream_test,
    fairway_scalar_index_for_upstream_test, fairway_scalar_partition, with_ips4o_bench_pool,
};
use libloading::Library;

/// IDs admitted by the selected pinned fixture before Criterion registration.
pub struct SortCases<'a>(BTreeSet<&'a str>);

impl<'a> SortCases<'a> {
    pub fn new(ids: impl IntoIterator<Item = &'a str>) -> Result<Self, String> {
        let mut unique = BTreeSet::new();
        for id in ids {
            if !unique.insert(id) {
                return Err(format!("duplicate sort case: {id}"));
            }
        }
        if unique.is_empty() {
            return Err("no sort cases for the selected fixture".into());
        }
        Ok(Self(unique))
    }

    fn register_original_timed(
        &self,
        group: &mut BenchmarkGroup<'_, WallTime>,
        id: &str,
        mut fairway: impl FnMut(u64) -> Duration,
        mut highway: impl FnMut(u64) -> Duration,
    ) {
        assert!(self.0.contains(id), "sort case was not admitted");
        group.bench_function(BenchmarkId::new("Fairway", id), |b| {
            b.iter_custom(&mut fairway);
        });
        group.bench_function(BenchmarkId::new("Highway", id), |b| {
            b.iter_custom(&mut highway);
        });
    }
}

mod native {
    use core::ffi::c_void;

    pub(super) type Direct = unsafe extern "C" fn(u32, u32, bool, *mut c_void, usize, usize);
    pub(super) type Indexed = unsafe extern "C" fn(
        u32,
        u32,
        bool,
        bool,
        *const c_void,
        usize,
        usize,
        *mut u64,
        *mut c_void,
    );
    pub(super) type TargetAt = unsafe extern "C" fn(usize) -> i64;
    pub(super) type TargetName = unsafe extern "C" fn(i64) -> *const core::ffi::c_char;
    pub(super) type SetTarget = unsafe extern "C" fn(i64);
    pub(super) type WarmSizes = unsafe extern "C" fn(u32, *mut usize, usize) -> usize;
    pub(super) type WarmFlags = unsafe extern "C" fn(i64) -> u32;
    pub(super) type StockSingleAvailable = unsafe extern "C" fn() -> bool;
    pub(super) type StockSingleSamples = unsafe extern "C" fn(u64, Option<Direct>) -> f64;
    pub(super) type MicroFlags = unsafe extern "C" fn() -> u32;
    pub(super) type BaseSamples = unsafe extern "C" fn(u32, u64, Option<Direct>) -> f64;
    pub(super) type Partition = unsafe extern "C" fn(u32, bool, *mut c_void, usize, *const c_void);
    pub(super) type PartitionSamples = unsafe extern "C" fn(u32, u64, Option<Partition>) -> f64;
    pub(super) type ColdAvailable = unsafe extern "C" fn() -> bool;
    pub(super) type ColdSamples = unsafe extern "C" fn(u64, Option<Direct>) -> f64;
    pub(super) type WarmSamples =
        unsafe extern "C" fn(u32, u32, u32, usize, u64, Option<Direct>, Option<Indexed>) -> f64;
}

#[derive(Clone)]
pub struct WarmCase {
    operation: u32,
    kind: u32,
    distribution: u32,
    n: usize,
    id: Cow<'static, str>,
    key_bytes: u64,
}

impl WarmCase {
    pub fn id(&self) -> &str {
        &self.id
    }

    fn bytes_per_iteration(&self) -> u64 {
        let inner_reps = if self.n <= 128 { 30 } else { 1 };
        self.key_bytes * self.n as u64 * inner_reps
    }
}

macro_rules! sizes {
    ($op:literal, $kind:literal, $bytes:literal, $name:literal, $dist:literal, $d:literal; $($n:literal),+ $(,)?) => {
        [$(WarmCase {
            operation: $op,
            kind: $kind,
            distribution: $dist,
            n: $n,
            id: Cow::Borrowed(concat!("sort/", $name, "/", $d, "/", stringify!($n))),
            key_bytes: $bytes,
        }),+]
    };
}

macro_rules! row {
    ($op:literal, $kind:literal, $bytes:literal, $name:literal) => {
        [
            sizes!($op, $kind, $bytes, $name, 0, "uniform8"; 2, 4, 8, 16, 32, 64, 128, 10000, 1000000),
            sizes!($op, $kind, $bytes, $name, 2, "uniform32"; 2, 4, 8, 16, 32, 64, 128, 10000, 1000000),
        ]
    };
}

const WARM_ROWS: &[[[WarmCase; 9]; 2]] = &[
    row!(0, 7, 4, "direct/f32/asc"),
    row!(0, 3, 4, "direct/i32/desc"),
    row!(0, 5, 8, "direct/i64/asc"),
    row!(0, 6, 2, "direct/f16/desc"),
    row!(0, 9, 16, "direct/u128/asc"),
    row!(0, 11, 16, "direct/kv64/asc"),
    row!(1, 7, 4, "argsort/f32/asc"),
    row!(1, 3, 4, "argsort/i32/asc"),
    row!(1, 8, 8, "argsort/f64/asc"),
    row!(2, 7, 4, "stable-argsort/f32/asc"),
    row!(2, 3, 4, "stable-argsort/i32/asc"),
    row!(2, 8, 8, "stable-argsort/f64/asc"),
];

/// Workload rows for a target admitted by the original warm driver.
pub fn warm_cases(has_f16: bool, has_f64: bool, has_128: bool) -> impl Iterator<Item = WarmCase> {
    WARM_ROWS
        .iter()
        .flatten()
        .flatten()
        .filter(move |case| match case.kind {
            6 => has_f16,
            8 => has_f64,
            9 | 11 => has_128,
            _ => true,
        })
        .cloned()
}

/// The index matches the extracted pinned Highway enum.
#[derive(Clone, Copy)]
#[repr(u32)]
pub enum WarmMode {
    Default,
    OneMillion,
    TenThousand,
    AllSmall,
    SmallPow2,
    SmallBetween,
    Pow4,
    Pow10,
}

impl WarmMode {
    pub const ALL: [Self; 8] = [
        Self::Default,
        Self::OneMillion,
        Self::TenThousand,
        Self::AllSmall,
        Self::SmallPow2,
        Self::SmallBetween,
        Self::Pow4,
        Self::Pow10,
    ];
}

#[derive(Clone, Copy)]
pub struct Target(i64);

impl Target {
    pub const fn raw(self) -> i64 {
        self.0
    }
}

#[derive(Clone, Copy)]
pub struct MicroCase {
    id: &'static str,
    kind: u32,
    operation: MicroOperation,
}

#[derive(Clone, Copy)]
enum MicroOperation {
    Base,
    Partition,
    PackedPartition,
}

impl MicroCase {
    pub fn id(self) -> &'static str {
        self.id
    }

    /// A pinned optional partition row has a raw, odd lane boundary for
    /// two-lane records. It is not equivalent to a rounded slice of keys.
    pub fn has_fairway_counterpart(self) -> bool {
        !matches!(self.operation, MicroOperation::PackedPartition)
    }
}

const fn micro_case(id: &'static str, kind: u32, operation: MicroOperation) -> MicroCase {
    MicroCase {
        id,
        kind,
        operation,
    }
}

const MICRO_CASES: &[MicroCase] = &[
    micro_case("sort/base/f32/asc/uniform32", 7, MicroOperation::Base),
    micro_case("sort/base/i64/desc/uniform32", 5, MicroOperation::Base),
    micro_case("sort/base/u128/asc/uniform32", 9, MicroOperation::Base),
    micro_case(
        "sort/partition/f32/desc/uniform8",
        7,
        MicroOperation::Partition,
    ),
    micro_case(
        "sort/partition/i32/desc/uniform8",
        3,
        MicroOperation::Partition,
    ),
    micro_case(
        "sort/partition/i64/desc/uniform8",
        5,
        MicroOperation::Partition,
    ),
    micro_case(
        "sort/partition/u128/asc/uniform8",
        9,
        MicroOperation::PackedPartition,
    ),
    micro_case(
        "sort/partition/kv64/asc/uniform8",
        11,
        MicroOperation::PackedPartition,
    ),
];

pub struct SortAdapter {
    micro_flags: native::MicroFlags,
    micro_base: native::BaseSamples,
    micro_partition: native::PartitionSamples,
    target_at: native::TargetAt,
    target_name: native::TargetName,
    set_target: native::SetTarget,
    warm_flags: native::WarmFlags,
    warm_sizes: native::WarmSizes,
    cold_available: native::ColdAvailable,
    cold: native::ColdSamples,
    sample: native::WarmSamples,
    library: Library,
}

impl SortAdapter {
    /// Load the pinned Release Highway benchmark adapter.
    ///
    /// # Safety
    /// `path` must point to the build of this checkout's C++ adapter with the
    /// matching ABI and native target representation. The caller must register
    /// only rows admitted by that target's original driver gates.
    pub unsafe fn open(path: &Path) -> Result<Self, libloading::Error> {
        // SAFETY: the caller selects the pinned adapter with this ABI;
        // retain the library for the lifetime of the symbol.
        let library = unsafe { Library::new(path)? };
        // SAFETY: all symbols come from the selected matching adapter.
        unsafe { Self::load_symbols(library) }
    }

    unsafe fn load_symbols(library: Library) -> Result<Self, libloading::Error> {
        macro_rules! get {
            ($name:literal) => {
                // SAFETY: the caller supplied the corresponding native adapter.
                *unsafe { library.get(concat!("fairway_hwy_", $name, "\0").as_bytes())? }
            };
        }
        Ok(Self {
            micro_flags: get!("micro_flags"),
            micro_base: get!("micro_base"),
            micro_partition: get!("micro_partition"),
            target_at: get!("target_at"),
            target_name: get!("target_name"),
            set_target: get!("set_target"),
            warm_flags: get!("warm_flags"),
            warm_sizes: get!("warm_sizes"),
            cold_available: get!("cold_available"),
            cold: get!("cold_samples"),
            sample: get!("warm_samples"),
            library,
        })
    }

    /// Capture the original target sweep before pinning any individual row.
    pub fn targets(&self) -> impl Iterator<Item = Target> + '_ {
        (0..).map_while(|index| {
            // SAFETY: the native adapter handles the end of the target list.
            let target = unsafe { (self.target_at)(index) };
            (target != 0).then_some(Target(target))
        })
    }

    pub fn target_name(&self, target: Target) -> String {
        // SAFETY: Highway returns a static C string for all target ids.
        unsafe { CStr::from_ptr((self.target_name)(target.0)) }
            .to_string_lossy()
            .into_owned()
    }

    /// Select the comparison preset. On Zen 4 a native SIMD benchmark
    /// must not compare against the generic AVX3 preset.
    pub fn comparison_target(&self, requested: Option<&OsStr>) -> Result<Target, &'static str> {
        let named = |name: &OsStr| {
            self.targets()
                .find(|target| self.target_name(*target).as_str() == name)
        };
        let forced_avx2 = cfg!(feature = "internal-force-avx2");
        let default = if forced_avx2 {
            named(OsStr::new("AVX2"))
        } else {
            named(OsStr::new("AVX3_ZEN4")).or_else(|| self.targets().next())
        };
        let target = match requested {
            Some(name) => named(name),
            None => default,
        }
        .ok_or("requested Highway target is unavailable")?;
        let name = self.target_name(target);
        if (name == "AVX2") != forced_avx2 {
            return Err(
                "use internal-force-avx2 for an AVX2 pair and the default build for native-width pairs",
            );
        }
        if !forced_avx2 && named(OsStr::new("AVX3_ZEN4")).is_some() && name != "AVX3_ZEN4" {
            return Err("on this Zen 4 host native Fairway must be paired with Highway AVX3_ZEN4");
        }
        Ok(target)
    }

    /// # Safety
    /// Physical hardware support must match the captured target list of this
    /// library instance; all benchmark reads occur serially in this process.
    pub unsafe fn select_target(&self, target: Target) {
        // SAFETY: caller supplies a supported target and serial access.
        unsafe { (self.set_target)(target.0) };
    }

    /// Uses the stock platform flags for the currently selected target.
    pub fn selected_warm_cases(&self, target: Target) -> impl Iterator<Item = WarmCase> {
        // SAFETY: harmless feature flags from the pinned adapter.
        let flags = unsafe { (self.warm_flags)(target.0) };
        warm_cases(flags & 2 != 0, flags & 4 != 0, flags & 8 != 0).filter(move |_| flags & 1 != 0)
    }

    pub fn selected_warm_mode_cases(&self, target: Target, mode: WarmMode) -> Vec<WarmCase> {
        // SAFETY: enum discriminants mirror the pinned C++ selector; a null
        // pointer with length zero queries the required storage.
        let count = unsafe { (self.warm_sizes)(mode as u32, std::ptr::null_mut(), 0) };
        let mut sizes = vec![0; count];
        // SAFETY: the initialized vector supplies count writable size_t slots.
        unsafe { (self.warm_sizes)(mode as u32, sizes.as_mut_ptr(), count) };
        let mut rows = Vec::new();
        for template in self.selected_warm_cases(target).filter(|case| case.n == 2) {
            let (prefix, _) = template.id().rsplit_once('/').expect("warm row size");
            rows.extend(sizes.iter().map(|&n| WarmCase {
                id: Cow::Owned(format!("{prefix}/{n}")),
                n,
                ..template.clone()
            }));
        }
        rows
    }

    /// The union of all original warm presets, retaining each workload ID once.
    pub fn original_warm_cases(&self, target: Target) -> Vec<WarmCase> {
        let mut seen = std::collections::HashSet::new();
        self.selected_warm_cases(target)
            .chain(
                WarmMode::ALL
                    .into_iter()
                    .flat_map(|mode| self.selected_warm_mode_cases(target, mode)),
            )
            .filter(|case| seen.insert(case.id.clone()))
            .collect()
    }

    /// Keep the independently linked Highway VQSort leaf on the chosen ISA.
    ///
    /// # Safety
    /// No other thread may modify either adapter's dispatch during a run.
    pub unsafe fn pin_ips4o_leaf(
        &self,
        target: Target,
    ) -> Result<libloading::Library, Box<dyn std::error::Error>> {
        use std::ffi::{CStr, c_char};
        let path = std::env::var_os("FAIRWAY_IPS4O_LEAF_DSO")
            .ok_or("hybrid mode requires the pinned Highway VQSort leaf adapter")?;
        // SAFETY: this exact pinned DT_NEEDED DSO exposes these documented
        // symbols and must remain live while the caller runs sequentially.
        let leaf = unsafe { libloading::Library::new(path)? };
        let reported = unsafe {
            let set = leaf.get::<unsafe extern "C" fn(i64)>(b"fairway_hwy_set_target")?;
            let actual =
                leaf.get::<unsafe extern "C" fn() -> *const c_char>(b"fairway_hwy_input_target")?;
            set(target.0);
            CStr::from_ptr(actual()).to_str()?.to_owned()
        };
        if reported != self.target_name(target) {
            return Err(format!("C++ leaf dispatch target mismatch: {reported}").into());
        }
        eprintln!("C++ VQSort leaf dispatch: {reported}");
        Ok(leaf)
    }

    pub fn stock_single_available(&self) -> Result<bool, libloading::Error> {
        // SAFETY: a stock fixture supplied to open has this ABI; this only
        // queries the selected Highway target. Hybrid never needs this symbol.
        let available = unsafe {
            self.library
                .get::<native::StockSingleAvailable>(b"fairway_hwy_stock_single_available\0")?
        };
        Ok(unsafe { available() })
    }

    pub fn selected_micro_cases(&self) -> impl Iterator<Item = MicroCase> {
        // SAFETY: this only reads the pinned optional benchmark's target gate.
        let flags = unsafe { (self.micro_flags)() };
        MICRO_CASES.iter().copied().filter(move |case| {
            let bit = match case.operation {
                MicroOperation::Base => 1,
                MicroOperation::Partition | MicroOperation::PackedPartition => 2,
            };
            flags & bit != 0
        })
    }

    /// # Safety
    /// The selected target must support this row. Packed odd-lane rows do
    /// not yet have a Fairway counterpart and must not be registered.
    pub unsafe fn register_micro(
        &self,
        matrix: &SortCases<'_>,
        group: &mut BenchmarkGroup<'_, WallTime>,
        case: MicroCase,
    ) {
        let timed = |iterations, fairway: bool| {
            // SAFETY: the original target gate governs the row; the native
            // workload keeps all key and pivot memory live for the callback.
            let seconds = unsafe {
                match case.operation {
                    MicroOperation::Base => (self.micro_base)(
                        case.kind,
                        iterations,
                        fairway.then_some(fairway_scalar_base_case),
                    ),
                    MicroOperation::Partition => (self.micro_partition)(
                        case.kind,
                        iterations,
                        fairway.then_some(fairway_scalar_partition),
                    ),
                    MicroOperation::PackedPartition => {
                        unreachable!("no matched odd-lane partition")
                    }
                }
            };
            Duration::from_secs_f64(seconds)
        };
        matrix.register_original_timed(
            group,
            case.id(),
            |iterations| timed(iterations, true),
            |iterations| timed(iterations, false),
        );
    }

    /// Keep the original Criterion ID for the one-worker stock workload.
    pub const STOCK_SINGLE_ID: &'static str = "sort/parallel/i64/asc/uniform32/100000000/1";

    /// # Safety
    /// The active stock fixture must support the one-worker workload.
    pub unsafe fn register_stock_single(
        &self,
        matrix: &SortCases<'_>,
        group: &mut BenchmarkGroup<'_, WallTime>,
    ) -> Result<(), libloading::Error> {
        // SAFETY: callers register this row only with the matching stock fixture.
        let samples = unsafe {
            self.library
                .get::<native::StockSingleSamples>(b"fairway_hwy_stock_single_samples\0")?
        };
        group.throughput(Throughput::Bytes(800_000_000));
        let timed = |iterations, kernel| {
            // SAFETY: the fixture owns the live buffers passed to the kernel.
            Duration::from_secs_f64(unsafe { samples(iterations, kernel) })
        };
        matrix.register_original_timed(
            group,
            Self::STOCK_SINGLE_ID,
            |iterations| timed(iterations, Some(fairway_scalar_for_upstream_test)),
            |iterations| timed(iterations, None),
        );
        Ok(())
    }

    /// # Safety
    /// `case` must be supported by the active target of this adapter.
    pub unsafe fn register_warm(
        &self,
        matrix: &SortCases<'_>,
        group: &mut BenchmarkGroup<'_, WallTime>,
        case: &WarmCase,
    ) {
        group.throughput(Throughput::Bytes(case.bytes_per_iteration()));
        matrix.register_original_timed(
            group,
            case.id(),
            |iterations| self.warm_duration(case, iterations, true),
            |iterations| self.warm_duration(case, iterations, false),
        );
    }

    /// Pair only the opt-in hybrid path against the hybrid fixture.
    ///
    /// # Safety
    /// The selected original case must be enabled on the pinned hybrid target.
    pub unsafe fn register_ips4o_warm(
        &self,
        matrix: &SortCases<'_>,
        group: &mut BenchmarkGroup<'_, WallTime>,
        case: &WarmCase,
    ) {
        group.throughput(Throughput::Bytes(case.bytes_per_iteration()));
        matrix.register_original_timed(
            group,
            case.id(),
            |iterations| {
                with_ips4o_bench_pool(|| {
                    self.warm_sample(
                        case,
                        iterations,
                        Some(fairway_ips4o_for_upstream_test),
                        None,
                    )
                })
            },
            |iterations| self.warm_duration(case, iterations, false),
        );
    }

    fn warm_duration(&self, case: &WarmCase, iterations: u64, fairway: bool) -> Duration {
        self.warm_sample(
            case,
            iterations,
            fairway.then_some(fairway_scalar_for_upstream_test),
            fairway.then_some(fairway_scalar_index_for_upstream_test),
        )
    }

    fn warm_sample(
        &self,
        case: &WarmCase,
        iterations: u64,
        direct: Option<native::Direct>,
        index: Option<native::Indexed>,
    ) -> Duration {
        // SAFETY: the admitted case selects a compatible ABI. C++ owns
        // its aligned initialized arrays for all Rust callback lifetimes.
        let seconds = unsafe {
            (self.sample)(
                case.kind,
                case.operation,
                case.distribution,
                case.n,
                iterations,
                direct,
                index,
            )
        };
        // Criterion iter_custom counts one original timed batch per
        // iteration; for <=128 keys a batch contains 30 sort calls.
        Duration::from_secs_f64(seconds)
    }

    pub const COLD_ID: &str = "sort/cold/u64/constant-one-outlier/10000";

    pub fn cold_available(&self) -> bool {
        // SAFETY: the loaded symbol takes no arguments and reports the
        // original platform gate without running a workload.
        unsafe { (self.cold_available)() }
    }

    /// # Safety
    /// Use only on the original first enabled target after the timer gate
    /// succeeds. Run in the separate cold-only process before other benches.
    pub unsafe fn register_cold(
        &self,
        matrix: &SortCases<'_>,
        group: &mut BenchmarkGroup<'_, WallTime>,
    ) {
        group.throughput(Throughput::Bytes(10_000 * 8));
        let timed = |iterations, kernel| {
            // SAFETY: caller supplies the original timing gate; C++ owns the
            // stack array and passes its exclusive borrow to the Rust shim.
            let seconds = unsafe { (self.cold)(iterations, kernel) };
            Duration::from_secs_f64(seconds)
        };
        let mut first_fairway = None;
        let mut first_highway = None;
        matrix.register_original_timed(
            group,
            Self::COLD_ID,
            |n| {
                let elapsed = timed(n, Some(fairway_scalar_for_upstream_test));
                first_fairway.get_or_insert((n, elapsed));
                elapsed
            },
            |n| {
                let elapsed = timed(n, None);
                first_highway.get_or_insert((n, elapsed));
                elapsed
            },
        );
        for (engine, first) in [("Fairway", first_fairway), ("Highway", first_highway)] {
            if let Some((n, elapsed)) = first {
                eprintln!("First cold batch: {engine} {n} iterations {elapsed:?}");
            }
        }
    }
}
