//! Paired scalar Criterion for the stock Cuckoo throughput sweep.

use core::{ffi::c_void, hint::black_box};
use criterion::{Criterion, Throughput};
use libloading::Library;

type Prepare = unsafe extern "C" fn(i64, usize, bool, bool, bool, bool, *mut CuckooBench) -> bool;

#[derive(Default)]
#[repr(C)]
struct CuckooBench {
    state: *mut c_void,
    run: Option<unsafe extern "C" fn(*mut c_void) -> u64>,
    valid: Option<unsafe extern "C" fn(*const c_void) -> bool>,
    drop: Option<unsafe extern "C" fn(*mut c_void)>,
    bytes: usize,
    workers: usize,
}

impl Drop for CuckooBench {
    fn drop(&mut self) {
        if let Some(drop) = self.drop {
            // SAFETY: the fixture transferred ownership to this object.
            unsafe { drop(self.state) };
        }
    }
}

impl CuckooBench {
    fn load(
        prepare: Prepare,
        target: i64,
        count: usize,
        u16_mode: bool,
        pow2: bool,
        rust: bool,
        native: bool,
    ) -> Option<Self> {
        let mut suite = Self::default();
        // SAFETY: repr(C) output matches the fixture.
        unsafe { prepare(target, count, u16_mode, pow2, rust, native, &mut suite) }.then_some(suite)
    }

    fn accepted(&self) -> bool {
        // SAFETY: live opaque state and the fixture's matching callbacks.
        unsafe {
            (self.run.expect("original worker pass"))(self.state);
            (self.valid.expect("original all-members check"))(self.state)
        }
    }
}

use std::{cell::OnceCell, env};

#[path = "cuckoo/build.rs"]
mod build;
mod support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut c = Criterion::default().configure_from_args();
    let (path, isa) = support::fixture("cuckoo")?;
    let native = env::var_os("FAIRWAY_CUCKOO_NATIVE").is_some();
    let mode = if native { "native" } else { "scalar" };
    let target = match isa.as_str() {
        "AVX2" => 1_i64 << 9,
        "AVX3_ZEN4" => 1_i64 << 6,
        _ => return Err("unknown original ISA".into()),
    };
    // SAFETY: the caller supplies the pinned fixture with the matching ABI.
    let lib = unsafe { Library::new(path)? };
    if native {
        let rust_target =
            unsafe { lib.get::<unsafe extern "C" fn() -> i64>(b"fairway_cuckoo_native_target")?() };
        if rust_target != target {
            return Err(
                format!("linked Fairway target {rust_target:#x} does not match {isa}").into(),
            );
        }
    }
    let prepare = unsafe { *lib.get::<Prepare>(b"fairway_cuckoo_prepare")? };
    let workers =
        unsafe { lib.get::<unsafe extern "C" fn() -> usize>(b"fairway_cuckoo_workers")?() };
    // The stock enabled sweeps: decimal sizes use default
    // power-of-two geometry; binary sizes exercise both original layouts.
    let mut rows = Vec::new();
    for n in [10_000, 100_000, 1_000_000, 10_000_000] {
        rows.extend([(n, false, true), (n, true, true)]);
    }
    for n in (15..=22).map(|bits| 1_usize << bits) {
        rows.extend([
            (n, false, true),
            (n, false, false),
            (n, true, true),
            (n, true, false),
        ]);
    }
    for (count, u16_mode, pow2) in rows {
        let algorithm = if u16_mode { "Cuckoo16" } else { "Cuckoo" };
        let geometry = if pow2 { "pow2" } else { "odd" };
        let name = format!("cuckoo/{mode}-vs-{isa}/{algorithm}/{geometry}/{count}");
        let pair = OnceCell::new();
        let mut group = c.benchmark_group(&name);
        let bytes = count * size_of::<u32>() * workers;
        group.throughput(Throughput::Bytes(bytes as u64));
        for (label, rust) in [("Fairway", true), ("Highway", false)] {
            group.bench_function(label, |b| {
                let (fairway, highway) = pair.get_or_init(|| {
                    let highway =
                        CuckooBench::load(prepare, target, count, u16_mode, pow2, false, native)
                            .unwrap_or_else(|| {
                                panic!("{name}: original stock table build unavailable")
                            });
                    let fairway =
                        CuckooBench::load(prepare, target, count, u16_mode, pow2, true, native)
                            .unwrap_or_else(|| panic!("{name}: Fairway table build failed"));
                    assert!(
                        fairway.bytes == bytes
                            && highway.bytes == bytes
                            && fairway.workers == workers
                            && highway.workers == workers
                            && workers <= 8,
                        "{name}: worker/byte mismatch or over the cap"
                    );
                    assert!(
                        highway.accepted() && fairway.accepted(),
                        "{name}: stock all-members gate failed"
                    );
                    (fairway, highway)
                });
                let suite = if rust { fairway } else { highway };
                let run = black_box(suite.run.expect("original worker pass"));
                b.iter(|| unsafe { run(suite.state) });
            });
        }
        group.finish();
    }
    build::register(&mut c, &lib, &isa, target)?;
    c.final_summary();
    Ok(())
}
