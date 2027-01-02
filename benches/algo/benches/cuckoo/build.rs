//! Criterion for the original standalone Cuckoo construction interval.

use core::{ffi::c_void, hint::black_box};
use criterion::{BatchSize, Criterion, Throughput};
use libloading::Library;
use std::env;

type Build = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type Drop = unsafe extern "C" fn(*mut c_void);
type Verify = unsafe extern "C" fn(*mut c_void, *const c_void) -> bool;
type Prepare =
    unsafe extern "C" fn(i64, usize, f64, u32, u32, usize, bool, bool, *mut Bench) -> bool;

#[derive(Default)]
#[repr(C)]
struct Bench {
    state: *mut c_void,
    build: Option<Build>,
    drop_table: Option<Drop>,
    verify: Option<Verify>,
    drop_state: Option<Drop>,
}

impl core::ops::Drop for Bench {
    fn drop(&mut self) {
        if let Some(drop) = self.drop_state {
            // SAFETY: state ownership was transferred by the fixture.
            unsafe { drop(self.state) };
        }
    }
}

struct Table(*mut c_void, Drop);
impl core::ops::Drop for Table {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: this handle was returned by the matching builder.
            unsafe { (self.1)(self.0) };
        }
    }
}

pub fn register(
    c: &mut Criterion,
    lib: &Library,
    isa: &str,
    target: i64,
) -> Result<(), Box<dyn std::error::Error>> {
    let keys = env::var("FAIRWAY_CUCKOO_KEYS").map_or(Ok(224_000), |v| v.parse())?;
    let epsilon = env::var("FAIRWAY_CUCKOO_EPSILON").map_or(Ok(1.0), |v| v.parse())?;
    let max_attempts = env::var("FAIRWAY_CUCKOO_MAX_ATTEMPTS").map_or(Ok(200), |v| v.parse())?;
    let pow2 = match env::var("FAIRWAY_CUCKOO_POW2").as_deref().unwrap_or("true") {
        "1" | "true" => true,
        "0" | "false" => false,
        _ => return Err("FAIRWAY_CUCKOO_POW2 must be true or false".into()),
    };
    if keys == 0 {
        return Err("FAIRWAY_CUCKOO_KEYS must be positive".into());
    }
    let prepare = unsafe { *lib.get::<Prepare>(b"fairway_cuckoo_build_prepare")? };
    for width in [1, 2, 4, 8, 16, 32] {
        for (policy, variant) in ["HopcroftKarp", "MinCost", "LocalSearch", "Cuckoo2x2"]
            .into_iter()
            .enumerate()
        {
            let name = format!(
                "cuckoo-build/{isa}/{variant}/{width}/{keys}-{epsilon}-{pow2}-{max_attempts}"
            );
            let setup = |rust| {
                let mut bench = Bench::default();
                // SAFETY: the repr(C) resource transfer is described by Prepare.
                unsafe {
                    prepare(
                        target,
                        keys,
                        epsilon,
                        max_attempts,
                        policy as u32,
                        width,
                        pow2,
                        rust,
                        &mut bench,
                    )
                }
                .then_some(bench)
                .ok_or_else(|| format!("{name}: original target or fixture unavailable"))
            };
            let validate = |bench: &Bench| {
                let build = bench.build.expect("fixture builder");
                let drop = bench.drop_table.expect("fixture table destructor");
                let verify = bench.verify;
                // SAFETY: each callback consumes the paired live fixture or table.
                let table = Table(unsafe { build(bench.state) }, drop);
                if table.0.is_null() {
                    None
                } else {
                    Some(verify.is_none_or(|f| unsafe { f(bench.state, table.0) }))
                }
            };

            let acceptance = std::cell::OnceCell::new();
            let mut group = c.benchmark_group(&name);
            group.throughput(Throughput::Elements(keys as u64));
            for (label, rust) in [("Highway", false), ("Fairway", true)] {
                group.bench_function(label, |b| {
                    acceptance.get_or_init(|| {
                        // Both stock acceptance passes must succeed before timing either side.
                        assert!(
                            validate(&setup(false).unwrap()) == Some(true)
                                && validate(&setup(true).unwrap()) == Some(true),
                            "{name}: original build/lookup gate failed; no comparison"
                        );
                    });
                    // Keep the Cuckoo2x2 worker pool local to one measurement.
                    let bench = setup(rust).unwrap();
                    let build = black_box(bench.build.expect("fixture builder"));
                    let drop = bench.drop_table.expect("fixture table destructor");
                    b.iter_batched(
                        || (),
                        |()| Table(unsafe { build(bench.state) }, drop),
                        BatchSize::PerIteration,
                    )
                });
            }
            group.finish();
        }
    }
    Ok(())
}
