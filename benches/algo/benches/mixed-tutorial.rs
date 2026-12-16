use std::{ffi::c_void, hint::black_box, time::Duration};

use criterion::{Criterion, SamplingMode, Throughput};
use libloading::Library;

type Prepare = unsafe extern "C" fn(i64, bool, bool) -> *mut c_void;
type Once = unsafe extern "C" fn(*mut c_void) -> f64;
type Validate = unsafe extern "C" fn(*mut c_void) -> bool;
type DropState = unsafe extern "C" fn(*mut c_void);

struct Live(*mut c_void, DropState);

impl Drop for Live {
    fn drop(&mut self) {
        // SAFETY: the state originated from the live fixture's Prepare.
        unsafe { (self.1)(self.0) };
    }
}

mod support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut criterion = Criterion::default().configure_from_args();
    let (path, isa) = support::fixture("mixed_tutorial")?;
    let target = match isa.as_str() {
        "AVX2" => 1 << 9,
        "AVX3_ZEN4" => 1 << 6,
        _ => return Err("not an approved baseline target".into()),
    };
    // SAFETY: the fixture's ABI owns each state until drop, and the library
    // stays open until every benchmark callback and state has been released.
    let library = unsafe { Library::new(path)? };
    let prepare: Prepare = unsafe { *library.get(b"fairway_mixed_tutorial_prepare")? };
    let once: Once = unsafe { *library.get(b"fairway_mixed_tutorial_once")? };
    let validate: Validate = unsafe { *library.get(b"fairway_mixed_tutorial_verify")? };
    let drop_state: DropState = unsafe { *library.get(b"fairway_mixed_tutorial_drop")? };
    for (simd, row) in [(false, "Scalar"), (true, "SIMD")] {
        let mut group =
            criterion.benchmark_group(format!("mixed-dot-tutorial/{isa}/{row}/10000025"));
        group.sampling_mode(SamplingMode::Flat);
        group.throughput(Throughput::Bytes(2 * 10_000_025));
        for (label, rust) in [("Highway", false), ("Fairway", true)] {
            group.bench_function(label, |b| {
                b.iter_custom(|iters| {
                    let mut elapsed = Duration::ZERO;
                    for _ in 0..iters {
                        let ptr = unsafe { prepare(target, simd, rust) };
                        assert!(!ptr.is_null(), "original mixed dot setup failed");
                        let state = Live(ptr, drop_state);
                        elapsed += Duration::from_secs_f64(black_box(unsafe { once(state.0) }));
                        assert!(
                            unsafe { validate(state.0) },
                            "original mixed dot equality failed"
                        );
                    }
                    elapsed
                });
            });
        }
        group.finish();
    }
    criterion.final_summary();
    Ok(())
}
