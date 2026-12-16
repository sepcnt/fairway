use std::{ffi::c_void, hint::black_box, time::Duration};

use criterion::{Criterion, SamplingMode, Throughput};
use libloading::Library;

type Prepare = unsafe extern "C" fn(i64, u32, bool) -> *mut c_void;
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
    let (path, isa) = support::fixture("stream_triad")?;
    let rows = ["Scalar", "SIMD", "Threaded scalar", "Threaded SIMD"];
    let target = match isa.as_str() {
        "AVX2" => 1 << 9,
        "AVX3_ZEN4" => 1 << 6,
        _ => return Err("not an approved baseline target".into()),
    };
    // SAFETY: the fixture's ABI owns each state until drop, and the library
    // stays open until every benchmark callback and state has been released.
    let library = unsafe { Library::new(path)? };
    let prepare: Prepare = unsafe { *library.get(b"fairway_stream_triad_prepare")? };
    let once: Once = unsafe { *library.get(b"fairway_stream_triad_once")? };
    let validate: Validate = unsafe { *library.get(b"fairway_stream_triad_validate")? };
    let drop_state: DropState = unsafe { *library.get(b"fairway_stream_triad_drop")? };
    let native_target: unsafe extern "C" fn() -> i64 =
        unsafe { *library.get(b"fairway_cuckoo_native_target")? };
    if unsafe { native_target() } != target {
        return Err("linked Fairway ISA does not match the selected original target".into());
    }
    for (variant, row) in rows.into_iter().enumerate() {
        let mut group = criterion.benchmark_group(format!("stream-triad/{isa}/{row}/20000025"));
        group.sampling_mode(SamplingMode::Flat);
        group.throughput(Throughput::Bytes(3 * 4 * 20_000_025));
        for (label, rust) in [("Highway", false), ("Fairway", true)] {
            group.bench_function(label, |b| {
                b.iter_custom(|iters| {
                    let mut elapsed = Duration::ZERO;
                    for _ in 0..iters {
                        let ptr = unsafe { prepare(target, variant as u32, rust) };
                        assert!(
                            !ptr.is_null(),
                            "original Stream Triad setup/validation failed"
                        );
                        let state = Live(ptr, drop_state);
                        elapsed += Duration::from_secs_f64(black_box(unsafe { once(state.0) }));
                        assert!(
                            unsafe { validate(state.0) },
                            "original aggregate validator failed"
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
