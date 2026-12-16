//! Matched Criterion runs of the pinned Highway math executable's exp closures.

use core::{
    ffi::{c_char, c_void},
    hint::black_box,
};
use criterion::Criterion;
use libloading::Library;
use std::env;
use std::ffi::CStr;

type Kernel = unsafe extern "C" fn(usize) -> u64;
type Enumerate = unsafe extern "C" fn(
    i64,
    bool,
    unsafe extern "C" fn(*mut c_void, *const Row),
    *mut c_void,
) -> bool;

#[repr(C)]
#[derive(Clone, Copy)]
struct Row {
    name: *const c_char,
    bits: u32,
    lanes: u32,
    highway: Kernel,
    fairway: Kernel,
    native: Option<Kernel>,
}

unsafe extern "C" fn record(context: *mut c_void, row: *const Row) {
    // SAFETY: enumeration is synchronous, and row is live for this callback.
    unsafe { &mut *context.cast::<Vec<Row>>() }.push(unsafe { *row });
}

mod support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut c = Criterion::default().configure_from_args();
    let isa = support::isa();
    let variant = env::var("FAIRWAY_MATH_VARIANT").unwrap_or_else(|_| "exp-scalar".into());
    let (family, mode) = variant
        .rsplit_once('-')
        .ok_or("expected <family>-scalar or <family>-native")?;
    let native = match mode {
        "scalar" => false,
        "native" => true,
        _ => return Err("expected a scalar or native math implementation".into()),
    };
    let symbol: &[u8] = match (family, native) {
        ("exp", _) => b"fairway_math_exp_enumerate",
        ("log", _) => b"fairway_math_log_enumerate",
        ("hyper", _) => b"fairway_math_hyper_enumerate",
        ("atan", _) => b"fairway_math_atan_enumerate",
        ("tan", true) => b"fairway_math_tan_enumerate",
        _ => return Err("not an original math fixture and implementation".into()),
    };
    let target = match isa.as_str() {
        "AVX2" => 1 << 9,
        "AVX3_ZEN4" => 1 << 6,
        "NEON" => 1 << 28,
        "NEON_WITHOUT_AES" => 1 << 29,
        _ => return Err("not an approved baseline target".into()),
    };
    let path = support::fixture_path(&format!("math_{family}"))?;
    // SAFETY: the fixture stays loaded while its names and callbacks are used.
    let lib = unsafe { Library::new(path)? };
    let enumerate = unsafe { lib.get::<Enumerate>(symbol)? };
    let mut rows = Vec::<Row>::new();
    if !unsafe { enumerate(target, native, record, (&mut rows as *mut Vec<Row>).cast()) } {
        return Err("requested Highway target unavailable".into());
    }
    // Kernel and width subsets are selected by Criterion's benchmark-ID filter.
    for row in rows {
        let name = unsafe { CStr::from_ptr(row.name) }.to_str()?;
        let candidate = if native {
            let Some(run) = row.native else { continue };
            run
        } else {
            row.fairway
        };
        let mode = if native { "simd" } else { "scalar" };
        let mut group = c.benchmark_group(format!(
            "math-{family}-{mode}/{isa}/{name}/f{}x{}",
            row.bits, row.lanes
        ));
        for (label, run) in [("Highway", row.highway), ("Fairway", candidate)] {
            group.bench_function(label, |b| {
                // Original closure receives IDs 0..15. Cycle without changing
                // inputs or precomputing the stock argument mapping.
                let mut input = 0;
                b.iter(|| {
                    let id = black_box(input);
                    input = (input + 1) & 15;
                    black_box(unsafe { run(id) })
                });
            });
        }
        group.finish();
    }
    c.final_summary();
    Ok(())
}
