use std::{
    ffi::{CString, c_char, c_void},
    hint::black_box,
    time::Duration,
};

use criterion::{Criterion, SamplingMode};
use libloading::Library;

#[derive(Default)]
#[repr(C)]
struct Bench {
    state: *mut c_void,
    once: Option<unsafe extern "C" fn(*mut c_void) -> f64>,
    verify: Option<unsafe extern "C" fn(*mut c_void) -> bool>,
    drop_state: Option<unsafe extern "C" fn(*mut c_void)>,
}

impl Drop for Bench {
    fn drop(&mut self) {
        if let Some(drop_state) = self.drop_state {
            // SAFETY: the fixture owns this state and outlives the callback.
            unsafe { drop_state(self.state) };
        }
    }
}

type Prepare = unsafe extern "C" fn(i64, *const c_char, bool, bool, *mut Bench) -> bool;

mod support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut c = Criterion::default().configure_from_args();
    let (path, isa) = support::fixture("unrolled_dot")?;
    let target = match isa.as_str() {
        "AVX2" => 1 << 9,
        "AVX3_ZEN4" => 1 << 6,
        _ => return Err("not an approved baseline target".into()),
    };
    // SAFETY: the fixture remains loaded until all benchmark states are dropped.
    let library = unsafe { Library::new(path)? };
    let prepare: Prepare = unsafe { *library.get(b"fairway_unrolled_dot_prepare")? };
    for kind in ["Float", "Double", "Int32"] {
        let type_name = CString::new(kind)?;
        for (simd, name) in [(false, "Scalar"), (true, "SIMD")] {
            let mut group =
                c.benchmark_group(format!("unrolled-dot/{isa}/{kind}/{name}/10000x100000"));
            group.sampling_mode(SamplingMode::Flat);
            for (label, rust) in [("Highway", false), ("Fairway", true)] {
                group.bench_function(label, |b| {
                    let mut state = Bench::default();
                    assert!(
                        unsafe { prepare(target, type_name.as_ptr(), simd, rust, &mut state) },
                        "original unrolled dot setup failed"
                    );
                    let once = state.once.expect("original repeated operation");
                    let verify = state.verify.expect("original dot validator");
                    b.iter_custom(|iters| {
                        (0..iters)
                            .map(|_| {
                                Duration::from_secs_f64(black_box(unsafe { once(state.state) }))
                            })
                            .sum()
                    });
                    assert!(unsafe { verify(state.state) }, "original dot check failed");
                });
            }
            group.finish();
        }
    }
    c.final_summary();
    Ok(())
}
