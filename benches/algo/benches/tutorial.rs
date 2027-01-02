use std::{ffi::c_void, hint::black_box};

use criterion::{Criterion, Throughput};
use libloading::Library;

#[derive(Default)]
#[repr(C)]
struct Bench {
    state: *mut c_void,
    count: usize,
    run: Option<unsafe extern "C" fn(*mut c_void, usize) -> u64>,
    verify: Option<unsafe extern "C" fn(*mut c_void, usize)>,
    drop_state: Option<unsafe extern "C" fn(*mut c_void)>,
}

impl Drop for Bench {
    fn drop(&mut self) {
        if let Some(drop) = self.drop_state {
            // SAFETY: this is the state created by the supplied fixture.
            unsafe { drop(self.state) };
        }
    }
}

type Prepare = unsafe extern "C" fn(i64, u32, bool, *mut Bench) -> bool;

use fairway_bench_algo as support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut c = Criterion::default().configure_from_args();
    let (path, isa) = support::fixture("tutorial")?;
    let target = support::baseline_target(&isa)?;
    // SAFETY: the benchmark states and callbacks do not outlive the library.
    let lib = unsafe { Library::new(path)? };
    let prepare: Prepare = unsafe { *lib.get(b"fairway_tutorial_prepare")? };
    for (mode, name) in ["dot", "delta"].into_iter().enumerate() {
        let mut group = c.benchmark_group(format!("tutorial/{isa}/{name}/3456"));
        group.throughput(Throughput::Elements(3456));
        for (label, rust) in [("Highway", false), ("Fairway", true)] {
            group.bench_function(label, |b| {
                let mut bench = Bench::default();
                if !unsafe { prepare(target, mode as u32, rust, &mut bench) } || bench.count != 3456
                {
                    panic!("original tutorial setup unavailable");
                }
                let run = black_box(bench.run.expect("original callback missing"));
                let verify = bench.verify.expect("original verifier missing");
                // Original verifier is untimed. The stock delta verifier reports
                // diagnostics and the stock dot verifier aborts on a mismatch.
                unsafe {
                    black_box(run(bench.state, bench.count));
                    verify(bench.state, bench.count);
                }
                let count = bench.count;
                b.iter(|| black_box(unsafe { run(bench.state, black_box(count)) }));
                unsafe { verify(bench.state, bench.count) };
            });
        }
        group.finish();
    }
    c.final_summary();
    Ok(())
}
