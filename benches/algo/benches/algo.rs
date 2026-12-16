//! Criterion adapter for the pinned optional 10K Algo workloads.
use core::{ffi::c_void, hint::black_box, mem::MaybeUninit, ptr::NonNull, slice};
use criterion::Criterion;
use fairway::algo::{CopyElement, Equal, UniqueElement, copy_if, unique};
use fairytile::dispatch::Tier;
use libloading::Library;
use std::time::{Duration, Instant};

const SIZE: usize = 10_000;
const INNER: usize = 500; // pinned 5_000_000 / 10_000
const RANDOM: &[usize] = &[0, 10, 20, 50, 80, 90, 100];
const FIXED: &[usize] = &[1, 31, 63, 127, 255, 511];

type Raw = *mut c_void;
type New = unsafe extern "C" fn(usize, usize, u8, usize, u64) -> Raw;
type Prepare = unsafe extern "C" fn(Raw) -> *const Raw;
type Highway = unsafe extern "C" fn(Raw) -> usize;
type Delete = unsafe extern "C" fn(Raw);

struct Batch {
    raw: NonNull<c_void>,
    delete: Delete,
}
impl Drop for Batch {
    fn drop(&mut self) {
        // SAFETY: the handle is live and owned by this object.
        unsafe { (self.delete)(self.raw.as_ptr()) };
    }
}

fn rust_unique<T: UniqueElement>(buffers: &[Raw]) -> usize {
    let mut total = 0;
    for &buf in buffers {
        // SAFETY: the shim allocated this uniquely owned typed 10K buffer,
        // and the paired series only access the batch serially.
        let data = unsafe { slice::from_raw_parts_mut(buf.cast::<T>(), SIZE) };
        total += unique(data);
    }
    total
}

fn rust_copy_if<T: CopyElement + From<u8>>(buffers: &[Raw]) -> usize {
    let mut total = 0;
    for &[input, output] in buffers.as_chunks::<2>().0 {
        // SAFETY: the fixture supplies two aligned, disjoint buffers per row.
        // The generator initializes input only; the output may be uninitialized.
        let input = unsafe { slice::from_raw_parts(input.cast::<T>(), SIZE) };
        let output = unsafe { slice::from_raw_parts_mut(output.cast::<MaybeUninit<T>>(), SIZE) };
        total += copy_if(input, output, Equal(T::from(1))).expect("original output capacity");
    }
    total
}

mod support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut c = Criterion::default()
        .without_plots()
        .sample_size(10)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2))
        .configure_from_args();
    let (path, isa) = support::fixture("algo")?;
    let target = match (isa.as_str(), Tier::best()) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX2", Tier::Avx2(_)) => 1 << 9,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX3_SPR", Tier::Avx512(_)) => 1 << 4,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX3_ZEN4", Tier::Avx512(_)) => 1 << 6,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX3_DL", Tier::Avx512(_)) => 1 << 7,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX3", Tier::Avx512(_)) => 1 << 8,
        #[cfg(target_arch = "aarch64")]
        ("NEON", Tier::Neon(_)) => 1 << 28,
        _ => return Err("requested Highway ISA does not match Fairway build/host".into()),
    };
    // SAFETY: the argument must be the workspace's pinned fixture shared object.
    let library = unsafe { Library::new(path)? };
    let (new, prepare, highway, delete, seed) = unsafe {
        let pick = library.get::<unsafe extern "C" fn(i64) -> i64>(b"fairway_algo_target")?;
        if pick(target) != target {
            return Err("pinned fixture cannot select the exact Highway ISA".into());
        }
        (
            *library.get::<New>(b"fairway_algo_batch_new")?,
            *library.get::<Prepare>(b"fairway_algo_batch_prepare")?,
            *library.get::<Highway>(b"fairway_algo_batch_highway")?,
            *library.get::<Delete>(b"fairway_algo_batch_delete")?,
            *library.get::<unsafe extern "C" fn() -> u64>(b"fairway_algo_seed")?,
        )
    };
    type Run = fn(&[Raw]) -> usize;
    let unique_lanes: [(&str, usize, Run); 4] = [
        ("u8", 1, rust_unique::<u8>),
        ("i16", 2, rust_unique::<i16>),
        ("i32", 4, rust_unique::<i32>),
        ("i64", 8, rust_unique::<i64>),
    ];
    let copy_lanes: [(&str, usize, Run); 3] = [
        ("i16", 2, rust_copy_if::<i16>),
        ("i32", 4, rust_copy_if::<i32>),
        ("i64", 8, rust_copy_if::<i64>),
    ];
    for (op, id, distribution, params, lanes, buffers_per_row) in [
        (
            "unique",
            0,
            "random-runs",
            RANDOM,
            unique_lanes.as_slice(),
            1,
        ),
        ("unique", 1, "fixed-runs", FIXED, unique_lanes.as_slice(), 1),
        (
            "copy-if",
            2,
            "random-density",
            RANDOM,
            copy_lanes.as_slice(),
            2,
        ),
    ] {
        for &(name, width, run) in lanes {
            for &p in params {
                let case = format!("{name}/{distribution}/{p}");
                let bench_id = format!("algo/{op}/{SIZE}/{isa}/{case}");
                let rng = unsafe { seed() };
                let mut group = c.benchmark_group(bench_id);
                for (candidate, rust) in [("Fairway", true), ("Highway", false)] {
                    group.bench_function(candidate, |b| {
                        let raw = NonNull::new(unsafe { new(width, SIZE, id, p, rng) })
                            .expect("pinned fixture allocation failed");
                        let batch = Batch { raw, delete };
                        b.iter_custom(|iters| {
                            let mut time = Duration::ZERO;
                            for _ in 0..iters {
                                // Refresh each distinct input buffer, outside timing.
                                let ptrs = unsafe {
                                    slice::from_raw_parts(
                                        prepare(batch.raw.as_ptr()),
                                        INNER * buffers_per_row,
                                    )
                                };
                                let start = Instant::now();
                                let total = if rust {
                                    run(ptrs)
                                } else {
                                    unsafe { highway(batch.raw.as_ptr()) }
                                };
                                time += start.elapsed();
                                black_box(total);
                            }
                            time
                        });
                    });
                }
                group.finish();
            }
        }
    }
    c.final_summary();
    Ok(())
}
