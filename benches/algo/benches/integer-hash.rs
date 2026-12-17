//! Criterion adapter for the original four integer-hash workloads.
use core::{ffi::c_void, hint::black_box};
use criterion::{Criterion, Throughput};
use fairway::hash::integer::{Moremur, Triple32, WeakTwoMul, WeakXmx};
use libloading::Library;
use std::env;

type One = unsafe extern "C" fn(u64, u64) -> u64;
type Batch = unsafe extern "C" fn(u64, *mut c_void, usize, usize) -> u64;

#[derive(Clone, Copy)]
#[repr(C)]
struct Ops {
    one: Option<One>,
    batch: Option<Batch>,
}

const KEYS: usize = 4096;

#[repr(align(128))]
struct Aligned<T>([T; KEYS]);

macro_rules! case {
    ($one:ident, $batch:ident, $name:ident, $ty:ty) => {
        #[inline(never)]
        unsafe extern "C" fn $one(key: u64, input: u64) -> u64 {
            $name::new(key as $ty).hash(input as $ty).into()
        }

        #[inline(never)]
        unsafe extern "C" fn $batch<const SCALAR: bool>(
            key: u64,
            buffer: *mut c_void,
            count: usize,
            input: usize,
        ) -> u64 {
            // SAFETY: the paired driver owns an aligned initialized buffer
            // with the matching lane type for this case. The input index is
            // the original Unpredictable1 result (0 or 1).
            let buffer = unsafe { core::slice::from_raw_parts_mut(buffer.cast::<$ty>(), count) };
            let hash = $name::new(key as $ty);
            if SCALAR {
                hash.hash_slice_scalar(buffer);
            } else {
                hash.hash_slice(buffer);
            }
            unsafe { *buffer.get_unchecked(input) }.into()
        }
    };
}

case!(triple_one, triple_batch, Triple32, u32);
case!(twomul_one, twomul_batch, WeakTwoMul, u32);
case!(moremur_one, moremur_batch, Moremur, u64);
case!(xmx_one, xmx_batch, WeakXmx, u64);

type Case = (&'static str, usize, One, Batch, Batch);
const CASES: [Case; 4] = [
    (
        "Triple32",
        4,
        triple_one,
        triple_batch::<true>,
        triple_batch::<false>,
    ),
    (
        "WeakTwoMul",
        4,
        twomul_one,
        twomul_batch::<true>,
        twomul_batch::<false>,
    ),
    (
        "Moremur",
        8,
        moremur_one,
        moremur_batch::<true>,
        moremur_batch::<false>,
    ),
    ("WeakXMX", 8, xmx_one, xmx_batch::<true>, xmx_batch::<false>),
];

mod support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut c = Criterion::default().configure_from_args();
    let (path, isa) = support::fixture("integer_hash")?;
    let fairway = env::var("FAIRWAY_INTEGER_HASH_MODE").unwrap_or_else(|_| "scalar".into());
    let target = match isa.as_str() {
        "AVX2" => 1_i64 << 9,
        "AVX3_ZEN4" => 1_i64 << 6,
        "NEON" => 1_i64 << 28,
        _ => return Err("unsupported original target".into()),
    };
    let matching_simd = match (isa.as_str(), fairytile::dispatch::Tier::best()) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX2", fairytile::dispatch::Tier::Avx2(_))
        | ("AVX3_ZEN4", fairytile::dispatch::Tier::Avx512(_)) => true,
        #[cfg(target_arch = "aarch64")]
        ("NEON", fairytile::dispatch::Tier::Neon(_)) => true,
        _ => false,
    };
    let scalar = match fairway.as_str() {
        "scalar" => true,
        "simd" if matching_simd => false,
        _ => return Err("Fairway mode does not match the requested fixture".into()),
    };
    // SAFETY: the argument is the standalone paired fixture built from the
    // pinned source. Hold the library for all uses of its function pointers.
    let lib = unsafe { Library::new(path)? };
    let prepare = unsafe {
        *lib.get::<unsafe extern "C" fn(i64, u32, *mut Ops, *mut u64, *mut usize) -> bool>(
            b"fairway_integer_hash_prepare",
        )?
    };
    let input =
        unsafe { *lib.get::<unsafe extern "C" fn() -> u64>(b"fairway_integer_hash_input")? };
    for (kind, (name, bytes, fw_one, scalar_batch, simd_batch)) in CASES.into_iter().enumerate() {
        let fw_batch = if scalar { scalar_batch } else { simd_batch };
        let mut ops = Ops {
            one: None,
            batch: None,
        };
        let mut key = 0;
        let mut count = 0;
        if !unsafe { prepare(target, kind as u32, &mut ops, &mut key, &mut count) } || count != KEYS
        {
            return Err("pinned target or workload shape unavailable".into());
        }
        let highway_one = ops.one.ok_or("missing original one-key operation")?;
        let highway_batch = ops.batch.ok_or("missing original bulk operation")?;
        let mut latency =
            c.benchmark_group(format!("integer-hash/{fairway}-vs-{isa}/{name}/latency"));
        let latency_input = unsafe { input() };
        for (label, fun) in [("Fairway", fw_one), ("Highway", highway_one)] {
            let fun = black_box(fun);
            latency.bench_function(label, |b| {
                b.iter(|| unsafe { fun(black_box(key), black_box(latency_input)) });
            });
        }
        latency.finish();

        // The original mutates one aligned buffer repeatedly.
        // Fork only the initial original generator output for the two series.
        let initial = std::array::from_fn(|_| unsafe { input() });
        let index = unsafe { input() } as usize;
        let mut bulk =
            c.benchmark_group(format!("integer-hash/{fairway}-vs-{isa}/{name}/throughput"));
        bulk.throughput(Throughput::Bytes((count * bytes) as u64));
        for (label, fun) in [("Fairway", fw_batch), ("Highway", highway_batch)] {
            let fun = black_box(fun);
            macro_rules! run {
                ($t:ty) => {{
                    let mut values = Aligned(initial.map(|x| x as $t));
                    let ptr = values.0.as_mut_ptr().cast::<c_void>();
                    bulk.bench_function(label, |b| {
                        b.iter(|| unsafe { fun(black_box(key), black_box(ptr), count, index) });
                    });
                }};
            }
            if bytes == 4 {
                run!(u32);
            } else {
                run!(u64);
            }
        }
        bulk.finish();
    }
    c.final_summary();
    Ok(())
}
