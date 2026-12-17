//! Test-derived Base64 timing, approved separately from stock benchmarks.

use core::{ffi::c_void, hint::black_box, ptr::NonNull, slice};
use criterion::{Criterion, Throughput};
use fairway::base64;
use fairytile::dispatch::Tier;
use libloading::Library;

#[repr(C)]
struct Row {
    input: *const u8,
    output: *mut u8,
    size: usize,
    capacity: usize,
}

type Raw = *mut c_void;
type Run = unsafe extern "C" fn(*const Row, usize, bool) -> usize;
type Delete = unsafe extern "C" fn(Raw);

struct Batch(NonNull<c_void>, Delete);
impl Drop for Batch {
    fn drop(&mut self) {
        // SAFETY: the fixture remains loaded for the lifetime of the batch.
        unsafe { (self.1)(self.0.as_ptr()) };
    }
}

unsafe extern "C" fn fairway_phase(rows: *const Row, count: usize, decode: bool) -> usize {
    // SAFETY: the bound C++ fixture owns the nonempty row array and its
    // disjoint initialized input/output allocations until this call returns.
    let rows = unsafe { slice::from_raw_parts(rows, count) };
    rows.iter()
        .map(|row| {
            let input = if row.size == 0 {
                &[]
            } else {
                // SAFETY: see fixture extent contract above.
                unsafe { slice::from_raw_parts(row.input, row.size) }
            };
            let output = if row.capacity == 0 {
                &mut []
            } else {
                // SAFETY: the disjoint output span is exclusive to this row.
                unsafe { slice::from_raw_parts_mut(row.output, row.capacity) }
            };
            if decode {
                base64::decode(input, output).map_or(0, |size| size * 2 + 1)
            } else {
                base64::encode(input, output).unwrap_or(0)
            }
        })
        .sum()
}

#[path = "support/real_base64.rs"]
mod real_base64;
mod support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if let Some(path) = std::env::var_os("FAIRWAY_BENCH_BASE64_INPUT") {
        return real_base64::run(std::path::Path::new(&path));
    }
    let mut c = Criterion::default().configure_from_args();
    let (path, isa) = support::fixture("base64")?;
    let target = match (isa.as_str(), Tier::best()) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX2", Tier::Avx2(_)) => 1 << 9,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX3_ZEN4", Tier::Avx512(_)) => 1 << 6,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX3", Tier::Avx512(_)) => 1 << 8,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX3_SPR", Tier::Avx512(_)) => 1 << 4,
        #[cfg(target_arch = "aarch64")]
        ("NEON", Tier::Neon(_)) => 1 << 28,
        _ => return Err("requested Highway ISA does not match Fairway build/host".into()),
    };
    // SAFETY: use only the matching workspace-built C++ fixture.
    let library = unsafe { Library::new(path)? };
    let (new, bytes, rows, run, delete) = unsafe {
        let select = library.get::<unsafe extern "C" fn(i64) -> i64>(b"fairway_base64_target")?;
        if select(target) != target {
            return Err("required Highway target unavailable".into());
        }
        (
            *library.get::<unsafe extern "C" fn(u32, bool) -> Raw>(b"fairway_base64_new")?,
            *library.get::<unsafe extern "C" fn(Raw) -> usize>(b"fairway_base64_bytes")?,
            *library.get::<unsafe extern "C" fn(Raw) -> usize>(b"fairway_base64_rows")?,
            *library
                .get::<unsafe extern "C" fn(Raw, Option<Run>) -> usize>(b"fairway_base64_run")?,
            *library.get::<Delete>(b"fairway_base64_delete")?,
        )
    };
    for (id, name, decode) in [
        (0, "known-vectors/encode", false),
        (0, "known-vectors/decode", true),
        (1, "lengths-0-to-257/encode", false),
        (1, "lengths-0-to-257/decode", true),
        (2, "malformed/decode", true),
    ] {
        let raw = NonNull::new(unsafe { new(id, decode) }).ok_or("missing original group")?;
        let batch = Batch(raw, delete);
        let mut g = c.benchmark_group(format!("base64/test-derived/{isa}/{name}"));
        let count = unsafe { rows(raw.as_ptr()) } as u64;
        let input_bytes = unsafe { bytes(raw.as_ptr()) } as u64;
        g.throughput(if id == 2 {
            Throughput::Elements(count)
        } else {
            Throughput::Bytes(input_bytes)
        });
        for (series, phase) in [("Fairway", Some(fairway_phase as Run)), ("Highway", None)] {
            g.bench_function(series, |b| {
                b.iter(|| black_box(unsafe { run(batch.0.as_ptr(), phase) }));
            });
        }
        g.finish();
    }
    c.final_summary();
    Ok(())
}
