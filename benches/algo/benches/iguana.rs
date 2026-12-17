//! Criterion timing for Highway's pinned Dickens throughput workload.

use core::{ffi::c_void, hint::black_box, ptr::NonNull};
use criterion::{Criterion, Throughput};
use libloading::Library;
use std::cell::OnceCell;

type Raw = *mut c_void;
type Prepare = unsafe extern "C" fn(Raw);
type PrepareDecode = unsafe extern "C" fn(Raw, bool);
type Encode = unsafe extern "C" fn(Raw, bool) -> usize;
type Decode = unsafe extern "C" fn(Raw, bool, bool) -> usize;
type Delete = unsafe extern "C" fn(Raw);

struct Fixture(NonNull<c_void>, Delete);
impl Drop for Fixture {
    fn drop(&mut self) {
        // SAFETY: the original fixture owns this pointer and remains loaded.
        unsafe { (self.1)(self.0.as_ptr()) };
    }
}

mod support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut c = Criterion::default().configure_from_args();
    let (path, isa) = support::fixture("iguana")?;
    let target = match isa.as_str() {
        "AVX2" => 1_i64 << 9,
        "AVX3_ZEN4" => 1_i64 << 6,
        "NEON" => 1_i64 << 28,
        _ => return Err("unknown Highway target".into()),
    };
    #[cfg(target_arch = "aarch64")]
    if isa == "NEON"
        && !matches!(
            fairytile::dispatch::Tier::best(),
            fairytile::dispatch::Tier::Neon(_)
        )
    {
        return Err("Fairway's native target does not match the original NEON workload".into());
    }

    // SAFETY: the caller passes only the workspace-built C++ fixture with
    // this ABI. Criterion uses its single fixture on the calling thread.
    let library = unsafe { Library::new(path)? };
    unsafe {
        let select = library.get::<unsafe extern "C" fn(i64) -> bool>(b"fairway_iguana_select")?;
        if !select(target) {
            return Err("required Highway ISA unavailable".into());
        }
        let create = library.get::<unsafe extern "C" fn() -> Raw>(b"fairway_iguana_new")?;
        let delete = *library.get::<Delete>(b"fairway_iguana_delete")?;
        let input = library.get::<unsafe extern "C" fn() -> u64>(b"fairway_iguana_input_bytes")?();
        let fixture = OnceCell::new();
        let fixture = || {
            fixture
                .get_or_init(|| Fixture(NonNull::new(create()).expect("Dickens fixture"), delete))
                .0
                .as_ptr()
        };
        let enc_prepare = library.get::<Prepare>(b"fairway_iguana_prepare_encode")?;
        let encode = library.get::<Encode>(b"fairway_iguana_encode_run")?;
        let dec_prepare = library.get::<Prepare>(b"fairway_iguana_prepare_decode")?;
        let dec_case = library.get::<PrepareDecode>(b"fairway_iguana_prepare_decode_case")?;
        let dec_check = library.get::<PrepareDecode>(b"fairway_iguana_verify_decode")?;
        let decode = library.get::<Decode>(b"fairway_iguana_decode_run")?;

        for placement in 1..=5 {
            let prepared = OnceCell::new();
            let mut g = c.benchmark_group(format!("iguana/dickens/{isa}/encode/{placement}"));
            g.throughput(Throughput::Bytes(input));
            for (series, fairway) in [("Fairway", true), ("Highway", false)] {
                g.bench_function(series, |b| {
                    let f = fixture();
                    prepared.get_or_init(|| enc_prepare(f));
                    b.iter(|| black_box(encode(f, fairway)));
                });
            }
            g.finish();
        }

        let retained = OnceCell::new();
        for (phase, scalar) in [("decode-static", false), ("decode-scalar", true)] {
            let prepared = OnceCell::new();
            let mut ran = [false; 2];
            let mut g = c.benchmark_group(format!("iguana/dickens/{isa}/{phase}"));
            g.throughput(Throughput::Bytes(input));
            for (series, fairway) in [("Fairway", true), ("Highway", false)] {
                g.bench_function(series, |b| {
                    let f = fixture();
                    retained.get_or_init(|| {
                        // Construct the original retained stream even when all encode IDs were filtered.
                        enc_prepare(f);
                        black_box(encode(f, true));
                        black_box(encode(f, false));
                        dec_prepare(f);
                    });
                    prepared.get_or_init(|| dec_case(f, scalar));
                    b.iter(|| black_box(decode(f, fairway, scalar)));
                    ran[usize::from(fairway)] = true;
                });
            }
            g.finish();
            if prepared.get().is_some() {
                let f = fixture();
                for (i, ran) in ran.into_iter().enumerate() {
                    if !ran {
                        black_box(decode(f, i != 0, scalar));
                    }
                }
                dec_check(f, scalar);
            }
        }
    }
    c.final_summary();
    Ok(())
}
