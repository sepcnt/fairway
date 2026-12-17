//! Criterion wrapper for the exact original LeMac rows.

use core::{ffi::c_void, hint::black_box, slice};
use criterion::{Criterion, Throughput};
use fairway::hash::lemac::LeMacKey;
use libloading::Library;
use std::env;

type Run = unsafe extern "C" fn(*const c_void, *const [u8; 16], *mut u8, usize, u64) -> u64;
type DropKey = unsafe extern "C" fn(*mut c_void);
type Prepare = unsafe extern "C" fn(
    i64,
    u32,
    *mut Ops,
    *mut u8,
    *mut [u8; 16],
    *mut [u8; 16],
    *mut [usize; 4],
) -> bool;

#[repr(C)]
struct Ops {
    key: *mut c_void,
    run: Option<Run>,
    drop: Option<DropKey>,
}

impl Drop for Ops {
    fn drop(&mut self) {
        if let Some(drop) = self.drop {
            // SAFETY: the fixture returns sole ownership of this handle.
            unsafe { drop(self.key) };
        }
    }
}

const MAX_SIZE: usize = 262144;

struct Aligned(Vec<u8>);

impl Aligned {
    fn new() -> Self {
        Self(vec![0; MAX_SIZE + 127])
    }

    fn data(&mut self) -> &mut [u8] {
        let start = self.0.as_ptr().align_offset(128);
        &mut self.0[start..start + MAX_SIZE]
    }
}

#[inline(never)]
unsafe extern "C" fn fairway<const S: usize, const F: bool, const SCALAR: bool>(
    key: *const c_void,
    nonce: *const [u8; 16],
    data: *mut u8,
    size: usize,
    input: u64,
) -> u64 {
    // SAFETY: the paired benchmark owns initialized, disjoint buffers and a
    // live key of the matching type. All pinned message sizes are nonzero.
    unsafe {
        *data = input as u8;
        let key = &*key.cast::<LeMacKey<S, F>>();
        let message = slice::from_raw_parts(data, size);
        let hash = if SCALAR {
            key.hash_scalar(*nonce, message)
        } else {
            key.hash(*nonce, message)
        };
        hash[0].into()
    }
}

mod support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut criterion = Criterion::default().configure_from_args();
    let path = support::fixture_path("lemac")?;
    let scalar = match env::var("FAIRWAY_LEMAC_MODE")
        .as_deref()
        .unwrap_or("scalar")
    {
        "scalar" => true,
        "native" => false,
        _ => return Err("FAIRWAY_LEMAC_MODE must be scalar or native".into()),
    };
    let mode = if scalar { "scalar" } else { "native" };
    let isa = support::isa();
    let target = match isa.as_str() {
        "AVX2" => 1 << 9,
        "NEON" => 1 << 28,
        _ => return Err("not a pinned LeMac benchmark target".into()),
    };
    #[cfg(target_arch = "aarch64")]
    if isa == "NEON" && !scalar && !std::arch::is_aarch64_feature_detected!("aes") {
        return Err("native NEON LeMac requires ARM AES".into());
    }
    // SAFETY: symbols belong to the pinned workload fixture and its library
    // remains loaded until the final case (including key destruction).
    let lib = unsafe { Library::new(path)? };
    let prepare = unsafe { *lib.get::<Prepare>(b"fairway_lemac_prepare")? };
    let input = unsafe { *lib.get::<unsafe extern "C" fn() -> u64>(b"fairway_lemac_bench_input")? };
    for (kind, label) in ["LeMac-x1", "LeMac-x2", "Fingerprint-x1", "Fingerprint-x2"]
        .into_iter()
        .enumerate()
    {
        let mut original = Aligned::new();
        let mut ours = Aligned::new();
        let mut key = [0; 16];
        let mut nonce = [0; 16];
        let mut sizes = [0; 4];
        let mut ops = Ops {
            key: core::ptr::null_mut(),
            run: None,
            drop: None,
        };
        if !unsafe {
            prepare(
                target,
                kind as u32,
                &mut ops,
                original.data().as_mut_ptr(),
                &mut key,
                &mut nonce,
                &mut sizes,
            )
        } {
            return Err("requested stock LeMac workload unavailable".into());
        }
        let hw = ops.run.ok_or("missing original LeMac operation")?;
        let fw: Run;
        let (full1, full2, fp1, fp2);
        let local: *const c_void = match kind {
            0 => {
                full1 = LeMacKey::<1>::new(key);
                fw = if scalar {
                    fairway::<1, false, true>
                } else {
                    fairway::<1, false, false>
                };
                (&raw const full1).cast()
            }
            1 => {
                full2 = LeMacKey::<2>::new(key);
                fw = if scalar {
                    fairway::<2, false, true>
                } else {
                    fairway::<2, false, false>
                };
                (&raw const full2).cast()
            }
            2 => {
                fp1 = LeMacKey::<1, true>::public();
                fw = if scalar {
                    fairway::<1, true, true>
                } else {
                    fairway::<1, true, false>
                };
                (&raw const fp1).cast()
            }
            _ => {
                fp2 = LeMacKey::<2, true>::public();
                fw = if scalar {
                    fairway::<2, true, true>
                } else {
                    fairway::<2, true, false>
                };
                (&raw const fp2).cast()
            }
        };
        ours.data().copy_from_slice(original.data());
        for size in sizes {
            let mut group =
                criterion.benchmark_group(format!("lemac/{mode}-vs-{isa}/{label}/{size}"));
            group.throughput(Throughput::Bytes(size as u64));
            let sample = unsafe { input() };
            for (participant, run, key, data) in [
                ("Fairway", fw, local, ours.data()),
                ("Highway", hw, ops.key.cast_const(), original.data()),
            ] {
                // Both original and Rust write byte zero and return the first tag byte.
                let run = black_box(run);
                group.bench_function(participant, |b| {
                    b.iter(|| unsafe {
                        run(key, &nonce, data.as_mut_ptr(), size, black_box(sample))
                    })
                });
            }
            group.finish();
        }
    }
    criterion.final_summary();
    Ok(())
}
