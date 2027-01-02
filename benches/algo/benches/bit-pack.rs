//! Criterion adapter for the pinned full-width bit-pack round trip.
use core::{ffi::c_void, hint::black_box, mem::MaybeUninit, ptr::NonNull, slice};
use criterion::{Criterion, Throughput};
use fairway::bit_pack::{
    Packing, pack8_blocks_fitting, pack16_blocks_fitting, pack32_blocks, pack64_blocks,
    unpack8_blocks, unpack16_blocks, unpack32_blocks, unpack64_blocks,
};
use libloading::Library;
use std::time::Duration;

type Raw = *mut c_void;
type Phase = unsafe extern "C" fn(*const c_void, Raw, usize, usize, usize, usize, bool);
type Delete = unsafe extern "C" fn(Raw);

struct Batch(NonNull<c_void>, Delete);
impl Drop for Batch {
    fn drop(&mut self) {
        // SAFETY: the handle is owned by this guard and the fixture is still live.
        unsafe { (self.1)(self.0.as_ptr()) };
    }
}

type Case = (usize, usize, Phase);

// Pick the const-generic callback when the fixture is created, just as
// Highway picks a Pack<BITS> instantiation. Keep width dispatch out of Run.
macro_rules! cases {
    ($ty:ty, $pack:ident, $unpack:ident $(, $mode:expr)?; $($bits:literal),+) => {{
        unsafe extern "C" fn phase<const BITS: usize>(
            input: *const c_void,
            output: Raw,
            lanes: usize,
            _size: usize,
            _bits: usize,
            blocks: usize,
            pack: bool,
        ) {
            let raw = lanes * <$ty>::BITS as usize;
            let packed = lanes * BITS;
            let (read, write) = if pack { (raw, packed) } else { (packed, raw) };
            // SAFETY: each callback is paired with its own (size, bits)
            // fixture, which owns disjoint full blocks for both phases.
            let input = unsafe { slice::from_raw_parts(input.cast::<$ty>(), read * blocks) };
            let output = unsafe {
                slice::from_raw_parts_mut(output.cast::<MaybeUninit<$ty>>(), write * blocks)
            };
            if pack {
                $pack::<BITS>(input, output, lanes, blocks $(, $mode)?)
            } else {
                $unpack::<BITS>(input, output, lanes, blocks $(, $mode)?)
            }
            .expect("original block shape");
        }
        &[$((size_of::<$ty>(), $bits, phase::<$bits> as Phase)),+]
    }};
}

const CASES: [&[Case]; 4] = [
    cases!(u8, pack8_blocks_fitting, unpack8_blocks; 1, 2, 3, 4, 5, 6, 7, 8),
    cases!(u16, pack16_blocks_fitting, unpack16_blocks;
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
    cases!(u32, pack32_blocks, unpack32_blocks, Packing::Fixed; 1, 2, 6, 11, 16, 31, 32),
    cases!(u64, pack64_blocks, unpack64_blocks, Packing::Fixed; 1, 5, 12, 16, 27, 31, 33, 41, 61),
];

use fairway_bench_algo as support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut c = Criterion::default()
        .without_plots()
        .sample_size(10)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2))
        .configure_from_args();
    let (path, isa) = support::fixture("bit_pack")?;
    let target = support::highway_target(&isa)?;
    // SAFETY: the provided file must be this workspace's paired fixture.
    let library = unsafe { Library::new(path)? };
    let (new, bytes, run, delete) = unsafe {
        let select = library.get::<unsafe extern "C" fn(i64) -> i64>(b"fairway_bit_pack_target")?;
        if select(target) != target {
            return Err("required Highway target not available".into());
        }
        (
            *library.get::<unsafe extern "C" fn(usize, usize) -> Raw>(b"fairway_bit_pack_new")?,
            *library.get::<unsafe extern "C" fn(Raw) -> usize>(b"fairway_bit_pack_bytes")?,
            *library
                .get::<unsafe extern "C" fn(Raw, Option<Phase>) -> u64>(b"fairway_bit_pack_run")?,
            *library.get::<Delete>(b"fairway_bit_pack_delete")?,
        )
    };
    for &(size, bits, callback) in CASES.into_iter().flatten() {
        let row = format!("u{}/{bits}", 8 * size);
        let mut group = c.benchmark_group(format!("bit-pack/{isa}/{row}"));
        for (series, phase) in [("Fairway", Some(callback)), ("Highway", None)] {
            let raw = NonNull::new(unsafe { new(size, bits) })
                .ok_or("fixture could not create original width")?;
            let batch = Batch(raw, delete);
            group.throughput(Throughput::Bytes(unsafe { bytes(raw.as_ptr()) } as u64));
            group.bench_function(series, |b| {
                b.iter(|| black_box(unsafe { run(batch.0.as_ptr(), phase) }));
            });
        }
        group.finish();
    }
    c.final_summary();
    Ok(())
}
