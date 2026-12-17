//! Criterion adapter for the pinned full-width bit-pack round trip.
use core::{ffi::c_void, hint::black_box, mem::MaybeUninit, ptr::NonNull, slice};
use criterion::{Criterion, Throughput};
use fairway::bit_pack::{
    Packing, pack8_blocks_fitting, pack16_blocks_fitting, pack32_blocks, pack64_blocks,
    unpack8_blocks, unpack16_blocks, unpack32_blocks, unpack64_blocks,
};
use fairytile::dispatch::Tier;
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

unsafe extern "C" fn fairway_phase(
    input: *const c_void,
    output: Raw,
    lanes: usize,
    size: usize,
    bits: usize,
    blocks: usize,
    pack: bool,
) {
    macro_rules! phase {
        ($f:ident, $bits:literal, $input:ident, $output:ident, narrow) => {
            $f::<$bits>($input, $output, lanes, blocks).expect("original block shape");
        };
        ($f:ident, $bits:literal, $input:ident, $output:ident, wide) => {
            $f::<$bits>($input, $output, lanes, blocks, Packing::Fixed)
                .expect("original block shape");
        };
    }
    macro_rules! width {
        ($ty:ty, $pack_op:ident, $unpack_op:ident, $mode:ident, $($n:literal),+) => {{
            let (raw, packed) = (lanes * size * 8, lanes * bits);
            let (read, write) = if pack { (raw, packed) } else { (packed, raw) };
            // SAFETY: the pinned fixture supplies these exact block extents and
            // disjoint buffers. The source is initialized for the current phase.
            let input = unsafe { slice::from_raw_parts(input.cast::<$ty>(), read * blocks) };
            let output = unsafe { slice::from_raw_parts_mut(output.cast::<MaybeUninit<$ty>>(), write * blocks) };
            match bits {
                $($n => {
                    if pack {
                        phase!($pack_op, $n, input, output, $mode);
                    } else {
                        phase!($unpack_op, $n, input, output, $mode);
                    }
                },)+
                _ => unreachable!("not a pinned bit-pack case"),
            }
        }};
    }
    match size {
        1 => width!(
            u8,
            pack8_blocks_fitting,
            unpack8_blocks,
            narrow,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8
        ),
        2 => width!(
            u16,
            pack16_blocks_fitting,
            unpack16_blocks,
            narrow,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16
        ),
        4 => width!(
            u32,
            pack32_blocks,
            unpack32_blocks,
            wide,
            1,
            2,
            6,
            11,
            16,
            31,
            32
        ),
        8 => width!(
            u64,
            pack64_blocks,
            unpack64_blocks,
            wide,
            1,
            5,
            12,
            16,
            27,
            31,
            33,
            41,
            61
        ),
        _ => unreachable!("not a pinned bit-pack lane type"),
    }
}

// The same phase ABI and Fairway kernels as fairway_phase. Only the
// width/bit dispatch is moved out of the original u8/7 round trip.
unsafe extern "C" fn fairway_byte7_phase(
    input: *const c_void,
    output: Raw,
    lanes: usize,
    _size: usize,
    _bits: usize,
    blocks: usize,
    pack: bool,
) {
    let words = lanes * blocks;
    let (read, write) = if pack { (8, 7) } else { (7, 8) };
    // SAFETY: this callback is bound only to the pinned u8/7 fixture.
    // Its disjoint buffers have the full phase extents for all blocks.
    let input = unsafe { slice::from_raw_parts(input.cast::<u8>(), read * words) };
    let output =
        unsafe { slice::from_raw_parts_mut(output.cast::<MaybeUninit<u8>>(), write * words) };
    if pack {
        pack8_blocks_fitting::<7>(input, output, lanes, blocks).expect("original block shape");
    } else {
        unpack8_blocks::<7>(input, output, lanes, blocks).expect("original block shape");
    }
}

mod support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut c = Criterion::default()
        .without_plots()
        .sample_size(10)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2))
        .configure_from_args();
    let (path, isa) = support::fixture("bit_pack")?;
    let target = match (isa.as_str(), Tier::best()) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX2", Tier::Avx2(_)) => 1 << 9,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX3_ZEN4", Tier::Avx512(_)) => 1 << 6,
        #[cfg(target_arch = "aarch64")]
        ("NEON", Tier::Neon(_)) => 1 << 28,
        _ => return Err("requested Highway ISA does not match Fairway build/host".into()),
    };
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
    let bind_byte7 =
        isa == "NEON" && std::env::var_os("FAIRWAY_BIT_PACK_TYPED_7").is_some_and(|v| v == "1");
    for (size, widths) in [
        (1, &[1, 2, 3, 4, 5, 6, 7, 8][..]),
        (
            2,
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16][..],
        ),
        (4, &[1, 2, 6, 11, 16, 31, 32][..]),
        (8, &[1, 5, 12, 16, 27, 31, 33, 41, 61][..]),
    ] {
        for &bits in widths {
            let row = format!("u{}/{bits}", 8 * size);
            let mut group = c.benchmark_group(format!("bit-pack/{isa}/{row}"));
            let fairway = if bind_byte7 && size == 1 && bits == 7 {
                fairway_byte7_phase as Phase
            } else {
                fairway_phase as Phase
            };
            for (series, phase) in [("Fairway", Some(fairway)), ("Highway", None)] {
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
    }
    c.final_summary();
    Ok(())
}
