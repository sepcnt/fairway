//! Vertically bit-packed integer blocks (Highway contrib/bit_pack).
//!
//! The [`CopyOutput`](crate::algo::CopyOutput) contract supports initialized or uninitialized output.

// Select the wire-format row independently of the CPU. Short rows keep
// the host ISA. Limit each row to a single native packet: expanding a
// wide layout into several registers bloats the native kernel on NEON.
macro_rules! dispatch_rows {
    ($ty:ty, $lanes:expr, $run:ident) => {
        fairytile::select_simd!(
            s,
            avx512 => dispatch_rows!(@on $ty, $lanes, $run, s, Avx512),
            avx2 => dispatch_rows!(@on $ty, $lanes, $run, s, Avx2),
            neon => dispatch_rows!(@on $ty, $lanes, $run, s, Neon),
            portable => dispatch_rows!(@on $ty, $lanes, $run, s, Portable),
            scalar => $run!(),
        )
    };
    (@on $ty:ty, $lanes:expr, $run:ident, $s:ident, $backend:ident) => {{
        let native = <typed_kernel!(@type $backend) as fearless_simd::Simd>::u8s::LEN;
        match $lanes.checked_mul(size_of::<$ty>())? {
            16 => $run!($s, $backend, V128),
            32 if native >= 32 => $run!($s, $backend, V256),
            64 if native >= 64 => $run!($s, $backend, V512),
            _ => $run!(),
        }
    }};
}

mod narrow;
mod wide;
mod word;
pub use narrow::{
    pack8, pack8_blocks, pack8_blocks_fitting, pack16, pack16_blocks, pack16_blocks_fitting,
    unpack8, unpack8_blocks, unpack16, unpack16_blocks,
};
pub use wide::{
    pack32, pack32_blocks, pack64, pack64_blocks, unpack32, unpack32_blocks, unpack64,
    unpack64_blocks,
};
/// Select raw bit packing or frame-of-reference packing.
#[derive(Clone, Copy)]
pub enum Packing<T> {
    Fixed,
    FrameOfReference(T),
}
