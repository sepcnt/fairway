//! Vertically bit-packed integer blocks (Highway contrib/bit_pack).
//!
//! The [`CopyOutput`](crate::algo::CopyOutput) contract supports initialized or uninitialized output.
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
