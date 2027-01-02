//! ISA-independent literal schedules shared by the macro host and the SIMD target.
#![no_std]
#![forbid(unsafe_code)]
mod narrow;
mod network;
mod shape;
mod xor;

pub use narrow::{PackRoute, PackShift, pack_routes};
pub use network::{column_pairs, merge_steps};
pub use shape::{MAX_LANES, MAX_ROWS, MAX_UNROLL, NetworkOp, NetworkShape};
pub use xor::{compose_xor, low_endpoints, xor_partner};
