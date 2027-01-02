//! Typed SIMD dispatch, lane operations and static network lowering.
#![forbid(unsafe_code)]
pub mod bits;
pub mod compress;
pub mod dispatch;
pub mod lanes;
pub mod network;
pub mod register;
pub use bits::{PackedField, VerticalBits};
pub use compress::CompressWindow;
pub use fairytile_macros::{
    base_case_networks, merge_rows, pack_routes, sort_columns, sorting_network, unroll,
};
pub use fairytile_schedule::{PackRoute, pack_routes};
pub use lanes::{LaneXor, overlapping_tail};
pub mod unroller;
